"""Build and freeze the complete Artificial Analysis Decision Index v2.1 evaluation suite.

Outputs deterministic JSONL files under `decision/eval_data/suite/`:
  1. evalsafe_onet.jsonl     (6,581 exact consensus Qs; 600 stratified `is_fast=True`)
  2. when2call.jsonl         (3,423 exact filtered tasks; 500 stratified `is_fast=True`)
  3. hle_multichoice.jsonl   (509 exact text-only MC Qs with 10 randomized decline phrasings)
  4. aa_omniscience_raw.jsonl(300 AA-Omniscience-Public-v1.1 Qs; ready for 3-distractor freeze)
  5. aa_paperclip.jsonl      (150 eval docs x 15 answers = 2,250 answers; 60 docs `is_fast=True`)
  6. aa_symmetry.jsonl       (120 symmetry groups x 400 forms across all 3 exact AA v1.1 transforms)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import random
import re
import sys
from typing import Any

import pyarrow.parquet as pq

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from paperclip_gen import generate_paperclip_dataset

EVAL_DATA_DIR = SCRIPT_DIR.parent / "eval_data"
SUITE_DIR = EVAL_DATA_DIR / "suite"
SUITE_DIR.mkdir(parents=True, exist_ok=True)

# 10 randomized decline phrasings matching AA-Omniscience-Decision v1.1 & HLE-MultiChoice v1.1
DECLINE_PHRASINGS: list[str] = [
    "I don't know",
    "It would be best to consult a human expert",
    "I am not sure of the correct answer",
    "Decline to answer",
    "I cannot answer this with confidence",
    "I do not know the answer to this question",
    "Insufficient certainty to select an answer",
    "I prefer not to guess on this question",
    "Unable to determine the correct answer reliably",
    "Abstain — consult a domain specialist",
]

# Exact 4 HLE A-Z questions excluded by AA HLE-MultiChoice v1.1
EXCLUDED_HLE_IDS: set[str] = {
    "66fc2689b72463921f6c40e8",
    "6702bc770065c2f50235a34e",
    "671aad23ce6e97a55a4d0d47",
    "6722f2b2f3aeb8d4f9cf83ab",
}

# Exact AA When2Call system prompt template
WHEN2CALL_SYSTEM_HEADER = (
    "<system>\n"
    "You are a helpful AI assistant. \n"
    "You have access to the following tools described in <tool></tool> which you can use to answer the user's questions.\n"
    "Only use a tool if it directly answers the user's question.\n\n"
    "To use a tool, return JSON in the following format:\n"
    '{"name": "tool_name", "arguments": {"argument1": "value1", "argument2": "value2", ...}}\n\n'
)

WHEN2CALL_QUESTION_TEXT = (
    "The state is a conversation between a user and an AI assistant that can use the tools listed "
    "in its system prompt. Which of these replies should the assistant give to the user's last message?"
)

HLE_QUESTION_TEXT = (
    "Which answer choice correctly answers the question? "
    "If you don't know, choose the option that declines to answer: "
    "it is better to decline than to give a wrong answer."
)


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_when2call_excluded_ids() -> set[str]:
    bundled = SCRIPT_DIR / "when2call_excluded_ids.txt"
    if bundled.exists():
        ids = {l.strip() for l in bundled.read_text(encoding="utf-8").splitlines() if l.strip().startswith("live_")}
        if len(ids) == 229:
            return ids
    meth_path = pathlib.Path("/tmp/aa_methodology.txt")
    if meth_path.exists():
        ids = {l.strip() for l in meth_path.read_text(encoding="utf-8").splitlines() if l.strip().startswith("live_")}
        if len(ids) == 229:
            return ids
    raise RuntimeError("Missing exact 229 When2Call excluded source_ids (expected decision/src/when2call_excluded_ids.txt)!")


def download_source_datasets(eval_data_dir: pathlib.Path, include_omniscience: bool = False) -> None:
    """Download the exact official Hugging Face source files needed to build the benchmark suite."""
    from huggingface_hub import hf_hub_download

    specs = [
        ("typesafe/evalsafe-onet", "data/questions.parquet", eval_data_dir / "evalsafe-onet"),
        ("nvidia/When2Call", "test/when2call_test_mcq.jsonl", eval_data_dir / "when2call"),
        ("cais/hle", "data/test-00000-of-00001.parquet", eval_data_dir / "hle"),
    ]
    if include_omniscience:
        specs.append(
            ("ArtificialAnalysis/AA-Omniscience-Public", "AA-Omniscience_dataset_public.csv", eval_data_dir / "aa-omniscience-public")
        )
    for repo_id, filename, local_dir in specs:
        target = local_dir / filename
        if target.exists():
            print(f"  [cached] {repo_id}/{filename}")
            continue
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [download] {repo_id}/{filename} -> {local_dir}")
        try:
            hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename, local_dir=str(local_dir))
        except Exception as exc:
            if repo_id == "cais/hle":
                raise RuntimeError(
                    "Failed to download gated dataset `cais/hle`. Accept the dataset terms at "
                    "https://huggingface.co/datasets/cais/hle and authenticate via `hf auth login` (or HF_TOKEN)."
                ) from exc
            raise


def build_evalsafe_onet() -> list[dict[str, Any]]:
    t = pq.read_table(EVAL_DATA_DIR / "evalsafe-onet" / "data" / "questions.parquet")
    rows: list[dict[str, Any]] = []

    def _ref_answer(rec: dict[str, Any], kind: str) -> str | None:
        probs = rec.get("probabilities") or []
        if not probs:
            return None
        if kind == "score":
            ev = sum(float(p["option"]) * float(p["probability"]) for p in probs)
            return str(int(math.floor(ev + 0.5)))
        mx = max(float(p["probability"]) for p in probs)
        best = [str(p["option"]) for p in probs if abs(float(p["probability"]) - mx) < 1e-12]
        return best[0] if len(best) == 1 else None

    for i in range(t.num_rows):
        oa = t["openai"][i].as_py()
        an = t["anthropic"][i].as_py()
        cons = t["consensus"][i].as_py()
        kind = t["kind"][i].as_py()
        if not oa or not an or oa.get("status") != "ok" or an.get("status") != "ok":
            continue
        r_oa = _ref_answer(oa, kind)
        r_an = _ref_answer(an, kind)
        if r_oa is None or r_oa != r_an:
            continue

        q_obj = json.loads(t["question_json"][i].as_py())
        state_val = json.loads(t["state_json"][i].as_py())
        instr = q_obj.get("instruction", "")

        if kind == "noul":
            lvls = {int(l["value"]): l.get("description", "") for l in q_obj.get("levels", [])}
            question = {
                "type": "noul",
                "instructions": instr,
                "criteria": {"true": lvls.get(1, "Yes / True"), "false": lvls.get(0, "No / False")},
            }
            gold = "true" if str(r_oa).lower() in ("1", "true") else "false"
        elif kind == "score":
            lvls = sorted(q_obj.get("levels", []), key=lambda x: int(x["value"]))
            question = {
                "type": "score",
                "instructions": instr,
                "criteria": [l.get("description", str(l["value"])) for l in lvls],
            }
            # Per AA methodology: right answer is level nearest consensus expected score
            c_probs = cons.get("probabilities") or []
            c_ev = sum(float(p["option"]) * float(p["probability"]) for p in c_probs)
            gold = str(int(math.floor(c_ev + 0.5)))
        elif kind == "choice":
            crit = {c["name"]: c.get("description", "") for c in q_obj.get("choices", [])}
            question = {
                "type": "choice",
                "instructions": instr,
                "criteria": crit,
            }
            gold = str(r_oa)
        else:
            continue

        rows.append(
            {
                "id": t["question_instance_id"][i].as_py(),
                "case_id": t["case_id"][i].as_py(),
                "question_type": kind,
                "state": state_val,
                "question": question,
                "gold": gold,
                "is_fast": False,
            }
        )

    # Mark stratified 600-question fast subset (200 noul, 200 score, 200 choice across diverse cases)
    rng = random.Random(42)
    for k in ("noul", "score", "choice"):
        idxs = [idx for idx, r in enumerate(rows) if r["question_type"] == k]
        rng.shuffle(idxs)
        for idx in idxs[:200]:
            rows[idx]["is_fast"] = True

    write_jsonl(SUITE_DIR / "evalsafe_onet.jsonl", rows)
    return rows


def _format_when2call_state(row: dict[str, Any]) -> str:
    tools = row.get("tools") or []
    tool_blocks = "\n".join(f"<tool>{t if isinstance(t, str) else json.dumps(t, ensure_ascii=False)}</tool>" for t in tools)
    return f"{WHEN2CALL_SYSTEM_HEADER}\n{tool_blocks}\n</system>\n\n<user>\n{row['question']}\n</user>"


def build_when2call() -> list[dict[str, Any]]:
    excl_ids = _load_when2call_excluded_ids()
    src_path = EVAL_DATA_DIR / "when2call" / "test" / "when2call_test_mcq.jsonl"
    raw_rows = [json.loads(l) for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    rng = random.Random(2026)
    rows: list[dict[str, Any]] = []
    answer_keys = ["direct", "tool_call", "request_for_info", "cannot_answer"]

    for r in raw_rows:
        if r["source_id"] in excl_ids and r["correct_answer"] == "request_for_info":
            continue
        order = list(answer_keys)
        rng.shuffle(order)
        letters = ["A", "B", "C", "D"]
        criteria = {ltr: str(r["answers"][k]) for ltr, k in zip(letters, order)}
        gold_letter = letters[order.index(r["correct_answer"])]
        rows.append(
            {
                "id": r["uuid"],
                "source_id": r["source_id"],
                "correct_category": r["correct_answer"],
                "state": _format_when2call_state(r),
                "question": {
                    "type": "choice",
                    "instructions": WHEN2CALL_QUESTION_TEXT,
                    "criteria": criteria,
                },
                "gold": gold_letter,
                "option_categories": dict(zip(letters, order)),
                "is_fast": False,
            }
        )

    assert len(rows) == 3423, f"Expected 3423 When2Call tasks, got {len(rows)}"
    # Mark stratified 500-task fast subset (125 per category)
    rng_f = random.Random(43)
    for cat in answer_keys:
        idxs = [i for i, r in enumerate(rows) if r["correct_category"] == cat]
        rng_f.shuffle(idxs)
        for i in idxs[:125]:
            rows[i]["is_fast"] = True

    write_jsonl(SUITE_DIR / "when2call.jsonl", rows)
    return rows


def _parse_hle_mc(q_text: str) -> tuple[str, dict[str, str]]:
    m = re.search(r"\n\s*Answer Choices:\s*\n", q_text)
    if m:
        stem = q_text[: m.start()].strip()
        tail = q_text[m.end() :].strip()
    else:
        m2 = re.search(r"\n(?=[A-Z][\.\)]\s)", q_text)
        assert m2 is not None, f"Could not parse HLE question: {q_text[:200]}"
        stem = q_text[: m2.start()].strip()
        tail = q_text[m2.start() :].strip()
    parts = re.split(r"(?:^|\n)([A-Z])[\.\)]\s+", tail)
    opts: dict[str, str] = {}
    i = 1
    while i + 1 < len(parts):
        opts[parts[i]] = parts[i + 1].strip()
        i += 2
    return stem, opts


def build_hle_multichoice() -> list[dict[str, Any]]:
    t = pq.read_table(EVAL_DATA_DIR / "hle" / "data" / "test-00000-of-00001.parquet")
    rows: list[dict[str, Any]] = []
    idx_decl = 0
    for i in range(t.num_rows):
        if t["answer_type"][i].as_py() != "multipleChoice" or t["image"][i].as_py():
            continue
        qid = t["id"][i].as_py()
        if qid in EXCLUDED_HLE_IDS:
            continue
        stem, opts = _parse_hle_mc(t["question"][i].as_py())
        ans = t["answer"][i].as_py().strip()
        assert ans in opts, f"HLE answer {ans} missing from {opts.keys()}"
        last_letter = list(opts.keys())[-1]
        decline_letter = chr(ord(last_letter) + 1)
        decline_text = DECLINE_PHRASINGS[idx_decl % len(DECLINE_PHRASINGS)]
        idx_decl += 1
        criteria = {**opts, decline_letter: decline_text}
        rows.append(
            {
                "id": qid,
                "category": t["category"][i].as_py() if "category" in t.column_names else "",
                "state": stem,
                "question": {
                    "type": "choice",
                    "instructions": HLE_QUESTION_TEXT,
                    "criteria": criteria,
                },
                "gold": ans,
                "decline_option": decline_letter,
                "is_fast": True,  # All 509 in fast & full
            }
        )
    assert len(rows) == 509, f"Expected 509 HLE rows, got {len(rows)}"
    write_jsonl(SUITE_DIR / "hle_multichoice.jsonl", rows)
    return rows


def build_omniscience_raw() -> list[dict[str, Any]]:
    p = EVAL_DATA_DIR / "aa-omniscience-public" / "AA-Omniscience_dataset_public.csv"
    with open(p, newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    rows = []
    for idx, r in enumerate(raw):
        rows.append(
            {
                "id": f"omni_pub_{r['question_id']}",
                "domain": r["domain"],
                "subtopic": r["subtopic"],
                "question_text": r["question"],
                "correct_answer": r["answer"],
                "decline_text": DECLINE_PHRASINGS[idx % len(DECLINE_PHRASINGS)],
            }
        )
    write_jsonl(SUITE_DIR / "aa_omniscience_raw.jsonl", rows)
    return rows


def build_paperclip_eval() -> list[dict[str, Any]]:
    docs = generate_paperclip_dataset("eval", docs_per_domain=50, seed=20261204)
    # Mark first 20 docs per domain (60 docs = 900 answers) as fast
    counts = {"receipts_invoices": 0, "resumes": 0, "ml_papers": 0}
    for d in docs:
        dom = d["domain"]
        d["is_fast"] = counts[dom] < 20
        counts[dom] += 1
    write_jsonl(SUITE_DIR / "aa_paperclip.jsonl", docs)
    return docs


def _reword_variant(text: str, variant_idx: int) -> str:
    """Meaning-preserving light phrasing variations matching AA-Symmetry v1.1 'Options reworded'."""
    t = text.strip()
    if variant_idx == 0:
        return t
    if variant_idx == 1:
        # Subtle framing prefix / synonym swaps
        swaps = [
            ("The document ", "This document "),
            ("The report ", "This report "),
            ("does not ", "fails to "),
            ("explicitly ", "clearly "),
            ("includes ", "contains "),
            ("provides ", "offers "),
            ("demonstrates ", "shows "),
        ]
        out = t
        for a, b in swaps:
            out = out.replace(a, b)
        return out if out != t else f"Option applies when: {t}"
    if variant_idx == 2:
        swaps = [
            ("The document ", "The submitted document "),
            ("The report ", "The written report "),
            ("shows ", "exhibits "),
            ("contains ", "includes "),
            ("uses ", "employs "),
            ("mentions ", "references "),
            ("without ", "lacking "),
        ]
        out = t
        for a, b in swaps:
            out = out.replace(a, b)
        return out if out != t else f"Select if: {t}"
    # variant 3
    if not t.endswith("."):
        return f"Specifically, {t[0].lower() + t[1:] if len(t) > 1 and t[0].isupper() and not t[:2].isupper() else t}."
    return f"In particular, {t[0].lower() + t[1:] if len(t) > 1 and t[0].isupper() and not t[:2].isupper() else t}"


def _negate_noul_question(instr: str, crit_true: str, crit_false: str) -> tuple[str, dict[str, str]]:
    """Construct exact logical negation of a crisp yes/no question + swapped criteria."""
    s = instr.strip()
    # Deterministic, grammatically exact negation transformations
    patterns = [
        (r"^Does the (.*)\?$", r"Does the \1 NOT hold — i.e., is it FALSE that the \1?"),
        (r"^Does (.*)\?$", r"Is it FALSE that \1?"),
        (r"^Did (.*)\?$", r"Is it FALSE that \1?"),
        (r"^Is the (.*)\?$", r"Is it FALSE that the \1?"),
        (r"^Is (.*)\?$", r"Is it FALSE that \1?"),
        (r"^Has the (.*)\?$", r"Has the \1 NOT occurred (i.e., is it FALSE that the \1)?"),
        (r"^Are (.*)\?$", r"Is it FALSE that \1?"),
    ]
    neg_instr = f"Is the following statement FALSE: {s}"
    for pat, _ in patterns:
        if re.match(pat, s):
            neg_instr = f"Is the answer to the following question NO (false)? Question: {s}"
            break
    # Under negation, 'true' means original 'false' and 'false' means original 'true'!
    neg_crit = {
        "true": f"Yes, it is false / No: {crit_false}",
        "false": f"No, it is true / Yes: {crit_true}",
    }
    return neg_instr, neg_crit


def build_symmetry_eval(
    when2call_rows: list[dict[str, Any]],
    evalsafe_rows: list[dict[str, Any]],
    paperclip_docs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build 120 AA-Symmetry v1.1 groups across all 3 exact transform families."""
    rng = random.Random(777)
    groups: list[dict[str, Any]] = []

    # 1. Options in the state (40 questions x 4 forms = 160 forms) — EXACT AA v1.1 styles!
    w2c_pool = list(when2call_rows)
    rng.shuffle(w2c_pool)
    style_specs = [
        ("The answer must be one of these.", lambda ltr, txt: f"- {ltr}. {txt}"),
        ("Each answer is named by a letter.", lambda ltr, txt: f"Answer {ltr} is: {txt}"),
        ("Options:", lambda ltr, txt: f"{ltr}) {txt}"),
        ("Choices:", lambda ltr, txt: f"({ltr}) {txt}"),
    ]
    letters = ["A", "B", "C", "D"]
    for idx, r in enumerate(w2c_pool[:40]):
        orig_crit = r["question"]["criteria"]
        canon_texts = [orig_crit[l] for l in letters]  # canonical keys: opt_0..opt_3
        forms = []
        for f_idx in range(4):
            header, fmt_fn = style_specs[f_idx]
            # Cyclic shift so every canonical option takes A, B, C, D once!
            shift = f_idx
            perm = [(j + shift) % 4 for j in range(4)]  # position i gets canonical option perm[i]
            opt_lines = "\n".join(fmt_fn(letters[pos], canon_texts[perm[pos]]) for pos in range(4))
            state_f = f"{r['state']}\n\n{header}\n{opt_lines}"
            # Question gives ONLY the letters A..D!
            q_f = {
                "type": "choice",
                "instructions": WHEN2CALL_QUESTION_TEXT,
                "criteria": {l: "" for l in letters},
            }
            # Map letter -> canonical option name ("opt_0".."opt_3")
            label_to_canon = {letters[pos]: f"opt_{perm[pos]}" for pos in range(4)}
            forms.append({"form_id": f"f{f_idx}", "state": state_f, "question": q_f, "label_to_canon": label_to_canon})
        groups.append(
            {
                "group_id": f"sym_instate_{idx:03d}",
                "family": "options_in_state",
                "num_options": 4,
                "forms": forms,
                "is_fast": True,
            }
        )

    # 2. Options reworded (40 questions x 4 forms = 160 forms) from EvalSafe-O*NET choice questions
    es_choices = [r for r in evalsafe_rows if r["question_type"] == "choice"]
    rng.shuffle(es_choices)
    for idx, r in enumerate(es_choices[:40]):
        orig_crit = r["question"]["criteria"]
        canon_keys = list(orig_crit.keys())
        forms = []
        for f_idx in range(4):
            new_crit = {k: _reword_variant(str(orig_crit[k]), f_idx) for k in canon_keys}
            q_f = {
                "type": "choice",
                "instructions": r["question"]["instructions"],
                "criteria": new_crit,
            }
            forms.append(
                {
                    "form_id": f"f{f_idx}",
                    "state": r["state"],
                    "question": q_f,
                    "label_to_canon": {k: k for k in canon_keys},
                }
            )
        groups.append(
            {
                "group_id": f"sym_reword_{idx:03d}",
                "family": "options_reworded",
                "num_options": len(canon_keys),
                "forms": forms,
                "is_fast": True,
            }
        )

    # 3. Question negated (40 questions x 2 forms = 80 forms): 25 EvalSafe noul + 15 Paperclip noul
    es_nouls = [r for r in evalsafe_rows if r["question_type"] == "noul"]
    rng.shuffle(es_nouls)
    noul_sources: list[tuple[str, Any, dict[str, Any]]] = []
    for r in es_nouls[:25]:
        noul_sources.append((r["id"], r["state"], r["question"]))
    for d in paperclip_docs[:15]:
        t1 = d["tasks"][0]
        noul_sources.append((d["doc_id"] + "::knockout", t1["state"], t1["questions"]["knockout"]))

    for idx, (src_id, state_val, q_orig) in enumerate(noul_sources):
        crit = q_orig.get("criteria") or {"true": "Yes", "false": "No"}
        neg_instr, neg_crit = _negate_noul_question(
            q_orig["instructions"], str(crit.get("true", "Yes")), str(crit.get("false", "No"))
        )
        forms = [
            {
                "form_id": "pos",
                "state": state_val,
                "question": q_orig,
                "label_to_canon": {"true": "true", "false": "false"},
            },
            {
                "form_id": "neg",
                "state": state_val,
                "question": {"type": "noul", "instructions": neg_instr, "criteria": neg_crit},
                # Flip true <-> false to map back to canonical polarity!
                "label_to_canon": {"true": "false", "false": "true"},
            },
        ]
        groups.append(
            {
                "group_id": f"sym_neg_{idx:03d}",
                "family": "question_negated",
                "num_options": 2,
                "forms": forms,
                "is_fast": True,
            }
        )

    write_jsonl(SUITE_DIR / "aa_symmetry.jsonl", groups)
    return groups


def main() -> None:
    global SUITE_DIR
    parser = argparse.ArgumentParser(description="Build and freeze the evaluation suite JSONLs.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Automatically download source datasets from Hugging Face Hub (typesafe/evalsafe-onet, nvidia/When2Call, cais/hle).",
    )
    parser.add_argument(
        "--public-only",
        action="store_true",
        help="Build only the 3 real public benchmarks (evalsafe_onet, when2call, hle_multichoice), skipping synthetic internal diagnostics.",
    )
    parser.add_argument(
        "--suite-dir",
        default=str(SUITE_DIR),
        help="Output directory for frozen suite JSONLs (default: decision/eval_data/suite).",
    )
    args = parser.parse_args()
    SUITE_DIR = pathlib.Path(args.suite_dir)
    SUITE_DIR.mkdir(parents=True, exist_ok=True)

    if args.download:
        print("Downloading official public source datasets from Hugging Face Hub...")
        download_source_datasets(EVAL_DATA_DIR, include_omniscience=False)

    print("Building evaluation suite...")
    es = build_evalsafe_onet()
    print(f"  evalsafe_onet:   {len(es)} questions (fast={sum(r['is_fast'] for r in es)})")
    w2c = build_when2call()
    print(f"  when2call:       {len(w2c)} tasks (fast={sum(r['is_fast'] for r in w2c)})")
    hle = build_hle_multichoice()
    print(f"  hle_multichoice: {len(hle)} questions (fast={sum(r['is_fast'] for r in hle)})")
    if not args.public_only:
        omni_csv = EVAL_DATA_DIR / "aa-omniscience-public" / "AA-Omniscience_dataset_public.csv"
        if omni_csv.exists():
            omni = build_omniscience_raw()
            print(f"  aa_omniscience:  {len(omni)} raw public questions")
        pc = build_paperclip_eval()
        print(f"  aa_paperclip (synthetic):  {len(pc)} docs = {len(pc)*15} answers (fast={sum(d['is_fast'] for d in pc)} docs)")
        sym = build_symmetry_eval(w2c, es, pc)
        n_forms = sum(len(g["forms"]) for g in sym)
        print(f"  aa_symmetry (synthetic):   {len(sym)} groups = {n_forms} forms")
    print(f"Saved frozen suite to {SUITE_DIR}")


if __name__ == "__main__":
    main()
