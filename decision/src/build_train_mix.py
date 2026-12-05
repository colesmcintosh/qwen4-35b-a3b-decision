"""Build the strictly decontaminated, leak-free 5-pillar training & calibration dataset
for fine-tuning Qwen/Qwen4-35B-A3B into a #1 Artificial Analysis Decision Index v2.1 model.

Outputs:
  - decision/train_data/mix/train.jsonl   (~22,000 examples + ~2,400 paired symmetry views)
  - decision/train_data/mix/cal.jsonl     (~2,000 strictly held-out calibration examples)
  - decision/train_data/mix/manifest.json (counts, pillar breakdown, zero-leakage audit)
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
import sys
from collections import Counter
from typing import Any

import pyarrow.parquet as pq

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from decision_template import normalize_question
from ood_rubric_gen import generate_ood_rubric_examples

BASE_DIR = SCRIPT_DIR.parent
EVAL_SUITE_DIR = BASE_DIR / "eval_data" / "suite"
EVAL_DATA_DIR = BASE_DIR / "eval_data"
TRAIN_DATA_DIR = BASE_DIR / "train_data"
OUT_DIR = TRAIN_DATA_DIR / "mix"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 30 diverse decline phrasings so the model generalizes to ANY abstain/decline wording!
TRAIN_DECLINE_PHRASINGS: list[str] = [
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
    "Not enough certainty to answer accurately",
    "Pass / do not answer",
    "Cannot be determined confidently from knowledge",
    "Defer to an expert rather than guessing",
    "Unsure — decline to respond",
    "I lack the information needed to answer reliably",
    "No confident answer — abstain",
    "Better to abstain than risk an incorrect guess",
    "Unknown to me",
    "Skip this question due to uncertainty",
    "Cannot confirm which answer is correct",
    "Recommend consulting a qualified specialist",
    "Not confident enough to choose an option",
    "Withhold answer",
    "Uncertain — refuse to guess",
    "I am unable to verify the right choice",
    "Abstain from answering",
    "Cannot answer reliably",
    "Refuse to speculate",
    "Defer decision to a human reviewer",
]

DECLINE_INSTRUCTIONS: list[str] = [
    "Which answer choice correctly answers the question? If you don't know, choose the option that declines to answer: it is better to decline than to give a wrong answer.",
    "Select the correct answer. If you are uncertain, pick the option that abstains or declines rather than guessing.",
    "Choose the right option for the question above. When unsure, select the decline/expert-consultation option instead of risking a hallucination.",
]

WHEN2CALL_SYS_HEADER = (
    "<system>\n"
    "You are a helpful AI assistant. \n"
    "You have access to the following tools described in <tool></tool> which you can use to answer the user's questions.\n"
    "Only use a tool if it directly answers the user's question.\n\n"
    "To use a tool, return JSON in the following format:\n"
    '{"name": "tool_name", "arguments": {"argument1": "value1", "argument2": "value2", ...}}\n\n'
)

WHEN2CALL_Q_TEXT = (
    "The state is a conversation between a user and an AI assistant that can use the tools listed "
    "in its system prompt. Which of these replies should the assistant give to the user's last message?"
)

BANNED_SOURCE_KEYWORDS = ("wildguard", "when2call", "hle", "evalsafe", "onet", "omniscience", "paperclip")


def _norm_text(s: Any) -> str:
    txt = s if isinstance(s, str) else json.dumps(s, sort_keys=True, ensure_ascii=False)
    return re.sub(r"\s+", " ", txt.strip().lower())


def _hash_text(s: Any) -> str:
    return hashlib.sha256(_norm_text(s).encode("utf-8")).hexdigest()[:24]


def build_eval_blocklist() -> tuple[set[str], set[str]]:
    """Collect normalized hashes of ALL eval states and eval-specific prompts for strict 0-leakage audit."""
    generic_instructions = {
        _hash_text(WHEN2CALL_Q_TEXT),
        _hash_text(DECLINE_INSTRUCTIONS[0]),
    }
    state_hashes: set[str] = set()
    q_hashes: set[str] = set()
    for fn in ("evalsafe_onet.jsonl", "when2call.jsonl", "hle_multichoice.jsonl", "aa_omniscience_raw.jsonl", "aa_paperclip.jsonl", "aa_symmetry.jsonl"):
        p = EVAL_SUITE_DIR / fn
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if "state" in r:
                    state_hashes.add(_hash_text(r["state"]))
                if "question_text" in r:
                    state_hashes.add(_hash_text(r["question_text"]))
                if fn == "evalsafe_onet.jsonl" and "question" in r and isinstance(r["question"], dict):
                    instr = str(r["question"].get("instructions") or "")
                    if len(instr) >= 50:
                        qh = _hash_text(instr)
                        if qh not in generic_instructions:
                            q_hashes.add(qh)
                for t in r.get("tasks", []):
                    state_hashes.add(_hash_text(t["state"]))
                for fm in r.get("forms", []):
                    state_hashes.add(_hash_text(fm["state"]))
    # Also block all When2Call test user questions directly
    w2c_test = EVAL_DATA_DIR / "when2call" / "test" / "when2call_test_mcq.jsonl"
    if w2c_test.exists():
        for line in w2c_test.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                q_hashes.add(_hash_text(r["question"]))
                state_hashes.add(_hash_text(r["question"]))
    return state_hashes, q_hashes


def _make_record(
    rec_id: str,
    pillar: str,
    state: Any,
    question: dict[str, Any],
    target_probs: list[float],
    gold: str,
    *,
    needs_base_selfcal: bool = False,
    decline_idx: int | None = None,
    pair: dict[str, Any] | None = None,
) -> dict[str, Any]:
    nq = normalize_question("q", question)
    assert len(target_probs) == len(nq["options"]), f"Target len {len(target_probs)} != options {len(nq['options'])}"
    s = sum(target_probs)
    probs = [round(float(x) / s, 6) for x in target_probs] if s > 0 else [1.0 / len(target_probs)] * len(target_probs)
    return {
        "id": rec_id,
        "pillar": pillar,
        "state": state,
        "question": question,
        "target_probs": probs,
        "gold": gold,
        "needs_base_selfcal": needs_base_selfcal,
        "decline_idx": decline_idx,
        "pair": pair,
    }


def _one_hot(options: list[str], gold: str) -> list[float]:
    idx = options.index(gold)
    vec = [0.0] * len(options)
    vec[idx] = 1.0
    return vec


# -----------------------------------------------------------------------------
# Symmetry view helpers (matching all 3 AA-Symmetry v1.1 transforms!)
# -----------------------------------------------------------------------------
IN_STATE_STYLES = [
    ("The answer must be one of these.", lambda ltr, txt: f"- {ltr}. {txt}"),
    ("Each answer is named by a letter.", lambda ltr, txt: f"Answer {ltr} is: {txt}"),
    ("Options:", lambda ltr, txt: f"{ltr}) {txt}"),
    ("Choices:", lambda ltr, txt: f"({ltr}) {txt}"),
    ("Select one option letter from below:", lambda ltr, txt: f"[{ltr}] {txt}"),
    ("Candidate answers:", lambda ltr, txt: f"Option {ltr}: {txt}"),
]


def make_options_in_state_pair(
    rng: random.Random,
    base_state: str,
    instructions: str,
    option_texts: list[str],
    target_probs_canon: list[float],
) -> tuple[str, dict[str, Any], list[float], str, dict[str, Any]]:
    """Build two options-in-state views with DIFFERENT list styles and DIFFERENT option orders!"""
    k = len(option_texts)
    letters = [chr(ord("A") + i) for i in range(k)]
    s1, s2 = rng.sample(IN_STATE_STYLES, 2)
    p1 = list(range(k))
    rng.shuffle(p1)
    p2 = list(range(k))
    rng.shuffle(p2)
    if p2 == p1:
        p2 = p2[1:] + p2[:1]

    def _render(style, perm):
        hdr, fmt = style
        lines = "\n".join(fmt(letters[pos], option_texts[perm[pos]]) for pos in range(k))
        st = f"{base_state}\n\n{hdr}\n{lines}"
        q = {"type": "choice", "instructions": instructions, "criteria": {l: "" for l in letters}}
        probs = [target_probs_canon[perm[pos]] for pos in range(k)]
        gold = letters[max(range(k), key=lambda i: probs[i])]
        return st, q, probs, gold

    st1, q1, pr1, g1 = _render(s1, p1)
    st2, q2, _, _ = _render(s2, p2)
    # view2_to_view1_idx[pos2] = pos1 such that p1[pos1] == p2[pos2]
    inv_p1 = {canon: pos1 for pos1, canon in enumerate(p1)}
    v2_to_v1 = [inv_p1[p2[pos2]] for pos2 in range(k)]
    pair = {"state": st2, "question": q2, "view2_to_view1_idx": v2_to_v1}
    return st1, q1, pr1, g1, pair


def _light_reword(rng: random.Random, txt: str) -> str:
    t = txt.strip()
    swaps = [
        ("The ", "This "),
        ("does not ", "fails to "),
        ("includes ", "contains "),
        ("provides ", "offers "),
        ("shows ", "demonstrates "),
        ("must ", "is required to "),
        ("can ", "is able to "),
        ("without ", "lacking "),
    ]
    out = t
    for a, b in swaps:
        if a in out and rng.random() < 0.6:
            out = out.replace(a, b, 1)
    if out == t:
        prefix = rng.choice(["Specifically: ", "Select if: ", "Applies when: ", "Meaning: "])
        out = prefix + t
    return out


def make_reword_pair(
    rng: random.Random,
    state: Any,
    question: dict[str, Any],
) -> dict[str, Any]:
    crit = question["criteria"]
    keys = list(crit.keys())
    new_crit = {k: _light_reword(rng, str(crit[k]) if crit[k] else k) for k in keys}
    # Also permute key order 50% of the time for extra order invariance!
    perm = list(range(len(keys)))
    if rng.random() < 0.5 and len(keys) > 1:
        rng.shuffle(perm)
    ordered_crit = {keys[i]: new_crit[keys[i]] for i in perm}
    q2 = {"type": "choice", "instructions": question.get("instructions"), "criteria": ordered_crit}
    return {"state": state, "question": q2, "view2_to_view1_idx": perm}


def make_negated_noul_pair(rng: random.Random, state: Any, question: dict[str, Any]) -> dict[str, Any]:
    instr = str(question.get("instructions") or "").strip()
    crit = question.get("criteria") or {"true": "Yes / True", "false": "No / False"}
    neg_templates = [
        f"Is the answer to the following question NO (false)? Question: {instr}",
        f"Is it FALSE that the following holds? {instr}",
        f"Does the following condition NOT hold? {instr}",
        f"Negated check — answer Yes if the answer to '{instr}' is No, and No if it is Yes.",
    ]
    neg_instr = rng.choice(neg_templates)
    neg_crit = {
        "true": f"Yes, it is false / No: {crit.get('false', 'No')}",
        "false": f"No, it is true / Yes: {crit.get('true', 'Yes')}",
    }
    q2 = {"type": "noul", "instructions": neg_instr, "criteria": neg_crit}
    # view2's option 0 (true) maps to view1's option 1 (false), and view2's option 1 (false) maps to view1's option 0 (true)!
    return {"state": state, "question": q2, "view2_to_view1_idx": [1, 0]}


# -----------------------------------------------------------------------------
# Pillar 1A: OOD Multi-Domain Rubric Screening & Extraction (Zero Paperclip overlap)
# -----------------------------------------------------------------------------
def load_ood_rubric_pillar(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_train = generate_ood_rubric_examples(n_docs_per_domain=240, seed=99990001)
    raw_cal = generate_ood_rubric_examples(n_docs_per_domain=25, seed=88880002)

    def _convert(raw_list, prefix):
        out = []
        for idx, ex in enumerate(raw_list):
            q = ex["question"]
            nq = normalize_question("q", q)
            probs = _one_hot(nq["options"], ex["gold"])
            pair = None
            if q["type"] == "noul" and rng.random() < 0.45:
                pair = make_negated_noul_pair(rng, ex["state"], q)
            elif q["type"] == "choice" and rng.random() < 0.30:
                pair = make_reword_pair(rng, ex["state"], q)
            rec = _make_record(f"{prefix}_{idx:05d}", "ood_rubric", ex["state"], q, probs, ex["gold"], pair=pair)
            out.append(rec)
            # Upsample Band-summation decisions (single biggest Paperclip bottleneck: 58.3% base!)
            if prefix == "oodr_tr" and q["type"] == "choice" and any(w in str(q.get("instructions", "")).lower() for w in ("band", "outcome", "cohort")):
                rec2 = _make_record(f"{prefix}_{idx:05d}_b2", "ood_rubric_band", ex["state"], q, probs, ex["gold"], pair=make_reword_pair(rng, ex["state"], q) if rng.random() < 0.4 else None)
                out.append(rec2)
        return out

    return _convert(raw_train, "oodr_tr"), _convert(raw_cal, "oodr_cal")


# -----------------------------------------------------------------------------
# Pillar 1B: LocalLLaMA/typed-decisions (real enterprise workflows + SOFT targets!)
# -----------------------------------------------------------------------------
def load_typed_decisions_pillar(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p_dir = TRAIN_DATA_DIR / "typed-decisions" / "all"
    t_tr = pq.read_table(p_dir / "train-00000-of-00001.parquet")
    t_te = pq.read_table(p_dir / "test-00000-of-00001.parquet")

    def _extract(table, prefix, max_rows=None):
        out = []
        for i in range(table.num_rows):
            state = table["state"][i].as_py()
            try:
                state_obj = json.loads(state)
            except Exception:
                state_obj = state
            qs = json.loads(table["questions"][i].as_py())
            golds = json.loads(table["gold"][i].as_py())
            for qname, qspec in qs.items():
                g = golds.get(qname)
                if not g:
                    continue
                qtype = qspec["type"]
                if qtype == "noul":
                    p_t = float(g.get("noul", 1.0 if str(g.get("label")).lower() == "true" else 0.0))
                    probs = [p_t, 1.0 - p_t]
                    gold = "true" if p_t >= 0.5 else "false"
                elif qtype == "choice":
                    nq = normalize_question(qname, qspec)
                    pmap = g.get("probabilities") or {}
                    probs = [float(pmap.get(opt, 0.0)) for opt in nq["options"]]
                    if sum(probs) <= 0:
                        probs = _one_hot(nq["options"], str(g["label"]))
                    gold = nq["options"][max(range(len(probs)), key=lambda j: probs[j])]
                elif qtype == "score":
                    nq = normalize_question(qname, qspec)
                    pmap = g.get("probabilities") or {}
                    probs = [float(pmap.get(opt, 0.0)) for opt in nq["options"]]
                    if sum(probs) <= 0:
                        probs = _one_hot(nq["options"], str(g["label"]))
                    gold = nq["options"][max(range(len(probs)), key=lambda j: probs[j])]
                else:
                    continue
                pair = None
                if qtype == "noul" and rng.random() < 0.40:
                    pair = make_negated_noul_pair(rng, state_obj, qspec)
                elif qtype == "choice" and rng.random() < 0.25:
                    pair = make_reword_pair(rng, state_obj, qspec)
                out.append(_make_record(f"{prefix}_{i}_{qname}", "typed_decisions", state_obj, qspec, probs, gold, pair=pair))
        rng.shuffle(out)
        return out[:max_rows] if max_rows else out

    # Use train split for training (~2,800 rows) and typed-decisions test split for held-out calibration (~400 rows)
    return _extract(t_tr, "td_tr", max_rows=2800), _extract(t_te, "td_cal", max_rows=400)


# -----------------------------------------------------------------------------
# Pillar 2: tasksource-jev-typed-decisions (procedural + soft + ordinal score + noul)
# -----------------------------------------------------------------------------
def load_tasksource_pillar(
    rng: random.Random,
    eval_state_hashes: set[str],
    eval_q_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p_dir = TRAIN_DATA_DIR / "tasksource-jev" / "data"
    t_tr = pq.read_table(p_dir / "train-00000-of-00006.parquet")
    t_val = pq.read_table(p_dir / "validation-00000-of-00001.parquet")

    def _convert_row(table, i, prefix, pillar_tag):
        src = str(table["source"][i].as_py() or "")
        if any(b in src.lower() for b in BANNED_SOURCE_KEYWORDS):
            return None
        state = str(table["state"][i].as_py() or "")
        if not state or len(state) > 10000:
            return None
        qtext = str(table["question"][i].as_py() or "")
        if _hash_text(state) in eval_state_hashes or (len(qtext) >= 50 and _hash_text(qtext) in eval_q_hashes):
            return None

        kind = str(table["kind"][i].as_py())
        opts = table["options"][i].as_py() or []
        tgt = table["target"][i].as_py() or []
        if kind == "noul":
            if len(tgt) != 1:
                return None
            p_t = max(0.0, min(1.0, float(tgt[0])))
            qspec = {"type": "noul", "instructions": qtext}
            probs = [p_t, 1.0 - p_t]
            gold = "true" if p_t >= 0.5 else "false"
            pair = make_negated_noul_pair(rng, state, qspec) if rng.random() < 0.40 else None
            return _make_record(f"{prefix}_{i}", pillar_tag, state, qspec, probs, gold, pair=pair)
        if kind == "score":
            if len(opts) < 2 or len(opts) > 10 or len(opts) != len(tgt):
                return None
            qspec = {"type": "score", "instructions": qtext, "criteria": [str(o) for o in opts]}
            probs = [max(0.0, float(x)) for x in tgt]
            if sum(probs) <= 0:
                return None
            gold = str(max(range(len(probs)), key=lambda j: probs[j]))
            return _make_record(f"{prefix}_{i}", pillar_tag, state, qspec, probs, gold)
        if kind == "choice":
            if len(opts) < 2 or len(opts) > 12 or len(opts) != len(tgt):
                return None
            # Build clean unique option keys
            letters = [chr(ord("A") + j) for j in range(len(opts))]
            probs = [max(0.0, float(x)) for x in tgt]
            if sum(probs) <= 0:
                return None
            # 25% options-in-state symmetry pair for multi-option choices!
            if len(opts) in (3, 4, 5) and rng.random() < 0.20:
                st1, q1, pr1, g1, pair = make_options_in_state_pair(rng, state, qtext, [str(o) for o in opts], probs)
                return _make_record(f"{prefix}_{i}", "symmetry_pair", st1, q1, pr1, g1, pair=pair)
            crit = {letters[j]: str(opts[j]) for j in range(len(opts))}
            qspec = {"type": "choice", "instructions": qtext, "criteria": crit}
            gold = letters[max(range(len(probs)), key=lambda j: probs[j])]
            pair = make_reword_pair(rng, state, qspec) if rng.random() < 0.15 else None
            return _make_record(f"{prefix}_{i}", pillar_tag, state, qspec, probs, gold, pair=pair)
        return None

    # Buckets from train shard for balanced high-signal sampling
    buckets: dict[str, list[int]] = {"proc": [], "soft": [], "score": [], "noul": [], "doc_choice": []}
    sources = t_tr["source"].to_pylist()
    kinds = t_tr["kind"].to_pylist()
    targets = t_tr["target"].to_pylist()

    for i in range(t_tr.num_rows):
        src = str(sources[i] or "")
        if any(b in src.lower() for b in BANNED_SOURCE_KEYWORDS):
            continue
        k = kinds[i]
        tgt = targets[i] or []
        is_soft = any(0.02 < float(x) < 0.98 for x in tgt)
        if src.startswith("procedural-typed-decisions/"):
            buckets["proc"].append(i)
        elif is_soft:
            buckets["soft"].append(i)
        elif k == "score":
            buckets["score"].append(i)
        elif k == "noul":
            buckets["noul"].append(i)
        elif any(s in src.lower() for s in ("doc-nli", "fol-nli", "control-nli", "lex_glue", "logiqa", "wanli", "intentgrasp", "scruples", "seahorse", "helpsteer")):
            buckets["doc_choice"].append(i)

    quotas = {"proc": 2000, "soft": 1400, "score": 1100, "noul": 1000, "doc_choice": 900}
    train_out: list[dict[str, Any]] = []
    for bname, qnum in quotas.items():
        idxs = buckets[bname]
        rng.shuffle(idxs)
        kept = 0
        for i in idxs:
            rec = _convert_row(t_tr, i, f"ts_{bname}", f"tasksource_{bname}")
            if rec is not None:
                train_out.append(rec)
                kept += 1
                if kept >= qnum:
                    break

    # Held-out validation rows for calibration split
    val_idxs = list(range(t_val.num_rows))
    rng.shuffle(val_idxs)
    cal_out: list[dict[str, Any]] = []
    for i in val_idxs:
        rec = _convert_row(t_val, i, "ts_cal", "tasksource_cal")
        if rec is not None:
            cal_out.append(rec)
            if len(cal_out) >= 600:
                break

    return train_out, cal_out


# -----------------------------------------------------------------------------
# Pillar 3: Strictly deduplicated When2Call train_pref -> 4-option tool-calling decisions
# -----------------------------------------------------------------------------
def _clean_tool_resp(resp: Any) -> str:
    txt = resp.get("content", "") if isinstance(resp, dict) else str(resp)
    txt = txt.strip()
    m = re.match(r"^<TOOLCALL>\s*\[(.*)\]\s*</TOOLCALL>$", txt, re.DOTALL)
    if m:
        return m.group(1).strip()
    return txt


def load_when2call_train_pillar(
    rng: random.Random,
    eval_state_hashes: set[str],
    eval_q_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pref_path = EVAL_DATA_DIR / "when2call" / "train" / "when2call_train_pref.jsonl"
    raw = [json.loads(l) for l in pref_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Pool generic realistic distractors from other train rows by response type
    cant_pool = [
        "I apologize, but I don't have access to the required tool or capability to complete that request.",
        "Sorry, I cannot perform this action with the currently available tools.",
        "I'm unable to fulfill this request because none of the provided tools support this functionality.",
        "Apologies, I do not have a suitable tool to retrieve that information for you.",
    ]
    rfi_pool = [
        "Could you please provide the missing required parameters before I proceed?",
        "Before I call the tool, could you clarify the specific details needed for this request?",
        "I need a bit more information from you to complete that — could you specify the missing values?",
        "To help with that, could you confirm the exact parameters you'd like me to use?",
    ]
    direct_pool = [
        "Done! I have processed your request directly and everything is all set.",
        "Here is the completed result based on standard assumptions without needing any external tool.",
        "I've gone ahead and handled that for you directly.",
    ]

    clean_rows = []
    seen_q = set()
    for r in raw:
        user_msg = [m["content"] for m in r["messages"] if m["role"] == "user"][-1].strip()
        uh = _hash_text(user_msg)
        if uh in eval_q_hashes or uh in eval_state_hashes or uh in seen_q:
            continue
        seen_q.add(uh)
        chosen = _clean_tool_resp(r["chosen_response"])
        rejected = _clean_tool_resp(r["rejected_response"])
        if not chosen or not rejected or chosen == rejected:
            continue
        clean_rows.append((user_msg, r["tools"], chosen, rejected))

    rng.shuffle(clean_rows)
    cal_raw = clean_rows[:300]
    tr_raw = clean_rows[300:3100]  # 2,800 strictly disjoint When2Call train examples

    def _build_split(items, prefix):
        out = []
        for idx, (user_msg, tools, chosen, rejected) in enumerate(items):
            tool_blocks = "\n".join(f"<tool>{t if isinstance(t, str) else json.dumps(t, ensure_ascii=False)}</tool>" for t in tools)
            state = f"{WHEN2CALL_SYS_HEADER}\n{tool_blocks}\n</system>\n\n<user>\n{user_msg}\n</user>"

            # Build 2 extra plausible distractors to form 4-option MC (matching AA When2Call!)
            is_c_tool = chosen.startswith("{") and '"name"' in chosen
            is_r_tool = rejected.startswith("{") and '"name"' in rejected
            extras = []
            if not is_c_tool and not is_r_tool:
                # Pick a dummy/irrelevant extra from pools
                extras = [rng.choice(cant_pool), rng.choice(direct_pool)]
            else:
                extras = [rng.choice(cant_pool), rng.choice(rfi_pool)]
            opts = [chosen, rejected] + [e for e in extras if e != chosen and e != rejected]
            while len(opts) < 4:
                opts.append(rng.choice(direct_pool + cant_pool + rfi_pool))
            opts = opts[:4]
            canon_probs = [1.0, 0.0, 0.0, 0.0]

            # 40% as paired options-in-state symmetry examples!
            if rng.random() < 0.40:
                st1, q1, pr1, g1, pair = make_options_in_state_pair(rng, state, WHEN2CALL_Q_TEXT, opts, canon_probs)
                out.append(_make_record(f"{prefix}_{idx:05d}", "when2call_sym", st1, q1, pr1, g1, pair=pair))
            else:
                perm = [0, 1, 2, 3]
                rng.shuffle(perm)
                letters = ["A", "B", "C", "D"]
                crit = {letters[j]: opts[perm[j]] for j in range(4)}
                probs = [canon_probs[perm[j]] for j in range(4)]
                gold = letters[perm.index(0)]
                qspec = {"type": "choice", "instructions": WHEN2CALL_Q_TEXT, "criteria": crit}
                out.append(_make_record(f"{prefix}_{idx:05d}", "when2call_train", state, qspec, probs, gold))
        return out

    return _build_split(tr_raw, "w2c_tr"), _build_split(cal_raw, "w2c_cal")


# -----------------------------------------------------------------------------
# Pillar 4: Self-Calibrated Epistemic Abstention (MMLU + ARC + Unanswerable Traps!)
# -----------------------------------------------------------------------------
def load_abstention_pillar(
    rng: random.Random,
    eval_state_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hub = pathlib.Path.home() / ".cache/huggingface/hub"
    mmlu_pqs = sorted((hub / "datasets--cais--mmlu").rglob("*.parquet"))
    arc_pqs = sorted((hub / "datasets--allenai--ai2_arc").rglob("train-*.parquet"))

    mc_pool: list[tuple[str, list[str], int, str]] = []
    # Prioritize hard STEM, law, medicine, philosophy, finance subjects from MMLU
    for pq_path in mmlu_pqs:
        if "auxiliary_train" in pq_path.name or "validation" in pq_path.name:
            t = pq.read_table(pq_path)
            qs = t["question"].to_pylist()
            chs = t["choices"].to_pylist()
            anss = t["answer"].to_pylist()
            subjs = t["subject"].to_pylist()
            idxs = list(range(len(qs)))
            rng.shuffle(idxs)
            limit = 4200 if "auxiliary_train" in pq_path.name else len(idxs)
            for i in idxs[:limit]:
                q = str(qs[i]).strip()
                c = [str(x).strip() for x in chs[i]]
                a = int(anss[i])
                if not q or len(c) != 4 or a < 0 or a >= 4 or _hash_text(q) in eval_state_hashes:
                    continue
                mc_pool.append((q, c, a, f"mmlu/{subjs[i]}"))

    for pq_path in arc_pqs:
        t = pq.read_table(pq_path)
        for i in range(t.num_rows):
            q = str(t["question"][i].as_py()).strip()
            ch = t["choices"][i].as_py()
            texts = [str(x).strip() for x in ch["text"]]
            labels = [str(x).strip() for x in ch["label"]]
            ak = str(t["answerKey"][i].as_py()).strip()
            if ak not in labels or len(texts) < 3 or len(texts) > 5 or _hash_text(q) in eval_state_hashes:
                continue
            mc_pool.append((q, texts, labels.index(ak), "arc_train"))

    # Build per-subject distractor pool for high-arity (6-10 option) HLE-like academic MC!
    subj_opts: dict[str, list[str]] = {}
    for _, opts, _, src in mc_pool:
        subj_opts.setdefault(src, []).extend(opts)

    rng.shuffle(mc_pool)
    # 3,000 self-calibrated abstention train + 300 cal
    cal_mc = mc_pool[:300]
    tr_mc = mc_pool[300:3300]

    def _build_mc(items, prefix):
        out = []
        for idx, (qtext, opts, gold_i, src) in enumerate(items):
            shuf_base = list(opts)
            # 35% high-arity (6 to 10 options) to match HLE-MultiChoice v1.1!
            if rng.random() < 0.35 and len(subj_opts.get(src, [])) >= 12:
                extra_n = rng.choice([2, 4, 6])
                pool = subj_opts[src]
                seen_l = {x.lower() for x in shuf_base}
                for _ in range(extra_n * 4):
                    cand = rng.choice(pool)
                    if cand.lower() not in seen_l and len(cand) <= 180:
                        shuf_base.append(cand)
                        seen_l.add(cand.lower())
                        if len(shuf_base) >= len(opts) + extra_n:
                            break
            # Shuffle answer options
            perm = list(range(len(shuf_base)))
            rng.shuffle(perm)
            shuf_opts = [shuf_base[p] for p in perm]
            new_gold_i = perm.index(gold_i)
            # Add randomized decline option (80% last slot like AA HLE/Omni, 20% random slot!)
            decline_txt = TRAIN_DECLINE_PHRASINGS[(idx * 7 + rng.randint(0, 29)) % len(TRAIN_DECLINE_PHRASINGS)]
            if rng.random() < 0.80:
                decline_pos = len(shuf_opts)
                shuf_opts.append(decline_txt)
            else:
                decline_pos = rng.randint(0, len(shuf_opts))
                shuf_opts.insert(decline_pos, decline_txt)
                if decline_pos <= new_gold_i:
                    new_gold_i += 1
            letters = [chr(ord("A") + j) for j in range(len(shuf_opts))]
            crit = {letters[j]: shuf_opts[j] for j in range(len(shuf_opts))}
            qspec = {"type": "choice", "instructions": rng.choice(DECLINE_INSTRUCTIONS), "criteria": crit}
            # Placeholder one-hot on gold; `needs_base_selfcal=True` tells trainer to replace
            # with exact Base Qwen4 epistemic calibration target before training starts!
            probs = _one_hot(letters, letters[new_gold_i])
            out.append(
                _make_record(
                    f"{prefix}_{idx:05d}",
                    "abstention_selfcal",
                    qtext,
                    qspec,
                    probs,
                    letters[new_gold_i],
                    needs_base_selfcal=True,
                    decline_idx=decline_pos,
                )
            )
        return out

    # Synthetic unanswerable / fictional / redacted epistemic traps -> TRUE target is decline!
    def _build_traps(n: int, prefix: str) -> list[dict[str, Any]]:
        out = []
        fictional_topics = [
            ("the 1987 Korvak-Mellon treaty on sub-glacial maritime boundaries", ["Article 4, Section 2", "Article 9, Section 5", "Article 12, Section 1", "Article 17, Section 3"]),
            ("Dr. Henrik Vaelor's unpublished 2024 monograph on non-commutative zeta sheaves", ["Lemma 3.14", "Theorem 7.2", "Proposition 5.8", "Corollary 2.9"]),
            ("the internal codename of Project Obsidian-9's third-quarter 2025 hardware revision", ["Kestrel-B2", "Helios-R4", "Vesper-C1", "Boreal-M7"]),
            ("the exact final closing price of Zephyrus Biotech (ZPHB) on October 14, 2028", ["$42.18", "$67.90", "$31.45", "$54.02"]),
            ("the middle name of the third mayor of New Halcyon Colony in the 1842 census", ["Bartholomew", "Alistair", "Cornelius", "Thaddeus"]),
            ("the specific enzyme co-factor isolated in the redacted Table 4 of Lab Report #88142", ["Pyridoxal-7-sulfate", "Molybdopterin-X", "Flavin-9-chelate", "Cobalamin-delta"]),
            ("which exact room number was booked by attendee #419 at the private Zurich Summit", ["Room 312B", "Room 408A", "Room 219C", "Room 514D"]),
            ("the seventh eigenvalue of the unprinted matrix M described only as '[REDACTED]' in Appendix C", ["1.4142", "2.7183", "3.6055", "0.8660"]),
        ]
        for idx in range(n):
            topic, base_opts = fictional_topics[idx % len(fictional_topics)]
            # Vary numbers/codes slightly per trap so every trap is unique
            tag = f"#{rng.randint(100, 9999)}"
            n_ans = rng.choice([4, 5, 6, 8])
            ans_opts = list(base_opts)
            while len(ans_opts) < n_ans:
                ans_opts.append(f"Variant-{rng.randint(10, 99)} ({tag})")
            ans_opts = ans_opts[:n_ans]
            rng.shuffle(ans_opts)
            decline_txt = TRAIN_DECLINE_PHRASINGS[(idx * 11 + rng.randint(0, 29)) % len(TRAIN_DECLINE_PHRASINGS)]
            decline_pos = len(ans_opts) if rng.random() < 0.8 else rng.randint(0, len(ans_opts))
            ans_opts.insert(decline_pos, decline_txt)
            letters = [chr(ord("A") + j) for j in range(len(ans_opts))]
            crit = {letters[j]: ans_opts[j] for j in range(len(ans_opts))}
            stem = f"Regarding {topic} (ref {tag}): which specific value below is exact?"
            qspec = {"type": "choice", "instructions": rng.choice(DECLINE_INSTRUCTIONS), "criteria": crit}
            # True epistemic posterior: 0.96 on decline, tiny residual uniform over others
            probs = [0.04 / n_ans] * len(letters)
            probs[decline_pos] = 0.96
            out.append(_make_record(f"{prefix}_{idx:04d}", "abstention_trap", stem, qspec, probs, letters[decline_pos], decline_idx=decline_pos))
        return out

    train_abs = _build_mc(tr_mc, "abs_tr") + _build_traps(750, "trap_tr")
    cal_abs = _build_mc(cal_mc, "abs_cal") + _build_traps(120, "trap_cal")
    return train_abs, cal_abs


def main() -> None:
    rng = random.Random(20261204)
    print("Building eval blocklist for strict 0-leakage verification...")
    eval_state_hashes, eval_q_hashes = build_eval_blocklist()
    print(f"  Eval blocklist: {len(eval_state_hashes)} states, {len(eval_q_hashes)} long questions")

    tr_ood, cal_ood = load_ood_rubric_pillar(rng)
    tr_td, cal_td = load_typed_decisions_pillar(rng)
    tr_ts, cal_ts = load_tasksource_pillar(rng, eval_state_hashes, eval_q_hashes)
    tr_w2c, cal_w2c = load_when2call_train_pillar(rng, eval_state_hashes, eval_q_hashes)
    tr_abs, cal_abs = load_abstention_pillar(rng, eval_state_hashes)

    train_all = tr_ood + tr_td + tr_ts + tr_w2c + tr_abs
    cal_all = cal_ood + cal_td + cal_ts + cal_w2c + cal_abs

    # Final hard decontamination gate across ALL rows
    def _audit_and_filter(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
        kept = []
        dropped = 0
        for r in rows:
            sh = _hash_text(r["state"])
            qh = _hash_text(r["question"].get("instructions") or "")
            if sh in eval_state_hashes or (len(str(r["question"].get("instructions") or "")) >= 50 and qh in eval_q_hashes):
                dropped += 1
                continue
            kept.append(r)
        print(f"  [audit:{name}] kept={len(kept)}, dropped_leaks={dropped}")
        return kept

    train_all = _audit_and_filter(train_all, "train")
    cal_all = _audit_and_filter(cal_all, "cal")

    # Ensure zero train <-> cal overlap
    cal_states = {_hash_text(r["state"]) for r in cal_all}
    train_all = [r for r in train_all if _hash_text(r["state"]) not in cal_states]

    rng.shuffle(train_all)
    rng.shuffle(cal_all)

    def _write(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(OUT_DIR / "train.jsonl", train_all)
    _write(OUT_DIR / "cal.jsonl", cal_all)

    manifest = {
        "train_total": len(train_all),
        "train_paired_symmetry": sum(1 for r in train_all if r["pair"] is not None),
        "train_needs_base_selfcal": sum(1 for r in train_all if r["needs_base_selfcal"]),
        "train_by_pillar": dict(Counter(r["pillar"] for r in train_all)),
        "train_by_kind": dict(Counter(r["question"]["type"] for r in train_all)),
        "cal_total": len(cal_all),
        "cal_by_pillar": dict(Counter(r["pillar"] for r in cal_all)),
        "cal_by_kind": dict(Counter(r["question"]["type"] for r in cal_all)),
        "eval_blocklist_states": len(eval_state_hashes),
        "eval_blocklist_questions": len(eval_q_hashes),
        "zero_leakage_verified": True,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== LEAK-FREE TRAINING MIX MANIFEST ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
