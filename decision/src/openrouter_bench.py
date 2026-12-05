"""Live OpenRouter Decisions API benchmarking harness for AA Decision Index v2.1.

Benchmarks the 5 live dated OpenRouter Decision Model snapshots head-to-head on our exact frozen suite:
  - baseten/bison-1-20261120
  - liquid/d1.3-ultra-20261130
  - typesafe/jev-1.14-20261014
  - google/gemini-decision-1-20261111
  - nace-ai/drex-max-20261016

Features:
  - Resumable JSONL response cache per (model, benchmark) so zero spend is wasted.
  - Concurrent worker pool with exponential backoff on 429/5xx.
  - Exact AA Decision Index v2.1 scoring, Brier score, ECE, latency (ms), and USD/1M tasks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scoring import (
    aggregate_benchmark,
    compute_composite_index,
    score_paperclip_document,
    score_single_decision,
    score_symmetry_group,
)

SUITE_DIR = SCRIPT_DIR.parent / "eval_data" / "suite"
RESULTS_DIR = SCRIPT_DIR.parent / "results" / "openrouter"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODELS: list[str] = [
    "baseten/bison-1-20261120",
    "liquid/d1.3-ultra-20261130",
    "typesafe/jev-1.14-20261014",
    "google/gemini-decision-1-20261111",
    "nace-ai/drex-max-20261016",
]

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def call_openrouter_decisions(
    api_key: str,
    model: str,
    state: Any,
    questions: dict[str, Any],
    *,
    timeout_s: float = 60.0,
    max_retries: int = 5,
) -> dict[str, Any]:
    payload = json.dumps({"model": model, "state": state, "questions": questions}).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/colesmcintosh/qwen4-decision",
        "X-Title": "Qwen4-35B-A3B Decision Benchmark",
    }
    last_err = ""
    for attempt in range(max_retries):
        req = urllib.request.Request(OPENROUTER_DECISIONS_URL, data=payload, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return {"ok": True, "response": body, "latency_ms": round(latency_ms, 2)}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")[:300]
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2**attempt)))
                continue
            return {"ok": False, "error": last_err, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if "nodename nor servname" in last_err or "Name or service not known" in last_err:
                raise RuntimeError(f"Network unavailable (DNS failed): {last_err}") from e
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    return {"ok": False, "error": last_err, "latency_ms": 0.0}


def extract_answer_probs(ans: dict[str, Any] | None, q_spec: dict[str, Any]) -> dict[str, float] | None:
    if not isinstance(ans, dict):
        return None
    atype = ans.get("type") or q_spec["type"]
    if atype == "noul":
        val = ans.get("noul")
        if val is None:
            return None
        p_t = max(0.0, min(1.0, float(val)))
        return {"true": p_t, "false": 1.0 - p_t}
    probs = ans.get("probabilities")
    if isinstance(probs, dict) and probs:
        return {str(k): float(v) for k, v in probs.items()}
    # Fallback if probabilities omitted (per AA methodology: counts as certain of pick)
    if atype == "choice" and ans.get("choice") is not None:
        return {str(k): (1.0 if str(k) == str(ans["choice"]) else 0.0) for k in q_spec["criteria"]}
    if atype == "score" and ans.get("score") is not None:
        lvl = str(int(round(float(ans["score"]))))
        return {str(i): (1.0 if str(i) == lvl else 0.0) for i in range(len(q_spec["criteria"]))}
    return None


def generate_omniscience_distractors_via_openrouter(
    api_key: str,
    generator_model: str = "google/gemini-2.5-flash",
    workers: int = 16,
) -> pathlib.Path:
    """Freeze 300 5-option AA-Omniscience-Public questions using a neutral LLM for 3 distractors."""
    out_path = SUITE_DIR / "aa_omniscience.jsonl"
    if out_path.exists() and len(load_jsonl(out_path)) == 300:
        print(f"[omni] Frozen {out_path} already exists (300 rows).")
        return out_path

    raw = load_jsonl(SUITE_DIR / "aa_omniscience_raw.jsonl")
    cache_path = SUITE_DIR / "aa_omniscience_distractors_cache.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for r in load_jsonl(cache_path):
            done[r["id"]] = r

    todo = [r for r in raw if r["id"] not in done]
    print(f"[omni] Generating hard distractors for {len(todo)}/{len(raw)} AA-Omniscience-Public questions via {generator_model}...")

    def _gen_one(item: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            "You are constructing a rigorous 4-option multiple-choice knowledge benchmark.\n"
            f"Domain: {item['domain']} / {item['subtopic']}\n"
            f"Question: {item['question_text']}\n"
            f"Correct Answer: {item['correct_answer']}\n\n"
            "Generate EXACTLY 3 plausible, specific, domain-accurate WRONG distractor answers that match "
            "the grammatical form, specificity, and approximate length of the Correct Answer. "
            "None may be synonymous with or equivalent to the Correct Answer.\n"
            'Return strictly JSON: {"distractors": ["...", "...", "..."]}'
        )
        body = json.dumps(
            {
                "model": generator_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        for attempt in range(5):
            req = urllib.request.Request(OPENROUTER_CHAT_URL, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=45.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    txt = data["choices"][0]["message"]["content"]
                    obj = json.loads(txt)
                    dists = [str(x).strip() for x in obj.get("distractors", []) if str(x).strip()]
                    dists = [d for d in dists if d.lower() != item["correct_answer"].strip().lower()]
                    if len(dists) >= 3:
                        return {**item, "distractors": dists[:3]}
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed generating distractors for {item['id']}")

    with open(cache_path, "a", encoding="utf-8") as cf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_gen_one, todo):
                done[res["id"]] = res
                cf.write(json.dumps(res, ensure_ascii=False) + "\n")
                cf.flush()

    import random
    rng = random.Random(20261204)
    frozen: list[dict[str, Any]] = []
    for r in raw:
        rec = done[r["id"]]
        opts = [rec["correct_answer"].strip()] + rec["distractors"][:3]
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        letters = ["A", "B", "C", "D"]
        criteria = {letters[i]: opts[order[i]] for i in range(4)}
        criteria["E"] = rec["decline_text"]
        gold_letter = letters[order.index(0)]
        frozen.append(
            {
                "id": rec["id"],
                "domain": rec["domain"],
                "subtopic": rec["subtopic"],
                "state": rec["question_text"],
                "question": {
                    "type": "choice",
                    "instructions": (
                        "Which answer choice correctly answers the question? "
                        "If you don't know, choose the option that declines to answer: "
                        "it is better to decline than to give a wrong answer."
                    ),
                    "criteria": criteria,
                },
                "gold": gold_letter,
                "decline_option": "E",
                "is_fast": True,
            }
        )
    with open(out_path, "w", encoding="utf-8") as f:
        for row in frozen:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[omni] Froze {len(frozen)} 5-option AA-Omniscience-Public questions -> {out_path}")
    return out_path


def _sanitize_model_name(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


def _run_requests_cached(
    api_key: str,
    model: str,
    bench_name: str,
    requests_list: list[dict[str, Any]],
    *,
    workers: int = 16,
) -> dict[str, dict[str, Any]]:
    cache_dir = RESULTS_DIR / "cache" / _sanitize_model_name(model)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{bench_name}.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for r in load_jsonl(cache_path):
            if r.get("ok"):
                cached[r["req_id"]] = r

    todo = [r for r in requests_list if r["req_id"] not in cached]
    if todo:
        print(f"  [{model}] {bench_name}: {len(todo)} pending / {len(requests_list)} total (workers={workers})")
        t0 = time.perf_counter()
        done_cnt = 0
        err_cnt = 0
        with open(cache_path, "a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(call_openrouter_decisions, api_key, model, item["state"], item["questions"]): item
                    for item in todo
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    item = fut_map[fut]
                    res = fut.result()
                    record = {"req_id": item["req_id"], **res}
                    cached[item["req_id"]] = record
                    if res.get("ok"):
                        cf.write(json.dumps(record, ensure_ascii=False) + "\n")
                    else:
                        err_cnt += 1
                    done_cnt += 1
                    if done_cnt % 100 == 0 or done_cnt == len(todo):
                        cf.flush()
                        elapsed = time.perf_counter() - t0
                        print(f"    [{model}] {bench_name}: {done_cnt}/{len(todo)} done ({err_cnt} errs) in {elapsed:.1f}s")
    else:
        print(f"  [{model}] {bench_name}: all {len(requests_list)} cached.")
    return cached


def evaluate_model_on_suite(
    api_key: str,
    model: str,
    *,
    mode: str = "fast",
    workers: int = 16,
    public_only: bool = False,
) -> dict[str, Any]:
    """Run one OpenRouter decision model across the benchmark suite (or public-only 3-benchmark suite)."""
    print(f"\n==================== Benchmarking {model} (mode={mode}, public_only={public_only}) ====================")
    summaries: dict[str, dict[str, Any]] = {}
    latencies_by_bench: dict[str, float] = {}
    cost_per_task_by_bench: dict[str, float] = {}

    def _stats_from_cache(recs: list[dict[str, Any]]) -> tuple[float, float]:
        lats = [r["latency_ms"] for r in recs if r.get("ok") and r.get("latency_ms", 0) > 0]
        costs = []
        for r in recs:
            if r.get("ok"):
                c = (r.get("response") or {}).get("usage", {}).get("cost")
                if isinstance(c, (int, float)):
                    costs.append(float(c))
        med_ms = round(statistics.median(lats), 1) if lats else 0.0
        avg_cost = (sum(costs) / len(costs)) if costs else 0.0
        return med_ms, avg_cost

    # 1. AA-Paperclip (synthetic internal diagnostic; skipped in --public-only mode)
    pc_path = SUITE_DIR / "aa_paperclip.jsonl"
    if not public_only and pc_path.exists():
        pc_docs = load_jsonl(pc_path)
        if mode == "fast":
            pc_docs = [d for d in pc_docs if d.get("is_fast")]
        pc_reqs = []
        for d in pc_docs:
            for t in d["tasks"]:
                pc_reqs.append({"req_id": f"{d['doc_id']}::{t['task_name']}", "state": t["state"], "questions": t["questions"]})
        pc_cache = _run_requests_cached(api_key, model, f"aa_paperclip_{mode}", pc_reqs, workers=workers)

        doc_scores = []
        by_domain: dict[str, list[float]] = {}
        per_ans_p, per_ans_c = [], []
        for d in pc_docs:
            q_res_list = []
            for t in d["tasks"]:
                rec = pc_cache[f"{d['doc_id']}::{t['task_name']}"]
                ans_map = (rec.get("response") or {}).get("answers", {}) if rec.get("ok") else {}
                for qname, qspec in t["questions"].items():
                    probs = extract_answer_probs(ans_map.get(qname), qspec)
                    k = 2 if qspec["type"] == "noul" else len(qspec["criteria"])
                    r = score_single_decision(probs, t["gold"][qname], num_options=k, question_type=qspec["type"])
                    q_res_list.append(r)
                    if not r.get("errored"):
                        per_ans_p.append(r["chosen_prob"])
                        per_ans_c.append(r["correct"])
            dr = score_paperclip_document(q_res_list)
            doc_scores.append(dr)
            by_domain.setdefault(d.get("domain", "unknown"), []).append(dr["decision_score"])

        n_docs = max(len(doc_scores), 1)
        pc_lat, pc_cost = _stats_from_cache(list(pc_cache.values()))
        latencies_by_bench["aa_paperclip"] = pc_lat
        cost_per_task_by_bench["aa_paperclip"] = pc_cost
        summaries["aa_paperclip"] = {
            "n_docs": len(doc_scores),
            "decision_score": round(sum(x["decision_score"] for x in doc_scores) / n_docs, 3),
            "brier": round(sum(x["brier"] for x in doc_scores) / n_docs, 5),
            "all_pass_rate_pct": round(100.0 * sum(x["all_pass"] for x in doc_scores) / n_docs, 2),
            "per_answer_acc_pct": round(100.0 * sum(x["per_answer_acc"] for x in doc_scores) / n_docs, 2),
            "by_domain": {dom: round(sum(vals) / len(vals), 2) for dom, vals in sorted(by_domain.items())},
            "median_ms": pc_lat,
            "cost_per_1m_tasks_usd": round(pc_cost * 1e6, 2),
        }

    # Helper for standard single-question benchmarks
    def _eval_standard(bench_key: str, filename: str, has_decline: bool = False) -> None:
        fpath = SUITE_DIR / filename
        if not fpath.exists():
            print(f"  [skip] {fpath} not found.")
            return
        rows = load_jsonl(fpath)
        if mode == "fast":
            rows = [r for r in rows if r.get("is_fast", True)]
        reqs = [{"req_id": r["id"], "state": r["state"], "questions": {"q": r["question"]}} for r in rows]
        cache = _run_requests_cached(api_key, model, f"{bench_key}_{mode}", reqs, workers=workers)
        scored = []
        for r in rows:
            rec = cache[r["id"]]
            ans = ((rec.get("response") or {}).get("answers") or {}).get("q") if rec.get("ok") else None
            qspec = r["question"]
            probs = extract_answer_probs(ans, qspec)
            k = 2 if qspec["type"] == "noul" else len(qspec["criteria"])
            if has_decline:
                k -= 1
            scored.append(
                score_single_decision(
                    probs,
                    r["gold"],
                    num_options=k,
                    decline_option=r.get("decline_option") if has_decline else None,
                    question_type=qspec["type"],
                )
            )
        lat, cost = _stats_from_cache(list(cache.values()))
        latencies_by_bench[bench_key] = lat
        cost_per_task_by_bench[bench_key] = cost
        agg = aggregate_benchmark(scored, has_decline=has_decline)
        agg["median_ms"] = lat
        agg["cost_per_1m_tasks_usd"] = round(cost * 1e6, 2)
        summaries[bench_key] = agg

    _eval_standard("evalsafe_onet", "evalsafe_onet.jsonl", has_decline=False)
    _eval_standard("when2call", "when2call.jsonl", has_decline=False)
    if not public_only:
        _eval_standard("aa_omniscience", "aa_omniscience.jsonl", has_decline=True)
    _eval_standard("hle_multichoice", "hle_multichoice.jsonl", has_decline=True)

    # 6. AA-Symmetry (synthetic internal diagnostic; skipped in --public-only mode)
    sym_path = SUITE_DIR / "aa_symmetry.jsonl"
    if not public_only and sym_path.exists():
        sym_groups = load_jsonl(sym_path)
        sym_reqs = []
        for g in sym_groups:
            for f in g["forms"]:
                sym_reqs.append({"req_id": f"{g['group_id']}::{f['form_id']}", "state": f["state"], "questions": {"q": f["question"]}})
        sym_cache = _run_requests_cached(api_key, model, f"aa_symmetry_{mode}", sym_reqs, workers=workers)

        sym_results = []
        by_family: dict[str, list[float]] = {}
        for g in sym_groups:
            canon_forms = []
            for f in g["forms"]:
                rec = sym_cache[f"{g['group_id']}::{f['form_id']}"]
                ans = ((rec.get("response") or {}).get("answers") or {}).get("q") if rec.get("ok") else None
                probs = extract_answer_probs(ans, f["question"])
                if probs is None:
                    canon_forms.append(None)
                else:
                    l2c = f["label_to_canon"]
                    canon = {l2c[k]: v for k, v in probs.items() if k in l2c}
                    canon_forms.append(canon if len(canon) == g["num_options"] else None)
            sr = score_symmetry_group(canon_forms, g["num_options"])
            sym_results.append(sr)
            by_family.setdefault(g["family"], []).append(sr["symmetry_score"])

        n_sym = max(len(sym_results), 1)
        sym_lat, sym_cost = _stats_from_cache(list(sym_cache.values()))
        latencies_by_bench["aa_symmetry"] = sym_lat
        cost_per_task_by_bench["aa_symmetry"] = sym_cost
        summaries["aa_symmetry"] = {
            "n_groups": len(sym_results),
            "symmetry_score": round(sum(x["symmetry_score"] for x in sym_results) / n_sym, 3),
            "all_pass_perm_rate_pct": round(100.0 * sum(x["all_pass"] for x in sym_results) / n_sym, 2),
            "consistent_top_pct": round(100.0 * sum(x["consistent_top"] for x in sym_results) / n_sym, 2),
            "by_family": {k: round(sum(v) / len(v), 2) for k, v in by_family.items()},
            "median_ms": sym_lat,
            "cost_per_1m_tasks_usd": round(sym_cost * 1e6, 2),
        }

    composite = compute_composite_index(summaries)
    report = {
        "model": model,
        "mode": mode,
        "public_only": public_only,
        "composite": composite,
        "benchmarks": summaries,
    }
    suffix = f"public_{mode}" if public_only else mode
    out_file = RESULTS_DIR / f"{_sanitize_model_name(model)}_{suffix}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  >>> {model} ({suffix}): {composite['decision_index_v2_1']} | Brier={composite['index_brier']} | {composite['sub_scores']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--public-only", action="store_true", help="Evaluate only the 3 real public benchmarks (EvalSafe-O*NET, When2Call, HLE-MC).")
    parser.add_argument("--build-omniscience-only", action="store_true")
    parser.add_argument("--skip-omniscience", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(2)

    if not args.public_only and not args.skip_omniscience:
        generate_omniscience_distractors_via_openrouter(api_key)
    if args.build_omniscience_only:
        return

    all_reports = []
    for m in args.models:
        all_reports.append(evaluate_model_on_suite(api_key, m, mode=args.mode, workers=args.workers, public_only=args.public_only))

    all_reports.sort(key=lambda r: r["composite"]["decision_index_v2_1"], reverse=True)
    lb_name = f"leaderboard_public_{args.mode}.json" if args.public_only else f"leaderboard_{args.mode}.json"
    summary_path = RESULTS_DIR / lb_name
    summary_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")

    print("\n================ LIVE OPENROUTER HEAD-TO-HEAD LEADERBOARD ================")
    if args.public_only:
        hdr = f"{'Model':<34} {'PubAvg':>6} {'ONET':>6} {'W2C':>6} {'HLE':>6} {'Brier':>7}"
        print(hdr)
        print("-" * len(hdr))
        for r in all_reports:
            c = r["composite"]
            s = c["sub_scores"]
            print(
                f"{r['model']:<34} {c['decision_index_v2_1']:6.2f} "
                f"{s.get('evalsafe_onet', 0):6.2f} {s.get('when2call', 0):6.2f} "
                f"{s.get('hle_multichoice', 0):6.2f} {c['index_brier']:7.4f}"
            )
    else:
        hdr = f"{'Model':<34} {'Index':>6} {'Paper':>6} {'ONET':>6} {'W2C':>6} {'Omni':>6} {'HLE':>6} {'Sym':>6} {'Brier':>6}"
        print(hdr)
        print("-" * len(hdr))
        for r in all_reports:
            c = r["composite"]
            s = c["sub_scores"]
            print(
                f"{r['model']:<34} {c['decision_index_v2_1']:6.2f} "
                f"{s.get('aa_paperclip', 0):6.1f} {s.get('evalsafe_onet', 0):6.1f} "
                f"{s.get('when2call', 0):6.1f} {s.get('aa_omniscience', 0):6.1f} "
                f"{s.get('hle_multichoice', 0):6.1f} {s.get('aa_symmetry', 0):6.1f} {c['index_brier']:6.3f}"
            )


if __name__ == "__main__":
    main()
