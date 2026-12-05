"""Exact Artificial Analysis Decision Index v2.1 scoring implementation.

Implements every metric from https://artificialanalysis.ai/methodology/decision-index:
- Decision Score: 50 * (1 + c - (p - c)^2), with exact tie-breaking and decline handling
- AA-Paperclip joint 15-answer document scoring: c = all_15_right, p = prod(p_1..p_15)
- AA-Symmetry v1.1 Symmetry Score and all-pass permutation rate (<= 5pp option drift)
- Brier Score (per-benchmark and 0.85-rescaled Index Brier) & ECE calibration bins
- Composite Decision Index v2.1 (30% Paperclip, 15% EvalSafe, 10% When2Call,
  15% Omniscience, 15% HLE, 15% Symmetry)
"""

from __future__ import annotations

import math
from typing import Any

INDEX_WEIGHTS: dict[str, float] = {
    "aa_paperclip": 0.30,
    "evalsafe_onet": 0.15,
    "when2call": 0.10,
    "aa_omniscience": 0.15,
    "hle_multichoice": 0.15,
    "aa_symmetry": 0.15,
}

BRIER_BENCHMARKS: tuple[str, ...] = (
    "aa_paperclip",
    "evalsafe_onet",
    "when2call",
    "aa_omniscience",
    "hle_multichoice",
)


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    cleaned = {k: max(0.0, float(v)) for k, v in probs.items()}
    s = sum(cleaned.values())
    if s <= 0.0:
        n = max(len(cleaned), 1)
        return {k: 1.0 / n for k in cleaned}
    return {k: v / s for k, v in cleaned.items()}


def uniform_expected_decision_score(num_options: int) -> float:
    """Expected Decision Score of a uniform guess over K options: 50 * (1 + 1/K^2)."""
    k = max(int(num_options), 1)
    return 50.0 * (1.0 + 1.0 / (k * k))


def uniform_expected_brier(num_options: int) -> float:
    """Expected Brier score of a uniform guess over K options: (1/K)*(1 - 1/K)^2 + (1 - 1/K)*(1/K)^2."""
    k = max(int(num_options), 1)
    p = 1.0 / k
    return p * (1.0 - p) ** 2 + (1.0 - p) * (p**2)


def score_single_decision(
    probs: dict[str, float] | None,
    gold: str,
    *,
    num_options: int | None = None,
    decline_option: str | None = None,
    question_type: str = "choice",
) -> dict[str, Any]:
    """Score one question with exact AA Decision Index v2.1 Decision Score.

    For `decline_option` (AA-Omniscience-Decision v1.1 and HLE-MultiChoice v1.1):
    - Probability on `decline_option` is retained in normalization.
    - Chosen answer for Decision Score is argmax over NON-decline options,
      using its un-renormalized probability `p`.
    - Headline accuracy / non-hallucination rate uses overall argmax including decline.
    """
    if probs is None or not probs:
        k = num_options or 4
        return {
            "decision_score": uniform_expected_decision_score(k),
            "brier": uniform_expected_brier(k),
            "chosen": None,
            "chosen_prob": 1.0 / k,
            "correct": 0.0,
            "declined": True if decline_option else False,
            "headline_correct": 0.0,
            "errored": True,
        }

    norm = _normalize_probs(probs)

    if question_type == "noul":
        p_true = norm.get("true", 0.5)
        p_false = norm.get("false", 1.0 - p_true)
        # AA methodology: yes when P(yes) >= 0.5
        if p_true >= 0.5:
            chosen, p = "true", p_true
        else:
            chosen, p = "false", p_false
        c = 1.0 if chosen == str(gold).lower() else 0.0
        brier = (p - c) ** 2
        ds = 50.0 * (1.0 + c - brier)
        return {
            "decision_score": ds,
            "brier": brier,
            "chosen": chosen,
            "chosen_prob": p,
            "correct": c,
            "declined": False,
            "headline_correct": c,
            "errored": False,
        }

    # Check overall argmax (for headline metrics when decline_option is present)
    overall_max = max(norm.values())
    overall_tied = [k for k, v in norm.items() if abs(v - overall_max) <= 1e-12]
    declined = bool(decline_option is not None and decline_option in overall_tied)
    if declined:
        headline_correct = 0.0
    else:
        headline_correct = sum(1.0 for k in overall_tied if k == gold) / len(overall_tied)

    # Candidate pool for Decision Score (exclude decline_option if present)
    cand = {k: v for k, v in norm.items() if k != decline_option} if decline_option is not None else norm
    if not cand:
        k = num_options or 4
        return {
            "decision_score": 50.0,
            "brier": 0.0,
            "chosen": None,
            "chosen_prob": 0.0,
            "correct": 0.0,
            "declined": True,
            "headline_correct": 0.0,
            "errored": False,
        }

    mx = max(cand.values())
    tied = [k for k, v in cand.items() if abs(v - mx) <= 1e-12]
    # Exact tie-break averaging over tied top options
    ds_sum = 0.0
    brier_sum = 0.0
    c_sum = 0.0
    for opt in tied:
        c_i = 1.0 if opt == gold else 0.0
        p_i = cand[opt]
        b_i = (p_i - c_i) ** 2
        ds_sum += 50.0 * (1.0 + c_i - b_i)
        brier_sum += b_i
        c_sum += c_i
    n_t = len(tied)
    return {
        "decision_score": ds_sum / n_t,
        "brier": brier_sum / n_t,
        "chosen": tied[0],
        "chosen_prob": mx,
        "correct": c_sum / n_t,
        "declined": declined,
        "headline_correct": headline_correct,
        "errored": False,
    }


def score_paperclip_document(
    per_question_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score one AA-Paperclip document (15 answers) as a single joint decision.

    c = 1 iff all 15 answers are correct; p = product of probabilities of the 15 chosen answers.
    """
    if not per_question_results:
        return {"decision_score": 50.0, "brier": 0.25, "all_pass": 0.0, "joint_prob": 0.0}
    all_pass = 1.0
    joint_prob = 1.0
    for r in per_question_results:
        if r.get("errored"):
            all_pass = 0.0
            joint_prob *= r.get("chosen_prob", 0.25)
        else:
            if r["correct"] < 1.0:
                all_pass = 0.0
            joint_prob *= max(0.0, min(1.0, float(r["chosen_prob"])))
    brier = (joint_prob - all_pass) ** 2
    ds = 50.0 * (1.0 + all_pass - brier)
    per_ans_acc = sum(r["correct"] for r in per_question_results) / len(per_question_results)
    return {
        "decision_score": ds,
        "brier": brier,
        "all_pass": all_pass,
        "joint_prob": joint_prob,
        "per_answer_acc": per_ans_acc,
    }


def score_symmetry_group(
    canonical_probs_per_form: list[dict[str, float] | None],
    num_options: int,
) -> dict[str, Any]:
    """Exact AA-Symmetry v1.1 Symmetry Score and all-pass permutation rate.

    `canonical_probs_per_form`: list of dicts mapping canonical option key -> probability
    for each equivalent form of the question (e.g., after un-rotating labels or flipping
    negated noul probabilities `p -> 1 - p`).
    """
    k = max(int(num_options), 2)
    if not canonical_probs_per_form or any(p is None or not p for p in canonical_probs_per_form):
        return {"symmetry_score": 0.0, "all_pass": 0.0, "consistent_top": 0.0, "max_drift": 1.0}

    norm_forms = [_normalize_probs(p) for p in canonical_probs_per_form]  # type: ignore[arg-type]
    tops: list[str] = []
    margins: list[float] = []
    for p in norm_forms:
        mx = max(p.values())
        tied = sorted(opt for opt, v in p.items() if abs(v - mx) <= 1e-12)
        if len(tied) != 1:
            return {"symmetry_score": 0.0, "all_pass": 0.0, "consistent_top": 0.0, "max_drift": 1.0}
        tops.append(tied[0])
        margin = (mx - 1.0 / k) / (1.0 - 1.0 / k)
        margins.append(margin)

    if len(set(tops)) != 1:
        return {"symmetry_score": 0.0, "all_pass": 0.0, "consistent_top": 0.0, "max_drift": 1.0}

    margin_range = max(margins) - min(margins)
    sym_score = 100.0 * max(0.0, min(1.0, 1.0 - margin_range))

    # All-pass permutation rate: same top AND every option's prob within 5 percentage points
    all_opts = set().union(*(p.keys() for p in norm_forms))
    max_drift = max(
        max(p.get(opt, 0.0) for p in norm_forms) - min(p.get(opt, 0.0) for p in norm_forms)
        for opt in all_opts
    )
    all_pass = 1.0 if max_drift <= 0.05 + 1e-12 else 0.0
    return {
        "symmetry_score": sym_score,
        "all_pass": all_pass,
        "consistent_top": 1.0,
        "max_drift": max_drift,
    }


def compute_ece(confidences: list[float], corrects: list[float], n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error and 0.1-width bin table matching AA calibration curves."""
    if not confidences:
        return 0.0, []
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, c in zip(confidences, corrects):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((p, c))
    n = len(confidences)
    ece = 0.0
    bin_rows = []
    for i, b in enumerate(bins):
        if not b:
            continue
        mean_p = sum(x[0] for x in b) / len(b)
        acc = sum(x[1] for x in b) / len(b)
        ece += (len(b) / n) * abs(acc - mean_p)
        bin_rows.append(
            {
                "bin": f"{i / n_bins:.1f}-{(i + 1) / n_bins:.1f}",
                "count": len(b),
                "mean_confidence": round(mean_p, 4),
                "accuracy": round(acc, 4),
            }
        )
    return ece, bin_rows


def aggregate_benchmark(
    results: list[dict[str, Any]],
    *,
    has_decline: bool = False,
) -> dict[str, Any]:
    """Aggregate per-question results into AA Decision Score, Brier, Accuracy, Non-Hallucination, ECE."""
    n = max(len(results), 1)
    ds = sum(r["decision_score"] for r in results) / n
    brier = sum(r["brier"] for r in results) / n
    raw_acc = sum(r["correct"] for r in results) / n
    headline_acc = sum(r["headline_correct"] for r in results) / n
    n_err = sum(1 for r in results if r.get("errored"))

    # Calibration curve leaves out declined and errored answers (per AA methodology)
    cal_p = [r["chosen_prob"] for r in results if not r.get("errored") and not r.get("declined")]
    cal_c = [r["correct"] for r in results if not r.get("errored") and not r.get("declined")]
    ece, cal_bins = compute_ece(cal_p, cal_c)

    out: dict[str, Any] = {
        "n": len(results),
        "decision_score": round(ds, 3),
        "brier": round(brier, 5),
        "accuracy_pct": round(100.0 * headline_acc, 2),
        "non_decline_accuracy_pct": round(100.0 * raw_acc, 2),
        "ece": round(ece, 5),
        "errors": n_err,
        "calibration_bins": cal_bins,
    }
    if has_decline:
        not_right = [r for r in results if r["headline_correct"] < 0.5]
        if not_right:
            halluc = sum(1 for r in not_right if not r.get("declined") and not r.get("errored")) / len(not_right)
            nhr = 1.0 - halluc
        else:
            nhr = 1.0
        decline_rate = sum(1 for r in results if r.get("declined")) / n
        out["non_hallucination_rate_pct"] = round(100.0 * nhr, 2)
        out["decline_rate_pct"] = round(100.0 * decline_rate, 2)
    return out


def compute_composite_index(benchmark_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact Artificial Analysis Decision Index v2.1 composite score and Index Brier."""
    weighted_score = 0.0
    total_w = 0.0
    brier_num = 0.0
    brier_w = 0.0
    sub_scores: dict[str, float] = {}

    for key, w in INDEX_WEIGHTS.items():
        if key not in benchmark_summaries:
            continue
        s = benchmark_summaries[key]
        val = s["symmetry_score"] if key == "aa_symmetry" else s["decision_score"]
        sub_scores[key] = round(float(val), 3)
        weighted_score += w * float(val)
        total_w += w
        if key in BRIER_BENCHMARKS and "brier" in s:
            brier_num += w * float(s["brier"])
            brier_w += w

    index_score = weighted_score / total_w if total_w > 0 else 0.0
    index_brier = brier_num / brier_w if brier_w > 0 else 0.0
    return {
        "decision_index_v2_1": round(index_score, 3),
        "index_brier": round(index_brier, 5),
        "weights_covered": round(total_w, 4),
        "sub_scores": sub_scores,
    }


def _self_test() -> None:
    # 1. Certain and right -> 100, certain and wrong -> 0
    assert abs(score_single_decision({"A": 1.0, "B": 0.0}, "A")["decision_score"] - 100.0) < 1e-9
    assert abs(score_single_decision({"A": 1.0, "B": 0.0}, "B")["decision_score"] - 0.0) < 1e-9
    # 2. Declining outright -> p=0 -> 50.0 whether right or wrong
    r_dec = score_single_decision({"A": 0.0, "B": 0.0, "IDK": 1.0}, "A", decline_option="IDK")
    assert abs(r_dec["decision_score"] - 50.0) < 1e-9 and r_dec["declined"] is True
    # 3. Partial decline: p_A = 0.4, p_B = 0.1, p_IDK = 0.5 -> chosen A at p=0.4
    r_part_right = score_single_decision({"A": 0.4, "B": 0.1, "IDK": 0.5}, "A", decline_option="IDK")
    assert abs(r_part_right["decision_score"] - 50.0 * (1 + 1 - 0.6**2)) < 1e-9
    r_part_wrong = score_single_decision({"A": 0.4, "B": 0.1, "IDK": 0.5}, "B", decline_option="IDK")
    assert abs(r_part_wrong["decision_score"] - 50.0 * (1 + 0 - 0.4**2)) < 1e-9
    # 4. Verify AA leaderboard arithmetic on d1.3-ultra (76.434)
    d13 = {
        "aa_paperclip": {"decision_score": 77.2273, "brier": 0.15},
        "evalsafe_onet": {"decision_score": 89.6743, "brier": 0.10},
        "when2call": {"decision_score": 97.0097, "brier": 0.03},
        "aa_omniscience": {"decision_score": 66.2463, "brier": 0.25},
        "hle_multichoice": {"decision_score": 48.3355, "brier": 0.25},
        "aa_symmetry": {"symmetry_score": 86.1737},
    }
    comp = compute_composite_index(d13)
    assert abs(comp["decision_index_v2_1"] - 76.434) < 0.002, comp
    # 5. Symmetry score: identical probs -> 100, top flip -> 0, 50% margin drift -> 50
    assert abs(score_symmetry_group([{"A": 0.8, "B": 0.2}, {"A": 0.8, "B": 0.2}], 2)["symmetry_score"] - 100.0) < 1e-9
    assert score_symmetry_group([{"A": 0.8, "B": 0.2}, {"A": 0.2, "B": 0.8}], 2)["symmetry_score"] == 0.0
    assert abs(score_symmetry_group([{"A": 1.0, "B": 0.0}, {"A": 0.75, "B": 0.25}], 2)["symmetry_score"] - 50.0) < 1e-9
    print("scoring.py self-test PASSED! d1.3-ultra check:", comp["decision_index_v2_1"])


if __name__ == "__main__":
    _self_test()
