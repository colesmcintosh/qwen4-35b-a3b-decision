"""End-to-end BF16 LoRA Decision Model Fine-Tuning for Qwen/Qwen4-35B-A3B on 1x H200.

Key innovations engineered to score #1 on Artificial Analysis Decision Index v2.1:
  1. Native HF DecisionPipeline alignment: uses exact `DECISION_PROMPT` + `Qwen4ChatEncoder`
     (`enable_thinking=False` -> `reasoning_effort="off"`), reading single-pass logits at the
     last token (`</think>`) with zero generation.
  2. Phase 0 Epistemic Self-Calibration: runs unmodified Base Qwen4 zero-shot on hard academic
     MC questions to discover Qwen4's true knowledge boundary, constructing Bayes-optimal
     abstention targets (calibrated known answers -> right option; unknown -> decline option
     across 30 randomized phrasings).
  3. Exact Decision-Score-Aligned Multi-Objective Loss:
     L = CE(z, y) + 1.5 * Brier(p, y) + 0.5 * 1[score] * RPS(p, y) + 0.03 * ValidMass(z)
       + 1[pair] * (0.5 * L_task(view2) + 2.0 * [JS(p1 || pi(p2)) + 2 * ||p1 - pi(p2)||^2])
     Directly optimizes correctness, Brier calibration, ordinal calibration, and bidirectional
     multi-view symmetry invariance across options-in-state, reworded options, and negated noul!
  4. Lean BF16 MoE LoRA across ALL 40 language model layers (10 QSA + 30 DeltaNet + 40 shared
     experts; vision tower, embeddings, and all 256-expert MoE routers strictly frozen).
  5. Post-hoc per-kind temperature calibration (`noul`, `choice`, `score`) fit on strictly
     held-out `cal.jsonl` maximizing AA Decision Score, saved directly to native `decision.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoTokenizer,
    Qwen4MoeForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from decision_template import build_decision_config_dict, normalize_question
from eval_qwen4_decision import (
    encode_decision_prompt_ids,
    evaluate_qwen4_on_aa_suite,
    get_label_token_ids,
    logits_to_probs,
    score_prompts_logits,
)
from scoring import score_single_decision

H200_COST_PER_HOUR = 5.00

# Proven Qwen4-35B-A3B LoRA target regex: all 40 LM layers (10 QSA + 30 DeltaNet + 40 shared experts),
# strictly excluding vision tower, embeddings, and 256-expert MoE routers.
LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.("
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
    r")"
)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gpu_mem_gb() -> float:
    return round(torch.cuda.memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0


def upload_safe(api: HfApi, repo_id: str, local_path: pathlib.Path, path_in_repo: str) -> None:
    try:
        if local_path.is_dir():
            api.upload_folder(folder_path=str(local_path), path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model")
        else:
            api.upload_file(path_or_fileobj=str(local_path), path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model")
        log(f"[upload] {path_in_repo} -> {repo_id}")
    except Exception as e:
        log(f"[upload] WARNING failed {path_in_repo}: {e}")


# -----------------------------------------------------------------------------
# Phase 0: On-GPU Base Qwen4 Epistemic Self-Calibration for Abstention Pillar
# -----------------------------------------------------------------------------
@torch.inference_mode()
def apply_base_epistemic_self_calibration(
    base_model: nn.Module,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    tag: str = "train",
    batch_size: int = 8,
    cache_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Query Base Qwen4 zero-shot (without decline option) on `needs_base_selfcal` rows
    to label each item with its true single-pass epistemic posterior!"""
    sc_idxs = [i for i, r in enumerate(rows) if r.get("needs_base_selfcal") and r.get("decline_idx") is not None]
    if not sc_idxs:
        return {"n": 0}

    # Load cached Base Qwen4 selfcal targets if available!
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        hits = 0
        for idx in sc_idxs:
            rid = rows[idx]["id"]
            if rid in cached:
                rows[idx]["target_probs"] = cached[rid]
                hits += 1
        if hits == len(sc_idxs):
            log(f"[selfcal:{tag}] Loaded {hits}/{len(sc_idxs)} cached Base Qwen4 epistemic posteriors from {cache_path}")
            return {"n": hits, "from_cache": True}

    log(f"[selfcal:{tag}] Running Base Qwen4 epistemic probe on {len(sc_idxs)} hard MC items (bs={batch_size})...")
    t0 = time.perf_counter()
    probe_items: list[tuple[Any, dict[str, Any]]] = []
    meta: list[tuple[int, int, int]] = []  # (row_idx, gold_idx_in_probe, full_k)

    for idx in sc_idxs:
        r = rows[idx]
        crit = dict(r["question"]["criteria"])
        keys = list(crit.keys())
        dec_idx = int(r["decline_idx"])
        dec_key = keys[dec_idx]
        # Strip decline option to test whether Base Qwen4 actually knows the answer!
        non_dec_keys = [k for k in keys if k != dec_key]
        probe_crit = {chr(ord("A") + j): crit[k] for j, k in enumerate(non_dec_keys)}
        probe_q = {
            "type": "choice",
            "instructions": "Select the single best answer choice for the question.",
            "criteria": probe_crit,
        }
        nq = normalize_question("q", probe_q)
        gold_key = r["gold"]
        gold_probe_idx = non_dec_keys.index(gold_key)
        probe_items.append((r["state"], nq))
        meta.append((idx, gold_probe_idx, len(keys)))

    raw_logits = score_prompts_logits(base_model, tokenizer, probe_items, batch_size=batch_size, max_len=2048)

    n_known = 0
    n_unknown = 0
    cache_out: dict[str, list[float]] = {}
    for (row_idx, gold_probe_idx, full_k), raw_l in zip(meta, raw_logits):
        r = rows[row_idx]
        probs = F.softmax(torch.tensor(raw_l, dtype=torch.float64), dim=-1).tolist()
        pred = max(range(len(probs)), key=lambda j: probs[j])
        p_gold_base = probs[gold_probe_idx]
        dec_idx = int(r["decline_idx"])
        nq_full = normalize_question("q", r["question"])
        gold_full_idx = nq_full["options"].index(r["gold"])

        new_tgt = [0.0] * full_k
        # Because Base Qwen4 is overconfident (T~2.6-3.8), require p_gold_base >= 0.78 to bet on gold;
        # otherwise route cleanly to the decline option (0.96 decline + tiny uniform residual over content options).
        if pred == gold_probe_idx and p_gold_base >= 0.78:
            p_g = max(0.70, min(0.90, float(p_gold_base) * 0.88))
            new_tgt[gold_full_idx] = round(p_g, 6)
            new_tgt[dec_idx] = round(1.0 - p_g, 6)
            n_known += 1
        else:
            rem = 0.04 / max(full_k - 1, 1)
            for j in range(full_k):
                new_tgt[j] = round(0.96 if j == dec_idx else rem, 6)
            n_unknown += 1
        r["target_probs"] = new_tgt
        cache_out[r["id"]] = new_tgt

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache_out), encoding="utf-8")

    secs = round(time.perf_counter() - t0, 1)
    stats = {
        "n": len(sc_idxs),
        "base_known": n_known,
        "base_unknown_routed_to_decline": n_unknown,
        "known_pct": round(100.0 * n_known / len(sc_idxs), 2),
        "secs": secs,
    }
    log(f"[selfcal:{tag}] Done in {secs}s: known={n_known} ({stats['known_pct']}%), unknown->decline={n_unknown}")
    return stats


# -----------------------------------------------------------------------------
# Tokenization & Last-Token Logit Forward Helper (90% less VRAM than full [B,L,V])
# -----------------------------------------------------------------------------
def pretokenize_dataset(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    max_len: int = 2048,
) -> list[dict[str, Any]]:
    lbl_cache: dict[tuple[str, ...], list[int]] = {}
    out: list[dict[str, Any]] = []

    def _enc_view(state: Any, question: dict[str, Any]) -> tuple[list[int], list[int], str]:
        nq = normalize_question("q", question)
        lkey = tuple(nq["labels"])
        if lkey not in lbl_cache:
            lbl_cache[lkey] = get_label_token_ids(tokenizer, list(lkey))
        ids = encode_decision_prompt_ids(tokenizer, state, nq, max_len=max_len)
        return ids, lbl_cache[lkey], nq["type"]

    for r in rows:
        ids1, lbl1, qtype = _enc_view(r["state"], r["question"])
        item: dict[str, Any] = {
            "id": r["id"],
            "pillar": r["pillar"],
            "qtype": qtype,
            "input_ids": ids1,
            "label_ids": lbl1,
            "target_probs": r["target_probs"],
            "gold_idx": int(max(range(len(r["target_probs"])), key=lambda j: r["target_probs"][j])),
            "pair": None,
        }
        if r.get("pair") is not None:
            p = r["pair"]
            ids2, lbl2, _ = _enc_view(p["state"], p["question"])
            v2_to_v1 = [int(x) for x in p["view2_to_view1_idx"]]
            # Target for view 2: tgt2[j] = tgt1[v2_to_v1[j]]
            tgt2 = [r["target_probs"][v2_to_v1[j]] for j in range(len(v2_to_v1))]
            item["pair"] = {
                "input_ids": ids2,
                "label_ids": lbl2,
                "target_probs": tgt2,
                "view2_to_view1_idx": v2_to_v1,
            }
        out.append(item)
    return out


FIXED_BUCKETS: tuple[int, ...] = (128, 256, 384, 512, 768, 1024, 1280, 1536, 2048)


def _bucket_len(max_l: int) -> int:
    for b in FIXED_BUCKETS:
        if max_l <= b:
            return b
    return ((max_l + 255) // 256) * 256


def forward_last_token_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    last_pos: torch.Tensor,
) -> torch.Tensor:
    """Run strictly-causal fixed-bucket right-padded forward pass (attention_mask=None) in native
    BF16 (preserving FP32 DeltaNet SSM!) and project ONLY target positions `last_pos` through `lm_head`!"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=input_ids, use_cache=False).last_hidden_state  # [B, L, H]
    bsz = hidden.shape[0]
    target_h = hidden[torch.arange(bsz, device=hidden.device), last_pos, :]  # [B, H]
    return base.lm_head(target_h).float()  # [B, V]


def compute_decision_loss_single(
    full_logits: torch.Tensor,  # [V] float32
    label_ids: list[int],
    target_probs: list[float],
    qtype: str,
    *,
    brier_w: float = 1.5,
    rps_w: float = 0.5,
    mass_w: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact Decision-Score-aligned loss and return (loss, active_probs)."""
    idx_t = torch.tensor(label_ids, dtype=torch.long, device=full_logits.device)
    tgt_t = torch.tensor(target_probs, dtype=torch.float32, device=full_logits.device)
    tgt_t = tgt_t / tgt_t.sum().clamp_min(1e-8)

    opt_logits = full_logits.index_select(0, idx_t)  # [K]
    log_p = F.log_softmax(opt_logits, dim=-1)
    p = log_p.exp()

    # 1. Soft cross-entropy
    ce = -(tgt_t * log_p).sum()

    # 2. Strictly proper multi-class Brier score (matches AA Decision Score!)
    brier = ((p - tgt_t) ** 2).sum()

    # 3. Ordinal Ranked Probability Score on `score` questions
    rps = torch.tensor(0.0, device=full_logits.device)
    if qtype == "score" and len(label_ids) > 2:
        cdf_p = torch.cumsum(p, dim=-1)[:-1]
        cdf_y = torch.cumsum(tgt_t, dim=-1)[:-1]
        rps = ((cdf_p - cdf_y) ** 2).mean()

    # 4. Invariance-preserving valid-option vocabulary mass term
    log_z_all = torch.logsumexp(full_logits, dim=-1)
    log_z_opt = torch.logsumexp(opt_logits, dim=-1)
    mass_loss = (log_z_all - log_z_opt).clamp_min(0.0)

    total = ce + brier_w * brier + rps_w * rps + mass_w * mass_loss
    return total, p


def compute_symmetry_loss(p1: torch.Tensor, p2: torch.Tensor, v2_to_v1: list[int]) -> torch.Tensor:
    """Bidirectional JS divergence + squared L2 drift between canonicalized View 1 and View 2 probs."""
    # Reorder p2 into View 1's option ordering: p2_aligned[v2_to_v1[j]] = p2[j]
    p2_aligned = torch.zeros_like(p1)
    for j, target_i in enumerate(v2_to_v1):
        p2_aligned[target_i] = p2[j]
    eps = 1e-7
    p1_c = p1.clamp(eps, 1.0)
    p2_c = p2_aligned.clamp(eps, 1.0)
    m = 0.5 * (p1_c + p2_c)
    js = 0.5 * (p1_c * (p1_c.log() - m.log())).sum() + 0.5 * (p2_c * (p2_c.log() - m.log())).sum()
    l2 = ((p1 - p2_aligned) ** 2).sum()
    return js + 2.0 * l2


# -----------------------------------------------------------------------------
# Held-Out Calibration & Per-Kind Temperature Optimization
# -----------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_and_calibrate_on_cal(
    model: nn.Module,
    tokenizer: Any,
    cal_rows: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    min_temp: float = 1.0,
) -> dict[str, Any]:
    """Evaluate model on held-out `cal.jsonl` and fit optimal per-kind temperatures (>= min_temp)."""
    items = [(r["state"], normalize_question("q", r["question"])) for r in cal_rows]
    raw_logits_list = score_prompts_logits(model, tokenizer, items, batch_size=batch_size, max_len=2048)

    by_kind: dict[str, list[tuple[list[float], dict[str, Any], dict[str, Any]]]] = {"noul": [], "choice": [], "score": []}
    for r, (_, nq), raw_l in zip(cal_rows, items, raw_logits_list):
        by_kind[nq["type"]].append((raw_l, nq, r))

    def _score_kind(entries, temp: float) -> tuple[float, float]:
        if not entries:
            return 50.0, 0.25
        ds_sum = 0.0
        br_sum = 0.0
        for raw_l, nq, r in entries:
            probs = logits_to_probs(raw_l, nq["options"], temperature=temp)
            dec_opt = nq["options"][r["decline_idx"]] if r.get("decline_idx") is not None else None
            # For selfcal items where gold was overridden to decline trap, score cleanly
            gold = r["gold"]
            k = len(nq["options"]) - (1 if dec_opt else 0)
            res = score_single_decision(probs, gold, num_options=max(k, 2), decline_option=dec_opt if dec_opt != gold else None, question_type=nq["type"])
            ds_sum += res["decision_score"]
            br_sum += res["brier"]
        return ds_sum / len(entries), br_sum / len(entries)

    raw_metrics = {}
    best_temps = {}
    cal_metrics = {}
    # Strictly >= min_temp (default 1.0) so held-out calibration NEVER over-sharpens OOD probabilities!
    start_i = max(6, int(round(min_temp / 0.05)))
    grid = [round(0.05 * i, 2) for i in range(start_i, 81)]  # min_temp .. 4.00

    for k in ("noul", "choice", "score"):
        ds_raw, br_raw = _score_kind(by_kind[k], 1.0)
        raw_metrics[k] = {"ds": round(ds_raw, 3), "brier": round(br_raw, 5), "n": len(by_kind[k])}
        best_t, best_ds, best_br = 1.0, ds_raw, br_raw
        for t in grid:
            ds_t, br_t = _score_kind(by_kind[k], t)
            if ds_t > best_ds + 1e-6:
                best_t, best_ds, best_br = t, ds_t, br_t
        best_temps[k] = best_t
        cal_metrics[k] = {"ds": round(best_ds, 3), "brier": round(best_br, 5), "T": best_t}

    overall_raw = sum(raw_metrics[k]["ds"] * raw_metrics[k]["n"] for k in ("noul", "choice", "score")) / max(len(cal_rows), 1)
    overall_cal = sum(cal_metrics[k]["ds"] * raw_metrics[k]["n"] for k in ("noul", "choice", "score")) / max(len(cal_rows), 1)
    return {
        "overall_cal_ds_raw": round(overall_raw, 3),
        "overall_cal_ds_calibrated": round(overall_cal, 3),
        "temperatures": best_temps,
        "raw_by_kind": raw_metrics,
        "calibrated_by_kind": cal_metrics,
    }


def _dynamic_micro_bs(bucket_l: int, max_tokens: int = 4096) -> int:
    """Choose VRAM-safe, H200-saturated micro-batch size for a given padded length bucket."""
    if bucket_l <= 256:
        return min(16, max(1, max_tokens // 256))
    if bucket_l <= 384:
        return min(10, max(1, max_tokens // 384))
    if bucket_l <= 512:
        return min(8, max(1, max_tokens // 512))
    if bucket_l <= 768:
        return min(5, max(1, max_tokens // 768))
    if bucket_l <= 1024:
        return min(4, max(1, max_tokens // 1024))
    return min(2, max(1, max_tokens // max(bucket_l, 1)))


def build_dynamic_optimizer_steps(
    train_tok: list[dict[str, Any]],
    *,
    epochs: float,
    eff_bs: int,
    max_micro_tokens: int,
    seed: int,
) -> list[list[list[int]]]:
    """Build length-bucketed dynamic micro-batches grouped into exact optimizer steps.

    Returns a list of optimizer steps, where each step is a list of micro-batches (each a list of indices).
    Every micro-batch contains examples of similar max-view length so padding waste is minimal and H200
    stays compute-saturated (~5,000 tok/s, <=122 GB peak VRAM with ckpt=True).
    """
    rng = random.Random(seed)
    total_examples_to_run = int(round(len(train_tok) * epochs))

    def _max_view_bucket(i: int) -> int:
        ex = train_tok[i]
        l1 = len(ex["input_ids"])
        l2 = len(ex["pair"]["input_ids"]) if ex["pair"] is not None else 0
        return _bucket_len(max(l1, l2))

    all_mbs: list[list[int]] = []
    collected = 0
    while collected < total_examples_to_run:
        ep_idxs = list(range(len(train_tok)))
        rng.shuffle(ep_idxs)
        need = total_examples_to_run - collected
        if len(ep_idxs) > need:
            ep_idxs = ep_idxs[:need]
        collected += len(ep_idxs)

        # Group within shuffled mega-batches of 1024 so every bucket forms full micro-batches
        for s in range(0, len(ep_idxs), 1024):
            chunk = ep_idxs[s : s + 1024]
            by_bucket: dict[int, list[int]] = {}
            for idx in chunk:
                by_bucket.setdefault(_max_view_bucket(idx), []).append(idx)
            chunk_mbs: list[list[int]] = []
            for b_len, b_idxs in by_bucket.items():
                mbs = _dynamic_micro_bs(b_len, max_tokens=max_micro_tokens)
                for j in range(0, len(b_idxs), mbs):
                    chunk_mbs.append(b_idxs[j : j + mbs])
            rng.shuffle(chunk_mbs)
            all_mbs.extend(chunk_mbs)

    # Pack micro-batches into optimizer steps targeting `eff_bs` examples per step
    opt_steps: list[list[list[int]]] = []
    cur_step: list[list[int]] = []
    cur_n = 0
    for mb in all_mbs:
        if cur_step and cur_n + len(mb) > eff_bs + 6:
            opt_steps.append(cur_step)
            cur_step = [mb]
            cur_n = len(mb)
        else:
            cur_step.append(mb)
            cur_n += len(mb)
            if cur_n >= eff_bs:
                opt_steps.append(cur_step)
                cur_step = []
                cur_n = 0
    if cur_step:
        opt_steps.append(cur_step)
    return opt_steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--train-mix-dir", default="/workspace/repo/train_mix")
    parser.add_argument("--suite-dir", default="/workspace/repo/eval_suite")
    parser.add_argument("--out-dir", default="/tmp/qwen4_decision_train")
    parser.add_argument("--upload-repo", default="colesmcintosh/Qwen4-35B-A3B-Decision")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--start-example", type=int, default=0)
    parser.add_argument("--max-train-examples", type=int, default=25000)
    parser.add_argument("--eff-batch-size", type=int, default=32)
    parser.add_argument("--max-micro-tokens", type=int, default=4096)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--run-label", default="qwen4_decision_v1")
    parser.add_argument("--init-adapter-dir", default=None, help="Optional LoRA adapter dir to warm-start from!")
    parser.add_argument("--selfcal-cache-dir", default=None, help="Optional precomputed Base Qwen4 selfcal cache dir!")
    parser.add_argument("--sym-weight", type=float, default=2.5, help="Multi-view symmetry loss weight.")
    parser.add_argument("--min-temp", type=float, default=1.0, help="Lower bound for held-out temperature calibration (1.0 prevents over-sharpening).")
    parser.add_argument("--eval-mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--run-final-full-eval", action="store_true")
    parser.add_argument("--merge-and-push", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_job_start = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # 1. Load datasets
    mix_dir = pathlib.Path(args.train_mix_dir)
    train_rows = load_jsonl(mix_dir / "train.jsonl")
    cal_rows = load_jsonl(mix_dir / "cal.jsonl")
    if args.start_example > 0:
        train_rows = train_rows[args.start_example :]
    if len(train_rows) > args.max_train_examples:
        train_rows = train_rows[: args.max_train_examples]
    log(f"Loaded train={len(train_rows)} (start={args.start_example}), cal={len(cal_rows)} from {mix_dir}")

    # 2. Load tokenizer & BF16 Qwen4-35B-A3B
    t0 = time.perf_counter()
    log(f"Loading tokenizer & BF16 model: {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 248044

    base_model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "130GiB", "cpu": "220GiB"},
        low_cpu_mem_usage=True,
    )
    base_model.eval()
    log(f"Loaded in {time.perf_counter() - t0:.1f}s | VRAM={gpu_mem_gb()} GB")

    # 3. Phase 0: On-GPU Base Qwen4 Epistemic Self-Calibration (always probed on UNMODIFIED base_model!)
    sc_cache_dir = pathlib.Path(args.selfcal_cache_dir) if args.selfcal_cache_dir else (mix_dir / "selfcal_cache")
    if args.selfcal_cache_dir:
        sc_train_cache = next(sc_cache_dir.glob("*_train.json"), sc_cache_dir / f"{args.run_label}_selfcal_train.json")
        sc_cal_cache = next(sc_cache_dir.glob("*_cal.json"), sc_cache_dir / f"{args.run_label}_selfcal_cal.json")
    else:
        cache_tag = f"{args.run_label}_selfcal"
        sc_train_cache = sc_cache_dir / f"{cache_tag}_train.json"
        sc_cal_cache = sc_cache_dir / f"{cache_tag}_cal.json"
    sc_train_stats = apply_base_epistemic_self_calibration(
        base_model, tokenizer, train_rows, tag="train", batch_size=args.eval_batch_size, cache_path=sc_train_cache
    )
    sc_cal_stats = apply_base_epistemic_self_calibration(
        base_model, tokenizer, cal_rows, tag="cal", batch_size=args.eval_batch_size, cache_path=sc_cal_cache
    )
    if not sc_train_stats.get("from_cache") and sc_train_cache.exists():
        upload_safe(api, args.upload_repo, sc_train_cache, f"{mix_dir.name}/selfcal_cache/{sc_train_cache.name}")
    if not sc_cal_stats.get("from_cache") and sc_cal_cache.exists():
        upload_safe(api, args.upload_repo, sc_cal_cache, f"{mix_dir.name}/selfcal_cache/{sc_cal_cache.name}")

    # Check Base Qwen4 score on held-out calibration split BEFORE training (skip if warm-starting to save GPU time!)
    if args.init_adapter_dir:
        base_cal_stats = {"skipped": True}
    else:
        base_cal_stats = evaluate_and_calibrate_on_cal(base_model, tokenizer, cal_rows, batch_size=args.eval_batch_size, min_temp=args.min_temp)
        log(f"[cal:base] raw_DS={base_cal_stats['overall_cal_ds_raw']} | cal_DS={base_cal_stats['overall_cal_ds_calibrated']} | T={base_cal_stats['temperatures']}")

    # 4. Pretokenize all training examples
    t0 = time.perf_counter()
    train_tok = pretokenize_dataset(tokenizer, train_rows, max_len=args.max_len)
    avg_len = sum(len(x["input_ids"]) for x in train_tok) / max(len(train_tok), 1)
    n_pairs = sum(1 for x in train_tok if x["pair"] is not None)
    log(f"Pretokenized {len(train_tok)} examples (avg_len={avg_len:.1f} toks, paired_sym={n_pairs}) in {time.perf_counter() - t0:.1f}s")

    # 5. Attach BF16 LoRA (or warm-start from Stage-1 adapter!) across all 40 Qwen4 LM layers (MoE routers strictly frozen!)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    if args.init_adapter_dir:
        log(f"Warm-starting Stage 2 trainable LoRA from {args.init_adapter_dir}...")
        model = PeftModel.from_pretrained(base_model, args.init_adapter_dir, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_REGEX,
        )
        model = get_peft_model(base_model, lora_cfg)
    # Verify zero router params trainable
    router_trainable = [n for n, p in model.named_parameters() if p.requires_grad and ("mlp.gate" in n or "shared_expert_gate" in n)]
    assert len(router_trainable) == 0, f"Router params leaked into LoRA: {router_trainable[:5]}"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    log(f"Attached LoRA (r={args.lora_r}, alpha={args.lora_alpha}) | trainable={n_trainable:,}/{n_total:,} ({100.0*n_trainable/n_total:.3f}%) | router_trainable=0 | VRAM={gpu_mem_gb()} GB")

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)

    opt_steps = build_dynamic_optimizer_steps(
        train_tok,
        epochs=args.epochs,
        eff_bs=args.eff_batch_size,
        max_micro_tokens=args.max_micro_tokens,
        seed=args.seed,
    )
    total_opt_steps = len(opt_steps)
    total_mbs = sum(len(st) for st in opt_steps)
    avg_mb = sum(len(mb) for st in opt_steps for mb in st) / max(total_mbs, 1)
    warmup_steps = max(10, int(0.05 * total_opt_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    log(f"Dynamic schedule ready: {total_opt_steps} opt steps | {total_mbs} micro-batches (avg_bs={avg_mb:.2f}) | warmup={warmup_steps}")

    # 6. Training Loop with Dynamic Token-Budgeted Micro-Batches & Paired Multi-View Symmetry Loss
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    model.train()

    t_train_start = time.perf_counter()
    global_step = 0
    total_tokens = 0
    total_examples_seen = 0
    loss_history: list[dict[str, Any]] = []
    best_cal_ds = -1.0
    best_ckpt_dir = out_dir / "best_adapter"
    best_temps = {"noul": 1.0, "choice": 1.0, "score": 1.0}
    ckpt_steps = {
        max(1, total_opt_steps // 3),
        max(2, (2 * total_opt_steps) // 3),
        total_opt_steps,
    }
    log(f"Checkpointing & held-out cal steps: {sorted(ckpt_steps)}")

    def _pack_causal_right_padded(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(seqs)
        L = _bucket_len(max(len(s) for s in seqs))
        inp = torch.full((B, L), pad_id, dtype=torch.long, device=device)
        lpos = torch.empty((B,), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            n = len(s)
            inp[bi, :n] = torch.tensor(s, dtype=torch.long, device=device)
            lpos[bi] = n - 1
        return inp, lpos

    for step_mbs in opt_steps:
        optimizer.zero_grad(set_to_none=True)
        step_n_examples = sum(len(mb) for mb in step_mbs)
        step_loss_sum = 0.0
        step_sym_sum = 0.0
        step_sym_count = 0

        for mb_idxs in step_mbs:
            batch = [train_tok[i] for i in mb_idxs]
            seqs1 = [x["input_ids"] for x in batch]
            inp1, lpos1 = _pack_causal_right_padded(seqs1)
            total_tokens += int(inp1.numel())
            logits1 = forward_last_token_logits(model, inp1, lpos1)

            per_ex_losses = []
            p1_list = []
            for bi, ex in enumerate(batch):
                l_i, p_i = compute_decision_loss_single(
                    logits1[bi], ex["label_ids"], ex["target_probs"], ex["qtype"]
                )
                per_ex_losses.append(l_i)
                p1_list.append(p_i)

            # Paired multi-view symmetry forward pass (only for rows in batch that carry a paired view!)
            pair_positions = [bi for bi, ex in enumerate(batch) if ex["pair"] is not None]
            if pair_positions:
                seqs2 = [batch[bi]["pair"]["input_ids"] for bi in pair_positions]
                inp2, lpos2 = _pack_causal_right_padded(seqs2)
                total_tokens += int(inp2.numel())
                logits2 = forward_last_token_logits(model, inp2, lpos2)
                for pi, bi in enumerate(pair_positions):
                    ex = batch[bi]
                    pr = ex["pair"]
                    l2_task, p2 = compute_decision_loss_single(
                        logits2[pi], pr["label_ids"], pr["target_probs"], ex["qtype"]
                    )
                    l_sym = compute_symmetry_loss(p1_list[bi], p2, pr["view2_to_view1_idx"])
                    per_ex_losses[bi] = per_ex_losses[bi] + 0.5 * l2_task + args.sym_weight * l_sym
                    step_sym_sum += float(l_sym.detach().cpu())
                    step_sym_count += 1

            # Exact sample-weighted loss across variable-size micro-batches!
            mb_loss_sum = torch.stack(per_ex_losses).sum()
            (mb_loss_sum / float(step_n_examples)).backward()
            step_loss_sum += float(mb_loss_sum.detach().cpu())

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        global_step += 1
        total_examples_seen += step_n_examples
        step_loss = step_loss_sum / max(step_n_examples, 1)
        step_sym = step_sym_sum / max(step_sym_count, 1) if step_sym_count > 0 else 0.0
        cur_lr = scheduler.get_last_lr()[0]
        loss_history.append(
            {"step": global_step, "loss": round(step_loss, 4), "sym": round(step_sym, 4), "gnorm": round(gnorm, 3), "lr": round(cur_lr, 7)}
        )

        if global_step == 1 or global_step == 5 or global_step % 15 == 0 or global_step == total_opt_steps:
            el = time.perf_counter() - t_train_start
            cost = (time.perf_counter() - t_job_start) / 3600.0 * H200_COST_PER_HOUR
            eta_m = ((el / max(global_step, 1)) * (total_opt_steps - global_step)) / 60.0
            peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            log(
                f"[train] step {global_step}/{total_opt_steps} | loss={step_loss:.4f} | sym={step_sym:.4f} "
                f"| gnorm={gnorm:.2f} | lr={cur_lr:.2e} | {el/60:.1f}m (ETA {eta_m:.1f}m) "
                f"| {total_examples_seen/max(el,1):.2f} ex/s ({total_tokens/max(el,1):.0f} tok/s) | peak={peak_gb}GB | cost=${cost:.2f}"
            )

        # Periodic & final held-out calibration + checkpoint selection!
        if global_step in ckpt_steps:
            model.gradient_checkpointing_disable()
            model.eval()
            cal_stats = evaluate_and_calibrate_on_cal(model, tokenizer, cal_rows, batch_size=args.eval_batch_size, min_temp=args.min_temp)
            log(
                f"[cal:step{global_step}] raw_DS={cal_stats['overall_cal_ds_raw']} | "
                f"cal_DS={cal_stats['overall_cal_ds_calibrated']} | T={cal_stats['temperatures']}"
            )
            ckpt_dir = out_dir / f"ckpt_step_{global_step}"
            model.save_pretrained(str(ckpt_dir))
            (ckpt_dir / "decision.json").write_text(
                json.dumps(build_decision_config_dict(temperatures=cal_stats["temperatures"]), indent=2) + "\n",
                encoding="utf-8",
            )
            upload_safe(api, args.upload_repo, ckpt_dir, f"checkpoints/{args.run_label}/step_{global_step}")

            if cal_stats["overall_cal_ds_calibrated"] >= best_cal_ds:
                best_cal_ds = cal_stats["overall_cal_ds_calibrated"]
                best_temps = cal_stats["temperatures"]
                best_ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_ckpt_dir))
                (best_ckpt_dir / "decision.json").write_text(
                    json.dumps(build_decision_config_dict(temperatures=best_temps), indent=2) + "\n",
                    encoding="utf-8",
                )
                log(f"[select] New BEST checkpoint at step {global_step}: cal_DS={best_cal_ds} | T={best_temps}")

            if global_step < total_opt_steps:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()

    train_secs = round(time.perf_counter() - t_train_start, 1)
    log(f"Training finished in {train_secs / 60:.2f} min! Reloading best checkpoint (cal_DS={best_cal_ds}, T={best_temps})...")

    # Reload best adapter cleanly & merge for zero-overhead inference + native HF DecisionPipeline!
    base_unloaded = model.unload()
    if hasattr(base_unloaded, "peft_config"):
        delattr(base_unloaded, "peft_config")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    best_peft = PeftModel.from_pretrained(base_unloaded, str(best_ckpt_dir))
    log("Merging winning LoRA adapter into Qwen4-35B-A3B BF16 weights...")
    merged_model = best_peft.merge_and_unload()
    merged_model.eval()
    del best_peft
    gc.collect()
    torch.cuda.empty_cache()

    # 7. Evaluate Merged Model on AA Decision Index v2.1 (calibrated T + save raw logits!)
    suite_dir = pathlib.Path(args.suite_dir)
    eval_cal_fast = evaluate_qwen4_on_aa_suite(
        merged_model,
        tokenizer,
        suite_dir,
        mode="fast",
        temperatures=best_temps,
        label=f"{args.run_label}_cal",
        save_logits_dir=out_dir / "logits_fast",
        verify_pipeline=True,
    )
    (out_dir / f"eval_{args.run_label}_cal_fast.json").write_text(json.dumps(eval_cal_fast, indent=2), encoding="utf-8")
    upload_safe(api, args.upload_repo, out_dir / f"eval_{args.run_label}_cal_fast.json", f"results/eval_{args.run_label}_cal_fast.json")
    upload_safe(api, args.upload_repo, out_dir / "logits_fast", f"results/logits_{args.run_label}_fast")

    eval_cal_full = None
    if args.run_final_full_eval:
        eval_cal_full = evaluate_qwen4_on_aa_suite(
            merged_model,
            tokenizer,
            suite_dir,
            mode="full",
            temperatures=best_temps,
            label=f"{args.run_label}_cal",
            save_logits_dir=out_dir / "logits_full",
            verify_pipeline=False,
        )
        (out_dir / f"eval_{args.run_label}_cal_full.json").write_text(json.dumps(eval_cal_full, indent=2), encoding="utf-8")
        upload_safe(api, args.upload_repo, out_dir / f"eval_{args.run_label}_cal_full.json", f"results/eval_{args.run_label}_cal_full.json")

    # 8. Upload best adapter + native `decision.json` (and optionally full merged weights!)
    upload_safe(api, args.upload_repo, best_ckpt_dir, f"adapter/{args.run_label}")
    if args.merge_and_push:
        merged_dir = out_dir / "merged_model"
        merged_dir.mkdir(parents=True, exist_ok=True)
        log(f"Saving merged BF16 Qwen4-35B-A3B-Decision + native decision.json -> {merged_dir}...")
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        # Copy custom Qwen4 tokenizer python modules so trust_remote_code=True works seamlessly!
        for extra_py in ("tokenization_qwen4.py", "encoding_qwen4.py"):
            src_py = pathlib.Path(tokenizer.vocab_file).parent / extra_py
            if src_py.exists():
                (merged_dir / extra_py).write_bytes(src_py.read_bytes())
        (merged_dir / "decision.json").write_text(
            json.dumps(build_decision_config_dict(temperatures=best_temps), indent=2) + "\n",
            encoding="utf-8",
        )
        log(f"Uploading merged model to private HF repo {args.upload_repo}...")
        upload_safe(api, args.upload_repo, merged_dir, ".")

    total_s = round(time.perf_counter() - t_job_start, 1)
    summary = {
        "model_id": args.model_id,
        "upload_repo": args.upload_repo,
        "total_job_secs": total_s,
        "total_job_cost_usd": round(total_s / 3600.0 * H200_COST_PER_HOUR, 3),
        "train_secs": train_secs,
        "train_examples": len(train_tok),
        "total_opt_steps": global_step,
        "selfcal_train": sc_train_stats,
        "selfcal_cal": sc_cal_stats,
        "base_cal": base_cal_stats,
        "best_cal_ds": best_cal_ds,
        "best_temperatures": best_temps,
        "eval_v1_cal_fast_composite": eval_cal_fast["composite"],
        "eval_v1_cal_full_composite": eval_cal_full["composite"] if eval_cal_full else None,
        "loss_history": loss_history,
    }
    (out_dir / f"train_summary_{args.run_label}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    upload_safe(api, args.upload_repo, out_dir / f"train_summary_{args.run_label}.json", f"results/train_summary_{args.run_label}.json")
    log(f"ALL DONE in {total_s/60:.2f}m (${summary['total_job_cost_usd']:.2f}) | Fast Composite={eval_cal_fast['composite']}")


if __name__ == "__main__":
    main()
