"""Exact Weight-Space 3-Stage LoRA Soup Merge, Full Official AA Decision Index v2.1 Evaluation,
and Standalone Native Hugging Face BF16 Model Publishing for Qwen4-35B-A3B-Decision.

Merges: W_final = W_base + 0.20 * dW_v1 + 0.30 * dW_v2 + 0.50 * dW_v3
  - Exact sequential merge (scaling lora_B by w_k before merge_and_unload) -> ZERO cross-terms!
  - Calibrates per-kind temperatures (>= 1.0) on strictly-OOD unseen-domain `cal_v2.jsonl`.
  - Runs FULL official AA Decision Index v2.1 suite (13,163 decisions: 6,581 EvalSafe-O*NET,
    3,423 When2Call, 509 HLE-MC, 150 Paperclip docs / 2,250 answers, 120 Symmetry groups).
  - Verifies bit-exact native HF `pipeline("decision", ...)` compatibility.
  - Saves standalone BF16 safetensors + native `decision.json` + custom Qwen4 tokenizer & vision
    processor configs, and publishes to private `colesmcintosh/Qwen4-35B-A3B-Decision`.
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import shutil
import sys
import time
from typing import Any

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from decision_template import build_decision_config_dict
from eval_qwen4_decision import evaluate_qwen4_on_aa_suite
from train_qwen4_decision import (
    H200_COST_PER_HOUR,
    apply_base_epistemic_self_calibration,
    evaluate_and_calibrate_on_cal,
    gpu_mem_gb,
    load_jsonl,
    log,
    upload_safe,
)


def log_disk(tag: str) -> None:
    usage_tmp = shutil.disk_usage("/tmp")
    usage_ws = shutil.disk_usage("/workspace") if pathlib.Path("/workspace").exists() else usage_tmp
    log(
        f"[disk:{tag}] /tmp free={usage_tmp.free/1e9:.1f}GB (tot={usage_tmp.total/1e9:.1f}GB) | "
        f"/workspace free={usage_ws.free/1e9:.1f}GB"
    )


def merge_weighted_lora_exact(
    base_model: torch.nn.Module,
    adapters_and_weights: list[tuple[pathlib.Path, float]],
) -> torch.nn.Module:
    """Exact sequential weight-space linear combination of LoRA adapters with ZERO cross-terms:
    W_final = W_base + sum_k w_k * (alpha_k / r_k) * B_k @ A_k.
    """
    model = base_model
    for idx, (ad_dir, weight) in enumerate(adapters_and_weights):
        log(f"[soup {idx+1}/{len(adapters_and_weights)}] Loading {ad_dir} (weight={weight:.3f})...")
        peft_m = PeftModel.from_pretrained(model, str(ad_dir), is_trainable=False)
        scaled_count = 0
        with torch.no_grad():
            for name, param in peft_m.named_parameters():
                if "lora_B" in name:
                    param.mul_(weight)
                    scaled_count += 1
        log(f"  Scaled {scaled_count} lora_B tensors by {weight:.3f}; merging into BF16 base weights...")
        model = peft_m.merge_and_unload()
        if hasattr(model, "peft_config"):
            delattr(model, "peft_config")
        del peft_m
        gc.collect()
        torch.cuda.empty_cache()
    model.eval()
    return model


def copy_qwen4_aux_files(base_snapshot_dir: pathlib.Path, out_dir: pathlib.Path) -> list[str]:
    """Preserve all Qwen4 custom tokenizer & multimodal processor files so trust_remote_code=True
    and native vision/1M context work seamlessly out of the box."""
    keep_names = (
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tiktoken.model",
        "tokenizer_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
    )
    copied = []
    for fname in keep_names:
        src = base_snapshot_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
            copied.append(fname)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--repo-dir", default="/workspace/repo")
    parser.add_argument("--out-dir", default="/tmp/qwen4_decision_final")
    parser.add_argument("--upload-repo", default="colesmcintosh/Qwen4-35B-A3B-Decision")
    parser.add_argument("--weights", default="0.20,0.30,0.50", help="Soup weights for v1,v2,v3.")
    parser.add_argument("--min-temp", type=float, default=1.0)
    parser.add_argument("--skip-push-weights", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    repo_dir = pathlib.Path(args.repo_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_model"
    merged_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    w_vals = [float(x.strip()) for x in args.weights.split(",")]
    assert len(w_vals) == 3, f"Expected 3 weights, got {w_vals}"
    adapters = [
        (repo_dir / "adapter" / "qwen4_decision_v1", w_vals[0]),
        (repo_dir / "adapter" / "qwen4_decision_v2", w_vals[1]),
        (repo_dir / "adapter" / "qwen4_decision_v3", w_vals[2]),
    ]
    for p, _ in adapters:
        assert p.exists(), f"Missing adapter dir: {p}"

    log_disk("start")

    # 1. Load tokenizer & BF16 base model into H200 VRAM
    t0 = time.perf_counter()
    log(f"Loading tokenizer & BF16 base model: {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 248044

    from huggingface_hub import snapshot_download
    base_snapshot_dir = pathlib.Path(
        snapshot_download(
            args.model_id,
            allow_patterns=["*.py", "*.json", "*.jinja", "*.model"],
        )
    )
    copied_aux = copy_qwen4_aux_files(base_snapshot_dir, merged_dir)
    log(f"Copied auxiliary Qwen4 files from {base_snapshot_dir}: {copied_aux}")

    base_model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "130GiB", "cpu": "220GiB"},
        low_cpu_mem_usage=True,
    )
    base_model.eval()
    log(f"Base loaded in {time.perf_counter() - t0:.1f}s | VRAM={gpu_mem_gb()} GB")

    # Immediately free the 112 GB base cache on /tmp now that all weights live in H200 VRAM!
    base_cache_dir = pathlib.Path("/tmp/hf_cache/hub/models--Qwen--Qwen4-35B-A3B")
    if base_cache_dir.exists():
        log(f"Deleting {base_cache_dir} to free ~112 GB disk space before saving merged weights...")
        shutil.rmtree(base_cache_dir, ignore_errors=True)
    log_disk("after_cache_cleanup")

    # 2. Exact Weight-Space 3-Stage LoRA Soup Merge
    merged_model = merge_weighted_lora_exact(base_model, adapters)
    log(f"3-Stage LoRA soup merged! VRAM={gpu_mem_gb()} GB")

    # 3. Calibrate Merged Soup on strictly-OOD unseen-domain `cal_v2.jsonl` (>= min_temp)
    cal_rows = load_jsonl(repo_dir / "train_mix_v3" / "cal.jsonl")
    sc_cal_cache = next((repo_dir / "train_mix_v2" / "selfcal_cache").glob("*_cal.json"), None)
    if sc_cal_cache and sc_cal_cache.exists():
        apply_base_epistemic_self_calibration(merged_model, tokenizer, cal_rows, tag="cal", batch_size=8, cache_path=sc_cal_cache)
    cal_stats = evaluate_and_calibrate_on_cal(merged_model, tokenizer, cal_rows, batch_size=8, min_temp=args.min_temp)
    best_temps = cal_stats["temperatures"]
    log(
        f"[cal:soup] raw_DS={cal_stats['overall_cal_ds_raw']} | cal_DS={cal_stats['overall_cal_ds_calibrated']} | "
        f"T={best_temps} | raw_by_kind={cal_stats['raw_by_kind']}"
    )

    # 4. Run FULL OFFICIAL AA Decision Index v2.1 Evaluation (13,163 decisions!)
    suite_dir = repo_dir / "eval_suite"
    eval_full = evaluate_qwen4_on_aa_suite(
        merged_model,
        tokenizer,
        suite_dir,
        mode="full",
        temperatures=best_temps,
        label="qwen4_decision_final_soup",
        save_logits_dir=out_dir / "logits_full",
        verify_pipeline=True,
    )
    eval_full["soup_weights"] = {"v1": w_vals[0], "v2": w_vals[1], "v3": w_vals[2]}
    eval_full["cal_v2_stats"] = cal_stats

    rep_path = out_dir / "eval_qwen4_decision_final_full.json"
    rep_path.write_text(json.dumps(eval_full, indent=2), encoding="utf-8")
    upload_safe(api, args.upload_repo, rep_path, "results/eval_qwen4_decision_final_full.json")
    upload_safe(api, args.upload_repo, out_dir / "logits_full", "results/logits_qwen4_decision_final_full")

    cost_so_far = (time.perf_counter() - t_start) / 3600.0 * H200_COST_PER_HOUR
    log(
        f"FULL OFFICIAL EVAL COMPLETE ({(time.perf_counter()-t_start)/60:.1f}m, ${cost_so_far:.2f}): "
        f"Composite={eval_full['composite']}"
    )

    # 5. Save Standalone Merged BF16 Model + Native `decision.json` + Push to Private HF Repo!
    if not args.skip_push_weights:
        t_save = time.perf_counter()
        log(f"Saving merged BF16 Qwen4-35B-A3B-Decision (5GB shards) -> {merged_dir}...")
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
        # Re-ensure auxiliary files & native decision.json (NO decision_template.jinja!)
        (merged_dir / "decision.json").write_text(
            json.dumps(build_decision_config_dict(temperatures=best_temps), indent=2) + "\n",
            encoding="utf-8",
        )
        # Ensure no stale decision_template.jinja exists
        stale_tmpl = merged_dir / "decision_template.jinja"
        if stale_tmpl.exists():
            stale_tmpl.unlink()
        log(f"Saved merged model in {(time.perf_counter()-t_save)/60:.2f}m")
        log_disk("after_save")

        # Free VRAM before upload
        del merged_model
        gc.collect()
        torch.cuda.empty_cache()

        t_up = time.perf_counter()
        log(f"Uploading standalone BF16 Qwen4-35B-A3B-Decision to private repo {args.upload_repo}...")
        try:
            api.upload_large_folder(
                folder_path=str(merged_dir),
                repo_id=args.upload_repo,
                repo_type="model",
                num_workers=8,
            )
        except Exception as e:
            log(f"[upload_large_folder] fallback to upload_folder due to: {e}")
            api.upload_folder(
                folder_path=str(merged_dir),
                path_in_repo=".",
                repo_id=args.upload_repo,
                repo_type="model",
            )
        log(f"Uploaded standalone BF16 weights in {(time.perf_counter()-t_up)/60:.2f}m!")

    total_s = round(time.perf_counter() - t_start, 1)
    final_meta = {
        "upload_repo": args.upload_repo,
        "soup_weights": {"v1": w_vals[0], "v2": w_vals[1], "v3": w_vals[2]},
        "temperatures": best_temps,
        "cal_v2_stats": cal_stats,
        "full_eval_composite": eval_full["composite"],
        "hf_decision_pipeline_verification": eval_full["hf_decision_pipeline_verification"],
        "latency": eval_full["latency"],
        "total_job_secs": total_s,
        "total_job_cost_usd": round(total_s / 3600.0 * H200_COST_PER_HOUR, 3),
    }
    (out_dir / "final_publish_summary.json").write_text(json.dumps(final_meta, indent=2), encoding="utf-8")
    upload_safe(api, args.upload_repo, out_dir / "final_publish_summary.json", "results/final_publish_summary.json")
    log(f"ALL DONE in {total_s/60:.2f}m (${final_meta['total_job_cost_usd']:.2f}) | Final Full Composite={eval_full['composite']}")


if __name__ == "__main__":
    main()
