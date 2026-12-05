"""Algebraically consolidate 3 sequential rank-32 LoRA stages into a single exact rank-96 PEFT adapter.

Given three same-target rank-r LoRA stages (A_k, B_k) with scaling s = lora_alpha / r
and soup weights (w_1, w_2, w_3):

    A_cat = [A_1; A_2; A_3]               in R^{(3r) x d_in}
    B_cat = [w_1*B_1, w_2*B_2, w_3*B_3]   in R^{d_out x (3r)}

With r_new = 3*r and lora_alpha_new = 3*lora_alpha (preserving scaling s = lora_alpha_new / r_new):

    s * (B_cat @ A_cat) == sum_k w_k * s * (B_k @ A_k)

Zero approximation error, zero cross-terms, and directly loadable via standard single-adapter
`PeftModel.from_pretrained(base_model, adapter_dir)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def consolidate(
    adapter_root: pathlib.Path,
    out_dir: pathlib.Path,
    stages: list[tuple[str, float]],
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs = [json.loads((adapter_root / s / "adapter_config.json").read_text(encoding="utf-8")) for s, _ in stages]
    r0 = int(cfgs[0]["r"])
    a0 = int(cfgs[0]["lora_alpha"])
    for c in cfgs:
        assert int(c["r"]) == r0 and int(c["lora_alpha"]) == a0, "All stage adapters must share r and lora_alpha"
        assert not c.get("use_rslora", False), "use_rslora not supported by linear concatenation"

    a_lists: dict[str, list[torch.Tensor]] = {}
    b_lists: dict[str, list[tuple[torch.Tensor, float]]] = {}
    meta = {"format": "pt"}
    for stage, weight in stages:
        with safe_open(str(adapter_root / stage / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
            meta = f.metadata() or meta
            for k in f.keys():
                t = f.get_tensor(k)
                if k.endswith(".lora_A.weight"):
                    a_lists.setdefault(k, []).append(t)
                elif k.endswith(".lora_B.weight"):
                    b_lists.setdefault(k, []).append((t, weight))
                else:
                    raise ValueError(f"Unexpected LoRA tensor key: {k}")

    assert len(a_lists) == len(b_lists) and len(a_lists) > 0
    k_stages = len(stages)
    r_new = r0 * k_stages
    alpha_new = a0 * k_stages
    scaling = float(a0) / float(r0)

    merged: dict[str, torch.Tensor] = {}
    max_diff = 0.0
    for ak in sorted(a_lists.keys()):
        bk = ak.replace(".lora_A.weight", ".lora_B.weight")
        a_cat = torch.cat(a_lists[ak], dim=0).contiguous()
        b_cat = torch.cat([(t.float() * w).to(t.dtype) for t, w in b_lists[bk]], dim=1).contiguous()
        merged[ak] = a_cat
        merged[bk] = b_cat

        ref = sum(scaling * w * (t.float() @ a.float()) for (t, w), a in zip(b_lists[bk], a_lists[ak]))
        got = (float(alpha_new) / float(r_new)) * (b_cat.float() @ a_cat.float())
        d = (ref - got).abs().max().item()
        if d > max_diff:
            max_diff = d

    new_cfg = dict(cfgs[-1])
    new_cfg["r"] = r_new
    new_cfg["lora_alpha"] = alpha_new
    new_cfg["lora_dropout"] = 0.0
    new_cfg["inference_mode"] = True

    cfg_path = out_dir / "adapter_config.json"
    weights_path = out_dir / "adapter_model.safetensors"
    cfg_path.write_text(json.dumps(new_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(merged, str(weights_path), metadata=meta)

    sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    summary = {
        "n_layers": len(a_lists),
        "r": r_new,
        "lora_alpha": alpha_new,
        "size_bytes": weights_path.stat().st_size,
        "max_abs_diff": max_diff,
        "sha256": sha256,
    }
    print(json.dumps(summary, indent=2))
    assert max_diff < 1e-6, f"Consolidation numerical error too large: {max_diff}"
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-root", type=pathlib.Path, required=True, help="Directory containing qwen4_decision_v1..v3")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--weights", default="0.20,0.30,0.50")
    args = ap.parse_args()
    w = [float(x) for x in args.weights.split(",")]
    assert len(w) == 3 and abs(sum(w) - 1.0) < 1e-6
    stages = [
        ("qwen4_decision_v1", w[0]),
        ("qwen4_decision_v2", w[1]),
        ("qwen4_decision_v3", w[2]),
    ]
    consolidate(args.adapter_root, args.out_dir, stages)


if __name__ == "__main__":
    main()
