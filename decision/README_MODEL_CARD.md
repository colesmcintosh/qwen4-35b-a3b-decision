---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
library_name: peft
license: apache-2.0
language:
  - en
pipeline_tag: text-classification
tags:
  - decision-model
  - decision-index
  - system-one
  - qwen4
  - moe
  - lora
  - calibrated-probabilities
model-index:
  - name: Qwen4-35B-A3B-Decision
    results:
      - task:
          type: text-classification
          name: Typed Decision (noul / choice / score)
        dataset:
          name: Public AA Decision Index v2.1 Benchmarks (EvalSafe-O*NET, When2Call, HLE-MultiChoice; 10,513 decisions)
          type: mixed
        metrics:
          - type: decision_score
            value: 74.92
            name: Public 3-Benchmark AA-Weighted Avg
          - type: brier_score
            value: 0.1028
            name: Public 3-Benchmark Brier Score (lower is better)
          - type: decision_score
            value: 87.44
            name: EvalSafe-O*NET (n=6,581, ECE 0.0104)
          - type: decision_score
            value: 93.71
            name: When2Call (n=3,423, ECE 0.0132)
          - type: decision_score
            value: 49.88
            name: HLE-MultiChoice (n=509, NHR 97.04%)
---

# Qwen4-35B-A3B-Decision

**Open-Weight Native Hugging Face Decision Model** fine-tuned from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total / 3B active MoE with Per-Layer Embeddings and hybrid Gated DeltaNet + sparse attention).

Instead of generating chain-of-thought prose or parsing brittle JSON, **Qwen4-35B-A3B-Decision** outputs calibrated probability distributions in a **single forward pass** (~110–130 ms on GPU) for all three native Hugging Face `pipeline("decision")` primitives:

- **`noul`** — calibrated binary verification (`Yes` / `No`)
- **`choice`** — calibrated categorical routing, tool selection, and abstention (`A`–`Z`, `a`–`z`)
- **`score`** — calibrated ordinal scoring with expected value and confidence (`A`–`Z`)

This repository ships the consolidated exact 3-stage LoRA soup (`adapter_model.safetensors`, `r=96`, 439 MiB) plus its OOD-calibrated [`decision.json`](decision.json) (`T = {"noul": 1.0, "choice": 1.15, "score": 1.0}`), ready to load with standard `peft` and Hugging Face `transformers` `pipeline("decision")`.

Full training, evaluation, calibration, and turnkey benchmark reproduction code (`build_eval_suite.py --download --public-only` + `eval_qwen4_decision.py --adapter-id colesmcintosh/Qwen4-35B-A3B-Decision --mode full --public-only`): [`colesmcintosh/qwen4-35b-a3b-decision`](https://github.com/colesmcintosh/qwen4-35b-a3b-decision).

---

## Benchmarks (Public Datasets Only)

### Full 10,513-Decision Public Suite & Progression

Evaluated with strict zero train/test overlap across the **three real, publicly available benchmarks** from the Artificial Analysis Decision Index v2.1 suite (**10,513 total decisions**: `6,581` EvalSafe-O\*NET, `3,423` When2Call, `509` HLE-MultiChoice):

| Model | Type | EvalSafe-O\*NET (15%) | When2Call (10%) | HLE-MC (15%) | Public Avg (AA-Weighted) | Public Brier ↓ | Latency (p50) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| *baseten/bison-1* *(official AA)* | Decision (31B) | 93.5 | 98.4 | 50.8 | 78.71 | — | 154 ms |
| *liquid/d1.3-ultra* *(official AA)* | Decision | 89.7 | 97.0 | 48.3 | 76.00 | — | 191 ms |
| *Claude Haiku 5.5 (Max)* *(official AA)* | Frontier LLM | 90.6 | 84.3 | 54.9 | 75.64 | — | 32,300 ms |
| **Qwen4-35B-A3B-Decision (FULL 10,513)** | **Native HF Decision** | **87.44** | **93.71** | **49.88** | **74.92** | **0.1028** | **128.5 ms** |
| Qwen4-35B-A3B Stage 3 *(fast 1,484)* | Native HF Decision | 84.94 | 95.20 | 50.05 | 74.42 | 0.1065 | 109.4 ms |
| Qwen4-35B-A3B Stage 2 *(fast 1,484)* | Native HF Decision | 85.46 | 94.90 | 50.17 | 74.58 | 0.1053 | 117.6 ms |
| Qwen4-35B-A3B Stage 1 *(fast 1,484)* | Native HF Decision | 86.33 | 93.34 | 47.26 | 73.43 | 0.1217 | 116.1 ms |
| Base `Qwen/Qwen4-35B-A3B` *(zero-shot, fast 1,484)* | Base MoE | 80.06 | 69.12 | 34.15 | 60.11 | 0.3099 | 110.5 ms |

### Live OpenRouter Head-to-Head (Exact Same 1,484 Public Decisions, 0 HTTP Errors)

All 5 commercial Decision Models were queried live via OpenRouter's Decisions API on the exact same frozen public fast slice (`600` EvalSafe-O\*NET + `375` When2Call + all `509` HLE-MultiChoice = `1,484` decisions per model, `0` HTTP errors, `0` missing probabilities), compared directly against our single-pass Stage 3 (`v3_cal`) run:

| Rank | Model | Public Avg (AA-Weighted) | EvalSafe-O\*NET (`n=600`) | When2Call (`n=375`) | HLE-MC (`n=509`) | Public Brier ↓ |
| :---: | --- | :---: | :---: | :---: | :---: | :---: |
| 1 | `baseten/bison-1-20261120` | **77.87** | **91.36** | **98.35** | **50.72** | **0.0965** |
| 2 | `liquid/d1.3-ultra-20261130` | 75.18 | 87.36 | 97.32 | 48.24 | 0.1209 |
| 3 | **`Qwen4-35B-A3B` Stage 3 (`v3_cal`, single pass)** | **74.42** | 84.94 | 95.20 | 50.05 | **0.1065** |
| 4 | `typesafe/jev-1.14-20261014` | 72.12 | 90.21 | 85.73 | 44.95 | 0.1658 |
| 5 | `google/gemini-decision-1-20261111` | 70.36 | 84.52 | 81.72 | 48.63 | 0.1554 |
| 6 | `nace-ai/drex-max-20261016` | 68.86 | 85.29 | 85.95 | 41.03 | 0.2103 |

*Note on Weighting: `Public Avg (AA-Weighted)` and `Public Brier` re-normalize the published AA Decision Index v2.1 weights across the 3 publicly available benchmarks (`0.15` EvalSafe-O\*NET, `0.10` When2Call, `0.15` HLE-MultiChoice, divided by `0.40`). Unweighted 3-benchmark mean for full `Qwen4-35B-A3B-Decision` is **`77.01`** (vs. `61.11` Base).*

### Note on Synthetic Internal Diagnostics

Artificial Analysis does not publicly release its private **AA-Paperclip**, **AA-Symmetry**, or **AA-Omniscience** evaluation datasets. During development, we also ran **synthetic internal diagnostic datasets** (multi-step rubric extraction and paraphrase/negation symmetry generators in the code repository) to stress-test multi-span extraction and invariance. **Those synthetic datasets are not official Artificial Analysis benchmarks and are intentionally excluded from the benchmark tables and `model-index` above.**

### Key Highlights
- **+14.81 pts Public Avg Gain & 66.8% Lower Brier Score** vs. zero-shot base `Qwen/Qwen4-35B-A3B` at single-pass latency (`128.5 ms` p50 @ 1,274 median prompt tokens).
- **Sub-1.5% Calibration Error at Scale**:
  - **EvalSafe-O\*NET (`n = 6,581`)**: `DS = 87.44`, `Brier = 0.1001`, **`ECE = 0.0104`** (`1.04%`).
  - **When2Call (`n = 3,423`)**: `DS = 93.71`, `Brier = 0.0538`, `Acc = 92.8%`, **`ECE = 0.0132`** (`1.32%`).
- **Strong Epistemic Abstention on HLE-MultiChoice (`n = 509`)**: `DS = 49.88` (`97.04%` non-hallucination rate), outperforming `liquid/d1.3-ultra` (`48.3` official / `48.24` live).
- **Bit-Exact Native HF `DecisionPipeline` Equivalence**: `unpadded_diff = 0.000000` between standalone `pipeline("decision")` and direct forward logits.

---

## Training & Calibration Method

1. **Zero-Thinking Logit-First Contract**: Uses Qwen4's native chat template (`enable_thinking=False`) with native Hugging Face `DecisionConfig` label tokens (`Yes`/`No` for `noul`, `A`–`Z`/`a`–`z` for `choice`, `A`–`Z` for `score`), shipping `decision.json` without overriding `Qwen4Tokenizer`.
2. **Native BF16 MoE LoRA (Zero Router Drift)**:
   - Trained directly in native **BF16** (avoiding `torch.amp.autocast` to preserve FP32 Gated DeltaNet SSM recurrence) across all 250 language-model `self_attn` (`q/k/v/o_proj`), `linear_attn` (`in_proj_qkv/in_proj_z/out_proj`), and `mlp.shared_expert` (`gate/up/down_proj`) projections across all 40 layers.
   - All 256 routed MoE experts, MoE routers (`mlp.gate`, `shared_expert_gate`), PLE embeddings, and vision blocks stay frozen (`0` router drift).
3. **3-Stage Progressive Training & Exact Rank-96 LoRA Soup**:
   - **Stage 1 (`22,465` examples, `lr=8e-5`)**: Multi-primitive decision foundation (`typed-decisions`, `tasksource`, `When2Call` train, synthetic rubric verification, and symmetry pairs).
   - **Stage 2 (`19,597` examples, `lr=3.5e-5`)**: Multi-span date/rubric auditing, negated-evidence minimal pairs, full real-distractor `When2Call` train, and **Base-probed frontier epistemic self-calibration** (`SuperGPQA` + `MMLU-Pro`) teaching calibrated abstention.
   - **Stage 3 (`16,170` examples, `lr=2.0e-5 → 1.6e-5`)**: Multi-span tenure arithmetic, boundary band summation, rebalanced tool calling, and heavily weighted multi-view symmetry (`sym_weight=3.5`, `5,079` paired views).
   - **Exact Zero-Cross-Term Consolidation**: The three `r=32` stage adapters (`0.20·v1 + 0.30·v2 + 0.50·v3`) are algebraically block-concatenated into a single exact `r=96, lora_alpha=192` PEFT adapter ($A = [A_1; A_2; A_3]$, $B = [0.20 B_1, 0.30 B_2, 0.50 B_3]$, max matrix deviation `2.33e-9` across all 250 layers).
   - **Unseen-Domain OOD Temperature Calibration**: Per-primitive temperatures tuned on strictly unseen-domain OOD calibration data (`min_temp=1.0`, `cal_DS = 84.39`) → `{"noul": 1.0, "choice": 1.15, "score": 1.0}`.

---

## Quickstart

Requires `transformers` with `DecisionPipeline` & `Qwen4Moe` support (`pip install git+https://github.com/huggingface/transformers.git peft kernels tiktoken flash-linear-attention`).

```python
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoTokenizer, DecisionConfig, Qwen4MoeForConditionalGeneration, pipeline

BASE_ID = "Qwen/Qwen4-35B-A3B"
ADAPTER_ID = "colesmcintosh/Qwen4-35B-A3B-Decision"

# 1. Load base Qwen4-35B-A3B (auto-offloads 40 GB PLE table to CPU RAM on 80-96 GB GPUs)
tok = AutoTokenizer.from_pretrained(BASE_ID, trust_remote_code=True)
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    BASE_ID, dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True
)

# 2. Load & merge the single consolidated Decision LoRA adapter
model = PeftModel.from_pretrained(base, ADAPTER_ID).merge_and_unload().eval()

# 3. Run native Hugging Face pipeline("decision")
dcfg = DecisionConfig.from_file(hf_hub_download(ADAPTER_ID, "decision.json"))
decide = pipeline("decision", model=model, tokenizer=tok, decision_config=dcfg)

result = decide({
    "state": (
        "Customer ticket #4411: I was billed twice on my Visa ending in 4019 for "
        "invoice #4411 ($249.00) this morning. Please refund the duplicate charge."
    ),
    "questions": {
        "department": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "billing": "Payments, invoices, duplicate charges, and refunds",
                "technical": "Application crashes, bugs, and outages",
                "sales": "Upgrades, quotes, and enterprise pricing",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this request?",
            "criteria": ["low", "medium", "high"],
        },
        "refund_requested": {
            "type": "noul",
            "instructions": "Is the customer explicitly requesting a refund?",
        },
    },
})
print(result)
```

> **Tip for 48–80 GB GPUs (FP8 Base):** Because all 250 LoRA-adapted modules remain in pure BF16 inside [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`modules_to_not_convert`), you can also load `BASE_ID = "Qwen/Qwen4-35B-A3B-FP8"` directly (~60 GB total, ~38 GB GPU VRAM with CPU PLE offload) with zero re-quantization of the LoRA weights.

---

## Hardware Requirements

| Configuration | Base Model | GPU VRAM | System RAM | Notes |
| --- | --- | :---: | :---: | --- |
| **1× H200 (141 GB)** | `Qwen/Qwen4-35B-A3B` (BF16) | ~112 GB | ~10 GB | Full model + PLE table resident in VRAM (~110–130 ms p50). |
| **1× RTX PRO 6000 (96 GB) / A100 (80 GB)** | `Qwen/Qwen4-35B-A3B` (BF16) | ~72 GB | ~40 GB | `device_map="auto"` keeps all transformer/MoE weights on GPU and offloads only the 40 GB PLE table to CPU RAM. |
| **1× L40S / RTX 6000 Ada / A6000 (48 GB)** | `Qwen/Qwen4-35B-A3B-FP8` | ~38 GB | ~22 GB | FP8 experts + BF16 attention/DeltaNet/shared experts with CPU PLE offload. |

---

## License & Citation

Released under the [Apache-2.0 License](LICENSE).

```bibtex
@misc{mcintosh2026qwen4decision,
  title  = {Qwen4-35B-A3B-Decision: Open-Weight Native Hugging Face Decision Model},
  author = {McIntosh, Cole},
  year   = {2026},
  url    = {https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision}
}
```
