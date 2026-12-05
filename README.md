# Qwen4-35B-A3B-Decision

[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Model-Qwen4--35B--A3B--Decision-blue)](https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision)
[![Base Model](https://img.shields.io/badge/Base-Qwen4--35B--A3B-purple)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

**Open-weight native Hugging Face Decision Model** fine-tuned from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total / 3B active MoE) for calibrated single-pass probability decisions (`noul`, `choice`, `score`) via `transformers` `pipeline("decision")`.

This repository contains the complete, reproducible training, calibration, consolidation, evaluation, quantization, and live OpenRouter head-to-head benchmarking pipeline for [`colesmcintosh/Qwen4-35B-A3B-Decision`](https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision).

---

## Highlights

- **Single-Pass Calibrated Probabilities (~110–130 ms)**: Native Hugging Face `pipeline("decision")` support for binary (`noul`), categorical (`choice`), and ordinal (`score`) judgments without chain-of-thought generation or brittle JSON parsing.
- **Full 10,513-Decision Public Benchmark Suite (`74.92` AA-Weighted Avg, `0.1028` Brier)**: **+14.81 pts** composite gain and **66.8% lower Brier score** vs. zero-shot base `Qwen/Qwen4-35B-A3B` (`60.11` / `0.3099`) across the three publicly available AA Decision Index v2.1 benchmarks (`EvalSafe-O*NET`, `When2Call`, `HLE-MultiChoice`), with sub-1.5% ECE at scale (`1.04%` on `6,581` EvalSafe-O\*NET items, `1.32%` on `3,423` When2Call items) and bit-exact native `pipeline("decision")` parity (`unpadded_diff = 0.000000`).
- **Live OpenRouter Head-to-Head (#3 Overall, #2 Lowest Brier)**: Evaluated live against 5 commercial Decision Models on the exact same frozen public slice (`1,484` public decisions per model, `0` HTTP errors) — outperforming `typesafe/jev-1.14`, `google/gemini-decision-1`, and `nace-ai/drex-max`, finishing within `0.76` pts of `liquid/d1.3-ultra` (`74.42` vs. `75.18`), and achieving the #2 lowest Brier score (`0.1065`) behind only `baseten/bison-1` (`0.0965`).
- **Exact Rank-96 PEFT Consolidation**: Three progressive `r=32` BF16 MoE LoRA stages (`0.20·v1 + 0.30·v2 + 0.50·v3`) are algebraically block-concatenated into a single exact `r=96` PEFT adapter (`439 MiB`, max deviation `2.33e-9`) with zero router drift.

---

## Quickstart

Install `transformers` with `DecisionPipeline` & `Qwen4Moe` support (see [`decision/requirements.txt`](decision/requirements.txt) for exact tested pins):

```bash
pip install -r decision/requirements.txt
```

Load the consolidated adapter and run native `pipeline("decision")`:

```python
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoTokenizer, DecisionConfig, Qwen4MoeForConditionalGeneration, pipeline

BASE_ID = "Qwen/Qwen4-35B-A3B"
ADAPTER_ID = "colesmcintosh/Qwen4-35B-A3B-Decision"

tok = AutoTokenizer.from_pretrained(BASE_ID, trust_remote_code=True)
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    BASE_ID, dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True
)
model = PeftModel.from_pretrained(base, ADAPTER_ID).merge_and_unload().eval()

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

> **48–80 GB GPUs**: All 250 LoRA-adapted modules remain in pure BF16 inside `Qwen/Qwen4-35B-A3B-FP8` (`modules_to_not_convert`), so setting `BASE_ID = "Qwen/Qwen4-35B-A3B-FP8"` runs in ~38 GB VRAM + ~22 GB RAM without re-quantizing the adapter.

---

## Benchmarks (Public Datasets Only)

All headline evaluations below use **only real, publicly published benchmarks** from the Artificial Analysis Decision Index v2.1 suite with strict zero train/test overlap: **EvalSafe-O\*NET** (`6,581` items), **When2Call** (`3,423` items), and **HLE-MultiChoice** (`509` items) — **10,513 total decisions** on the full suite.

### 1. Full Public Suite & Training Progression

| Model | EvalSafe-O\*NET (15%) | When2Call (10%) | HLE-MC (15%) | Public Avg (AA-Weighted) | Public Brier ↓ | Latency (p50) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B-Decision (FULL 10,513)** | **87.44** | **93.71** | **49.88** | **74.92** | **0.1028** | **128.5 ms** |
| Stage 3 (`v3_cal`, fast 1,484) | 84.94 | 95.20 | 50.05 | 74.42 | 0.1065 | 109.4 ms |
| Stage 2 (`v2_cal`, fast 1,484) | 85.46 | 94.90 | 50.17 | 74.58 | 0.1053 | 117.6 ms |
| Stage 1 (`v1_cal`, fast 1,484) | 86.33 | 93.34 | 47.26 | 73.43 | 0.1217 | 116.1 ms |
| Base `Qwen/Qwen4-35B-A3B` (zero-shot, fast 1,484) | 80.06 | 69.12 | 34.15 | 60.11 | 0.3099 | 110.5 ms |

- `Public Avg (AA-Weighted)` and `Public Brier` re-normalize the published AA Decision Index v2.1 weights across the 3 public benchmarks (`0.15` EvalSafe-O\*NET, `0.10` When2Call, `0.15` HLE-MultiChoice, divided by `0.40`). Unweighted 3-benchmark mean is **`77.01`** (vs. `61.11` Base).
- Machine-verified summary & full raw telemetry: [`decision/results/public_benchmarks_summary.json`](decision/results/public_benchmarks_summary.json) and [`decision/hf_results/results/eval_qwen4_decision_final_full.json`](decision/hf_results/results/eval_qwen4_decision_final_full.json).

### 2. Live OpenRouter Head-to-Head (Exact Same 1,484 Public Decisions, 0 HTTP Errors)

All 5 commercial Decision Models were queried live via OpenRouter's Decisions API on the exact same frozen public fast slice (`600` EvalSafe-O\*NET + `375` When2Call + all `509` HLE-MultiChoice = `1,484` decisions per model, `0` HTTP errors, `0` missing probabilities), compared directly against our single-pass Stage 3 (`v3_cal`) run:

| Rank | Model | Public Avg (AA-Weighted) | EvalSafe-O\*NET (`n=600`) | When2Call (`n=375`) | HLE-MC (`n=509`) | Public Brier ↓ |
| :---: | --- | :---: | :---: | :---: | :---: | :---: |
| 1 | `baseten/bison-1-20261120` *(Live OR)* | **77.87** | **91.36** | **98.35** | **50.72** | **0.0965** |
| 2 | `liquid/d1.3-ultra-20261130` *(Live OR)* | 75.18 | 87.36 | 97.32 | 48.24 | 0.1209 |
| 3 | **`Qwen4-35B-A3B` Stage 3 (`v3_cal`, single pass)** | **74.42** | 84.94 | 95.20 | 50.05 | **0.1065** |
| 4 | `typesafe/jev-1.14-20261014` *(Live OR)* | 72.12 | 90.21 | 85.73 | 44.95 | 0.1658 |
| 5 | `google/gemini-decision-1-20261111` *(Live OR)* | 70.36 | 84.52 | 81.72 | 48.63 | 0.1554 |
| 6 | `nace-ai/drex-max-20261016` *(Live OR)* | 68.86 | 85.29 | 85.95 | 41.03 | 0.2103 |

### Note on Synthetic Internal Diagnostics (Excluded from Main Benchmarks)

- Artificial Analysis does not publicly release its private **AA-Paperclip**, **AA-Symmetry**, or **AA-Omniscience** evaluation datasets.
- During development, we created **synthetic internal diagnostic datasets** (`decision/src/paperclip_gen.py`, `decision/src/build_eval_suite.py`) inspired by the published AA-Paperclip multi-step rubric and AA-Symmetry phrasing-invariance specifications to stress-test multi-span extraction, negation handling, and paraphrase consistency.
- **These are synthetic datasets — not official Artificial Analysis benchmarks — and are intentionally left out of our headline benchmark tables above.** Raw JSON outputs from those synthetic diagnostic runs remain archived in `decision/hf_results/results/` and `decision/results/openrouter/` purely for transparency and code reproducibility.
- **No Gated Benchmark Redistribution**: `cais/hle` is a gated dataset; raw HLE questions and gold answer keys are intentionally excluded from this repository. Run `decision/src/build_eval_suite.py` locally with an authorized Hugging Face token to reconstruct the full evaluation suite.

---

## Reproducing the Benchmarks

### 1. Offline Audit (No GPU or API Key Required)

Verify scoring math, raw-logit recomputation (`0.000000` diff), all archived OpenRouter responses (`0` HTTP errors), and [public_benchmarks_summary.json](decision/results/public_benchmarks_summary.json):

```bash
python3 decision/src/verify_reproducibility.py
```

### 2. Re-Run the Full 10,513-Decision Public Benchmark from Scratch

1. **Download & freeze the exact 3 official Hugging Face source datasets** (`typesafe/evalsafe-onet`, `nvidia/When2Call` with the exact 229 AA exclusions in `when2call_excluded_ids.txt`, and gated `cais/hle` — requires `hf auth login` after accepting `cais/hle` terms):

```bash
python3 decision/src/build_eval_suite.py --download --public-only
```

2. **Evaluate `colesmcintosh/Qwen4-35B-A3B-Decision` directly from Hugging Face Hub** (automatically merges the consolidated `r=96` PEFT adapter and loads calibrated temperatures from `decision.json`; use `--mode fast` for the `1,484`-decision slice or `--model-id Qwen/Qwen4-35B-A3B-FP8` on 48 GB GPUs):

```bash
python3 decision/src/eval_qwen4_decision.py \
  --adapter-id colesmcintosh/Qwen4-35B-A3B-Decision \
  --mode full \
  --public-only
```

3. **Optional — Re-run the live OpenRouter head-to-head** on the exact same `1,484`-decision public fast slice:

```bash
OPENROUTER_API_KEY=sk-or-v1-... python3 decision/src/openrouter_bench.py \
  --mode fast \
  --public-only
```

---

## Repository Structure

```text
.
├── LICENSE                             # Apache-2.0 license
├── README.md                           # Project overview & public benchmark summary
└── decision/
    ├── README_MODEL_CARD.md            # Hugging Face Hub model card
    ├── decision.json                   # Calibrated native DecisionConfig (T = {noul: 1.0, choice: 1.15, score: 1.0})
    ├── requirements.txt                # Pinned GPU training & inference dependencies
    ├── src/
    │   ├── scoring.py                  # Official AA Decision Index v2.1 metrics (DS, Brier, ECE, Symmetry)
    │   ├── decision_template.py        # Native HF DecisionConfig prompt & label formatter
    │   ├── paperclip_gen.py            # Synthetic internal rubric diagnostic generator (not official AA data)
    │   ├── build_eval_suite.py         # Auto-downloading public benchmark & suite builder
    │   ├── when2call_excluded_ids.txt  # Exact 229 Artificial Analysis When2Call excluded source IDs
    │   ├── ood_rubric*_gen.py          # Disjoint-domain synthetic training rubric generators (Stages 1–3)
    │   ├── build_train_mix*.py         # Progressive 3-stage training & OOD calibration dataset builders
    │   ├── profile_qwen4_train.py      # BF16 MoE training memory & throughput profiler
    │   ├── train_qwen4_decision.py     # Native BF16 LoRA trainer with symmetry loss & base epistemic probing
    │   ├── eval_qwen4_decision.py      # Full/fast causal fixed-bucket evaluator & OOD temperature tuner
    │   ├── merge_and_full_eval.py      # Exact sequential 3-stage LoRA merge & full evaluator
    │   ├── consolidate_lora_soup.py    # Zero-cross-term block concatenation of 3×r=32 adapters -> r=96 PEFT
    │   ├── openrouter_bench.py         # Resumable live OpenRouter Decisions API head-to-head harness
    │   ├── build_fp8_decision.py       # Lossless BF16-shard surgery onto Qwen4-35B-A3B-FP8
    │   ├── build_gguf_decision.py      # llama.cpp Q4_K_M / Q8_0 GGUF quantization & live verification
    │   ├── gguf_decision_client.py     # Calibrated Decision client for local llama-server
    │   └── verify_reproducibility.py   # Offline reproducibility & integrity audit suite
    ├── hf_results/results/             # Official Base, Stage 1–3 & Full eval JSONs + raw fast logits
    └── results/
        ├── public_benchmarks_summary.json  # Machine-verified public-only benchmark summary (10,513 full / 1,484 fast)
        └── openrouter/                     # Live 0-error OpenRouter reports & raw cached API responses
```

---

## License & Citation

Released under the [Apache-2.0 License](LICENSE). Base model weights remain subject to the Apache-2.0 license of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

```bibtex
@misc{mcintosh2026qwen4decision,
  title  = {Qwen4-35B-A3B-Decision: Open-Weight Native Hugging Face Decision Model},
  author = {McIntosh, Cole},
  year   = {2026},
  url    = {https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision}
}
```
