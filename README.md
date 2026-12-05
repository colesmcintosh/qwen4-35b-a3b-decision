# Qwen4-35B-A3B-Decision

[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Model-Qwen4--35B--A3B--Decision-blue)](https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision)
[![Base Model](https://img.shields.io/badge/Base-Qwen4--35B--A3B-purple)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

**Open-weight native Hugging Face Decision Model** fine-tuned from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total / 3B active MoE) for calibrated single-pass probability decisions (`noul`, `choice`, `score`) via `transformers` `pipeline("decision")`.

This repository contains the complete, reproducible training, calibration, consolidation, evaluation, quantization, and live OpenRouter head-to-head benchmarking pipeline for [`colesmcintosh/Qwen4-35B-A3B-Decision`](https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision).

---

## Highlights

- **Single-Pass Calibrated Probabilities (~110–130 ms)**: Native Hugging Face `pipeline("decision")` support for binary (`noul`), categorical (`choice`), and ordinal (`score`) judgments without chain-of-thought generation or brittle JSON parsing.
- **Shipped r=96 soup, full public suite (10,513 decisions, choice T=1.15):** Self-evaluated 3-benchmark average **`74.92`**, Brier **`0.1028`** on EvalSafe-O\*NET (`6,581`), When2Call (`3,423`), and HLE-MultiChoice (`509`). The average renormalizes the three public Decision Index v2.1 weights (`0.15` / `0.10` / `0.15`, divided by `0.40`). It is a self-evaluated 3-public-benchmark average. The official Decision Index is a separate six-benchmark score (AA-Paperclip, EvalSafe-O\*NET, When2Call, AA-Omniscience, HLE-MultiChoice, and AA-Symmetry). EvalSafe-O\*NET ECE is **`0.0104`** and When2Call ECE is **`0.0132`**. HLE-MultiChoice full-run ECE is **`0.4527`**: the model declines **`96.66%`** of those items, and ECE is computed only on the non-declined answers. Bit-exact native `pipeline("decision")` parity (`unpadded_diff = 0.000000`).
- **Like-for-like gain on the shared 1,484-decision fast slice:** Stage 3 (`v3_cal`, choice T=1.1) scores **`74.42` / `0.1065`** against zero-shot base `Qwen/Qwen4-35B-A3B` at **`60.11` / `0.3099`**: **+14.31 pts** and a **65.6%** lower Brier score. The base model was evaluated on this 1,484-decision slice.
- **Cross-set comparison (10,513 vs 1,484):** The shipped soup's full-suite `74.92` / `0.1028` and the base model's fast-slice `60.11` / `0.3099` cover different decision sets. The arithmetic gap between those two pairs is `+14.81` pts and a `66.8%` Brier drop. That gap is a cross-set comparison.
- **Live OpenRouter head-to-head is Stage 3 (`v3_cal`, choice T=1.1): #3 overall, #2 lowest Brier on the 1,484 slice.** Five commercial Decision Models were queried on the same frozen public slice (`1,484` decisions each, `0` HTTP errors). Stage 3 scores `74.42`, above `typesafe/jev-1.14` (`72.12`), `google/gemini-decision-1` (`70.36`), and `nace-ai/drex-max` (`68.86`), and `0.76` pts behind `liquid/d1.3-ultra` (`75.18`). Stage 3 Brier `0.1065` is second to `baseten/bison-1` (`0.0965`). The released `r=96` adapter (choice T=1.15) has not been run on this slice, so these ranks are Stage 3 ranks.
- **Exact Rank-96 PEFT Consolidation**: Three progressive `r=32` BF16 MoE LoRA stages (`0.20·v1 + 0.30·v2 + 0.50·v3`) are algebraically block-concatenated into a single exact `r=96` PEFT adapter (`439 MiB`, max deviation `2.33e-9`) with zero router drift.

---

## Quickstart

Install the tested pins from [`decision/requirements.txt`](decision/requirements.txt). That file pins `transformers` to commit `08641c5b43aff7e606734299c606e3a62171bc5f` and `peft==0.22.0`:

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

Headline rows below use the three public benchmarks from the Artificial Analysis Decision Index v2.1 suite, with strict zero train/test overlap: **EvalSafe-O\*NET** (`6,581` items), **When2Call** (`3,423` items), and **HLE-MultiChoice** (`509` items) — **10,513** decisions on the full suite, **1,484** on the fast slice (`600` + `375` + all `509`).

`3-benchmark avg` and `3-benchmark Brier` renormalize the published weights on those three benchmarks only (`0.15` EvalSafe-O\*NET, `0.10` When2Call, `0.15` HLE-MultiChoice, divided by `0.40`). **`74.92` is a self-evaluated 3-public-benchmark average.** The official Decision Index is the six-benchmark score. `scoring.py` checks that six-benchmark arithmetic on its d1.3-ultra reference inputs at `76.434`, which is a different statistic from the `76.00` three-benchmark renormalization of the rounded public sub-scores in the published table below.

### 1. Published Artificial Analysis sub-scores

These figures are cited from Artificial Analysis. This repository did not recompute them, and they are kept separate from the self-eval table. `3-of-6 renormalization` applies the same three-benchmark formula to the published sub-scores. It is separate from the official Decision Index. Brier is omitted because this repository does not have published Brier scores for these rows.

| Model | EvalSafe-O\*NET | When2Call | HLE-MC | 3-of-6 renormalization | Reported latency |
| --- | :---: | :---: | :---: | :---: | :---: |
| *baseten/bison-1* *(published AA)* | 93.5 | 98.4 | 50.8 | 78.71 | 154 ms |
| *liquid/d1.3-ultra* *(published AA)* | 89.7 | 97.0 | 48.3 | 76.00 | 191 ms |
| *Claude Haiku 5.5 (Max)* *(published AA)* | 90.6 | 84.3 | 54.9 | 75.64 | 32,300 ms |

### 2. Self-evaluated public suite and training progression

| Model | EvalSafe-O\*NET (15%) | When2Call (10%) | HLE-MC (15%) | 3-benchmark avg | 3-benchmark Brier ↓ | Latency (p50) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B-Decision r=96 soup (choice T=1.15, full 10,513)** | **87.44** | **93.71** | **49.88** | **74.92** | **0.1028** | **128.5 ms** |
| Stage 3 (`v3_cal`, choice T=1.1, fast 1,484) | 84.94 | 95.20 | 50.05 | 74.42 | 0.1065 | 109.4 ms |
| Stage 2 (`v2_cal`, fast 1,484) | 85.46 | 94.90 | 50.17 | 74.58 | 0.1053 | 117.6 ms |
| Stage 1 (`v1_cal`, fast 1,484) | 86.33 | 93.34 | 47.26 | 73.43 | 0.1217 | 116.1 ms |
| Base `Qwen/Qwen4-35B-A3B` (zero-shot, fast 1,484) | 80.06 | 69.12 | 34.15 | 60.11 | 0.3099 | 110.5 ms |

- **Like-for-like, same 1,484 slice:** Stage 3 (`74.42` / `0.1065`) versus base (`60.11` / `0.3099`) is **+14.31 pts** and a **65.6%** lower Brier score. Unweighted 3-benchmark means on that slice are **`76.73`** (Stage 3) and **`61.11`** (base).
- **Cross-set:** full-suite soup `74.92` / `0.1028` (unweighted mean **`77.01`**) versus base fast-slice `60.11` / `0.3099` (unweighted mean `61.11`) compares 10,513 decisions with 1,484. The arithmetic gap is `+14.81` pts and a `66.8%` Brier drop.
- **Calibration:** sub-1.5% ECE holds for EvalSafe-O\*NET (`0.0104` on `6,581` items) and When2Call (`0.0132` on `3,423` items). HLE-MultiChoice full-run ECE is `0.4527` (`n=509`). The model declines `96.66%` of HLE items. ECE is computed on non-declined answers only.
- Stage 1 p50 is `116.05` ms in `eval_qwen4_decision_v1_cal_fast.json` (shown here as `116.1` ms). The released soup's full-run p50 is `128.5` ms.
- On the shared 509-item HLE-MultiChoice set, the shipped soup scores `49.88` (non-hallucination rate `97.04%`). Live `liquid/d1.3-ultra-20261130` scores `48.24` on those same 509 items. On the 1,484-slice 3-benchmark average, Stage 3 (`74.42`) is `0.76` pts behind that live run (`75.18`).
- Machine-verified summary and raw telemetry: [`decision/results/public_benchmarks_summary.json`](decision/results/public_benchmarks_summary.json) and [`decision/hf_results/results/eval_qwen4_decision_final_full.json`](decision/hf_results/results/eval_qwen4_decision_final_full.json).

### 3. Live OpenRouter Head-to-Head (Exact Same 1,484 Public Decisions, 0 HTTP Errors)

All 5 commercial Decision Models were queried live via OpenRouter's Decisions API on the frozen public fast slice (`600` EvalSafe-O\*NET + `375` When2Call + all `509` HLE-MultiChoice = `1,484` decisions per model, `0` HTTP errors, `0` missing probabilities). The local row is **Stage 3 (`v3_cal`, choice T=1.1)**, single pass. The released `r=96` soup (choice T=1.15) has not been run on this slice.

| Rank | Model | 3-benchmark avg | EvalSafe-O\*NET (`n=600`) | When2Call (`n=375`) | HLE-MC (`n=509`) | 3-benchmark Brier ↓ |
| :---: | --- | :---: | :---: | :---: | :---: | :---: |
| 1 | `baseten/bison-1-20261120` *(Live OR)* | **77.87** | **91.36** | **98.35** | **50.72** | **0.0965** |
| 2 | `liquid/d1.3-ultra-20261130` *(Live OR)* | 75.18 | 87.36 | 97.32 | 48.24 | 0.1209 |
| 3 | **Stage 3 (`v3_cal`, choice T=1.1, single pass)** | **74.42** | 84.94 | 95.20 | 50.05 | **0.1065** |
| 4 | `typesafe/jev-1.14-20261014` *(Live OR)* | 72.12 | 90.21 | 85.73 | 44.95 | 0.1658 |
| 5 | `google/gemini-decision-1-20261111` *(Live OR)* | 70.36 | 84.52 | 81.72 | 48.63 | 0.1554 |
| 6 | `nace-ai/drex-max-20261016` *(Live OR)* | 68.86 | 85.29 | 85.95 | 41.03 | 0.2103 |

Ranks in this table are Stage 3 ranks on the 1,484-decision slice. They are separate from the shipped soup's full-suite `74.92` / `0.1028`.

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
