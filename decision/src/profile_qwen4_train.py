"""Fast H200 profiler v2: measure B=2..16 with ckpt=True AND exactness on real Decision prompts."""

from __future__ import annotations

import gc
import pathlib
import sys
import time
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

REPO_CODE = pathlib.Path("/workspace/repo/code")
if str(REPO_CODE) not in sys.path:
    sys.path.insert(0, str(REPO_CODE))

from decision_template import normalize_question
from eval_qwen4_decision import encode_decision_prompt_ids, get_label_token_ids

LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.("
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
    r")"
)


def sync():
    torch.cuda.synchronize()


def mem_gb():
    return round(torch.cuda.memory_allocated() / 1e9, 2), round(torch.cuda.max_memory_allocated() / 1e9, 2)


def main():
    model_id = "Qwen/Qwen4-35B-A3B"
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    pad_id = tok.pad_token_id or 248044

    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "130GiB", "cpu": "220GiB"},
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | mem={mem_gb()} GB", flush=True)

    # 1. EXACTNESS TEST ON 8 REAL DECISION PROMPTS
    raw_items = [
        (
            "Customer: I was billed twice on invoice #9921 and want a refund.",
            {"type": "choice", "instructions": "Route ticket.", "criteria": {"billing": "Billing", "tech": "Tech", "sales": "Sales"}},
        ),
        (
            "Server alert: primary database has been unreachable for 14 minutes; all checkout requests return 503.",
            {"type": "choice", "instructions": "Pick severity.", "criteria": {"low": "Low", "med": "Medium", "high": "High"}},
        ),
        (
            "User asks: What is the current temperature in Tokyo right now?",
            {"type": "choice", "instructions": "Should we call tool?", "criteria": {"A": "Call get_weather", "B": "Answer directly", "C": "Ask user"}},
        ),
        (
            "Applicant has 5 years of Python experience, no Rust, and applies for a Senior Rust Systems Engineer role requiring 3+ years Rust.",
            {"type": "choice", "instructions": "Qualification verdict.", "criteria": {"A": "Qualified", "B": "Borderline", "C": "Not qualified"}},
        ),
        (
            "Which planet is closest to the Sun? A: Venus, B: Mercury, C: Earth",
            {"type": "choice", "instructions": "Select answer.", "criteria": {"A": "Venus", "B": "Mercury", "C": "Earth"}},
        ),
        (
            "The contract expires in 2 days and the customer requested immediate cancellation.",
            {"type": "choice", "instructions": "Urgency bucket.", "criteria": {"low": "Low", "med": "Medium", "high": "High"}},
        ),
        (
            "Receipt date: 2026-01-04. Return policy: 30 days. Today: 2026-03-10. Item: headphones.",
            {"type": "choice", "instructions": "Return eligible?", "criteria": {"A": "Eligible", "B": "Ineligible", "C": "Needs manager"}},
        ),
        (
            "Paper abstract: We introduce a sparse attention method evaluated on ImageNet-1K with 12M parameters.",
            {"type": "choice", "instructions": "Domain?", "criteria": {"A": "NLP", "B": "Computer Vision", "C": "Robotics"}},
        ),
    ]
    seqs = []
    lbl_lists = []
    for st, q in raw_items:
        nq = normalize_question("q", q)
        seqs.append(encode_decision_prompt_ids(tok, st, nq, max_len=2048))
        lbl_lists.append(get_label_token_ids(tok, nq["labels"]))
    print(f"Real decision prompt lengths: {[len(s) for s in seqs]}", flush=True)

    @torch.inference_mode()
    def run_unpadded():
        out_z, out_p = [], []
        for s, lbls in zip(seqs, lbl_lists):
            inp = torch.tensor([s], dtype=torch.long, device="cuda")
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, -1, :]
            z = model.lm_head(h).float()[torch.tensor(lbls, device="cuda")]
            out_z.append(z.cpu())
            out_p.append(F.softmax(z, dim=-1).cpu())
        return torch.stack(out_z), torch.stack(out_p)

    @torch.inference_mode()
    def run_batched(bsz: int, bucket_len: int, use_mask: bool):
        out_z, out_p = [], []
        t_s = time.perf_counter()
        for start in range(0, len(seqs), bsz):
            chunk = seqs[start : start + bsz]
            chunk_lbls = lbl_lists[start : start + bsz]
            B = len(chunk)
            inp = torch.full((B, bucket_len), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((B, bucket_len), dtype=torch.long, device="cuda") if use_mask else None
            lpos = torch.empty((B,), dtype=torch.long, device="cuda")
            for bi, s in enumerate(chunk):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                if mask is not None:
                    mask[bi, : len(s)] = 1
                lpos[bi] = len(s) - 1
            h = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
            th = h[torch.arange(B, device="cuda"), lpos, :]
            z_all = model.lm_head(th).float()
            for bi, lbls in enumerate(chunk_lbls):
                z = z_all[bi, torch.tensor(lbls, device="cuda")]
                out_z.append(z.cpu())
                out_p.append(F.softmax(z, dim=-1).cpu())
        sync()
        dt = (time.perf_counter() - t_s) * 1000.0
        return torch.stack(out_z), torch.stack(out_p), dt

    z_ref, p_ref = run_unpadded()
    z_ref2, p_ref2 = run_unpadded()
    print(f"[DET CHECK] unpadded repeat: max_z={(z_ref-z_ref2).abs().max():.6f} max_p={(p_ref-p_ref2).abs().max():.6f}", flush=True)
    for bsz, use_mask in [(1, False), (1, True), (4, False), (4, True), (8, False), (8, True)]:
        run_batched(bsz, 256, use_mask)  # warmup
        zb, pb, dt = run_batched(bsz, 256, use_mask)
        dz = (zb - z_ref).abs().max().item()
        dp = (pb - p_ref).abs().max().item()
        print(f"[DECISION EXACTNESS] B={bsz} L=256 mask={use_mask} | max_z_diff={dz:.5f} max_p_diff={dp:.6f} | {dt/8:.1f}ms/ex", flush=True)

    # 2. TRAINING THROUGHPUT WITH ckpt=True ACROSS B=1, 2, 4, 8, 12, 16!
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_REGEX,
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()
    base = peft_model.get_base_model()
    label_ids = torch.tensor([tok.encode(x, add_special_tokens=False)[0] for x in ["A", "B", "C"]], device="cuda")

    def bench_train(bsz: int, seq_len: int, grad_ckpt: bool, iters: int = 3):
        if grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        else:
            base.gradient_checkpointing_disable()
        torch.cuda.reset_peak_memory_stats()
        inp = torch.randint(100, 50000, (bsz, seq_len), dtype=torch.long, device="cuda")
        lpos = torch.full((bsz,), seq_len - 10, dtype=torch.long, device="cuda")
        try:
            for _ in range(2):
                peft_model.zero_grad(set_to_none=True)
                h = base.model(input_ids=inp, use_cache=False).last_hidden_state
                th = h[torch.arange(bsz, device="cuda"), lpos, :]
                z = base.lm_head(th).float()[:, label_ids]
                loss = F.cross_entropy(z, torch.zeros(bsz, dtype=torch.long, device="cuda"))
                loss.backward()
            sync()
            t_fwd, t_bwd = 0.0, 0.0
            for _ in range(iters):
                peft_model.zero_grad(set_to_none=True)
                sync()
                t1 = time.perf_counter()
                h = base.model(input_ids=inp, use_cache=False).last_hidden_state
                th = h[torch.arange(bsz, device="cuda"), lpos, :]
                z = base.lm_head(th).float()[:, label_ids]
                loss = F.cross_entropy(z, torch.zeros(bsz, dtype=torch.long, device="cuda"))
                sync()
                t2 = time.perf_counter()
                loss.backward()
                sync()
                t3 = time.perf_counter()
                t_fwd += t2 - t1
                t_bwd += t3 - t2
            fwd_ms = 1000.0 * t_fwd / iters
            bwd_ms = 1000.0 * t_bwd / iters
            tot_ms = fwd_ms + bwd_ms
            ex_s = bsz / (tot_ms / 1000.0)
            tok_s = (bsz * seq_len) / (tot_ms / 1000.0)
            _, peak_g = mem_gb()
            mins_16k = (19200.0 / ex_s) / 60.0
            print(
                f"[TRAIN] B={bsz:2d} L={seq_len:4d} ckpt={str(grad_ckpt):5s} | fwd={fwd_ms:6.1f}ms bwd={bwd_ms:6.1f}ms tot={tot_ms:6.1f}ms | "
                f"{ex_s:5.2f} ex/s ({tok_s:6.0f} tok/s) | peak={peak_g:6.2f}GB | proj_16k={mins_16k:5.1f}m",
                flush=True,
            )
        except Exception as e:
            print(f"[TRAIN] B={bsz:2d} L={seq_len:4d} ckpt={str(grad_ckpt):5s} | FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)
        finally:
            peft_model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()

    for bsz, seq_len, ckpt in [
        (2, 512, False),
        (4, 512, True),
        (8, 512, True),
        (12, 512, True),
        (16, 512, True),
        (8, 256, True),
        (16, 256, True),
        (4, 1024, True),
        (8, 1024, True),
        (2, 2048, True),
        (4, 2048, True),
    ]:
        bench_train(bsz, seq_len, ckpt, iters=3)


if __name__ == "__main__":
    main()
