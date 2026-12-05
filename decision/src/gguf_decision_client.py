"""Lightweight Decision Model client for GGUF (`llama-server` / OpenAI-compatible logprobs API).

Runs calibrated single-pass `noul`, `choice`, and `score` decisions against a local
`llama-server` hosting `colesmcintosh/Qwen4-35B-A3B-Decision-GGUF` (Q4_K_M / Q8_0).

Usage:
    # Start llama-server (with qwen4_moe support, llama.cpp >= PR #33626):
    llama-server -hf colesmcintosh/Qwen4-35B-A3B-Decision-GGUF:Q4_K_M --port 8089 --reasoning-budget 0

    # Query in Python:
    from gguf_decision_client import GGUFDecisionClient
    client = GGUFDecisionClient("http://127.0.0.1:8089")
    res = client.decide({
        "state": "I was billed twice for invoice #4411. Please refund the duplicate charge.",
        "questions": {
            "department": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"billing": "Payments & refunds", "technical": "Bugs", "sales": "Pricing"},
            },
            "refund": {"type": "noul", "instructions": "Is the customer requesting a refund?"},
        },
    })
"""

from __future__ import annotations

import json
import math
import string
import urllib.request
from typing import Any

CHOICE_LABELS = list(string.ascii_uppercase) + list(string.ascii_lowercase)
SCORE_LABELS = list(string.ascii_uppercase)
DEFAULT_TEMPERATURES = {"noul": 1.0, "choice": 1.15, "score": 1.0}


def _normalize_question(qspec: dict[str, Any]) -> dict[str, Any]:
    qtype = qspec["type"]
    instr = qspec.get("instructions", "")
    criteria = qspec.get("criteria")
    if qtype == "noul":
        return {"type": "noul", "instructions": instr, "options": ["true", "false"], "labels": ["Yes", "No"], "lines": []}
    if qtype == "choice":
        if isinstance(criteria, dict):
            opts = list(criteria.keys())
            descs = [str(criteria[k]) for k in opts]
        else:
            opts = [str(x) for x in criteria]
            descs = opts
        labels = CHOICE_LABELS[: len(opts)]
        lines = [f"{lbl}: {desc}" for lbl, desc in zip(labels, descs)]
        return {"type": "choice", "instructions": instr, "options": opts, "labels": labels, "lines": lines}
    if qtype == "score":
        if isinstance(criteria, dict):
            keys = list(criteria.keys())
            descs = [str(criteria[k]) for k in keys]
        else:
            keys = [str(i) for i in range(len(criteria))]
            descs = [str(x) for x in criteria]
        labels = SCORE_LABELS[: len(keys)]
        lines = [f"{lbl}: {desc}" for lbl, desc in zip(labels, descs)]
        return {"type": "score", "instructions": instr, "options": keys, "labels": labels, "lines": lines, "legend": dict(zip(keys, descs))}
    raise ValueError(f"Unsupported question type: {qtype}")


def _render_user_prompt(state: Any, nq: dict[str, Any]) -> str:
    state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=2)
    if nq["type"] == "noul":
        return (
            f"{state_str}\n\n"
            f"Question: {nq['instructions']}\n"
            "Answer with a single word: Yes or No."
        )
    opts_block = "\n".join(nq["lines"])
    valid = ", ".join(nq["labels"])
    return (
        f"{state_str}\n\n"
        f"Question: {nq['instructions']}\n"
        f"Options:\n{opts_block}\n"
        f"Answer with a single letter ({valid})."
    )


def _softmax_with_temp(logprobs: list[float], temp: float) -> list[float]:
    t = max(float(temp), 1e-4)
    scaled = [x / t for x in logprobs]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


class GGUFDecisionClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8089",
        temperatures: dict[str, float] | None = None,
        top_logprobs: int = 64,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.temperatures = dict(DEFAULT_TEMPERATURES)
        if temperatures:
            self.temperatures.update(temperatures)
        self.top_logprobs = top_logprobs
        self.timeout = timeout

    def _query_first_token_logprobs(self, user_text: str) -> dict[str, float]:
        payload = {
            "model": "qwen4-decision",
            "messages": [{"role": "user", "content": user_text}],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = data["choices"][0]
        lp_info = choice.get("logprobs") or {}
        content = lp_info.get("content") or []
        if not content:
            raise RuntimeError(f"Server did not return logprobs: {data}")
        top = content[0].get("top_logprobs") or []
        out: dict[str, float] = {}
        for item in top:
            tok = item.get("token", "")
            lp = float(item.get("logprob", -30.0))
            if tok not in out or lp > out[tok]:
                out[tok] = lp
        return out

    def decide_one(self, state: Any, qspec: dict[str, Any]) -> dict[str, Any]:
        nq = _normalize_question(qspec)
        user_text = _render_user_prompt(state, nq)
        tok_lps = self._query_first_token_logprobs(user_text)

        # Match exact token (or stripped token fallback if llama.cpp emitted whitespace prefix)
        floor_lp = min(tok_lps.values(), default=-25.0) - 5.0
        raw_lps = []
        for lbl in nq["labels"]:
            if lbl in tok_lps:
                raw_lps.append(tok_lps[lbl])
            elif (" " + lbl) in tok_lps:
                raw_lps.append(tok_lps[" " + lbl])
            else:
                raw_lps.append(floor_lp)

        probs = _softmax_with_temp(raw_lps, self.temperatures.get(nq["type"], 1.0))
        if nq["type"] == "noul":
            return {"type": "noul", "noul": probs[0]}
        pmap = dict(zip(nq["options"], probs))
        k = len(probs)
        top_p = max(probs)
        conf = max(0.0, (top_p - 1.0 / k) / (1.0 - 1.0 / k)) if k > 1 else 1.0
        if nq["type"] == "choice":
            best = max(pmap, key=pmap.get)
            return {"type": "choice", "choice": best, "confidence": conf, "probabilities": pmap}
        exp_score = sum(i * p for i, p in enumerate(probs))
        return {
            "type": "score",
            "score": exp_score,
            "legend": nq["legend"],
            "confidence": conf,
            "probabilities": pmap,
        }

    def decide(self, request: dict[str, Any]) -> dict[str, Any]:
        state = request["state"]
        return {qname: self.decide_one(state, qspec) for qname, qspec in request["questions"].items()}
