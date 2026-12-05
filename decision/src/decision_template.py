"""Native Hugging Face DecisionPipeline / DecisionConfig rendering for Qwen4-35B-A3B.

Matches `transformers.decision.template_utils.DECISION_PROMPT` byte-for-byte so that
training, local GPU evaluation, `pipeline("decision", model=...)`, and
`transformers serve` (`/v1/systemone`) produce the EXACT same prompt token IDs!
"""

from __future__ import annotations

import json
import string
from typing import Any

# Default labels saved into `decision.json` (all distinct single tokens in Qwen4Tokenizer).
# For <= 26 choice options, labels[:K] == ["A", ..., ] which triggers `DECISION_PROMPT`
# to say "letter of the option that fits best (A to ...)".
DEFAULT_DECISION_LABELS: dict[str, list[str]] = {
    "noul": ["Yes", "No"],
    "choice": list(string.ascii_uppercase) + list(string.ascii_lowercase),
    "score": list(string.ascii_uppercase),
}

DEFAULT_NOUL_OPTIONS: list[str] = ["true", "false"]


def _text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False)


def normalize_question(
    name: str,
    question: dict[str, Any],
    labels_map: dict[str, list[str]] | None = None,
    noul_options: list[str] | None = None,
) -> dict[str, Any]:
    """Normalize a System One question dict to match `transformers.decision.Question`."""
    labels_map = labels_map or DEFAULT_DECISION_LABELS
    noul_options = noul_options or DEFAULT_NOUL_OPTIONS
    qtype = question["type"]
    instructions = question.get("instructions")
    criteria = question.get("criteria")

    if qtype == "noul":
        crit_dict = {opt: (criteria or {}).get(opt) for opt in noul_options}
    elif qtype == "score":
        assert isinstance(criteria, list) and len(criteria) > 0, f"Invalid score criteria: {criteria}"
        crit_dict = {str(i): lvl for i, lvl in enumerate(criteria)}
    elif qtype == "choice":
        assert isinstance(criteria, dict) and len(criteria) > 0, f"Invalid choice criteria: {criteria}"
        crit_dict = dict(criteria)
    else:
        raise ValueError(f"Unknown question type: {qtype}")

    options = list(crit_dict.keys())
    descriptions = list(crit_dict.values())
    all_labels = labels_map[qtype]
    if len(all_labels) < len(options):
        raise ValueError(f"Question {name}: {len(options)} options exceeds max {len(all_labels)} for {qtype}")
    labels = all_labels[: len(options)]
    return {
        "name": name,
        "type": qtype,
        "instructions": instructions,
        "options": options,
        "labels": labels,
        "descriptions": descriptions,
    }


def render_decision_user_prompt(state: Any, norm_q: dict[str, Any]) -> str:
    """Exact Python mirror of `transformers.decision.template_utils.DECISION_PROMPT`.

    Keeping this identical to `transformers`'s built-in `DECISION_PROMPT` ensures
    `DecisionConfig(labels=..., temperature=..., chat_template=None)` works 100%
    natively with `Qwen4Tokenizer` (which renders via `Qwen4ChatEncoder`) in
    `pipeline("decision", model=...)` and `transformers serve /v1/systemone`.
    """
    qtype = norm_q["type"]
    options = norm_q["options"]
    labels = norm_q["labels"]
    descriptions = norm_q["descriptions"]

    lines: list[str] = []
    instr = _text(norm_q.get("instructions"))
    if instr:
        lines.append(instr)

    for opt, label, desc in zip(options, labels, descriptions):
        answer = _text(desc)
        if qtype == "noul":
            if not answer and labels != ["Yes", "No"]:
                answer = opt
            if answer:
                lines.append(f"{label}: {answer}")
        else:
            if qtype == "choice":
                answer = f"{opt}: {answer}" if answer else opt
            lines.append(f"{label}. {answer}")

    body = _text(state) + "\n\n" + "\n".join(lines) + "\n"
    if qtype == "noul":
        closing = f"Answer {labels[0]} or {labels[1]} only."
    else:
        is_alpha = labels == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(labels)])
        kind_word = "letter" if is_alpha else "label"
        item_word = "option" if qtype == "choice" else "level"
        closing = f"Answer with the {kind_word} of the {item_word} that fits best ({labels[0]} to {labels[-1]}) only."
    return body + closing


def build_decision_config_dict(
    temperatures: dict[str, float] | None = None,
    labels: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Produce a Hugging Face `decision.json` dict for `DecisionConfig.from_pretrained`."""
    return {
        "labels": labels or DEFAULT_DECISION_LABELS,
        "temperature": temperatures or {"noul": 1.0, "choice": 1.0, "score": 1.0},
        "noul_options": DEFAULT_NOUL_OPTIONS,
        "sanitize_control_tokens": True,
        "adapter": None,
    }


def _self_test() -> None:
    q = normalize_question(
        "dept",
        {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {"billing": "Refunds and invoices", "tech": "Bugs"},
        },
    )
    txt = render_decision_user_prompt("Charged twice.", q)
    expected = (
        "Charged twice.\n\n"
        "Which team should handle this?\n"
        "A. billing: Refunds and invoices\n"
        "B. tech: Bugs\n"
        "Answer with the letter of the option that fits best (A to B) only."
    )
    assert txt == expected, f"Mismatch:\n{txt!r}\nvs\n{expected!r}"

    q_noul = normalize_question("refund", {"type": "noul", "instructions": "Is a refund requested?"})
    txt_noul = render_decision_user_prompt("Charged twice.", q_noul)
    assert txt_noul == "Charged twice.\n\nIs a refund requested?\nAnswer Yes or No only.", repr(txt_noul)

    q_score = normalize_question(
        "urgency",
        {"type": "score", "instructions": "How urgent?", "criteria": ["Low", "Medium", "High"]},
    )
    txt_score = render_decision_user_prompt("Charged twice.", q_score)
    assert txt_score.endswith("Answer with the letter of the level that fits best (A to C) only."), repr(txt_score)
    print("decision_template.py self-test PASSED!")


if __name__ == "__main__":
    _self_test()
