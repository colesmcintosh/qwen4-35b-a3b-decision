"""Stage 3 Surgical Strictly-OOD Generator targeting the exact residual AA-Paperclip bottlenecks:
  1. Implicit `Present = 2026` multi-span duration summation (WITHOUT printing 'Reference Year: 2026'!),
     heavily covering boundary cases (4y vs 3y, 7y vs 6y) + excluded non-qualifying spans.
  2. Hard skewed 3-criterion mental summation -> Band on long multi-section OOD documents,
     specifically oversampling boundary triples: (3,1,1)=5, (1,3,1)=5, (2,2,1)=5, (3,2,1)=6,
     (1,3,2)=6, (3,3,1)=7, (3,2,2)=7, (3,3,2)=8, (0,2,0)=2, (3,0,2)=5.
  3. Month/year-crossing calendar date-difference edge cases (ISO, US long, EU short).
  4. Retention of balanced minimal-pair negated-evidence `noul` checks (keeps extraction at 100%).

100% DISJOINT from AA-Paperclip domains (receipts/returns, resumes, ML papers).
"""

from __future__ import annotations

import datetime
import random
from typing import Any

from ood_rubric_v2_gen import (
    NEG_EVIDENCE_TOPICS,
    NEG_PHRASES,
    POS_PHRASES,
    _band_idx,
    _fmt_date,
    _neg_evidence_pair,
    _sample_date_pair,
)

# Skewed boundary triples that caused ALL remaining Stage 2 band summation errors!
HARD_BOUNDARY_TRIPLES: list[tuple[int, int, int]] = [
    (3, 1, 1), (1, 3, 1), (1, 1, 3),  # sum = 5 (right below 6!)
    (2, 2, 1), (2, 1, 2), (1, 2, 2),  # sum = 5
    (3, 0, 2), (2, 0, 3), (0, 3, 2),  # sum = 5 with zero!
    (3, 2, 1), (3, 1, 2), (1, 3, 2), (2, 3, 1), (2, 1, 3), (1, 2, 3),  # sum = 6 (right at B cutoff!)
    (3, 3, 0), (3, 0, 3), (0, 3, 3),  # sum = 6 with zero!
    (3, 3, 1), (3, 1, 3), (1, 3, 3), (3, 2, 2), (2, 3, 2), (2, 2, 3),  # sum = 7 (right below 8!)
    (3, 3, 2), (3, 2, 3), (2, 3, 3),  # sum = 8 (right at A cutoff!)
    (0, 2, 0), (1, 1, 1), (2, 1, 0), (0, 3, 0),  # sum = 2-3 (D boundary!)
    (2, 2, 0), (3, 1, 0), (1, 2, 1),  # sum = 4 (C boundary!)
    (3, 3, 3),  # sum = 9
]


def _pick_triple(rng: random.Random) -> tuple[int, int, int]:
    if rng.random() < 0.72:
        return rng.choice(HARD_BOUNDARY_TRIPLES)
    return (rng.randint(0, 3), rng.randint(0, 3), rng.randint(0, 3))


def _implicit_2026_spans(
    rng: random.Random,
    target_years: int,
    *,
    role_names: tuple[str, str],
    excluded_label: str,
) -> str:
    """Build realistic multi-span history ending in `YYYY–Present` WITHOUT printing 'Reference Year: 2026'!
    Directly teaches Qwen4 that in 2026 documents, `2024–Present` = 2 years, `2022–Present` = 4 years, etc."""
    cur_yr = 2026
    r1, r2 = role_names
    lines = []
    if target_years == 0:
        lines.append(f"{r1} (2026–Present, 4 months)")
        lines.append(f"{excluded_label} (12 months, 2024–2025)")
        return "\n".join(lines)
    if target_years == 1:
        lines.append(f"{r1} (2025–Present)")
        if rng.random() < 0.75:
            lines.append(f"{excluded_label} (12 months, 2024–2025)")
        return "\n".join(lines)

    # Specifically emphasize exact Stage-2 boundary patterns (2+2=4, 4+3=7, 4+4=8, 5+4=9, 3+3=6, 2+1=3)
    if target_years == 4 and rng.random() < 0.65:
        s1, s2 = 2, 2  # 2024-Present + 2022-2024
    elif target_years == 7 and rng.random() < 0.65:
        s1, s2 = rng.choice([(4, 3), (3, 4)])  # 2022-Present + 2019-2022
    elif target_years == 3 and rng.random() < 0.65:
        s1, s2 = rng.choice([(1, 2), (2, 1)])  # 2025-Present + 2023-2025
    elif target_years == 6 and rng.random() < 0.65:
        s1, s2 = rng.choice([(3, 3), (2, 4)])
    else:
        s1 = rng.randint(1, target_years - 1)
        s2 = target_years - s1

    use_present = rng.random() < 0.85
    if use_present:
        st1 = cur_yr - s1
        span1 = f"{st1}–Present"
    else:
        en1 = cur_yr - 1
        st1 = en1 - s1
        span1 = f"{st1}–{en1}"

    gap = rng.choice([0, 0, 0, 1])
    en2 = st1 - gap
    st2 = en2 - s2
    lines.append(f"{r1} ({span1})")
    lines.append(f"{r2} ({st2}–{en2})")

    if rng.random() < 0.80:
        ex_d = rng.choice([1, 2])
        lines.append(f"{excluded_label} ({ex_d*12} months, {st2 - ex_d}–{st2})")
    return "\n".join(lines)


def gen_loan_v3(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    """Commercial Loan Underwriting with IMPLICIT 2026 multi-span tenure + skewed boundary band triples."""
    cutoffs = rng.choice([(8, 6, 4), (8, 6, 4), (7, 5, 3)])
    guide = f"""# Crestview Commercial Lending: Underwriting Matrix

Assess the commercial credit packet strictly by this matrix. Count ONLY completed active revenue-generating commercial operating periods (do NOT count pre-launch R&D, dormant periods, sandbox pilots, or overlapping ranges twice).

## Step 1: Disqualifiers (automatic Declined regardless of Step 2 scores)
1. **Active insolvency or sanctions.** Borrower is currently in bankruptcy/receivership OR listed on an active sanctions list. (Discharged bankruptcies >7 years ago or resolved tax liens do NOT disqualify.)
2. **Insufficient active history.** Active commercial operating history is strictly less than 12 months.

## Step 2: Score three criteria (0 to 3 each)
- **Criterion 1 (Active Operating Tenure):** Total completed active commercial operating years (excluding R&D/dormant/pilot periods).
  - 3: 7 or more years
  - 2: 4 to 6 years
  - 1: 2 to 3 years
  - 0: Less than 2 years
- **Criterion 2 (Audited DSCR):**
  - 3: >= 1.50x
  - 2: 1.25x to 1.49x
  - 1: 1.05x to 1.24x
  - 0: < 1.05x or unreported
- **Criterion 3 (Collateral & Guarantee Coverage):**
  - 3: First-lien titled machinery + full corporate guarantee + >=25% cash equity
  - 2: First-lien titled machinery + 15–24% cash equity (no corporate guarantee)
  - 1: Second-lien or specialized equipment only
  - 0: Unsecured facility

## Step 3: Decision Band (add the three scores from Step 2, total 0 to 9)
- **A, Prime:** no disqualifier and total >= {cutoffs[0]}
- **B, Standard:** no disqualifier and total {cutoffs[1]} to {cutoffs[0]-1}
- **C, Conditional:** no disqualifier and total {cutoffs[2]} to {cutoffs[1]-1}
- **D, Declined:** total <= {cutoffs[2]-1}, OR any disqualifier."""

    ko_mode = rng.choices(["none", "old_discharged", "resolved_lien", "active_bk"], [0.60, 0.16, 0.12, 0.12])[0]
    ko = ko_mode == "active_bk"
    c1, c2, c3 = _pick_triple(rng)
    # Map c1 cleanly to boundary-heavy tenure years
    yrs = {
        3: rng.choice([7, 7, 8, 9]),
        2: rng.choice([4, 4, 5, 6]),
        1: rng.choice([2, 3, 3]),
        0: rng.choice([0, 1]),
    }[c1]
    if yrs == 0:
        ko = True  # <12 months triggers disqualifier #2
    span_txt = _implicit_2026_spans(
        rng,
        yrs,
        role_names=("Active Commercial Division — Primary Plant Operations", "Regional Commercial Subsidiary — Production Operations"),
        excluded_label="Pre-Launch R&D Sandbox / Dormant Pilot (Non-Commercial)",
    )
    dscr_str = {3: f"{rng.uniform(1.54, 2.15):.2f}x", 2: f"{rng.uniform(1.26, 1.47):.2f}x", 1: f"{rng.uniform(1.06, 1.23):.2f}x", 0: rng.choice(["0.91x", "Unreported"])}[c2]
    collat_txt = {
        3: "First-lien titled CNC production line, full corporate guarantee, 28% cash equity.",
        2: "First-lien titled fleet equipment, 18% cash equity (no corporate guarantee).",
        1: "Second-lien specialized packaging machinery only.",
        0: "Unsecured working capital request; no collateral pledged.",
    }[c3]
    legal_txt = {
        "none": "Clean legal screening; zero bankruptcies or liens.",
        "old_discharged": "Chapter 11 bankruptcy discharged 9 years ago (2017); clean since.",
        "resolved_lien": "Historical 2023 tax lien paid in full and officially released.",
        "active_bk": "Borrower currently under active Chapter 11 receivership.",
    }[ko_mode]
    has_aml = rng.random() < 0.30
    aml_note = rng.choice(POS_PHRASES if has_aml else NEG_PHRASES).format(item="sanctions overlap / AML watchlist hits")

    bands = ("A", "B", "C", "D")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)
    doc = (
        f"# Credit Application Packet #{idx:05d}\n"
        f"Borrower: Northstar Precision Fabrication LLC\n"
        f"Legal Screening: {legal_txt}\n"
        f"AML Audit Note: {aml_note}\n\n"
        f"## Operating History\n{span_txt}\n\n"
        f"## Financial & Collateral Summary\n"
        f"- Audited DSCR: {dscr_str}\n"
        f"- Collateral Package: {collat_txt}\n"
        f"- Secondary Note: Routine annual equipment insurance renewal confirmed active."
    )
    st = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": st, "question": {"type": "noul", "instructions": "Does a Step 1 Disqualifier apply to this packet?"}, "gold": "true" if ko else "false", "source": "ood_v3/loan"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 1 (Active Operating Tenure, excluding R&D/dormant/pilot periods) from 0 to 3 per Step 2.", "criteria": ["0: <2 years", "1: 2 to 3 years", "2: 4 to 6 years", "3: 7 or more years"]}, "gold": str(c1), "source": "ood_v3/loan_span2026"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 2 (Audited DSCR) from 0 to 3 per Step 2.", "criteria": ["0: <1.05x or unreported", "1: 1.05x-1.24x", "2: 1.25x-1.49x", "3: >=1.50x"]}, "gold": str(c2), "source": "ood_v3/loan"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 3 (Collateral & Guarantee Coverage) from 0 to 3 per Step 2.", "criteria": ["0: Unsecured", "1: Second-lien only", "2: First-lien + 15-24% equity", "3: First-lien + guarantee + >=25% equity"]}, "gold": str(c3), "source": "ood_v3/loan"},
        {"state": st, "question": {"type": "choice", "instructions": "Which Step 3 Decision Band applies to this packet?", "criteria": {"A": f"Prime: no disqualifier, sum >= {cutoffs[0]}", "B": f"Standard: no disqualifier, sum {cutoffs[1]}..{cutoffs[0]-1}", "C": f"Conditional: no disqualifier, sum {cutoffs[2]}..{cutoffs[1]-1}", "D": f"Declined: disqualifier OR sum <= {cutoffs[2]-1}"}}, "gold": bands[b_i], "source": "ood_v3/loan_band"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the AML Audit Note report sanctions overlap / AML watchlist hits?"}, "gold": "true" if has_aml else "false", "source": "ood_v3/loan_neg"},
    ]


def gen_insurance_v3(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    """Insurance Claim Adjudication with edge-case calendar date diffs + skewed boundary band triples."""
    cutoffs = rng.choice([(8, 6, 4), (8, 6, 4), (7, 5, 3)])
    w1, w2, w3 = rng.choice([(14, 30, 60), (7, 30, 90), (10, 28, 45)])
    guide = f"""# Harborline Mutual: Claim Triage Protocol

Evaluate the submitted claim strictly under this protocol. Compute calendar days accurately from Loss Date to Filing Date.

## Step 1: Knock-outs (automatic band D)
1. **Policy inactive on loss date.** Policy was lapsed, cancelled, or not yet effective on the loss date. ("Grace period — active" counts as active.)
2. **Excluded peril.** Loss caused by intentional damage or commercial rideshare use under a personal-only policy.

## Step 2: Score three criteria (0 to 3 each)
- **Criterion 1 (Time to Filing):** Calendar days from Loss Date to Filing Date.
  - 3: {w1} days or fewer
  - 2: {w1+1} to {w2} days
  - 1: {w2+1} to {w3} days
  - 0: More than {w3} days
- **Criterion 2 (Supporting Evidence):**
  - 3: Official police/fire report + licensed shop estimate + scene photos
  - 2: Licensed shop estimate + scene photos (no police report)
  - 1: Photos OR shop estimate only
  - 0: Verbal statement only
- **Criterion 3 (Repair Valuation):**
  - 3: Single itemized licensed shop estimate
  - 2: Two conflicting shop estimates
  - 1: Policyholder self-estimate only
  - 0: No dollar valuation provided

## Step 3: Band (sum of Step 2 scores, total 0 to 9)
- **A, Fast-Pay:** no knock-out and total >= {cutoffs[0]}
- **B, Standard Adjuster:** no knock-out and total {cutoffs[1]} to {cutoffs[0]-1}
- **C, Manual Audit:** no knock-out and total {cutoffs[2]} to {cutoffs[1]-1}
- **D, Deny:** total <= {cutoffs[2]-1}, OR any knock-out."""

    ko = rng.random() < 0.16
    c1, c2, c3 = _pick_triple(rng)
    # Bias calendar days near exact threshold boundaries!
    days = {
        3: rng.choice([max(1, w1 - 3), max(1, w1 - 1), w1, rng.randint(1, w1)]),
        2: rng.choice([w1 + 1, w1 + 2, w2 - 1, w2, rng.randint(w1 + 1, w2)]),
        1: rng.choice([w2 + 1, w2 + 2, w3 - 1, w3, rng.randint(w2 + 1, w3)]),
        0: rng.choice([w3 + 1, w3 + 3, w3 + 12, rng.randint(w3 + 1, w3 + 35)]),
    }[c1]
    d_loss, d_file = _sample_date_pair(rng, days)
    status_txt = "Lapsed 11 days before loss date (unpaid)." if ko else rng.choice(["Active (paid in full)", "Grace period — active coverage confirmed", "Active ($1,000 deductible)"])
    ev_txt = {
        3: "Attached: Municipal Police Report #4491, Certified Shop Estimate, 12 scene photos.",
        2: "Attached: Licensed Shop Estimate and 8 damage photos (no police report).",
        1: "Attached: 5 smartphone photos only (no shop estimate or police report).",
        0: "Attached: None (verbal claimant statement only).",
    }[c2]
    val_txt = {
        3: "Valuation: Single itemized licensed estimate from Precision Body LLC ($4,250).",
        2: "Valuation: Two conflicting shop estimates — Metro Auto ($3,900) and Precision Body ($4,400).",
        1: "Valuation: Claimant self-estimate of ~$4,000 (no shop quote).",
        0: "Valuation: No dollar estimate submitted.",
    }[c3]
    has_fraud = rng.random() < 0.30
    siu_note = rng.choice(POS_PHRASES if has_fraud else NEG_PHRASES).format(item="altered timestamps / claim fraud")
    bands = ("A", "B", "C", "D")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)

    doc = (
        f"# Claim Packet CLM-2026-{idx:05d}\n"
        f"Policy Status: {status_txt}\n"
        f"Loss Date: {d_loss}\nFiling Date: {d_file}\n"
        f"Peril: Severe hailstorm roof impact\n"
        f"SIU Audit Note: {siu_note}\n"
        f"{ev_txt}\n{val_txt}"
    )
    st = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": st, "question": {"type": "noul", "instructions": "Does a Step 1 Knock-out apply to this claim?"}, "gold": "true" if ko else "false", "source": "ood_v3/ins"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 1 (Time to Filing) from 0 to 3 per Step 2.", "criteria": [f"0: >{w3}d", f"1: {w2+1}-{w3}d", f"2: {w1+1}-{w2}d", f"3: <={w1}d"]}, "gold": str(c1), "source": "ood_v3/ins_date"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 2 (Supporting Evidence) from 0 to 3 per Step 2.", "criteria": ["0: Verbal only", "1: Photos or estimate only", "2: Estimate + photos", "3: Police report + estimate + photos"]}, "gold": str(c2), "source": "ood_v3/ins"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 3 (Repair Valuation) from 0 to 3 per Step 2.", "criteria": ["0: None", "1: Self-estimate", "2: Two conflicting estimates", "3: Single itemized licensed shop estimate"]}, "gold": str(c3), "source": "ood_v3/ins"},
        {"state": st, "question": {"type": "choice", "instructions": "Which Step 3 Band applies to this claim?", "criteria": {"A": f"Fast-Pay: no knock-out, total >= {cutoffs[0]}", "B": f"Standard Adjuster: no knock-out, total {cutoffs[1]}..{cutoffs[0]-1}", "C": f"Manual Audit: no knock-out, total {cutoffs[2]}..{cutoffs[1]-1}", "D": f"Deny: knock-out OR total <= {cutoffs[2]-1}"}}, "gold": bands[b_i], "source": "ood_v3/ins_band"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the SIU Audit Note report altered timestamps / claim fraud?"}, "gold": "true" if has_fraud else "false", "source": "ood_v3/ins_neg"},
    ]


def gen_maritime_license_v3(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    """Maritime Charter Compliance Rubric — ANOTHER brand-new OOD domain combining implicit 2026 spans + skewed boundary sums!"""
    cutoffs = rng.choice([(8, 6, 4), (8, 6, 4), (7, 5, 3)])
    guide = f"""# Pacific Maritime Authority: Charter Permit Rubric

Screen the vessel operator's charter application strictly under this rubric. For Active Fleet Tenure, count ONLY completed active commercial charter years (do NOT count dry-dock refits, lay-up storage, or trial sea-shakedowns).

## Step 1: Knock-outs (automatic band D)
1. **Expired hull classification.** Vessel lacks an active IACS class certificate.
2. **Open Port State detention.** Vessel has an unresolved Port State Control detention order.

## Step 2: Score three criteria (0 to 3 each)
- **Criterion 1 (Active Commercial Charter Tenure):** Completed commercial charter years (excluding dry-dock/lay-up/trial periods).
  - 3: 7 or more years
  - 2: 4 to 6 years
  - 1: 2 to 3 years
  - 0: Less than 2 years
- **Criterion 2 (Safety Inspection Record):**
  - 3: Zero deficiencies across last 3 port inspections
  - 2: 1–2 minor administrative deficiencies (all rectified)
  - 1: 3+ minor deficiencies (all rectified)
  - 0: Major unrectified deficiency
- **Criterion 3 (Crew Telemetry & Redundancy):**
  - 3: Dual ECDIS + satellite AIS + automated engine-room telemetry
  - 2: Single ECDIS + satellite AIS (no automated engine telemetry)
  - 1: Basic VHF/AIS only
  - 0: Legacy analog navigation only

## Step 3: Permit Band (sum of Step 2 scores, total 0 to 9)
- **A, Multi-Year Express:** no knock-out and total >= {cutoffs[0]}
- **B, Standard Annual:** no knock-out and total {cutoffs[1]} to {cutoffs[0]-1}
- **C, Conditional 90-Day:** no knock-out and total {cutoffs[2]} to {cutoffs[1]-1}
- **D, Denied:** total <= {cutoffs[2]-1}, OR any knock-out."""

    ko = rng.random() < 0.15
    c1, c2, c3 = _pick_triple(rng)
    yrs = {3: rng.choice([7, 7, 8, 9]), 2: rng.choice([4, 4, 5, 6]), 1: rng.choice([2, 3, 3]), 0: rng.choice([0, 1])}[c1]
    span_txt = _implicit_2026_spans(
        rng,
        yrs,
        role_names=("MV Horizon Star — Commercial Coastal Charter Service", "MV Horizon Star — Offshore Supply Charter Contract"),
        excluded_label="Dry-Dock Refit / Non-Commercial Sea-Trial Lay-Up",
    )
    insp_txt = {
        3: "Port Inspections: Zero deficiencies recorded across the last 3 port state inspections.",
        2: "Port Inspections: 2 minor administrative deficiencies noted and fully rectified.",
        1: "Port Inspections: 4 minor deficiencies logged; all rectified prior to sailing.",
        0: "Port Inspections: 1 major fire-suppression deficiency remains unrectified.",
    }[c2]
    nav_txt = {
        3: "Bridge Suite: Dual ECDIS, satellite AIS transponder, and automated engine-room telemetry.",
        2: "Bridge Suite: Single ECDIS and satellite AIS transponder (manual engine log).",
        1: "Bridge Suite: Basic VHF radio and AIS transponder only.",
        0: "Bridge Suite: Legacy paper charts and analog navigation instruments only.",
    }[c3]
    has_spill = rng.random() < 0.30
    env_note = rng.choice(POS_PHRASES if has_spill else NEG_PHRASES).format(item="bilge discharge violations / fuel contamination")
    bands = ("A", "B", "C", "D")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)

    doc = (
        f"# Charter Application MAR-{idx:05d}\n"
        f"IACS Hull Class: {'Expired 2025-12-31 (suspension pending)' if ko else 'Active (valid through 2028)'}\n"
        f"Port State Detention: None\n"
        f"Environmental Audit Note: {env_note}\n\n"
        f"## Vessel Service Log\n{span_txt}\n\n"
        f"## Safety & Equipment\n- {insp_txt}\n- {nav_txt}"
    )
    st = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": st, "question": {"type": "noul", "instructions": "Does a Step 1 Knock-out apply to this charter application?"}, "gold": "true" if ko else "false", "source": "ood_v3/maritime"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 1 (Active Commercial Charter Tenure, excluding dry-dock/lay-up/trial periods) from 0 to 3 per Step 2.", "criteria": ["0: <2 years", "1: 2 to 3 years", "2: 4 to 6 years", "3: 7 or more years"]}, "gold": str(c1), "source": "ood_v3/maritime_span2026"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 2 (Safety Inspection Record) from 0 to 3 per Step 2.", "criteria": ["0: Major unrectified", "1: 3+ minor rectified", "2: 1-2 minor rectified", "3: Zero deficiencies"]}, "gold": str(c2), "source": "ood_v3/maritime"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 3 (Crew Telemetry & Redundancy) from 0 to 3 per Step 2.", "criteria": ["0: Legacy analog", "1: Basic VHF/AIS", "2: Single ECDIS + AIS", "3: Dual ECDIS + AIS + telemetry"]}, "gold": str(c3), "source": "ood_v3/maritime"},
        {"state": st, "question": {"type": "choice", "instructions": "Which Step 3 Permit Band applies to this vessel?", "criteria": {"A": f"Multi-Year Express: no knock-out, total >= {cutoffs[0]}", "B": f"Standard Annual: no knock-out, total {cutoffs[1]}..{cutoffs[0]-1}", "C": f"Conditional 90-Day: no knock-out, total {cutoffs[2]}..{cutoffs[1]-1}", "D": f"Denied: knock-out OR total <= {cutoffs[2]-1}"}}, "gold": bands[b_i], "source": "ood_v3/maritime_band"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the Environmental Audit Note report bilge discharge violations / fuel contamination?"}, "gold": "true" if has_spill else "false", "source": "ood_v3/maritime_neg"},
    ]


def generate_ood_rubric_v3_train(n_docs_per_domain: int = 180, n_neg_pairs: int = 200, seed: int = 20263030) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(n_docs_per_domain):
        out.extend(gen_loan_v3(rng, 10000 + i))
        out.extend(gen_insurance_v3(rng, 20000 + i))
        out.extend(gen_maritime_license_v3(rng, 30000 + i))
    for i in range(n_neg_pairs):
        dom, title, item, qpos = NEG_EVIDENCE_TOPICS[i % len(NEG_EVIDENCE_TOPICS)]
        header = f"# {title} (Ref #{rng.randint(10000, 99999)})\nReviewed: 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        out.extend(_neg_evidence_pair(rng, dom, header, item, qpos, i))
    return out


if __name__ == "__main__":
    tr = generate_ood_rubric_v3_train(n_docs_per_domain=5, n_neg_pairs=5)
    print(f"Stage 3 OOD smoke test OK: {len(tr)} examples")
