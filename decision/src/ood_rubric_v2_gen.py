"""Stage 2 Strictly-OOD Multi-Domain Enterprise Rubric, Date/Span Arithmetic,
Negated-Evidence Verification, and Mental Band-Summation Generator.

ZERO overlap with AA-Paperclip domains (receipts/returns, resumes, ML papers).
Uses 6 completely disjoint enterprise domains:
  TRAIN (4 domains):
    1. Insurance Claim Adjudication  (calendar date diff, negated fraud audit, 3-crit sum -> band)
    2. Commercial Loan Underwriting  (multi-span operating tenure excl. dormant/R&D, negated AML/OFAC, role hierarchy, 3-crit sum -> band)
    3. Enterprise SaaS Security RFP  (calendar audit age diff, negated pentest/breach audit, 3-crit sum -> band)
    4. Clinical Trial Eligibility    (calendar washout diff, multi-span therapy excl. placebo/maint, negated metastasis audit, 3-crit sum -> band)
  HELD-OUT CAL ONLY (2 completely unseen domains for OOD calibration!):
    5. Supplier Quality Audit Triage (calendar inspection diff, multi-span cert history excl. provisional, negated contamination/defect audit, 3-crit sum -> band)
    6. Commercial Real Estate Lease  (calendar notice diff, multi-span occupancy excl. sublease, negated environmental contamination audit, 3-crit sum -> band)

Also generates standalone minimal-pair Negated-Evidence `noul` checks and OOD Date/Span Arithmetic drills.
"""

from __future__ import annotations

import datetime
import random
from typing import Any


def _band_idx(ko: bool, total: int, cutoffs: tuple[int, int, int]) -> int:
    if ko:
        return 3
    a_c, b_c, c_c = cutoffs
    if total >= a_c:
        return 0
    if total >= b_c:
        return 1
    if total >= c_c:
        return 2
    return 3


def _fmt_date(rng: random.Random, d: datetime.date) -> str:
    style = rng.choice(["iso", "us_long", "eu_short"])
    if style == "iso":
        return d.strftime("%Y-%m-%d")
    if style == "us_long":
        return d.strftime("%B %d, %Y").replace(" 0", " ")
    return d.strftime("%d %b %Y").lstrip("0")


def _sample_date_pair(rng: random.Random, days_diff: int) -> tuple[str, str]:
    base = datetime.date(2025, 11, 1) + datetime.timedelta(days=rng.randint(0, 140))
    later = base + datetime.timedelta(days=days_diff)
    return _fmt_date(rng, base), _fmt_date(rng, later)


def _sample_multi_span_years(
    rng: random.Random,
    target_years: int,
    *,
    current_year: int = 2026,
    excluded_label: str = "Pre-launch sandbox / non-qualifying period",
) -> tuple[str, int]:
    """Build 2-3 chronological spans summing to `target_years` PLUS a distractor excluded span."""
    lines = []
    if target_years == 0:
        # Only an excluded span or <1 year
        lines.append(f"- Current qualifying period: {current_year}–Present (3 months)")
        lines.append(f"- {excluded_label} (24 months, {current_year-2}–{current_year}) [Excluded from qualifying tenure]")
        return "\n".join(lines), 0

    if target_years == 1:
        y1 = current_year - 1
        lines.append(f"- Active qualifying operations ({y1}–Present)")
        if rng.random() < 0.7:
            lines.append(f"- {excluded_label} ({y1-2}–{y1})")
        return "\n".join(lines), 1

    # Split target_years across 2 contiguous or non-overlapping qualifying spans
    s1 = rng.randint(1, max(1, target_years - 1))
    s2 = target_years - s1
    end1_is_present = rng.random() < 0.75
    if end1_is_present:
        start1 = current_year - s1
        span1_str = f"{start1}–Present"
    else:
        end1 = current_year - rng.randint(1, 2)
        start1 = end1 - s1
        span1_str = f"{start1}–{end1}"

    gap = rng.choice([0, 0, 1])
    end2 = start1 - gap
    start2 = end2 - s2
    lines.append(f"- Primary qualifying engagement ({span1_str})")
    lines.append(f"- Prior qualifying engagement ({start2}–{end2})")

    # Add distractor excluded span (so model MUST ignore it when summing!)
    if rng.random() < 0.85:
        ex_dur = rng.choice([1, 2])
        ex_end = start2
        ex_start = ex_end - ex_dur
        lines.append(f"- {excluded_label} ({ex_dur*12} months, {ex_start}–{ex_end})")
    return "\n".join(lines), target_years


# -----------------------------------------------------------------------------
# Negated-Evidence Audit Phrases (Directly cures lexical false-positive bias!)
# -----------------------------------------------------------------------------
NEG_PHRASES = [
    "Strict automated cross-check confirmed zero {item}.",
    "Independent audit verified zero instances of {item}.",
    "Forensic review ruled out any {item}.",
    "No evidence of {item} was detected across all submitted records.",
    "Inspection confirmed the submission is completely free of {item}.",
    "Systematic deduplication and verification found 0 {item} (clean).",
    "Audit Note: Full screening confirmed absence of {item}.",
    "Neither {item} nor secondary anomalies were observed.",
]

POS_PHRASES = [
    "Audit Note: Automated cross-check detected {item} (flagged for review).",
    "Independent review confirmed 2 instances of {item}.",
    "Forensic check reported partial {item} in Section 3.",
    "Screening identified unresolved {item} affecting primary records.",
    "Inspection documented confirmed {item} requiring remediation.",
    "Audit Note: Verification found 4.8% {item} in the submitted packet.",
]


def _neg_evidence_pair(
    rng: random.Random,
    domain: str,
    context_header: str,
    item_phrase: str,
    question_pos: str,
    idx: int,
) -> list[dict[str, Any]]:
    """Generate a balanced minimal pair (one clean/zero -> false, one detected -> true)."""
    neg_line = rng.choice(NEG_PHRASES).format(item=item_phrase)
    pos_line = rng.choice(POS_PHRASES).format(item=item_phrase)
    st_neg = f"{context_header}\nAudit Finding: {neg_line}"
    st_pos = f"{context_header}\nAudit Finding: {pos_line}"
    return [
        {
            "state": st_neg,
            "question": {"type": "noul", "instructions": question_pos},
            "gold": "false",
            "source": f"ood_neg_evidence/{domain}_neg",
        },
        {
            "state": st_pos,
            "question": {"type": "noul", "instructions": question_pos},
            "gold": "true",
            "source": f"ood_neg_evidence/{domain}_pos",
        },
    ]


# -----------------------------------------------------------------------------
# Domain 1 (TRAIN): Insurance Claim Adjudication (Real Calendar Dates + Negated Fraud Note)
# -----------------------------------------------------------------------------
def gen_insurance_claim_v2(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = rng.choice([(8, 6, 4), (7, 5, 3)])
    bands = rng.choice([("Tier 1", "Tier 2", "Tier 3", "Tier 4"), ("Fast-Pay", "Adjuster", "SIU-Hold", "Deny")])
    w1, w2, w3 = rng.choice([(5, 15, 30), (7, 21, 45), (10, 30, 60)])

    guide = f"""# Harborline Mutual: Claim Triage Protocol

Evaluate the submitted claim strictly under this protocol. Compute date differences accurately from the calendar dates provided.

## Knock-out Rules (automatic {bands[3]})
1. **Policy inactive on loss date.** Policy was lapsed, cancelled, or not yet effective on the date of loss. ("Grace period — active" counts as active.)
2. **Excluded peril.** Loss caused directly by intentional damage or commercial rideshare use under a personal-only policy. (Weather/hail/collision are covered; a standard deductible is NOT a knock-out.)

## Criteria (0 to 3 each)
- **Criterion 1 (Filing Timeliness):** Calendar days elapsed from Loss Date to Filing Date.
  - 3: {w1} days or fewer
  - 2: {w1+1} to {w2} days
  - 1: {w2+1} to {w3} days
  - 0: More than {w3} days
- **Criterion 2 (Evidence Quality):**
  - 3: Official police/fire report + licensed shop estimate + scene photos
  - 2: Licensed shop estimate + scene photos (no police report)
  - 1: Scene photos OR shop estimate only
  - 0: Verbal description only
- **Criterion 3 (Valuation Clarity):**
  - 3: Single itemized licensed shop estimate
  - 2: Two conflicting shop estimates (use higher verified shop)
  - 1: Policyholder self-estimated amount
  - 0: No dollar amount stated

## Final Band (sum of 3 criteria, 0 to 9)
- {bands[0]}: No knock-out and total >= {cutoffs[0]}
- {bands[1]}: No knock-out and total {cutoffs[1]} to {cutoffs[0]-1}
- {bands[2]}: No knock-out and total {cutoffs[2]} to {cutoffs[1]-1}
- {bands[3]}: Any knock-out OR total <= {cutoffs[2]-1}"""

    ko_mode = rng.choices(["none", "grace_active", "deductible_distractor", "lapsed", "excluded_peril"], [0.40, 0.18, 0.14, 0.14, 0.14])[0]
    knockout = ko_mode in ("lapsed", "excluded_peril")
    c1 = rng.choices([3, 2, 1, 0], [0.28, 0.28, 0.24, 0.20])[0]
    days = {
        3: rng.randint(0, w1),
        2: rng.randint(w1 + 1, w2),
        1: rng.randint(w2 + 1, w3),
        0: rng.randint(w3 + 1, w3 + 35),
    }[c1]
    loss_str, file_str = _sample_date_pair(rng, days)
    c2 = rng.choices([3, 2, 1, 0], [0.28, 0.32, 0.22, 0.18])[0]
    c3 = rng.choices([3, 2, 1, 0], [0.28, 0.28, 0.24, 0.20])[0]
    b_i = _band_idx(knockout, c1 + c2 + c3, cutoffs)

    status_txt = {
        "none": "Active (paid in full)",
        "grace_active": "Grace period — active coverage confirmed on loss date",
        "deductible_distractor": "Active ($1,000 standard deductible applies)",
        "lapsed": "Lapsed 14 days prior to loss date (unpaid renewal)",
        "excluded_peril": "Active (Personal-Only Auto Policy)",
    }[ko_mode]
    peril = rng.choice(["Hailstorm roof impact", "Rear-end collision at intersection", "Fallen tree limb"]) if ko_mode != "excluded_peril" else rng.choice(["Commercial rideshare passenger trip collision", "Intentional vandalism by policyholder"])
    ev_txt = {
        3: "Attached: Municipal Police Report #88412, Certified Shop Estimate, 14 scene photos.",
        2: "Attached: Repair Shop Estimate and 9 damage photos (no police report filed).",
        1: "Attached: 4 smartphone photos only (no estimate or police report).",
        0: "Attached: None (claimant verbal statement only).",
    }[c2]
    amt = rng.choice([850, 2400, 6800, 14500])
    val_txt = {
        3: f"Valuation: Single itemized estimate from Certified Auto Body LLC for ${amt:,}.",
        2: f"Valuation: Conflicting estimates — QuickFix Body (${amt-400:,}) and Certified Auto Body LLC (${amt:,}).",
        1: f"Valuation: Claimant rough self-estimate of ~${amt:,} (no shop quote).",
        0: "Valuation: No repair cost or dollar estimate submitted.",
    }[c3]
    has_fraud = rng.random() < 0.35
    siu_note = rng.choice(POS_PHRASES if has_fraud else NEG_PHRASES).format(item="fraud indicators / altered metadata")

    doc = (
        f"Claim ID: CLM-2026-{idx:05d}\nPolicy Status on Loss Date: {status_txt}\n"
        f"Incident Cause: {peril}\nLoss Date: {loss_str}\nClaim Filing Date: {file_str}\n"
        f"SIU Audit Note: {siu_note}\n{ev_txt}\n{val_txt}"
    )
    state_full = f"{guide}\n\n---\n\n{doc}"
    band_crit = {
        bands[0]: f"No knock-out and total >= {cutoffs[0]}",
        bands[1]: f"No knock-out and total {cutoffs[1]}..{cutoffs[0]-1}",
        bands[2]: f"No knock-out and total {cutoffs[2]}..{cutoffs[1]-1}",
        bands[3]: f"Knock-out applies OR total <= {cutoffs[2]-1}",
    }
    return [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does a Knock-out Rule apply to this claim?"}, "gold": "true" if knockout else "false", "source": "ood_v2/insurance"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 1 (Filing Timeliness) from 0 to 3 per the protocol.", "criteria": [f"0: >{w3}d", f"1: {w2+1}-{w3}d", f"2: {w1+1}-{w2}d", f"3: <={w1}d"]}, "gold": str(c1), "source": "ood_v2/insurance_date"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 2 (Evidence Quality) from 0 to 3 per the protocol.", "criteria": ["0: Verbal only", "1: Photos or estimate only", "2: Estimate + photos", "3: Official report + estimate + photos"]}, "gold": str(c2), "source": "ood_v2/insurance"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 3 (Valuation Clarity) from 0 to 3 per the protocol.", "criteria": ["0: No dollar amount", "1: Self-estimated", "2: Two conflicting estimates", "3: Single itemized shop estimate"]}, "gold": str(c3), "source": "ood_v2/insurance"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which Final Band applies to this claim?", "criteria": band_crit}, "gold": bands[b_i], "source": "ood_v2/insurance_band"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the SIU Audit Note report fraud indicators / altered metadata?"}, "gold": "true" if has_fraud else "false", "source": "ood_v2/insurance_neg_ext"},
    ]


# -----------------------------------------------------------------------------
# Domain 2 (TRAIN): Commercial Loan Underwriting (Multi-Span Tenure Excl. Dormant + Authority Hierarchy + Negated AML)
# -----------------------------------------------------------------------------
def gen_loan_underwriting_v2(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = rng.choice([(8, 6, 4), (7, 5, 3)])
    guide = f"""# Crestview Commercial Lending: Underwriting Matrix (Reference Year: 2026)

Assess the commercial equipment loan packet strictly by this matrix. For Operating Tenure, sum ONLY completed active revenue-generating commercial operating periods (do NOT count pre-launch R&D, dormant periods, or sandbox pilot periods).

## Disqualifiers (automatic Declined)
1. **Active insolvency or sanctions.** Borrower is currently in bankruptcy/receivership OR listed on an active sanctions list. (Discharged bankruptcies >7 years ago or resolved tax liens do NOT disqualify.)
2. **Insufficient operating history.** Total active commercial operating history is strictly less than 12 months.

## Scoring Criteria (0 to 3 each)
- **Criterion 1 (Active Operating Tenure):** Sum of completed active commercial operating years (excluding R&D/dormant/pilot periods; assume current year is 2026).
  - 3: 7 or more years
  - 2: 4 to 6 years
  - 1: 2 to 3 years
  - 0: Less than 2 years
- **Criterion 2 (DSCR — Debt Service Coverage Ratio):**
  - 3: >= 1.50x
  - 2: 1.25x to 1.49x
  - 1: 1.05x to 1.24x
  - 0: < 1.05x or unreported
- **Criterion 3 (Syndicate Sponsor Role — judge by formal sponsor designation, not routine operational tasks):**
  - 3: Lead Arranger across a multi-bank syndicate (3+ lenders)
  - 2: Sole Administrative Agent managing the entire credit facility
  - 1: Co-lender participant (independent lender without administrative role)
  - 0: Unsponsored direct borrower (no institutional lender sponsor)

## Decision Band (sum of 3 criteria, 0 to 9)
- Prime: No disqualifier and sum >= {cutoffs[0]}
- Standard: No disqualifier and sum {cutoffs[1]} to {cutoffs[0]-1}
- Conditional: No disqualifier and sum {cutoffs[2]} to {cutoffs[1]-1}
- Declined: Any disqualifier OR sum <= {cutoffs[2]-1}"""

    ko_mode = rng.choices(["none", "old_discharged", "resolved_lien", "active_bk", "too_young"], [0.44, 0.16, 0.14, 0.13, 0.13])[0]
    if ko_mode == "too_young":
        c1 = 0
        tenure_yrs = 0
    else:
        c1 = rng.choices([3, 2, 1, 0], [0.28, 0.34, 0.24, 0.14])[0]
        tenure_yrs = {3: rng.randint(7, 11), 2: rng.randint(4, 6), 1: rng.randint(2, 3), 0: 1}[c1]
    span_txt, _ = _sample_multi_span_years(rng, tenure_yrs, current_year=2026, excluded_label="Pre-launch R&D / dormant pilot")

    c2 = rng.choices([3, 2, 1, 0], [0.30, 0.30, 0.22, 0.18])[0]
    dscr_str = {3: f"{rng.uniform(1.52, 2.20):.2f}x", 2: f"{rng.uniform(1.26, 1.48):.2f}x", 1: f"{rng.uniform(1.06, 1.23):.2f}x", 0: rng.choice(["0.92x", "Unreported"])}[c2]

    # Authority role with technical distractors to teach role-level vs task-level discrimination!
    c3 = rng.choices([3, 2, 1, 0], [0.25, 0.25, 0.25, 0.25])[0]
    role_txt = {
        3: "Sponsor Designation: Lead Arranger across a 4-bank credit syndicate.\n  - Managed quarterly covenant calculations and collateral reporting.",
        2: "Sponsor Designation: Sole Administrative Agent for the facility.\n  - Owned end-to-end disbursement workflow and payment monitoring.",
        1: "Sponsor Designation: Co-Lender Participant (independent lender, non-agent).\n  - Owned internal credit risk telemetry and led quarterly audit sign-off for its own book.",
        0: "Sponsor Designation: Unsponsored Direct Borrower (no institutional bank sponsor).\n  - Owned internal ERP billing pipelines and led plant safety compliance reviews.",
    }[c3]

    knockout = ko_mode in ("active_bk", "too_young")
    bands = ("Prime", "Standard", "Conditional", "Declined")
    b_i = _band_idx(knockout, c1 + c2 + c3, cutoffs)

    legal_txt = {
        "none": "Clean legal check; no bankruptcies or liens.",
        "old_discharged": "Chapter 11 bankruptcy discharged 9 years ago (2017); clean since.",
        "resolved_lien": "State tax lien from 2023 fully paid and released.",
        "active_bk": "Borrower currently in active Chapter 11 bankruptcy proceedings.",
        "too_young": "Clean legal check.",
    }[ko_mode]
    has_aml_hit = rng.random() < 0.35
    aml_note = rng.choice(POS_PHRASES if has_aml_hit else NEG_PHRASES).format(item="OFAC/AML watchlist matches")

    doc = (
        f"Packet #{idx:05d} | Evaluation Date: 2026-04-15\n"
        f"## Operating History\n{span_txt}\n"
        f"Audited DSCR: {dscr_str}\n"
        f"Legal Status: {legal_txt}\n"
        f"AML Compliance Note: {aml_note}\n"
        f"## Facility Structure\n{role_txt}"
    )
    state_full = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does either Disqualifier apply to this loan packet?"}, "gold": "true" if knockout else "false", "source": "ood_v2/loan"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 1 (Active Operating Tenure, excluding R&D/dormant periods) from 0 to 3.", "criteria": ["0: <2 years", "1: 2-3 years", "2: 4-6 years", "3: >=7 years"]}, "gold": str(c1), "source": "ood_v2/loan_span"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 2 (DSCR) from 0 to 3.", "criteria": ["0: <1.05x or unreported", "1: 1.05x-1.24x", "2: 1.25x-1.49x", "3: >=1.50x"]}, "gold": str(c2), "source": "ood_v2/loan"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 3 (Syndicate Sponsor Role) from 0 to 3.", "criteria": ["0: Unsponsored direct borrower", "1: Co-lender participant", "2: Sole Administrative Agent", "3: Lead Arranger (3+ banks)"]}, "gold": str(c3), "source": "ood_v2/loan_role"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which final Decision Band applies?", "criteria": {"Prime": f"No disqualifier, sum >= {cutoffs[0]}", "Standard": f"No disqualifier, sum {cutoffs[1]}-{cutoffs[0]-1}", "Conditional": f"No disqualifier, sum {cutoffs[2]}-{cutoffs[1]-1}", "Declined": f"Disqualifier OR sum <= {cutoffs[2]-1}"}}, "gold": bands[b_i], "source": "ood_v2/loan_band"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the AML Compliance Note report any OFAC/AML watchlist matches?"}, "gold": "true" if has_aml_hit else "false", "source": "ood_v2/loan_neg_ext"},
    ]


# -----------------------------------------------------------------------------
# Domain 3 (TRAIN): Enterprise SaaS Security RFP (Calendar Audit Age + Negated Pentest Finding)
# -----------------------------------------------------------------------------
def gen_saas_rfp_v2(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = rng.choice([(8, 6, 4), (7, 5, 3)])
    w1, w2, w3 = rng.choice([(30, 90, 180), (14, 60, 120)])
    guide = f"""# Veridian Security Procurement: Vendor Gate Rubric

Screen the vendor RFP response strictly per these rules.

## Hard Blockers (automatic Reject)
1. **Missing SOC 2 Type II for PII workloads.** If the engagement involves customer PII, the vendor MUST hold a CURRENT SOC 2 Type II report. ("SOC 2 Type I" or "Type II audit in progress" does NOT satisfy this.)
2. **Unencrypted data at rest.** Customer data stored without AES-256 or equivalent encryption at rest.

## Rubric Scores (0 to 3 each)
- **Criterion 1 (Pen-Test Recency):** Calendar days from Last Pen-Test Date to RFP Review Date.
  - 3: {w1} days or fewer
  - 2: {w1+1} to {w2} days
  - 1: {w2+1} to {w3} days
  - 0: More than {w3} days
- **Criterion 2 (IAM & Access Control):**
  - 3: SAML SSO + SCIM + granular RBAC + MFA enforced
  - 2: SSO + MFA (no SCIM)
  - 1: MFA only (no SSO)
  - 0: Password-only
- **Criterion 3 (Data Residency & Retention):**
  - 3: Region-pinned US/EU + customer-managed keys (CMEK) + 30d purge SLA
  - 2: Region-pinned + purge SLA (no CMEK)
  - 1: US-only without purge SLA
  - 0: Unspecified / global unpinned

## Procurement Outcome (sum of 3 scores, 0 to 9)
- FastTrack: No hard blocker, sum >= {cutoffs[0]}
- Approve: No hard blocker, sum {cutoffs[1]} to {cutoffs[0]-1}
- Remediate: No hard blocker, sum {cutoffs[2]} to {cutoffs[1]-1}
- Reject: Any hard blocker OR sum <= {cutoffs[2]-1}"""

    handles_pii = rng.random() < 0.65
    soc_status = rng.choices(["type2_current", "type2_in_progress", "type1_only", "none"], [0.55, 0.18, 0.15, 0.12])[0]
    enc_rest = rng.random() < 0.88
    ko = (handles_pii and soc_status != "type2_current") or (not enc_rest)

    c1 = rng.choices([3, 2, 1, 0], [0.28, 0.28, 0.24, 0.20])[0]
    days = {3: rng.randint(2, w1), 2: rng.randint(w1 + 1, w2), 1: rng.randint(w2 + 1, w3), 0: rng.randint(w3 + 5, w3 + 90)}[c1]
    pt_date, rev_date = _sample_date_pair(rng, days)
    c2 = rng.choices([3, 2, 1, 0], [0.30, 0.30, 0.22, 0.18])[0]
    c3 = rng.choices([3, 2, 1, 0], [0.30, 0.30, 0.22, 0.18])[0]
    bands = ("FastTrack", "Approve", "Remediate", "Reject")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)

    soc_txt = {
        "type2_current": "Current SOC 2 Type II report (clean opinion).",
        "type2_in_progress": "SOC 2 Type II audit currently in progress (expected Q2 2027); holds Type I.",
        "type1_only": "Holds SOC 2 Type I only.",
        "none": "No SOC 2 certification.",
    }[soc_status]
    has_vuln = rng.random() < 0.35
    pt_note = rng.choice(POS_PHRASES if has_vuln else NEG_PHRASES).format(item="unresolved critical/high vulnerabilities")

    doc = (
        f"Vendor RFP #{idx:05d} | Handles Customer PII: {'Yes' if handles_pii else 'No (anonymized telemetry only)'}\n"
        f"Compliance: {soc_txt}\n"
        f"Encryption at Rest: {'AES-256-GCM enabled across all datastores' if enc_rest else 'Plaintext storage on regional SSDs'}\n"
        f"Last Pen-Test Date: {pt_date}\nRFP Review Date: {rev_date}\n"
        f"Pen-Test Audit Note: {pt_note}\n"
        f"IAM: {['Password-only login', 'MFA supported; no SAML SSO', 'SAML 2.0 SSO + mandatory MFA (SCIM not supported)', 'SAML SSO + SCIM provisioning + granular RBAC + enforced MFA'][c2]}\n"
        f"Residency: {['Global unpinned storage, retention unspecified', 'US-only hosting; no contractual deletion SLA', 'Region-pinned US/EU hosting with 30-day data purge SLA (vendor-managed keys)', 'Region-pinned US/EU + customer-managed encryption keys (CMEK) + 30-day purge SLA'][c3]}"
    )
    state_full = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does a Hard Blocker apply to this vendor RFP?"}, "gold": "true" if ko else "false", "source": "ood_v2/rfp"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 1 (Pen-Test Recency) from 0 to 3.", "criteria": [f"0: >{w3}d", f"1: {w2+1}-{w3}d", f"2: {w1+1}-{w2}d", f"3: <={w1}d"]}, "gold": str(c1), "source": "ood_v2/rfp_date"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 2 (IAM & Access Control) from 0 to 3.", "criteria": ["0: Password only", "1: MFA only", "2: SSO+MFA", "3: SSO+SCIM+RBAC+MFA"]}, "gold": str(c2), "source": "ood_v2/rfp"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 3 (Data Residency & Retention) from 0 to 3.", "criteria": ["0: Unspecified", "1: US-only no purge SLA", "2: Region-pinned + purge SLA", "3: Region-pinned + CMEK + purge SLA"]}, "gold": str(c3), "source": "ood_v2/rfp"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which Procurement Outcome applies?", "criteria": {"FastTrack": f"No blocker, sum >= {cutoffs[0]}", "Approve": f"No blocker, sum {cutoffs[1]}-{cutoffs[0]-1}", "Remediate": f"No blocker, sum {cutoffs[2]}-{cutoffs[1]-1}", "Reject": f"Blocker OR sum <= {cutoffs[2]-1}"}}, "gold": bands[b_i], "source": "ood_v2/rfp_band"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the Pen-Test Audit Note report unresolved critical/high vulnerabilities?"}, "gold": "true" if has_vuln else "false", "source": "ood_v2/rfp_neg_ext"},
    ]


# -----------------------------------------------------------------------------
# Domain 4 (TRAIN): Clinical Trial Eligibility (Washout Date Diff + Negated Metastasis Note)
# -----------------------------------------------------------------------------
def gen_clinical_triage_v2(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = rng.choice([(7, 5, 3), (8, 6, 4)])
    guide = f"""# Phase-II Oncology Trial ONC-409: Screening Rubric

Determine screening status strictly from the patient summary.

## Exclusion Criteria (automatic ScreenFail)
1. **Active prohibited medication.** Currently taking systemic corticosteroids (>10mg/day). (Discontinued >30 days prior to screening is PERMITTED.)
2. **Severe renal impairment.** eGFR strictly below 45 mL/min.

## Readiness Criteria (0 to 3 each)
- **Criterion 1 (Washout Window):** Calendar days from Last Prior Systemic Dose Date to Screening Date.
  - 3: 42 days or more
  - 2: 28 to 41 days
  - 1: 14 to 27 days
  - 0: Fewer than 14 days
- **Criterion 2 (Biomarker Verification):**
  - 3: Central-lab NGS confirmed
  - 2: Local-lab IHC/PCR confirmed
  - 1: Pending confirmation
  - 0: Negative / unknown
- **Criterion 3 (Performance Status — ECOG):**
  - 3: ECOG 0
  - 2: ECOG 1
  - 1: ECOG 2
  - 0: ECOG >= 3

## Cohort Assignment (sum of 3 scores, 0 to 9)
- PriorityEnroll: No exclusion, sum >= {cutoffs[0]}
- StandardEnroll: No exclusion, sum {cutoffs[1]} to {cutoffs[0]-1}
- HoldReview: No exclusion, sum {cutoffs[2]} to {cutoffs[1]-1}
- ScreenFail: Any exclusion OR sum <= {cutoffs[2]-1}"""

    ko_mode = rng.choices(["none", "old_steroid", "active_steroid", "low_egfr"], [0.55, 0.17, 0.14, 0.14])[0]
    ko = ko_mode in ("active_steroid", "low_egfr")
    egfr = rng.randint(25, 43) if ko_mode == "low_egfr" else rng.randint(48, 96)
    steroid_txt = {
        "none": "None.",
        "old_steroid": "Prednisone 20mg/day discontinued 52 days prior to screening (resolved).",
        "active_steroid": "Currently on daily prednisone 20mg/day (active).",
        "low_egfr": "None.",
    }[ko_mode]
    c1 = rng.choices([3, 2, 1, 0], [0.28, 0.28, 0.24, 0.20])[0]
    w_days = {3: rng.randint(42, 85), 2: rng.randint(28, 41), 1: rng.randint(14, 27), 0: rng.randint(3, 13)}[c1]
    dose_str, scr_str = _sample_date_pair(rng, w_days)
    c2 = rng.choices([3, 2, 1, 0], [0.30, 0.30, 0.22, 0.18])[0]
    c3 = rng.choices([3, 2, 1, 0], [0.30, 0.30, 0.22, 0.18])[0]
    bands = ("PriorityEnroll", "StandardEnroll", "HoldReview", "ScreenFail")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)
    has_cns = rng.random() < 0.35
    path_note = rng.choice(POS_PHRASES if has_cns else NEG_PHRASES).format(item="CNS metastasis / leptomeningeal spread")

    doc = (
        f"Patient Screening #{idx:05d} | eGFR: {egfr} mL/min\n"
        f"Steroid History: {steroid_txt}\n"
        f"Last Prior Systemic Dose Date: {dose_str}\nScreening Date: {scr_str}\n"
        f"Biomarker Status: {['Negative / unknown', 'Local assay pending', 'Local-lab IHC confirmed positive', 'Central-lab NGS confirmed positive'][c2]}\n"
        f"ECOG Score: {['ECOG 3', 'ECOG 2', 'ECOG 1', 'ECOG 0'][c3]}\n"
        f"Radiology Audit Note: {path_note}"
    )
    state_full = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does an Exclusion Criterion apply to this patient?"}, "gold": "true" if ko else "false", "source": "ood_v2/clinical"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 1 (Washout Window) from 0 to 3.", "criteria": ["0: <14d", "1: 14-27d", "2: 28-41d", "3: >=42d"]}, "gold": str(c1), "source": "ood_v2/clinical_date"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 2 (Biomarker Verification) from 0 to 3.", "criteria": ["0: Negative/unknown", "1: Pending", "2: Local IHC/PCR", "3: Central NGS"]}, "gold": str(c2), "source": "ood_v2/clinical"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Criterion 3 (ECOG Performance Status) from 0 to 3.", "criteria": ["0: ECOG >=3", "1: ECOG 2", "2: ECOG 1", "3: ECOG 0"]}, "gold": str(c3), "source": "ood_v2/clinical"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which Cohort Assignment applies?", "criteria": {"PriorityEnroll": f"No exclusion, sum >= {cutoffs[0]}", "StandardEnroll": f"No exclusion, sum {cutoffs[1]}-{cutoffs[0]-1}", "HoldReview": f"No exclusion, sum {cutoffs[2]}-{cutoffs[1]-1}", "ScreenFail": f"Exclusion OR sum <= {cutoffs[2]-1}"}}, "gold": bands[b_i], "source": "ood_v2/clinical_band"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the Radiology Audit Note report CNS metastasis / leptomeningeal spread?"}, "gold": "true" if has_cns else "false", "source": "ood_v2/clinical_neg_ext"},
    ]


# -----------------------------------------------------------------------------
# HELD-OUT CAL ONLY Domains 5 & 6 (100% UNSEEN DURING TRAINING -> True OOD Calibration!)
# -----------------------------------------------------------------------------
def gen_supplier_audit_cal(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = (8, 6, 4)
    guide = """# Apex Manufacturing: Supplier Quality Gate (Reference Year: 2026)

Evaluate the supplier audit packet strictly per this rubric. For ISO-9001 Certification Tenure, sum ONLY active full certification periods (exclude provisional/probationary periods).

## Disqualifiers (automatic Blocked)
1. **Unresolved safety recall.** Active mandatory regulatory safety recall in effect. (Closed historical recalls >3 years ago do NOT disqualify.)
2. **Failed lot contamination test.** Contamination detected in the submitted production sample.

## Criteria (0 to 3 each)
- **Criterion 1 (Active ISO-9001 Tenure):** Completed active full certification years (excluding provisional periods).
  - 3: 7+ years | 2: 4–6 years | 1: 2–3 years | 0: <2 years
- **Criterion 2 (Last Inspection Recency):** Calendar days from Inspection Date to Gate Review Date.
  - 3: <=30d | 2: 31–90d | 1: 91–180d | 0: >180d
- **Criterion 3 (Defect Rate PPM):**
  - 3: <100 PPM | 2: 100–499 PPM | 1: 500–1499 PPM | 0: >=1500 PPM

## Supplier Tier (sum of 3 scores, 0 to 9)
- Preferred: No disqualifier, sum 8-9
- Approved: No disqualifier, sum 6-7
- Probation: No disqualifier, sum 4-5
- Blocked: Disqualifier OR sum <= 3"""

    has_contam = rng.random() < 0.22
    has_recall = rng.random() < 0.16
    ko = has_contam or has_recall
    c1 = rng.choices([3, 2, 1, 0], [0.25, 0.30, 0.25, 0.20])[0]
    yrs = {3: rng.randint(7, 10), 2: rng.randint(4, 6), 1: rng.randint(2, 3), 0: rng.choice([0, 1])}[c1]
    span_txt, _ = _sample_multi_span_years(rng, yrs, current_year=2026, excluded_label="Provisional/probationary onboarding")
    c2 = rng.choices([3, 2, 1, 0], [0.25, 0.30, 0.25, 0.20])[0]
    days = {3: rng.randint(3, 30), 2: rng.randint(31, 90), 1: rng.randint(91, 180), 0: rng.randint(185, 280)}[c2]
    d1, d2 = _sample_date_pair(rng, days)
    c3 = rng.choices([3, 2, 1, 0], [0.25, 0.30, 0.25, 0.20])[0]
    ppm = {3: rng.randint(10, 85), 2: rng.randint(120, 450), 1: rng.randint(550, 1400), 0: rng.randint(1600, 3200)}[c3]
    bands = ("Preferred", "Approved", "Probation", "Blocked")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)
    contam_note = rng.choice(POS_PHRASES if has_contam else NEG_PHRASES).format(item="lot contamination / heavy-metal residue")
    recall_txt = "Active FDA Class-I recall issued 2026-02-10." if has_recall else rng.choice(["No active recalls.", "Historical voluntary recall closed in 2021; no active recalls."])

    doc = (
        f"Supplier Packet #{idx:05d}\nRecall Status: {recall_txt}\n"
        f"Lab Audit Note: {contam_note}\n"
        f"## ISO-9001 Certification History\n{span_txt}\n"
        f"Last Inspection Date: {d1}\nGate Review Date: {d2}\n"
        f"Measured Defect Rate: {ppm} PPM"
    )
    st = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": st, "question": {"type": "noul", "instructions": "Does a Disqualifier apply to this supplier?"}, "gold": "true" if ko else "false", "source": "ood_cal_unseen/supplier"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 1 (Active ISO-9001 Tenure) from 0 to 3.", "criteria": ["0: <2y", "1: 2-3y", "2: 4-6y", "3: 7+y"]}, "gold": str(c1), "source": "ood_cal_unseen/supplier"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 2 (Last Inspection Recency) from 0 to 3.", "criteria": ["0: >180d", "1: 91-180d", "2: 31-90d", "3: <=30d"]}, "gold": str(c2), "source": "ood_cal_unseen/supplier"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 3 (Defect Rate PPM) from 0 to 3.", "criteria": ["0: >=1500", "1: 500-1499", "2: 100-499", "3: <100"]}, "gold": str(c3), "source": "ood_cal_unseen/supplier"},
        {"state": st, "question": {"type": "choice", "instructions": "Which Supplier Tier applies?", "criteria": {"Preferred": "No disqualifier, sum 8-9", "Approved": "No disqualifier, sum 6-7", "Probation": "No disqualifier, sum 4-5", "Blocked": "Disqualifier OR sum <=3"}}, "gold": bands[b_i], "source": "ood_cal_unseen/supplier"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the Lab Audit Note report lot contamination / heavy-metal residue?"}, "gold": "true" if has_contam else "false", "source": "ood_cal_unseen/supplier"},
    ]


def gen_lease_approval_cal(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = (7, 5, 3)
    guide = """# Granite REIT: Commercial Lease Approval Guide (Reference Year: 2026)

## Knock-outs (automatic Decline)
1. **Unresolved eviction judgment.** Active eviction or unlawful detainer judgment within the last 3 years.
2. **Environmental hazard.** Phase-I ESA reports soil or groundwater contamination.

## Criteria (0 to 3 each)
- **Criterion 1 (Verified Lease History):** Completed direct commercial lease years (exclude temporary pop-up/sublease stalls).
  - 3: 7+ years | 2: 4–6 years | 1: 2–3 years | 0: <2 years
- **Criterion 2 (Notice Lead Time):** Calendar days from Application Date to Requested Move-In Date.
  - 3: >=60d | 2: 30–59d | 1: 14–29d | 0: <14d
- **Criterion 3 (Security Deposit Coverage):**
  - 3: >=3 months | 2: 2 months | 1: 1 month | 0: None

## Lease Tier (sum 0-9)
- TierA: No knock-out, sum 7-9
- TierB: No knock-out, sum 5-6
- TierC: No knock-out, sum 3-4
- Decline: Knock-out OR sum <=2"""

    has_env = rng.random() < 0.20
    has_evict = rng.random() < 0.16
    ko = has_env or has_evict
    c1 = rng.choices([3, 2, 1, 0], [0.25, 0.30, 0.25, 0.20])[0]
    yrs = {3: rng.randint(7, 10), 2: rng.randint(4, 6), 1: rng.randint(2, 3), 0: rng.choice([0, 1])}[c1]
    span_txt, _ = _sample_multi_span_years(rng, yrs, current_year=2026, excluded_label="Temporary pop-up / sublease kiosk")
    c2 = rng.choices([3, 2, 1, 0], [0.25, 0.30, 0.25, 0.20])[0]
    days = {3: rng.randint(60, 120), 2: rng.randint(30, 59), 1: rng.randint(14, 29), 0: rng.randint(3, 13)}[c2]
    d1, d2 = _sample_date_pair(rng, days)
    c3 = rng.choices([3, 2, 1, 0], [0.25, 0.30, 0.25, 0.20])[0]
    bands = ("TierA", "TierB", "TierC", "Decline")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)
    env_note = rng.choice(POS_PHRASES if has_env else NEG_PHRASES).format(item="soil or groundwater contamination")

    doc = (
        f"Lease Application #{idx:05d}\nEviction Record: {'Active 2025 eviction judgment.' if has_evict else 'No eviction history.'}\n"
        f"Phase-I ESA Audit Note: {env_note}\n"
        f"## Commercial Tenancy History\n{span_txt}\n"
        f"Application Date: {d1}\nRequested Move-In Date: {d2}\n"
        f"Security Deposit Offered: {['None', '1 month rent', '2 months rent', '3 months rent'][c3]}"
    )
    st = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": st, "question": {"type": "noul", "instructions": "Does a Knock-out apply to this lease application?"}, "gold": "true" if ko else "false", "source": "ood_cal_unseen/lease"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 1 (Verified Lease History) from 0 to 3.", "criteria": ["0: <2y", "1: 2-3y", "2: 4-6y", "3: 7+y"]}, "gold": str(c1), "source": "ood_cal_unseen/lease"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 2 (Notice Lead Time) from 0 to 3.", "criteria": ["0: <14d", "1: 14-29d", "2: 30-59d", "3: >=60d"]}, "gold": str(c2), "source": "ood_cal_unseen/lease"},
        {"state": st, "question": {"type": "score", "instructions": "Score Criterion 3 (Security Deposit Coverage) from 0 to 3.", "criteria": ["0: None", "1: 1 month", "2: 2 months", "3: >=3 months"]}, "gold": str(c3), "source": "ood_cal_unseen/lease"},
        {"state": st, "question": {"type": "choice", "instructions": "Which Lease Tier applies?", "criteria": {"TierA": "No knock-out, sum 7-9", "TierB": "No knock-out, sum 5-6", "TierC": "No knock-out, sum 3-4", "Decline": "Knock-out OR sum <=2"}}, "gold": bands[b_i], "source": "ood_cal_unseen/lease"},
        {"state": doc, "question": {"type": "noul", "instructions": "Does the Phase-I ESA Audit Note report soil or groundwater contamination?"}, "gold": "true" if has_env else "false", "source": "ood_cal_unseen/lease"},
    ]


# -----------------------------------------------------------------------------
# Standalone Negated-Evidence Minimal Pairs across Diverse OOD Audit Topics
# -----------------------------------------------------------------------------
NEG_EVIDENCE_TOPICS = [
    ("compliance_audit", "Quarterly SOC-2 Audit Packet", "unauthorized data exfiltration / access breaches", "Does the audit note report unauthorized data exfiltration / access breaches?"),
    ("food_safety", "Batch #4412 Food Safety Inspection", "microbial contamination / allergen cross-contact", "Does the inspection report microbial contamination / allergen cross-contact?"),
    ("pharma_qc", "Lot QC Release Certificate", "batch impurity / solvent contamination", "Does the QC note report batch impurity / solvent contamination?"),
    ("financial_audit", "Annual External Financial Audit Memo", "material misstatements / revenue leakage", "Does the audit memo report material misstatements / revenue leakage?"),
    ("legal_review", "M&A Due Diligence Disclosure Summary", "undisclosed IP litigation / patent infringement", "Does the due diligence note report undisclosed IP litigation / patent infringement?"),
    ("aviation_maint", "Airframe Pre-Flight Structural Check", "hydraulic leakage / structural fatigue cracks", "Does the inspection report hydraulic leakage / structural fatigue cracks?"),
    ("water_testing", "Municipal Reservoir Water Quality Log", "lead exceedance / chemical contamination", "Does the water log report lead exceedance / chemical contamination?"),
    ("privacy_review", "GDPR Data Governance Assessment", "PII retention overlap / consent violations", "Does the assessment report PII retention overlap / consent violations?"),
]


def generate_ood_rubric_v2_train(n_docs_per_domain: int = 240, n_neg_pairs: int = 450, seed: int = 20262026) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    gens = [gen_insurance_claim_v2, gen_loan_underwriting_v2, gen_saas_rfp_v2, gen_clinical_triage_v2]
    for gi, fn in enumerate(gens):
        for i in range(n_docs_per_domain):
            out.extend(fn(rng, gi * 10000 + i))

    # Standalone minimal-pair negated-evidence checks (900 balanced neg/pos examples!)
    for i in range(n_neg_pairs):
        dom, title, item, qpos = NEG_EVIDENCE_TOPICS[i % len(NEG_EVIDENCE_TOPICS)]
        header = f"# {title} (Ref #{rng.randint(10000, 99999)})\nReviewed: 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} | Reviewer: QA-Board-{rng.randint(1,9)}"
        out.extend(_neg_evidence_pair(rng, dom, header, item, qpos, i))

    return out


def generate_ood_rubric_v2_cal_unseen(n_docs_per_domain: int = 50, seed: int = 88889999) -> list[dict[str, Any]]:
    """Generate 600 strictly UNSEEN-domain calibration examples from Domains 5 & 6."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(n_docs_per_domain):
        out.extend(gen_supplier_audit_cal(rng, 50000 + i))
        out.extend(gen_lease_approval_cal(rng, 60000 + i))
    return out


if __name__ == "__main__":
    tr = generate_ood_rubric_v2_train(n_docs_per_domain=5, n_neg_pairs=8)
    ca = generate_ood_rubric_v2_cal_unseen(n_docs_per_domain=5)
    print(f"Smoke test OK: train={len(tr)}, unseen_cal={len(ca)}")
    for ex in tr[:2] + tr[-2:]:
        print(" ", ex["source"], ex["question"]["type"], "gold=", ex["gold"])
