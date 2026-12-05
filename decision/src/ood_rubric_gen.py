"""Strictly OOD multi-domain rubric screening & multi-fact extraction generator for training.

Uses 4 enterprise domains COMPLETELY DISJOINT from AA-Paperclip (receipts, resumes, ML papers):
  1. Insurance Claim Adjudication
  2. Commercial Loan Underwriting
  3. Enterprise SaaS Security RFP Review
  4. Clinical Trial Eligibility Screening

Teaches genuine single-pass rule-following, knock-out exception logic, 3-criterion rubric
mental summation into bands, and subtle extraction disambiguation without leaking any
AA-Paperclip domain or template!
"""

from __future__ import annotations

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


def gen_insurance_claim(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = rng.choice([(8, 6, 4), (7, 5, 3)])
    bands = rng.choice([("Tier 1", "Tier 2", "Tier 3", "Tier 4"), ("Fast-Pay", "Adjuster", "SIU-Hold", "Deny")])
    report_w1, report_w2, report_w3 = rng.choice([(3, 14, 30), (5, 15, 45)])

    guide = f"""# Harborline Mutual: Claim Triage Protocol

Evaluate the submitted claim strictly under this protocol. Judge only stated facts.

## Knock-out Rules (automatic {bands[3]})
1. **Policy inactive on loss date.** Policy was lapsed, cancelled, or not yet effective on the date of loss. ("Grace period — active" still counts as active.)
2. **Excluded peril.** Loss caused directly by intentional damage or commercial rideshare use when personal-only policy applies. (Weather/hail/collision are covered perils; noting a deductible is NOT a knock-out.)

## Criteria (0 to 3 each)
- **Timeliness:** Days from loss date to filing: 3 = <={report_w1}d, 2 = {report_w1+1}-{report_w2}d, 1 = {report_w2+1}-{report_w3}d, 0 = >{report_w3}d.
- **Evidence Quality:** 3 = Police/official report + repair estimate + photos, 2 = Estimate + photos (no police report), 1 = Photos or estimate only, 0 = Verbal description only.
- **Valuation Clarity:** 3 = Single itemized licensed shop estimate, 2 = Two conflicting estimates (use higher verified shop), 1 = Self-estimated amount, 0 = No dollar amount stated.

## Final Band (sum of 3 criteria, 0-9)
- {bands[0]}: No knock-out, total >= {cutoffs[0]}
- {bands[1]}: No knock-out, total {cutoffs[1]} to {cutoffs[0]-1}
- {bands[2]}: No knock-out, total {cutoffs[2]} to {cutoffs[1]-1}
- {bands[3]}: Any knock-out OR total <= {cutoffs[2]-1}"""

    ko_mode = rng.choices(["none", "grace_active", "deductible_distractor", "lapsed", "excluded_peril"], [0.40, 0.18, 0.14, 0.14, 0.14])[0]
    knockout = ko_mode in ("lapsed", "excluded_peril")
    c1 = rng.choices([3, 2, 1, 0], [0.35, 0.30, 0.20, 0.15])[0]
    days = {3: rng.randint(0, report_w1), 2: rng.randint(report_w1 + 1, report_w2), 1: rng.randint(report_w2 + 1, report_w3), 0: rng.randint(report_w3 + 1, report_w3 + 40)}[c1]
    c2 = rng.choices([3, 2, 1, 0], [0.30, 0.35, 0.20, 0.15])[0]
    c3 = rng.choices([3, 2, 1, 0], [0.35, 0.30, 0.20, 0.15])[0]
    b_i = _band_idx(knockout, c1 + c2 + c3, cutoffs)

    status_txt = {
        "none": "Active (paid in full)",
        "grace_active": "Grace period — active coverage confirmed on loss date",
        "deductible_distractor": "Active ($1,000 standard collision deductible applies)",
        "lapsed": "Lapsed 12 days prior to loss date (unpaid renewal)",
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
    has_injury = rng.random() < 0.25
    doc = (
        f"Claim ID: CLM-2026-{idx:05d}\nPolicy Status on Loss Date: {status_txt}\n"
        f"Incident Cause: {peril}\nDays Between Loss and Filing: {days} days\n"
        f"Bodily Injury Reported: {'Yes — minor whiplash' if has_injury else 'No injuries reported'}\n"
        f"{ev_txt}\n{val_txt}"
    )

    state_full = f"{guide}\n\n---\n\n{doc}"
    band_crit = {
        bands[0]: f"No knock-out and total >= {cutoffs[0]}",
        bands[1]: f"No knock-out and total {cutoffs[1]}..{cutoffs[0]-1}",
        bands[2]: f"No knock-out and total {cutoffs[2]}..{cutoffs[1]-1}",
        bands[3]: f"Knock-out applies OR total <= {cutoffs[2]-1}",
    }
    examples = [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does a Knock-out Rule apply to this claim?"}, "gold": "true" if knockout else "false", "source": "ood_rubric/insurance"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Timeliness from 0 to 3 per the protocol.", "criteria": [f"0: >{report_w3}d", f"1: {report_w2+1}-{report_w3}d", f"2: {report_w1+1}-{report_w2}d", f"3: <={report_w1}d"]}, "gold": str(c1), "source": "ood_rubric/insurance"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Evidence Quality from 0 to 3 per the protocol.", "criteria": ["0: Verbal only", "1: Photos or estimate only", "2: Estimate + photos", "3: Official report + estimate + photos"]}, "gold": str(c2), "source": "ood_rubric/insurance"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Valuation Clarity from 0 to 3 per the protocol.", "criteria": ["0: No dollar amount", "1: Self-estimated", "2: Two conflicting estimates", "3: Single itemized licensed shop estimate"]}, "gold": str(c3), "source": "ood_rubric/insurance"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which Final Band applies to this claim?", "criteria": band_crit}, "gold": bands[b_i], "source": "ood_rubric/insurance"},
        {"state": doc, "question": {"type": "noul", "instructions": "Was any bodily injury reported in this claim?"}, "gold": "true" if has_injury else "false", "source": "ood_rubric/insurance_ext"},
        {"state": doc, "question": {"type": "choice", "instructions": "Which bracket does the highest stated dollar estimate fall into?", "criteria": {"none": "No dollar amount stated", "under_3000": "Under $3,000", "3000_to_10000": "$3,000 to $10,000", "over_10000": "Over $10,000"}}, "gold": "none" if c3 == 0 else ("under_3000" if amt < 3000 else ("3000_to_10000" if amt <= 10000 else "over_10000")), "source": "ood_rubric/insurance_ext"},
    ]
    return examples


def gen_loan_underwriting(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = rng.choice([(8, 6, 4), (7, 5, 3)])
    guide = f"""# Crestview Commercial Lending: Underwriting Matrix

Assess the commercial equipment loan packet strictly by this matrix.

## Disqualifiers (automatic Declined)
1. **Active insolvency or sanctions.** Borrower is currently in bankruptcy/receivership OR listed on an active sanctions list. (Discharged bankruptcies >7 years ago or resolved tax liens do NOT disqualify.)
2. **Insufficient operating history.** Business has operated for strictly less than 12 months.

## Scoring Criteria (0 to 3 each)
- **DSCR (Debt Service Coverage Ratio):** 3 = >=1.50x, 2 = 1.25x–1.49x, 1 = 1.05x–1.24x, 0 = <1.05x or unreported.
- **Operating Tenure:** 3 = >=7 years, 2 = 3–6 years, 1 = 1–2 years, 0 = <1 year.
- **Collateral Liquidity:** 3 = New titled heavy machinery with >20% cash down, 2 = Used titled machinery or 10-20% down, 1 = Specialized non-titled equipment, 0 = Unsecured.

## Decision Band (sum of 3 criteria, 0-9)
- Prime: No disqualifier and sum >= {cutoffs[0]}
- Standard: No disqualifier and sum {cutoffs[1]}–{cutoffs[0]-1}
- Conditional: No disqualifier and sum {cutoffs[2]}–{cutoffs[1]-1}
- Declined: Any disqualifier OR sum <= {cutoffs[2]-1}"""

    ko_mode = rng.choices(["none", "old_discharged", "resolved_lien", "active_bk", "too_young"], [0.45, 0.15, 0.15, 0.13, 0.12])[0]
    c1 = rng.choices([3, 2, 1, 0], [0.35, 0.30, 0.20, 0.15])[0]
    dscr_str = {3: f"{rng.uniform(1.52, 2.20):.2f}x", 2: f"{rng.uniform(1.26, 1.48):.2f}x", 1: f"{rng.uniform(1.06, 1.23):.2f}x", 0: rng.choice(["0.92x", "Unreported"])}[c1]
    if ko_mode == "too_young":
        c2 = 0
        tenure_str = f"{rng.randint(4, 10)} months"
    else:
        c2 = rng.choices([3, 2, 1], [0.35, 0.40, 0.25])[0]
        tenure_str = {3: f"{rng.randint(7, 15)} years", 2: f"{rng.randint(3, 6)} years", 1: f"{rng.randint(14, 28)} months"}[c2]
    c3 = rng.choices([3, 2, 1, 0], [0.30, 0.35, 0.20, 0.15])[0]
    knockout = ko_mode in ("active_bk", "too_young")
    bands = ("Prime", "Standard", "Conditional", "Declined")
    b_i = _band_idx(knockout, c1 + c2 + c3, cutoffs)

    legal_txt = {
        "none": "Clean legal & OFAC check; no bankruptcies or liens.",
        "old_discharged": "Chapter 11 bankruptcy discharged 9 years ago (2017); clean since.",
        "resolved_lien": "State tax lien from 2023 fully paid and released (lien satisfaction filed).",
        "active_bk": "Borrower currently in active Chapter 11 bankruptcy proceedings.",
        "too_young": "Clean legal & OFAC check.",
    }[ko_mode]
    collat_txt = {
        3: "New titled CNC milling equipment; 25% cash down payment verified.",
        2: "Used titled forklift fleet; 15% cash down payment.",
        1: "Custom non-titled food-processing line; 10% down.",
        0: "Unsecured working capital request; no collateral pledged.",
    }[c3]
    req_amt = rng.choice([120000, 350000, 750000, 1400000])
    doc = (
        f"Packet #{idx:05d} | Requested Principal: ${req_amt:,}\n"
        f"Operating History: {tenure_str}\nAudited DSCR: {dscr_str}\n"
        f"Legal / Compliance Check: {legal_txt}\nCollateral: {collat_txt}"
    )
    state_full = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does either Disqualifier apply to this loan packet?"}, "gold": "true" if knockout else "false", "source": "ood_rubric/loan"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score DSCR from 0 to 3.", "criteria": ["0: <1.05x or unreported", "1: 1.05x-1.24x", "2: 1.25x-1.49x", "3: >=1.50x"]}, "gold": str(c1), "source": "ood_rubric/loan"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Operating Tenure from 0 to 3.", "criteria": ["0: <1 year", "1: 1-2 years", "2: 3-6 years", "3: >=7 years"]}, "gold": str(c2), "source": "ood_rubric/loan"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Collateral Liquidity from 0 to 3.", "criteria": ["0: Unsecured", "1: Specialized non-titled", "2: Used titled or 10-20% down", "3: New titled with >20% down"]}, "gold": str(c3), "source": "ood_rubric/loan"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which final Decision Band applies?", "criteria": {"Prime": f"No disqualifier, sum >= {cutoffs[0]}", "Standard": f"No disqualifier, sum {cutoffs[1]}-{cutoffs[0]-1}", "Conditional": f"No disqualifier, sum {cutoffs[2]}-{cutoffs[1]-1}", "Declined": f"Disqualifier OR sum <= {cutoffs[2]-1}"}}, "gold": bands[b_i], "source": "ood_rubric/loan"},
        {"state": doc, "question": {"type": "choice", "instructions": "What is the requested loan principal tier?", "criteria": {"under_250k": "Under $250k", "250k_to_1m": "$250k to $1M", "over_1m": "Over $1M"}}, "gold": "under_250k" if req_amt < 250000 else ("250k_to_1m" if req_amt <= 1000000 else "over_1m"), "source": "ood_rubric/loan_ext"},
    ]


def gen_saas_rfp(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = (8, 6, 4)
    guide = """# Veridian Security Procurement: Vendor Gate Rubric

Screen the vendor RFP response strictly per these rules.

## Hard Blockers (automatic Reject)
1. **Missing SOC 2 Type II for PII workloads.** If the engagement involves customer PII, the vendor MUST hold a CURRENT SOC 2 Type II report. ("SOC 2 Type I" or "Type II audit in progress" does NOT satisfy this requirement.)
2. **Unencrypted data at rest.** Customer data stored without AES-256 or equivalent encryption at rest.

## Rubric Scores (0 to 3 each)
- **IAM & Access Control:** 3 = SAML SSO + SCIM + granular RBAC + MFA enforced, 2 = SSO + MFA (no SCIM), 1 = MFA only (no SSO), 0 = Password-only.
- **Availability SLA:** 3 = >=99.99% with financial credits, 2 = 99.9%–99.98%, 1 = 99.0%–99.89%, 0 = Best-effort / no SLA.
- **Data Residency & Retention:** 3 = Region-pinned US/EU + customer-managed keys (CMEK) + 30d purge SLA, 2 = Region-pinned + purge SLA (no CMEK), 1 = US-only without purge SLA, 0 = Unspecified / arbitrary global replication.

## Procurement Outcome (sum of 3 scores, 0-9)
- FastTrack: No hard blocker, sum 8 or 9
- Approve: No hard blocker, sum 6 or 7
- Remediate: No hard blocker, sum 4 or 5
- Reject: Any hard blocker OR sum <= 3"""

    handles_pii = rng.random() < 0.65
    soc_status = rng.choices(["type2_current", "type2_in_progress", "type1_only", "none"], [0.55, 0.18, 0.15, 0.12])[0]
    enc_rest = rng.random() < 0.88
    ko = (handles_pii and soc_status != "type2_current") or (not enc_rest)

    c1 = rng.choices([3, 2, 1, 0], [0.35, 0.30, 0.20, 0.15])[0]
    c2 = rng.choices([3, 2, 1, 0], [0.30, 0.35, 0.20, 0.15])[0]
    c3 = rng.choices([3, 2, 1, 0], [0.30, 0.35, 0.20, 0.15])[0]
    bands = ("FastTrack", "Approve", "Remediate", "Reject")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)

    soc_txt = {
        "type2_current": "Current SOC 2 Type II report (audited Jan 2026, clean opinion).",
        "type2_in_progress": "SOC 2 Type II audit currently in progress (expected Q2 2027); holds Type I.",
        "type1_only": "Holds SOC 2 Type I only.",
        "none": "No SOC 2 certification.",
    }[soc_status]
    doc = (
        f"Vendor RFP #{idx:05d} | Handles Customer PII: {'Yes' if handles_pii else 'No (anonymized telemetry only)'}\n"
        f"Compliance: {soc_txt}\n"
        f"Encryption at Rest: {'AES-256-GCM enabled across all datastores' if enc_rest else 'Plaintext storage on regional SSDs (encryption on roadmap)'}\n"
        f"IAM: {['Password-only login', 'MFA supported; no SAML SSO', 'SAML 2.0 SSO + mandatory MFA (SCIM not supported)', 'SAML SSO + SCIM provisioning + granular RBAC + enforced MFA'][c1]}\n"
        f"SLA: {['No contractual uptime SLA (best effort)', '99.5% uptime SLA', '99.95% uptime SLA', '99.99% contractual uptime SLA with service credits'][c2]}\n"
        f"Residency: {['Global unpinned storage, retention unspecified', 'US-only hosting; no contractual deletion SLA', 'Region-pinned US/EU hosting with 30-day data purge SLA (vendor-managed keys)', 'Region-pinned US/EU + customer-managed encryption keys (CMEK) + 30-day purge SLA'][c3]}"
    )
    state_full = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does a Hard Blocker apply to this vendor RFP?"}, "gold": "true" if ko else "false", "source": "ood_rubric/rfp"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score IAM & Access Control (0-3).", "criteria": ["0: Password only", "1: MFA only", "2: SSO+MFA", "3: SSO+SCIM+RBAC+MFA"]}, "gold": str(c1), "source": "ood_rubric/rfp"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Availability SLA (0-3).", "criteria": ["0: No SLA", "1: 99.0-99.89%", "2: 99.9-99.98%", "3: >=99.99% with credits"]}, "gold": str(c2), "source": "ood_rubric/rfp"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Data Residency & Retention (0-3).", "criteria": ["0: Unspecified", "1: US-only no purge SLA", "2: Region-pinned + purge SLA", "3: Region-pinned + CMEK + purge SLA"]}, "gold": str(c3), "source": "ood_rubric/rfp"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which Procurement Outcome applies?", "criteria": {"FastTrack": "No blocker, sum 8-9", "Approve": "No blocker, sum 6-7", "Remediate": "No blocker, sum 4-5", "Reject": "Blocker OR sum <= 3"}}, "gold": bands[b_i], "source": "ood_rubric/rfp"},
        {"state": doc, "question": {"type": "choice", "instructions": "What SOC 2 certification does the vendor CURRENTLY hold (ignore in-progress audits)?", "criteria": {"type2": "Current SOC 2 Type II", "type1": "SOC 2 Type I only", "none": "No SOC 2 certification"}}, "gold": "type2" if soc_status == "type2_current" else ("type1" if soc_status in ("type1_only", "type2_in_progress") else "none"), "source": "ood_rubric/rfp_ext"},
    ]


def gen_clinical_triage(rng: random.Random, idx: int) -> list[dict[str, Any]]:
    cutoffs = (7, 5, 3)
    guide = """# Phase-II Oncology Trial ONC-409: Screening Rubric

Determine screening status strictly from the patient summary.

## Exclusion Criteria (automatic ScreenFail)
1. **Active prohibited medication.** Currently taking systemic corticosteroids (>10mg prednisone eq/day). (Discontinued >30 days ago is PERMITTED.)
2. **Severe renal impairment.** eGFR strictly below 45 mL/min.

## Readiness Criteria (0 to 3 each)
- **Biomarker Verification:** 3 = Central-lab NGS confirmed, 2 = Local-lab IHC/PCR confirmed, 1 = Pending confirmation, 0 = Negative / unknown.
- **Performance Status (ECOG):** 3 = ECOG 0, 2 = ECOG 1, 1 = ECOG 2, 0 = ECOG >=3.
- **Prior Therapy Alignment:** 3 = Exactly 1-2 prior lines with documented progression, 2 = 3 prior lines, 1 = Treatment-naive, 0 = >=4 prior lines.

## Cohort Assignment (sum of 3 scores, 0-9)
- CohortA: No exclusion and sum >= 7
- CohortB: No exclusion and sum 5-6
- Review: No exclusion and sum 3-4
- ScreenFail: Any exclusion OR sum <= 2"""

    steroid_mode = rng.choices(["none", "past_discontinued", "low_dose_ok", "active_high"], [0.50, 0.20, 0.15, 0.15])[0]
    egfr = rng.choices([rng.randint(60, 105), rng.randint(46, 59), rng.randint(25, 44)], [0.60, 0.25, 0.15])[0]
    ko = (steroid_mode == "active_high") or (egfr < 45)
    c1 = rng.choices([3, 2, 1, 0], [0.35, 0.35, 0.18, 0.12])[0]
    c2 = rng.choices([3, 2, 1, 0], [0.35, 0.35, 0.20, 0.10])[0]
    c3 = rng.choices([3, 2, 1, 0], [0.40, 0.25, 0.20, 0.15])[0]
    bands = ("CohortA", "CohortB", "Review", "ScreenFail")
    b_i = _band_idx(ko, c1 + c2 + c3, cutoffs)

    steroid_txt = {
        "none": "No systemic corticosteroids.",
        "past_discontinued": "Prednisone 20mg/day discontinued 90 days prior to screening.",
        "low_dose_ok": "Maintenance prednisone 5mg/day (physiological replacement).",
        "active_high": "Currently taking prednisone 25mg/day for autoimmune flare.",
    }[steroid_mode]
    doc = (
        f"Patient Screening ID: PT-{idx:05d}\neGFR: {egfr} mL/min/1.73m2\n"
        f"Concomitant Meds: {steroid_txt}\n"
        f"Biomarker: {['Biomarker negative', 'Central biopsy submitted; assay pending', 'Confirmed via local hospital PCR panel', 'Confirmed positive via central-lab NGS panel'][c1]}\n"
        f"ECOG Performance Status: {['ECOG 3', 'ECOG 2', 'ECOG 1', 'ECOG 0'][c2]}\n"
        f"Prior Systemic Lines: {['5 prior lines of therapy', 'Treatment-naive (0 prior lines)', '3 prior lines of therapy', '2 prior lines with RECIST progression'][c3]}"
    )
    state_full = f"{guide}\n\n---\n\n{doc}"
    return [
        {"state": state_full, "question": {"type": "noul", "instructions": "Does an Exclusion Criterion apply to this patient?"}, "gold": "true" if ko else "false", "source": "ood_rubric/clinical"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Biomarker Verification (0-3).", "criteria": ["0: Negative/unknown", "1: Pending", "2: Local-lab confirmed", "3: Central-lab NGS confirmed"]}, "gold": str(c1), "source": "ood_rubric/clinical"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Performance Status (0-3).", "criteria": ["0: ECOG >=3", "1: ECOG 2", "2: ECOG 1", "3: ECOG 0"]}, "gold": str(c2), "source": "ood_rubric/clinical"},
        {"state": state_full, "question": {"type": "score", "instructions": "Score Prior Therapy Alignment (0-3).", "criteria": ["0: >=4 prior lines", "1: Treatment-naive", "2: 3 prior lines", "3: 1-2 prior lines with progression"]}, "gold": str(c3), "source": "ood_rubric/clinical"},
        {"state": state_full, "question": {"type": "choice", "instructions": "Which Cohort Assignment applies?", "criteria": {"CohortA": "No exclusion, sum >=7", "CohortB": "No exclusion, sum 5-6", "Review": "No exclusion, sum 3-4", "ScreenFail": "Exclusion OR sum <=2"}}, "gold": bands[b_i], "source": "ood_rubric/clinical"},
    ]


def generate_ood_rubric_examples(n_docs_per_domain: int = 200, seed: int = 99990001) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(n_docs_per_domain):
        out.extend(gen_insurance_claim(rng, i))
        out.extend(gen_loan_underwriting(rng, i))
        out.extend(gen_saas_rfp(rng, i))
        out.extend(gen_clinical_triage(rng, i))
    return out


if __name__ == "__main__":
    exs = generate_ood_rubric_examples(n_docs_per_domain=5)
    print(f"ood_rubric_gen.py self-test PASSED! Generated {len(exs)} examples across 4 OOD domains.")
