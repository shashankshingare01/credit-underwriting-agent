"""
risk_scorer.py
--------------
Risk Analyst Agent: applies hard policy rules (Section 1-6 of the credit
policy) to the extracted application fields, flags breaches, and produces a
weighted risk score. The rule thresholds intentionally mirror the policy
document in data/credit_policy.txt so every flag can be traced back to a
specific clause - this is the "explains its reasoning against the source
document" behaviour underwriters actually need, not a black-box score.
"""

LTV_CAPS = {"commercial property": 0.65, "residential property": 0.70}


def _pct(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate(fields: dict) -> dict:
    flags = []

    cibil = fields.get("cibil_score")
    if cibil is not None and cibil < 700:
        flags.append({
            "clause": "1.1",
            "severity": "high",
            "message": f"CIBIL score {int(cibil)} is below the 700 minimum; route to senior credit committee.",
        })

    years = fields.get("years_in_business")
    amount = fields.get("loan_amount_requested")
    if years is not None and amount and amount > 1_000_000 and years < 3:
        flags.append({
            "clause": "1.2",
            "severity": "high",
            "message": f"Only {int(years)} years in business for a loan above INR 10,00,000 (min. 3 years).",
        })

    if fields.get("loan_written_off") == "Yes":
        flags.append({
            "clause": "1.3",
            "severity": "high",
            "message": "Applicant has a loan written off - disqualifying under current policy.",
        })

    collateral_type = (fields.get("collateral_type") or "").strip().lower()
    collateral_value = fields.get("collateral_value")
    if amount and collateral_value and collateral_type in LTV_CAPS:
        ltv = _pct(amount, collateral_value)
        cap = LTV_CAPS[collateral_type]
        if ltv > cap:
            flags.append({
                "clause": "2.1/2.2",
                "severity": "medium",
                "message": f"LTV is {ltv:.0%}, above the {cap:.0%} cap for {collateral_type}.",
            })

    income = fields.get("monthly_income")
    existing_emi = fields.get("existing_emi")
    if income and existing_emi is not None:
        # Approximate the proposed EMI on the new loan (simple placeholder amortization
        # assumption for the demo - a real model would use tenure & rate).
        proposed_emi = (amount or 0) * 0.02
        foir = _pct(existing_emi + proposed_emi, income)
        if foir > 0.55:
            flags.append({
                "clause": "3.1",
                "severity": "high",
                "message": f"FOIR is {foir:.0%}, above the 55% cap including the proposed EMI.",
            })

        avg_balance = fields.get("avg_monthly_balance")
        if avg_balance is not None and proposed_emi and avg_balance < 0.4 * proposed_emi:
            flags.append({
                "clause": "3.2",
                "severity": "medium",
                "message": "Average monthly balance is below 40% of the proposed EMI.",
            })

    cash_ratio = fields.get("cash_deposit_ratio")
    if cash_ratio is not None and cash_ratio > 30:
        flags.append({
            "clause": "3.3",
            "severity": "medium",
            "message": f"Cash deposit ratio is {int(cash_ratio)}%, above 30% - additional source-of-funds docs required.",
        })

    bounces = fields.get("bounced_transactions")
    if bounces is not None and bounces > 2:
        flags.append({
            "clause": "4.1",
            "severity": "medium",
            "message": f"{int(bounces)} bounced transactions in 6 months - escalate to risk operations.",
        })

    if fields.get("loan_overdue_12m") == "Yes":
        flags.append({
            "clause": "4.2",
            "severity": "high",
            "message": "An overdue loan in the last 12 months disqualifies the file from straight-through processing.",
        })

    if amount and collateral_value:
        ltv = _pct(amount, collateral_value)
        if amount > 2_500_000 and ltv > 0.55 and fields.get("guarantor_provided") != "Yes":
            flags.append({
                "clause": "5.1",
                "severity": "high",
                "message": "Guarantor is mandatory for this loan size and LTV, but none is on file.",
            })

    severity_weight = {"high": 25, "medium": 10, "low": 3}
    risk_score = min(100, sum(severity_weight[f["severity"]] for f in flags))
    if cibil is not None:
        risk_score = max(0, risk_score - max(0, (cibil - 700) // 20))  # good bureau history offsets a little risk

    decision = "REFER_TO_MANUAL_UNDERWRITING" if any(f["severity"] == "high" for f in flags) else (
        "APPROVE_WITH_CONDITIONS" if flags else "STRAIGHT_THROUGH_APPROVE"
    )

    return {
        "flags": flags,
        "risk_score": risk_score,
        "decision": decision,
    }
