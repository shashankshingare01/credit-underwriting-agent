"""
eval/run_eval.py
-----------------
Runs the actual pipeline (app.agents.UnderwritingCrew) against 18 synthetic
loan applications with KNOWN correct answers, and reports real numbers:
  - field extraction accuracy (per field, against ground truth)
  - policy flag precision/recall (did it catch the planted breaches, and
    did it avoid false positives on clean applications)
  - processing time per application

Several cases deliberately use messy/non-standard document formatting
(a mislabeled field, a missing line, a different number format) so the
extraction accuracy number is real and not trivially 100%. The results
include the misses, not just the hits.

Run with:
    python eval/run_eval.py
"""

import os
import sys
import time
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents import UnderwritingCrew

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_PATH = os.path.join(PROJECT_DIR, "data", "credit_policy.txt")

FIELD_KEYS = [
    "applicant_name", "pan", "loan_type", "loan_amount_requested", "loan_purpose",
    "years_in_business", "monthly_income", "existing_emi", "collateral_type",
    "collateral_value", "cibil_score", "existing_loans", "loan_overdue_12m",
    "loan_written_off", "avg_monthly_balance", "bounced_transactions",
    "cash_deposit_ratio", "declared_end_use", "guarantor_provided",
]


def build_doc(f, cibil_label="CIBIL Score", amount_label="INR", amount_val=None,
              cash_label="Cash Deposits Ratio", include_guarantor=True):
    """Builds a raw application document from a field dict. Supports deliberately
    'breaking' specific field labels/formats to test extraction robustness."""
    amount_str = f"{amount_label} {amount_val or f['loan_amount_requested']:,.0f}" if amount_label == "INR" \
        else f"Rs. {(amount_val or f['loan_amount_requested']) / 100000:.0f} Lakh"
    lines = [
        "LOAN APPLICATION FORM", "",
        f"Applicant Name: {f['applicant_name']}",
        f"PAN: {f['pan']}",
        f"Loan Type: {f['loan_type']}",
        f"Loan Amount Requested: {amount_str}",
        f"Loan Purpose: {f['loan_purpose']}", "",
        f"Years in Business: {f['years_in_business']}",
        f"Monthly Business Income: INR {f['monthly_income']:,.0f}",
        f"Existing EMI Obligations: INR {f['existing_emi']:,.0f}", "",
    ]
    if f.get("collateral_type"):
        lines += [
            f"Collateral Type: {f['collateral_type']}",
            f"Appraised Collateral Value: INR {f['collateral_value']:,.0f}", "",
        ]
    lines += [
        f"{cibil_label}: {f['cibil_score']}",
        f"Number of Existing Loans: {f['existing_loans']}",
        f"Any Loan Overdue in Last 12 Months: {f['loan_overdue_12m']}",
        f"Any Loan Written Off: {f['loan_written_off']}", "",
        f"Average Monthly Balance: INR {f['avg_monthly_balance']:,.0f}",
        f"Number of Bounced Transactions: {f['bounced_transactions']}",
        f"{cash_label}: {f['cash_deposit_ratio']}%", "",
        f"Declared Purpose of Funds: {f['declared_end_use']}",
    ]
    if include_guarantor:
        lines.append(f"Guarantor Provided: {f['guarantor_provided']}")
    return "\n".join(lines)


def base_fields(**overrides):
    f = dict(
        applicant_name="Test Applicant", pan="ABCDE1234F", loan_type="Business Term Loan",
        loan_amount_requested=2000000, loan_purpose="Working capital",
        years_in_business=5, monthly_income=400000, existing_emi=50000,
        collateral_type="Commercial Property", collateral_value=4000000,
        cibil_score=750, existing_loans=2, loan_overdue_12m="No", loan_written_off="No",
        avg_monthly_balance=200000, bounced_transactions=0, cash_deposit_ratio=10,
        declared_end_use="Working capital", guarantor_provided="Yes",
    )
    f.update(overrides)
    return f


# Each case: (name, fields, doc_builder_kwargs, expected_missing_fields, expected_flag_clauses)
CASES = [
    ("01_clean_no_flags", base_fields(), {}, [], []),
    ("02_cibil_breach", base_fields(cibil_score=650, loan_amount_requested=1500000,
        collateral_type="Residential Property", collateral_value=3000000,
        monthly_income=300000, existing_emi=30000, avg_monthly_balance=150000, cash_deposit_ratio=15), {}, [], ["1.1"]),
    ("03_years_in_business_breach", base_fields(cibil_score=720, years_in_business=2,
        loan_amount_requested=1200000, collateral_value=2500000, monthly_income=250000,
        existing_emi=20000, avg_monthly_balance=100000, bounced_transactions=1, cash_deposit_ratio=20), {}, [], ["1.2"]),
    ("04_written_off_breach", base_fields(cibil_score=710, years_in_business=5,
        loan_amount_requested=1100000, collateral_value=2000000, monthly_income=300000,
        existing_emi=30000, avg_monthly_balance=150000, loan_written_off="Yes", cash_deposit_ratio=10), {}, [], ["1.3"]),
    ("05_ltv_breach_commercial", base_fields(cibil_score=740, years_in_business=4,
        loan_amount_requested=3000000, collateral_value=4000000, monthly_income=500000,
        existing_emi=60000, avg_monthly_balance=300000, cash_deposit_ratio=15), {}, [], ["2.1/2.2"]),
    ("06_ltv_breach_residential", base_fields(cibil_score=730, years_in_business=5,
        loan_amount_requested=2800000, collateral_type="Residential Property", collateral_value=3500000,
        monthly_income=450000, existing_emi=50000, avg_monthly_balance=250000, bounced_transactions=1, cash_deposit_ratio=20), {}, [], ["2.1/2.2"]),
    ("07_foir_breach", base_fields(cibil_score=720, years_in_business=5,
        loan_amount_requested=2000000, collateral_value=4000000, monthly_income=200000,
        existing_emi=100000, avg_monthly_balance=100000, cash_deposit_ratio=10), {}, [], ["3.1"]),
    ("08_low_balance_breach", base_fields(cibil_score=715, years_in_business=5,
        loan_amount_requested=1500000, collateral_value=3000000, monthly_income=300000,
        existing_emi=30000, avg_monthly_balance=5000, cash_deposit_ratio=10), {}, [], ["3.2"]),
    ("09_cash_ratio_breach", base_fields(cibil_score=725, years_in_business=4,
        loan_amount_requested=1800000, collateral_value=3600000, monthly_income=350000,
        existing_emi=35000, avg_monthly_balance=200000, bounced_transactions=1, cash_deposit_ratio=45), {}, [], ["3.3"]),
    ("10_bounce_breach", base_fields(cibil_score=710, years_in_business=5,
        loan_amount_requested=1600000, collateral_value=3200000, monthly_income=320000,
        existing_emi=32000, avg_monthly_balance=150000, bounced_transactions=4, cash_deposit_ratio=15), {}, [], ["4.1"]),
    ("11_overdue_breach", base_fields(cibil_score=705, years_in_business=5,
        loan_amount_requested=1700000, collateral_value=3400000, monthly_income=340000,
        existing_emi=34000, avg_monthly_balance=170000, loan_overdue_12m="Yes", cash_deposit_ratio=12), {}, [], ["4.2"]),
    ("12_guarantor_missing_breach", base_fields(cibil_score=750, years_in_business=6,
        loan_amount_requested=3000000, collateral_value=5000000, monthly_income=500000,
        existing_emi=50000, avg_monthly_balance=300000, cash_deposit_ratio=15, guarantor_provided="No"), {}, [], ["5.1"]),
    ("13_multi_breach_combo", base_fields(cibil_score=680, years_in_business=5,
        loan_amount_requested=3500000, collateral_value=4500000, monthly_income=400000,
        existing_emi=60000, avg_monthly_balance=200000, bounced_transactions=3, cash_deposit_ratio=20), {}, [], ["1.1", "2.1/2.2", "4.1"]),
    ("14_clean_unsecured_no_collateral", base_fields(cibil_score=740, years_in_business=4,
        loan_amount_requested=2000000, collateral_type=None, collateral_value=None,
        monthly_income=350000, existing_emi=40000, avg_monthly_balance=200000,
        bounced_transactions=1, cash_deposit_ratio=18, guarantor_provided="No"), {}, ["collateral_type", "collateral_value"], []),
    ("15_messy_cibil_mislabeled", base_fields(cibil_score=730, years_in_business=5,
        loan_amount_requested=3200000, collateral_value=4200000, monthly_income=380000,
        existing_emi=45000, avg_monthly_balance=200000, bounced_transactions=1, cash_deposit_ratio=15),
        {"cibil_label": "Credit Score"}, ["cibil_score"], ["2.1/2.2"]),
    ("16_messy_amount_format", base_fields(cibil_score=715, years_in_business=5,
        loan_amount_requested=2500000, collateral_type="Residential Property", collateral_value=3000000,
        monthly_income=300000, existing_emi=25000, avg_monthly_balance=100000, bounced_transactions=1, cash_deposit_ratio=10),
        {"amount_label": "Rs.", "amount_val": 2500000}, ["loan_amount_requested"], []),
    ("17_messy_guarantor_missing_line", base_fields(cibil_score=705, years_in_business=5,
        loan_amount_requested=3500000, collateral_value=5200000, monthly_income=450000,
        existing_emi=50000, avg_monthly_balance=250000, bounced_transactions=1, cash_deposit_ratio=20),
        {"include_guarantor": False}, ["guarantor_provided"], ["2.1/2.2", "5.1"]),
    ("18_messy_cash_ratio_mislabeled", base_fields(cibil_score=712, years_in_business=5,
        loan_amount_requested=1900000, collateral_value=3800000, monthly_income=320000,
        existing_emi=30000, avg_monthly_balance=180000, bounced_transactions=1, cash_deposit_ratio=35),
        {"cash_label": "Cash Deposit Percentage"}, ["cash_deposit_ratio"], []),
]


def normalize(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return str(v).strip()


def run():
    crew = UnderwritingCrew(policy_path=POLICY_PATH)

    total_fields_checked = 0
    total_fields_correct = 0
    total_flag_tp = total_flag_fp = total_flag_fn = 0
    timings = []
    rows = []

    for name, fields, doc_kwargs, expected_missing, expected_flags in CASES:
        doc = build_doc(fields, **doc_kwargs)

        start = time.perf_counter()
        result = crew.run(doc)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)

        extracted = result["extracted_fields"]
        actual_flags = {f["clause"] for f in result["risk_assessment"]["flags"]}
        expected_flags_set = set(expected_flags)

        # --- extraction scoring ---
        case_correct, case_total = 0, 0
        field_misses = []
        for key in FIELD_KEYS:
            expected_val = normalize(fields.get(key))
            actual_val = normalize(extracted.get(key))
            case_total += 1
            if expected_val == actual_val:
                case_correct += 1
            else:
                field_misses.append(f"{key}: expected={expected_val!r} got={actual_val!r}")
        total_fields_checked += case_total
        total_fields_correct += case_correct

        # --- flag scoring ---
        tp = len(actual_flags & expected_flags_set)
        fp = len(actual_flags - expected_flags_set)
        fn = len(expected_flags_set - actual_flags)
        total_flag_tp += tp
        total_flag_fp += fp
        total_flag_fn += fn

        rows.append({
            "case": name,
            "extraction_accuracy": f"{case_correct}/{case_total} ({case_correct/case_total:.0%})",
            "expected_flags": ", ".join(sorted(expected_flags_set)) or "(none)",
            "actual_flags": ", ".join(sorted(actual_flags)) or "(none)",
            "flags_match": "YES" if actual_flags == expected_flags_set else "NO",
            "field_misses": "; ".join(field_misses) if field_misses else "(none)",
            "time_ms": f"{elapsed_ms:.1f}",
        })

    # --- write raw CSV ---
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- summary ---
    print(f"{'CASE':35} {'EXTRACTION':16} {'FLAGS MATCH':12} {'TIME (ms)':10}")
    print("-" * 80)
    for r in rows:
        print(f"{r['case']:35} {r['extraction_accuracy']:16} {r['flags_match']:12} {r['time_ms']:>8}")

    print("\n=== FIELD-LEVEL MISSES (for transparency) ===")
    for r in rows:
        if r["field_misses"] != "(none)":
            print(f"  {r['case']}: {r['field_misses']}")

    field_acc = total_fields_correct / total_fields_checked
    precision = total_flag_tp / (total_flag_tp + total_flag_fp) if (total_flag_tp + total_flag_fp) else 1.0
    recall = total_flag_tp / (total_flag_tp + total_flag_fn) if (total_flag_tp + total_flag_fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    avg_time = sum(timings) / len(timings)

    print("\n=== SUMMARY (18 test cases) ===")
    print(f"Field extraction accuracy : {total_fields_correct}/{total_fields_checked} = {field_acc:.1%}")
    print(f"Policy flag precision     : {precision:.1%}  (correct flags / all flags raised)")
    print(f"Policy flag recall        : {recall:.1%}  (correct flags / all flags that should fire)")
    print(f"Policy flag F1            : {f1:.1%}")
    print(f"Avg. processing time      : {avg_time:.1f} ms/application")
    print(f"\nRaw per-case results written to: {out_path}")


if __name__ == "__main__":
    run()
