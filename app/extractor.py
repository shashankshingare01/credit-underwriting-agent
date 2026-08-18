"""
extractor.py
------------
Extraction Agent: turns an unstructured loan application document (text) into
a structured dict of fields the rest of the pipeline can reason over.

This version uses regex/rule-based parsing so the whole project runs offline,
with zero external dependencies or API keys. In production, swap
`extract_fields()`'s body for a call to a fine-tuned NER/BERT model (the same
pattern used in the HDFC bank-statement classification project) - the output
contract (the dict shape below) stays identical, so nothing downstream needs
to change.
"""

import re
from typing import Optional


FIELD_PATTERNS = {
    "applicant_name": r"Applicant Name:\s*(.+)",
    "pan": r"PAN:\s*(\S+)",
    "loan_type": r"Loan Type:\s*(.+)",
    "loan_amount_requested": r"Loan Amount Requested:\s*INR\s*([\d,]+)",
    "loan_purpose": r"Loan Purpose:\s*(.+)",
    "years_in_business": r"Years in Business:\s*(\d+)",
    "monthly_income": r"Monthly Business Income:\s*INR\s*([\d,]+)",
    "existing_emi": r"Existing EMI Obligations:\s*INR\s*([\d,]+)",
    "collateral_type": r"Collateral Type:\s*(.+)",
    "collateral_value": r"Appraised Collateral Value:\s*INR\s*([\d,]+)",
    "cibil_score": r"CIBIL Score:\s*(\d+)",
    "existing_loans": r"Number of Existing Loans:\s*(\d+)",
    "loan_overdue_12m": r"Any Loan Overdue in Last 12 Months:\s*(Yes|No)",
    "loan_written_off": r"Any Loan Written Off:\s*(Yes|No)",
    "avg_monthly_balance": r"Average Monthly Balance:\s*INR\s*([\d,]+)",
    "bounced_transactions": r"Number of Bounced Transactions:\s*(\d+)",
    "cash_deposit_ratio": r"Cash Deposits Ratio:\s*(\d+)%",
    "declared_end_use": r"Declared Purpose of Funds:\s*(.+)",
    "guarantor_provided": r"Guarantor Provided:\s*(Yes|No)",
}

NUMERIC_FIELDS = {
    "loan_amount_requested", "years_in_business", "monthly_income",
    "existing_emi", "collateral_value", "cibil_score", "existing_loans",
    "avg_monthly_balance", "bounced_transactions", "cash_deposit_ratio",
}


def _clean_number(raw: str) -> float:
    return float(raw.replace(",", ""))


def extract_fields(document_text: str) -> dict:
    """Extract structured loan fields from a raw application document."""
    fields: dict = {}
    missing: list = []

    for field_name, pattern in FIELD_PATTERNS.items():
        match = re.search(pattern, document_text, re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            fields[field_name] = _clean_number(value) if field_name in NUMERIC_FIELDS else value
        else:
            fields[field_name] = None
            missing.append(field_name)

    fields["_missing_fields"] = missing
    fields["_extraction_confidence"] = round(1 - len(missing) / len(FIELD_PATTERNS), 2)
    return fields


def extract_fields_from_file(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return extract_fields(f.read())
