"""
run_demo.py
-----------
Runs the full underwriting pipeline on the sample loan application, with no
server needed. Good for a quick CV/portfolio demo or a screen-recording.

Usage:
    python run_demo.py
"""

import json
import os

from app.agents import UnderwritingCrew

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
POLICY_PATH = os.path.join(PROJECT_DIR, "data", "credit_policy.txt")
APPLICATION_PATH = os.path.join(PROJECT_DIR, "data", "sample_application.txt")


def main():
    with open(APPLICATION_PATH, "r", encoding="utf-8") as f:
        document_text = f.read()

    crew = UnderwritingCrew(policy_path=POLICY_PATH)
    result = crew.run(document_text)

    print("\n=== EXTRACTED FIELDS ===")
    print(json.dumps(result["extracted_fields"], indent=2))

    print("\n=== RETRIEVED POLICY CLAUSES ===")
    for clause in result["retrieved_policy_clauses"]:
        print(f"  ({clause['score']}) {clause['clause']}")

    print("\n=== RISK ASSESSMENT ===")
    print(json.dumps(result["risk_assessment"], indent=2))

    print("\n=== UNDERWRITING MEMO ===")
    print(result["underwriting_memo"])


if __name__ == "__main__":
    main()
