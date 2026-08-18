"""
llm_client.py
-------------
Report Generation Agent: turns the structured extraction + policy-check
output into a human-readable underwriting memo.

Works in two modes:
  1. If GROQ_API_KEY or ANTHROPIC_API_KEY is set in the environment, calls
     that LLM (same pattern as the Medical AI Platform project, which used
     Groq's Llama 3.3 70B).
  2. Otherwise, falls back to a deterministic template so the project is
     fully runnable/demoable with zero API keys or cost.
"""

import os
from dotenv import load_dotenv

# Loads variables from a ".env" file (see .env.example) into the environment.
# This is where your GROQ_API_KEY / ANTHROPIC_API_KEY actually gets read from.
load_dotenv()


def _template_summary(applicant: str, fields: dict, risk: dict) -> str:
    lines = [
        f"UNDERWRITING MEMO - {applicant}",
        f"Decision: {risk['decision']}  |  Risk Score: {risk['risk_score']}/100",
        "",
        f"Requested: INR {fields.get('loan_amount_requested'):,.0f} "
        f"for {fields.get('loan_purpose', 'unspecified purpose')}",
        f"CIBIL Score: {fields.get('cibil_score')}  |  "
        f"Years in Business: {fields.get('years_in_business')}",
        "",
    ]
    if risk["flags"]:
        lines.append(f"Policy flags ({len(risk['flags'])}):")
        for f in risk["flags"]:
            lines.append(f"  - [clause {f['clause']}, {f['severity']}] {f['message']}")
    else:
        lines.append("No policy flags raised. File is eligible for straight-through processing.")
    return "\n".join(lines)


def _call_groq(prompt: str) -> str:
    from groq import Groq  # imported lazily so it's an optional dependency
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
    )
    return resp.choices[0].message.content


def _call_anthropic(prompt: str) -> str:
    import anthropic  # imported lazily so it's an optional dependency
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def generate_memo(fields: dict, risk: dict, retrieved_clauses: list) -> str:
    applicant = fields.get("applicant_name", "Unknown Applicant")

    if os.environ.get("GROQ_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"):
        clause_text = "\n".join(f"- {c['clause']}" for c in retrieved_clauses)
        prompt = (
            "You are a credit underwriting assistant. Write a concise, professional "
            "underwriting memo (under 200 words) based on this data.\n\n"
            f"Applicant fields: {fields}\n\nRisk assessment: {risk}\n\n"
            f"Relevant policy clauses:\n{clause_text}\n"
        )
        try:
            if os.environ.get("GROQ_API_KEY"):
                return _call_groq(prompt)
            return _call_anthropic(prompt)
        except Exception as e:  # network/key issues -> fall back gracefully
            return _template_summary(applicant, fields, risk) + f"\n\n[LLM call failed, showing template summary: {e}]"

    return _template_summary(applicant, fields, risk)
