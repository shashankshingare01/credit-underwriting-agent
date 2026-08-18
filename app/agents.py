"""
agents.py
---------
Orchestrates the four-agent pipeline:

    ExtractionAgent -> PolicyComplianceAgent -> RiskAnalystAgent -> ReportAgent

Each stage is a plain Python class with a single `run()` method, so the
control flow is easy to read and easy to test stage-by-stage. This is written
so it's a straightforward lift to real CrewAI Agents/Tasks/Crew objects
(commented template at the bottom of this file) once you want each stage
driven by its own LLM persona instead of deterministic code - useful if the
project needs to demonstrate CrewAI specifically in an interview.
"""

from . import extractor, risk_scorer, llm_client
from .policy_rag import PolicyRAG


class ExtractionAgent:
    """Turns the raw application document into structured fields."""
    def run(self, document_text: str) -> dict:
        return extractor.extract_fields(document_text)


class PolicyComplianceAgent:
    """Retrieves the policy clauses most relevant to this application."""
    def __init__(self, policy_rag: PolicyRAG):
        self.policy_rag = policy_rag

    def run(self, fields: dict) -> list:
        query = (
            f"{fields.get('loan_type', '')} {fields.get('collateral_type', '')} "
            f"CIBIL {fields.get('cibil_score', '')} LTV FOIR bounced transactions guarantor"
        )
        return self.policy_rag.retrieve(query, top_k=5)


class RiskAnalystAgent:
    """Applies policy rules to the fields and produces a risk decision."""
    def run(self, fields: dict) -> dict:
        return risk_scorer.evaluate(fields)


class ReportAgent:
    """Writes the final underwriting memo."""
    def run(self, fields: dict, risk: dict, retrieved_clauses: list) -> str:
        return llm_client.generate_memo(fields, risk, retrieved_clauses)


class UnderwritingCrew:
    """Coordinates the four agents into a single end-to-end pipeline."""
    def __init__(self, policy_path: str):
        self.policy_rag = PolicyRAG.from_file(policy_path)
        self.extraction_agent = ExtractionAgent()
        self.compliance_agent = PolicyComplianceAgent(self.policy_rag)
        self.risk_agent = RiskAnalystAgent()
        self.report_agent = ReportAgent()

    def run(self, document_text: str) -> dict:
        fields = self.extraction_agent.run(document_text)
        retrieved_clauses = self.compliance_agent.run(fields)
        risk = self.risk_agent.run(fields)
        memo = self.report_agent.run(fields, risk, retrieved_clauses)

        return {
            "extracted_fields": fields,
            "retrieved_policy_clauses": retrieved_clauses,
            "risk_assessment": risk,
            "underwriting_memo": memo,
        }


# ---------------------------------------------------------------------------
# Optional: equivalent structure using the real CrewAI framework, for when
# you want each agent driven by its own LLM persona rather than deterministic
# code. Requires `pip install crewai` and an LLM API key.
# ---------------------------------------------------------------------------
#
# from crewai import Agent, Task, Crew
#
# extraction_agent = Agent(
#     role="Document Extraction Specialist",
#     goal="Extract structured loan fields from raw application documents",
#     backstory="An expert in parsing financial documents for BFSI underwriting.",
# )
# compliance_agent = Agent(
#     role="Credit Policy Analyst",
#     goal="Retrieve and apply the relevant credit policy clauses",
#     backstory="Knows the credit policy manual clause by clause.",
# )
# risk_agent = Agent(
#     role="Risk Analyst",
#     goal="Score the application and flag policy breaches",
#     backstory="A conservative underwriter who never lets a breach slide.",
# )
# report_agent = Agent(
#     role="Underwriting Report Writer",
#     goal="Summarize findings into a concise memo for a human underwriter",
#     backstory="Writes clearly and always cites the policy clause for a flag.",
# )
#
# crew = Crew(agents=[extraction_agent, compliance_agent, risk_agent, report_agent],
#             tasks=[...])  # define Task objects chaining each agent's output
# crew.kickoff()
