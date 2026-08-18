"""
streamlit_app.py
-----------------
Web frontend for the Credit Underwriting AI Agent. Runs the pipeline
directly (no separate API server needed), so this one file is enough to
deploy a free, live demo link on Streamlit Community Cloud.

Run locally with:
    streamlit run streamlit_app.py
"""

import json
import os

import streamlit as st

from app.agents import UnderwritingCrew

# --- Bridge Streamlit Cloud "Secrets" into normal environment variables, so
# llm_client.py's os.environ.get(...) works the same locally and in the cloud.
# Locally, no secrets.toml file exists yet, so st.secrets raises an error on
# access - that's expected and safe to ignore (it just means "no cloud secrets").
try:
    for key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except Exception:
    pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
POLICY_PATH = os.path.join(PROJECT_DIR, "data", "credit_policy.txt")
SAMPLE_PATH = os.path.join(PROJECT_DIR, "data", "sample_application.txt")

st.set_page_config(page_title="Credit Underwriting AI Agent", page_icon="🏦", layout="wide")


@st.cache_resource
def load_crew():
    return UnderwritingCrew(policy_path=POLICY_PATH)


crew = load_crew()

st.title("🏦 Credit Underwriting AI Agent")
st.caption(
    "Multi-agent pipeline: document extraction → RAG-based policy compliance "
    "→ risk scoring → underwriting memo."
)

with st.sidebar:
    st.header("About")
    st.write(
        "Paste a loan application below (or load the sample) and the agent "
        "pipeline extracts structured fields, checks them against the credit "
        "policy manual, flags any breaches, and drafts an underwriting memo."
    )
    st.write("Uses a free template summary by default. Set `GROQ_API_KEY` "
             "as a Streamlit secret for LLM-written memos (still free).")
    if os.environ.get("GROQ_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"):
        st.success("LLM key detected - memos will be LLM-generated.")
    else:
        st.info("No LLM key set - using free template memos.")

with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
    sample_text = f.read()

col1, col2 = st.columns([1, 1])
with col1:
    use_sample = st.button("Load sample application")

if "document_text" not in st.session_state:
    st.session_state.document_text = ""
if use_sample:
    st.session_state.document_text = sample_text

document_text = st.text_area(
    "Loan application text",
    value=st.session_state.document_text,
    height=280,
    placeholder="Paste a raw loan application document here...",
)

if st.button("Analyze application", type="primary"):
    if not document_text.strip():
        st.warning("Paste an application (or click 'Load sample application') first.")
    else:
        with st.spinner("Running extraction → policy retrieval → risk scoring → memo..."):
            result = crew.run(document_text)

        risk = result["risk_assessment"]
        decision_color = {
            "STRAIGHT_THROUGH_APPROVE": "green",
            "APPROVE_WITH_CONDITIONS": "orange",
            "REFER_TO_MANUAL_UNDERWRITING": "red",
        }.get(risk["decision"], "gray")

        st.markdown(f"### Decision: :{decision_color}[{risk['decision']}]")
        st.metric("Risk score", f"{risk['risk_score']}/100")

        tab1, tab2, tab3, tab4 = st.tabs(
            ["Underwriting memo", "Policy flags", "Extracted fields", "Retrieved policy clauses"]
        )

        with tab1:
            st.text(result["underwriting_memo"])

        with tab2:
            if risk["flags"]:
                for flag in risk["flags"]:
                    st.warning(f"[Clause {flag['clause']}] ({flag['severity'].upper()}) {flag['message']}")
            else:
                st.success("No policy flags raised.")

        with tab3:
            st.json(result["extracted_fields"])

        with tab4:
            for clause in result["retrieved_policy_clauses"]:
                st.write(f"**Score {clause['score']}** — {clause['clause']}")
