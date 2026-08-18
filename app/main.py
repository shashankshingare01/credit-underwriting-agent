"""
main.py
-------
FastAPI entry point. Exposes the multi-agent underwriting pipeline as a
REST API so it can be demoed live or wired into a frontend.

Run with:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for interactive Swagger docs.
"""

import os

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from .agents import UnderwritingCrew

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(APP_DIR)
POLICY_PATH = os.path.join(PROJECT_DIR, "data", "credit_policy.txt")

app = FastAPI(
    title="Credit Underwriting AI Agent",
    description="Multi-agent pipeline for loan document extraction, policy compliance, and risk scoring.",
    version="1.0.0",
)

crew = UnderwritingCrew(policy_path=POLICY_PATH)


class ApplicationText(BaseModel):
    document_text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(payload: ApplicationText):
    """Analyze a loan application submitted as raw text."""
    return crew.run(payload.document_text)


@app.post("/analyze-file")
async def analyze_file(file: UploadFile = File(...)):
    """Analyze a loan application submitted as an uploaded .txt file."""
    raw = (await file.read()).decode("utf-8")
    return crew.run(raw)
