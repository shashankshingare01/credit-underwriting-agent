# Credit Underwriting AI Agent

A multi-agent pipeline that reads a raw loan application document, extracts
structured fields, checks it against a credit policy manual using
retrieval-augmented generation (RAG), scores the risk, and writes an
underwriting memo — modeled on real BFSI use cases (credit policy checks,
document extraction, exception reporting) used by lending and banking teams.

## Architecture

```
Loan application (raw text)
        |
        v
 [1] ExtractionAgent      -> structured fields (name, CIBIL, LTV inputs, FOIR inputs, etc.)
        |
        v
 [2] PolicyComplianceAgent -> retrieves the most relevant credit-policy clauses (RAG, TF-IDF)
        |
        v
 [3] RiskAnalystAgent      -> applies policy rules, flags breaches, computes a risk score
        |
        v
 [4] ReportAgent           -> writes a human-readable underwriting memo (LLM or template)
        |
        v
   Underwriting memo + risk score + decision + cited policy clauses
```

Each agent is a single-responsibility Python class in `app/agents.py`,
coordinated by `UnderwritingCrew`. This keeps the pipeline easy to test stage
by stage, and easy to re-wire onto the real CrewAI framework later (a
commented template for that is included at the bottom of `agents.py`).

## Why these design choices

- **Extraction is regex-based, not a live BERT call.** This keeps the whole
  project runnable offline with no model download. `extractor.py` is written
  so a fine-tuned BERT/NER model (the same approach used for HDFC bank
  statement classification) can replace the regex logic without changing the
  output contract.
- **RAG uses TF-IDF instead of neural embeddings**, for the same reason —
  no internet/model download required to run it. `policy_rag.py` notes
  exactly where to swap in `sentence-transformers` + FAISS for a production
  version.
- **The LLM step is optional.** If `GROQ_API_KEY` or `ANTHROPIC_API_KEY` is
  set, the memo is LLM-generated. Otherwise it falls back to a deterministic
  template, so the project always produces a complete result with zero cost
  and zero setup.
- **Every risk flag cites a policy clause number.** This mirrors what real
  underwriters need: not a black-box score, but a traceable "why."

## Project structure

```
credit-underwriting-agent/
├── app/
│   ├── extractor.py      # Agent 1: document field extraction
│   ├── policy_rag.py     # Agent 2: policy clause retrieval (RAG)
│   ├── risk_scorer.py    # Agent 3: rule engine + risk scoring
│   ├── llm_client.py     # Agent 4: memo generation (LLM or template)
│   ├── agents.py         # Orchestrator wiring all four agents together
│   └── main.py           # FastAPI app exposing the pipeline as an API
├── data/
│   ├── sample_application.txt
│   └── credit_policy.txt
├── run_demo.py            # CLI demo, no server needed
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

# Option A: CLI demo (fastest way to see it work end to end)
python run_demo.py

# Option B: run as an API
uvicorn app.main:app --reload
# then open http://127.0.0.1:8000/docs
```

### Where to put your API key

To get LLM-written memos instead of the template summary:

1. Copy `.env.example` to a new file named `.env` (same folder, next to `README.md`).
2. Open `.env` and paste your key on the right side of the `=`, e.g.:
   ```
   GROQ_API_KEY=gsk_your_actual_key_here
   ```
3. Save the file. That's it — `app/llm_client.py` calls `load_dotenv()` on
   startup, which reads `.env` automatically. No export commands, no editing
   any code.

Get a free Groq key (no credit card) at https://console.groq.com. If you
leave `.env` empty or don't create it at all, the project still runs fine —
it just uses the free template summary instead of an LLM call.

**Never commit your `.env` file** — `.gitignore` in this project already
excludes it, so your key won't accidentally end up on GitHub.

## Testing with your own application

POST any loan application text to `/analyze`:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"document_text": "Applicant Name: ... (see data/sample_application.txt for the expected format)"}'
```

Or upload a `.txt` file to `/analyze-file` via the Swagger UI at `/docs`.

## Running the web frontend (Streamlit)

```bash
streamlit run streamlit_app.py
```
Opens at `http://localhost:8501` — paste an application, click "Load sample
application" to try it instantly, or click "Analyze application".

## Deploying a free live link (Streamlit Community Cloud)

1. Push this project to a **public** GitHub repo (see steps above) — make
   sure `.env` is NOT committed (it's already in `.gitignore`).
2. Go to https://share.streamlit.io and sign in with your GitHub account
   (free, no credit card).
3. Click **"New app"**, pick your repo and branch, and set the main file
   path to `streamlit_app.py`.
4. (Optional, for LLM-written memos) Click **"Advanced settings" → "Secrets"**
   before deploying, and add:
   ```
   GROQ_API_KEY = "gsk_your_actual_key_here"
   ```
   This is Streamlit Cloud's equivalent of your local `.env` file — `streamlit_app.py`
   already reads it and wires it into the same code path as local runs.
5. Click **Deploy**. After the build finishes (a couple of minutes) you get a
   permanent link like `https://your-app-name.streamlit.app` — put that
   directly on your CV/GitHub README.

Free tier limits: the app "sleeps" after a period of no traffic and wakes up
on the next visit (a few seconds delay) — completely normal and fine for a
portfolio demo.

## Possible extensions

- Swap the regex extractor for your fine-tuned BERT classifier.
- Swap TF-IDF retrieval for sentence-transformer embeddings + FAISS.
- Wire the four agents into real CrewAI `Agent`/`Task`/`Crew` objects (template
  included in `agents.py`) so each stage is driven by its own LLM persona.
- Add a second policy document (e.g. consumer loans) and route by loan type.
- Persist results to SQLite and add a simple Streamlit review dashboard.
