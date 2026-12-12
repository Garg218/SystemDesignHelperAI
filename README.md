# System Design Helper AI

An AI-powered assistant for system design questions, built with FastAPI.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env` and set your `ANTHROPIC_API_KEY`.

## Run

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`. Health check: `GET /health`.
