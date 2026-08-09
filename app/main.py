"""HTTP API.

POST /ask is the endpoint reviewers call to ask questions. Ingestion can be
run as `python ingest.py` (recommended for the initial load) or triggered
over HTTP via POST /ingest -- either satisfies "no CLI for asking
questions"; only /ask needs to be a pure API call.
"""
from __future__ import annotations

from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from app import config
from app.graph import ask as run_ask
from ingest import run_ingest

app = FastAPI(title="Gen AI take-home Q&A API")


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    citations: list[dict]
    trace: list[str]


class IngestRequest(BaseModel):
    corpus_dir: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    config.require_keys()
    return run_ask(req.question)


@app.post("/ingest")
def ingest(req: IngestRequest = IngestRequest(), background_tasks: BackgroundTasks = BackgroundTasks()):
    """Optional: trigger ingestion over HTTP instead of the CLI script."""
    config.require_keys()
    target_dir = req.corpus_dir or config.CORPUS_DIR
    background_tasks.add_task(run_ingest, target_dir)
    return {"status": "ingestion_started", "corpus_dir": target_dir}
