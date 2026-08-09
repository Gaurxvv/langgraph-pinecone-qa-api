"""LangGraph flow for the /ask endpoint.

    retrieve -> grade -> (generate | rewrite -> retrieve | cannot_answer)

The loop between grade and retrieve is capped by MAX_RETRY_STEPS via the
step_count field in state; route_after_grade enforces the limit so the
graph can never spin forever. See docs/langgraph.md for the node table and
a diagram.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph
from openai import OpenAI

from app import config
from app.pinecone_store import query as pinecone_query

logger = logging.getLogger(__name__)
_chat_client: Optional[OpenAI] = None


def get_chat_client() -> OpenAI:
    global _chat_client
    if _chat_client is None:
        kwargs = {}
        api_key = config.CHAT_API_KEY or config.OPENAI_API_KEY
        base_url = config.CHAT_BASE_URL or config.OPENAI_BASE_URL
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        _chat_client = OpenAI(**kwargs)
    return _chat_client


class RetrievedChunk(TypedDict):
    id: str
    score: float
    source: str
    chunk_index: int
    text: str


SCORE_THRESHOLD = 0.25


class AskState(TypedDict, total=False):
    question: str
    search_query: str
    retrieved: list[RetrievedChunk]
    grade: Literal["sufficient", "insufficient"]
    low_confidence: bool
    step_count: int
    answer: str
    citations: list[dict]
    trace: list[str]


def _parse_json_from_text(text: str) -> dict:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    try:
        return json.loads(text)
    except Exception:
        return {}


def _chat_json(system: str, user: str) -> dict:
    """Call the chat model and parse a JSON object response safely."""
    client = get_chat_client()
    try:
        resp = client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
        )
        content = resp.choices[0].message.content or ""
        return _parse_json_from_text(content)
    except Exception as exc:
        logger.error("Chat model completion failed: %s", exc, exc_info=True)
        return {}


# ---- Nodes -----------------------------------------------------------------


def retrieve_node(state: AskState) -> dict:
    search_query = state.get("search_query") or state["question"]
    matches = pinecone_query(search_query, top_k=config.TOP_K)
    trace = list(state.get("trace", []))
    
    top_score = max((m.get("score", 0.0) for m in matches), default=0.0)
    low_confidence = not matches or top_score < SCORE_THRESHOLD

    if low_confidence:
        trace.append(
            f"retrieve(step={state.get('step_count', 0)}): fast-path exit "
            f"(top_score={top_score:.3f} < {SCORE_THRESHOLD})"
        )
    else:
        trace.append(
            f"retrieve(step={state.get('step_count', 0)}): {len(matches)} chunks "
            f"(top_score={top_score:.3f})"
        )
    return {"retrieved": matches, "low_confidence": low_confidence, "trace": trace}


def grade_node(state: AskState) -> dict:
    trace = list(state.get("trace", []))
    step_count = state.get("step_count", 0) + 1

    if state.get("low_confidence"):
        trace.append(f"grade(step={step_count}): skipped via fast-path (insufficient)")
        return {"grade": "insufficient", "step_count": config.MAX_RETRY_STEPS, "trace": trace}

    retrieved = state.get("retrieved", [])
    context = "\n\n".join(f"[{c['id']}] {c['text']}" for c in retrieved)
    result = _chat_json(
        system=(
            "You judge whether retrieved document excerpts are sufficient to "
            'answer a question. Reply as JSON: {"grade": "sufficient" | '
            '"insufficient"}. Grade "sufficient" only if the excerpts directly '
            "contain the answer -- do not use outside knowledge."
        ),
        user=f"Question: {state['question']}\n\nExcerpts:\n{context or '(none retrieved)'}",
    )
    grade = result.get("grade", "insufficient")
    trace.append(f"grade(step={step_count}): {grade}")
    return {"grade": grade, "step_count": step_count, "trace": trace}


def rewrite_node(state: AskState) -> dict:
    result = _chat_json(
        system=(
            "Rewrite the user's question to improve document search recall "
            "(add likely synonyms/keywords, keep it a single question). "
            'Reply as JSON: {"search_query": "..."}'
        ),
        user=f"Original question: {state['question']}",
    )
    new_query = result.get("search_query") or state["question"]
    trace = list(state.get("trace", []))
    trace.append(f"rewrite -> '{new_query}'")
    return {"search_query": new_query, "trace": trace}


def generate_node(state: AskState) -> dict:
    retrieved = state.get("retrieved", [])
    context = "\n\n".join(f"[{c['id']} | {c['source']}] {c['text']}" for c in retrieved)
    result = _chat_json(
        system=(
            "Answer the question using ONLY the provided excerpts. Never use "
            "outside knowledge, and never cite an excerpt id that isn't listed "
            'below. Reply as JSON: {"answer": "...", "citations": [{"id": '
            '"...", "source": "..."}]}'
        ),
        user=f"Question: {state['question']}\n\nExcerpts:\n{context}",
    )
    # Ground citations against actual retrieved chunk metadata to prevent source hallucinations
    retrieved_map = {c["id"]: c.get("source", "") for c in retrieved if "id" in c}
    raw_citations = result.get("citations", [])
    if not isinstance(raw_citations, list):
        raw_citations = []

    citations = []
    seen_ids = set()
    for c in raw_citations:
        if isinstance(c, dict):
            cid = c.get("id")
            if cid in retrieved_map and cid not in seen_ids:
                citations.append({"id": cid, "source": retrieved_map[cid]})
                seen_ids.add(cid)

    trace = list(state.get("trace", []))
    trace.append(f"generate: {len(citations)} grounded citation(s)")
    return {"answer": result.get("answer", ""), "citations": citations, "trace": trace}


def cannot_answer_node(state: AskState) -> dict:
    trace = list(state.get("trace", []))
    trace.append("cannot_answer: no sufficient match after retries")
    return {
        "answer": "I cannot find this in the provided documents.",
        "citations": [],
        "trace": trace,
    }


# ---- Routing (the required branch + max-loop guard) ------------------------


def route_after_grade(state: AskState) -> str:
    if state.get("grade") == "sufficient":
        return "generate"
    if state.get("low_confidence"):
        return "cannot_answer"
    if state.get("step_count", 0) < config.MAX_RETRY_STEPS:
        return "rewrite"
    return "cannot_answer"


# ---- Graph assembly ----------------------------------------------------------


def build_graph():
    graph = StateGraph(AskState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("generate", generate_node)
    graph.add_node("cannot_answer", cannot_answer_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "rewrite": "rewrite", "cannot_answer": "cannot_answer"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("cannot_answer", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def ask(question: str) -> dict:
    result = get_graph().invoke({"question": question, "step_count": 0, "trace": []})
    return {
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "trace": result.get("trace", []),
    }
