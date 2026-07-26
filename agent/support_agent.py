"""
Support agent module that handles user queries and returns responses.
This module integrates intent classification, document retrieval, 
and language model generation to provide answers to user questions.
"""

from agent.intent_classifier import classify_intent
from agent.escalation import build_escalation_payload
from agent.llm_client import LLMError, generate
from agent.orchestrator import decide
from agent.prompts import SUPPORT_PROMPT
from agent.retriever import RetrievalError, retrieve


def handle_query(query: str) -> dict:
    """
    Handle a support query and return the answer plus useful metadata.
    """
    if not query or not query.strip():
        return {
            "response": "Please enter a support question.",
            "intent": "Escalate",
            "sources": [],
            "escalated": True,
            "decision": "escalate",
            "decision_reason": "Empty query.",
        }

    if _is_greeting(query):
        return {
            "response": (
                "Hi, I am the WEE Mobile support assistant. Ask me about billing, "
                "device troubleshooting, service terms, or product plans."
            ),
            "intent": "Greeting",
            "sources": [],
            "escalated": False,
            "decision": "resolve",
            "decision_reason": "Greeting handled directly.",
        }

    intent = classify_intent(query)

    if intent == "Escalate":
        escalation = build_escalation_payload(
            query=query,
            sources=[],
        )
        return {
            "response": escalation["response"],
            "intent": intent,
            "sources": [],
            "escalated": True,
            "decision": "escalate",
            "decision_reason": "Intent classifier selected escalation.",
            **_escalation_metadata(escalation),
        }

    try:
        retrieved_chunks = retrieve(query)
    except RetrievalError as exc:
        return {
            "response": f"Knowledge base is unavailable: {exc}",
            "intent": intent,
            "sources": [],
            "escalated": True,
            "decision": "escalate",
            "decision_reason": "Knowledge base retrieval failed.",
        }

    if not retrieved_chunks:
        return {
            "response": (
                "I could not find relevant support documentation for that question. "
                "Please contact a human support agent."
            ),
            "intent": intent,
            "sources": [],
            "escalated": True,
            "decision": "escalate",
            "decision_reason": "No relevant support documentation was retrieved.",
        }

    decision = decide(query, retrieved_chunks)
    sources = _dedupe_sources(retrieved_chunks)

    if decision.escalated:
        escalation = build_escalation_payload(
            query=query,
            sources=sources,
        )
        return {
            "response": escalation["response"],
            "intent": intent,
            "sources": sources,
            "escalated": True,
            **decision.to_dict(),
            **_escalation_metadata(escalation),
        }

    context = "\n\n".join(
        (
            f"Source: {chunk['source']} "
            f"({chunk.get('source_type', 'Document')} | {chunk.get('department', 'General Support')})\n"
            f"{chunk['text']}"
        )
        for chunk in retrieved_chunks
    )
    prompt = SUPPORT_PROMPT.format(
        context=context,
        question=query,
    )

    try:
        response = generate(prompt)
    except LLMError as exc:
        return {
            "response": f"Language model is unavailable: {exc}",
            "intent": intent,
            "sources": sources,
            "escalated": True,
            "decision": "escalate",
            "decision_reason": "Language model generation failed.",
        }

    return {
        "response": response,
        "intent": intent,
        "sources": sources,
        "escalated": False,
        **decision.to_dict(),
    }


def answer_query(query: str) -> str:
    """
    Compatibility helper for clients that only need the response text.
    """
    return handle_query(query)["response"]


def _dedupe_sources(chunks: list[dict]) -> list[dict]:
    seen = set()
    sources = []
    for chunk in chunks:
        source = chunk.get("source", "unknown")
        if source in seen:
            continue
        seen.add(source)
        sources.append(
            {
                "source": source,
                "document": chunk.get("document"),
                "department": chunk.get("department"),
                "source_type": chunk.get("source_type"),
                "score": chunk.get("score"),
            }
        )
    return sources


def _is_greeting(query: str) -> bool:
    normalized = query.strip().lower().strip("!.?")
    return normalized in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}


def _escalation_metadata(escalation: dict) -> dict:
    """
    Return only the structured escalation fields that should travel with API/UI responses.
    """
    return {
        "case_reference": escalation["case_reference"],
        "escalation_department": escalation["escalation_department"],
        "response_window": escalation["response_window"],
        "contact_channel": escalation["contact_channel"],
        "customer_visible_reason": escalation["customer_visible_reason"],
    }
