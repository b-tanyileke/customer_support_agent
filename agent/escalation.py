"""
Deterministic escalation response helpers.

The support agent should not rely on the LLM to invent operational facts such as
case IDs, response windows, or contact channels. This module keeps those details
in code so escalation messages stay consistent and auditable.
"""

from __future__ import annotations

import hashlib
import time


DEFAULT_DEPARTMENT = "Customer Support"
DEFAULT_RESPONSE_WINDOW = "2-4 business hours"
DEFAULT_CONTACT_CHANNEL = "the email address or phone number registered to your account"
DEFAULT_CUSTOMER_MESSAGE = "This request needs human review before a final answer is provided."


def build_escalation_payload(
    query: str,
    sources: list[dict],
) -> dict:
    """
    Build a customer-facing escalation response plus structured metadata.

    Parameters
    ----------
    query:
        Original customer message. It is used only to create a short, non-secret
        case reference.
    reason:
        Internal routing reason from the orchestrator-lite decision.
    sources:
        Retrieved source metadata. The top source is used to infer the most
        relevant department.

    Returns
    -------
    dict
        Contains the final message and metadata that the API/UI can display.
    """
    department = _best_department(sources)
    case_reference = _case_reference(query)

    return {
        "response": _format_escalation_message(
            department=department,
            case_reference=case_reference,
            response_window=DEFAULT_RESPONSE_WINDOW,
            contact_channel=DEFAULT_CONTACT_CHANNEL,
        ),
        "case_reference": case_reference,
        "escalation_department": department,
        "response_window": DEFAULT_RESPONSE_WINDOW,
        "contact_channel": DEFAULT_CONTACT_CHANNEL,
        "customer_visible_reason": DEFAULT_CUSTOMER_MESSAGE,
    }


def _format_escalation_message(
    department: str,
    case_reference: str,
    response_window: str,
    contact_channel: str,
) -> str:
    """
    Format the escalation message shown to the customer.

    The wording intentionally avoids exposing raw risk labels such as "legal" or
    "negative tone" while still explaining that the issue needs human review.
    """
    return (
        "Sorry, I can't answer this question confidently, so I have routed your "
        f"case to our {department} team for human review.\n\n"
        f"Case reference: **{case_reference}**\n"
        f"Expected response time: **{response_window}**\n"
        f"Follow-up channel: **{contact_channel}**\n\n"
        "Please keep the case reference available if you contact support again."
    )


def _case_reference(query: str) -> str:
    """
    Create a compact case reference without storing customer data.

    The timestamp keeps references changing over time; the query hash lowers the
    chance of two cases created in the same second looking identical.
    """
    timestamp_part = int(time.time()) % 1_000_000
    query_part = hashlib.sha1(query.encode("utf-8")).hexdigest()[:4].upper()
    return f"ESC-{timestamp_part:06d}-{query_part}"


def _best_department(sources: list[dict]) -> str:
    """
    Pick the department from the highest-ranked retrieved source.
    """
    if not sources:
        return DEFAULT_DEPARTMENT
    return sources[0].get("department") or DEFAULT_DEPARTMENT
