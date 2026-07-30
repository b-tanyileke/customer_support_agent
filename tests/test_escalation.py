"""
Tests for structured escalation payload generation.

The escalation helper is deterministic except for the timestamp section of the
case reference, so tests assert the stable shape rather than one exact ID.
"""

import re

from agent.escalation import (
    DEFAULT_CONTACT_CHANNEL,
    DEFAULT_CUSTOMER_MESSAGE,
    DEFAULT_DEPARTMENT,
    DEFAULT_RESPONSE_WINDOW,
    build_escalation_payload,
)


def test_escalation_payload_uses_top_source_department():
    """
    The escalation department should come from the highest-ranked source metadata.
    """
    payload = build_escalation_payload(
        query="I am furious about this duplicate charge.",
        sources=[
            {
                "source": "billing_policy.txt",
                "department": "Billing & Payments",
                "score": 0.91,
            }
        ],
    )

    assert payload["escalation_department"] == "Billing & Payments"
    assert payload["response_window"] == DEFAULT_RESPONSE_WINDOW
    assert payload["contact_channel"] == DEFAULT_CONTACT_CHANNEL
    assert payload["customer_visible_reason"] == DEFAULT_CUSTOMER_MESSAGE
    assert "Billing & Payments team" in payload["response"]


def test_escalation_payload_falls_back_to_default_department():
    """
    Missing source metadata should still produce a clear customer support handoff.
    """
    payload = build_escalation_payload(
        query="I need help with an unusual account issue.",
        sources=[],
    )

    assert payload["escalation_department"] == DEFAULT_DEPARTMENT
    assert f"our {DEFAULT_DEPARTMENT} team" in payload["response"]


def test_case_reference_has_expected_format():
    """
    Case references should be compact, non-secret, and easy for a customer to quote.
    """
    payload = build_escalation_payload(
        query="This looks like fraud.",
        sources=[],
    )

    assert re.fullmatch(r"ESC-\d{6}-[A-F0-9]{4}", payload["case_reference"])
    assert payload["case_reference"] in payload["response"]


def test_escalation_response_includes_operational_details():
    """
    The customer-facing response should include the fixed handoff facts.
    """
    payload = build_escalation_payload(
        query="This is urgent.",
        sources=[{"department": "Technical Support"}],
    )
    response = payload["response"]

    assert "Case reference:" in response
    assert f"Expected response time: **{DEFAULT_RESPONSE_WINDOW}**" in response
    assert f"Follow-up channel: **{DEFAULT_CONTACT_CHANNEL}**" in response
    assert "Please keep the case reference" in response
