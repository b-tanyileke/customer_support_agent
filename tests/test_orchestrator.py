"""
Tests for the deterministic orchestrator-lite decision layer.

These tests avoid LLM and FAISS dependencies by passing simple retrieved-chunk
dictionaries directly into the decision function.
"""

from agent.orchestrator import decide


def test_resolves_high_confidence_query_without_risk_signals():
    """
    A normal support query with a strong retrieval match should be answered automatically.
    """
    decision = decide("What is the late payment fee?", [{"score": 0.82}])

    assert decision.decision == "resolve"
    assert decision.escalated is False
    assert decision.confidence == 0.82
    assert decision.risk_signals == []
    assert "Resolved automatically" in decision.reason


def test_escalates_low_confidence_query():
    """
    A weak retrieval match should escalate because the agent cannot answer confidently.
    """
    decision = decide("Can you help with something unusual?", [{"score": 0.22}])

    assert decision.decision == "escalate"
    assert decision.escalated is True
    assert decision.confidence == 0.22
    assert "retrieval confidence is low" in decision.reason


def test_escalates_legal_or_fraud_language_even_with_good_retrieval():
    """
    Legal and fraud-related wording should trigger escalation even when retrieval is strong.
    """
    decision = decide(
        "This looks like fraud and I may take legal action.",
        [{"score": 0.91}],
    )

    assert decision.decision == "escalate"
    assert decision.legal_flag is True
    assert "fraud" in decision.risk_signals
    assert "legal action" in decision.risk_signals
    assert "legal, fraud, or chargeback language detected" in decision.reason


def test_escalates_high_urgency_language():
    """
    Strong urgency language should route the case to a human review path.
    """
    decision = decide("This is urgent and needs fixing immediately.", [{"score": 0.88}])

    assert decision.decision == "escalate"
    assert decision.urgency_score >= 0.5
    assert "urgent" in decision.risk_signals
    assert "immediately" in decision.risk_signals
    assert "high urgency score" in decision.reason


def test_escalates_repeat_contact_language():
    """
    Repeated failed contact attempts are a useful signal that a human should review the case.
    """
    decision = decide(
        "I contacted support multiple times and this still is not fixed.",
        [{"score": 0.86}],
    )

    assert decision.decision == "escalate"
    assert decision.repeat_contact is True
    assert "multiple times" in decision.risk_signals
    assert "repeated support contact" in decision.reason


def test_decision_to_dict_uses_api_field_names():
    """
    The response dictionary should expose stable field names for the API and UI.
    """
    decision = decide("What is the late payment fee?", [{"score": 0.82}])
    data = decision.to_dict()

    assert data["decision"] == "resolve"
    assert data["decision_reason"] == decision.reason
    assert data["retrieval_confidence"] == 0.82
    assert data["risk_signals"] == []
