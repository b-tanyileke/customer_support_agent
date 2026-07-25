"""
Lightweight routing decision layer for support queries.

This module intentionally stays deterministic and easy to inspect. It uses
retrieval confidence plus a few support-risk signals to decide whether the agent
should answer directly or hand the customer to a human.
"""

from dataclasses import dataclass, field
import re


LOW_CONFIDENCE_THRESHOLD = 0.45
NEGATIVE_SIGNAL_THRESHOLD = 0.50
URGENT_SIGNAL_THRESHOLD = 0.50


_NEGATIVE_PATTERNS: list[tuple[str, float]] = [
    (r"\bangry\b", 0.35),
    (r"\bfurious\b", 0.60),
    (r"\bfrustrated\b", 0.30),
    (r"\bunacceptable\b", 0.50),
    (r"\bterrible\b", 0.35),
    (r"\bawful\b", 0.35),
    (r"\bnot happy\b", 0.35),
    (r"\bsick of\b", 0.45),
]

_URGENCY_PATTERNS: list[tuple[str, float]] = [
    (r"\burgent\b", 0.60),
    (r"\basap\b", 0.55),
    (r"\bimmediately\b", 0.50),
    (r"\bright now\b", 0.45),
    (r"\bemergency\b", 0.75),
    (r"\bno service\b", 0.35),
]

_LEGAL_PATTERNS: list[str] = [
    r"\blegal action\b",
    r"\blawyer\b",
    r"\blawsuit\b",
    r"\bsue\b",
    r"\bfraud\b",
    r"\bchargeback\b",
    r"\bunauthorized\b",
    r"\bunauthorised\b",
]

_REPEAT_CONTACT_PATTERNS: list[str] = [
    r"\bthird time\b",
    r"\bmultiple times\b",
    r"\bagain and again\b",
    r"\bkeep contacting\b",
    r"\bcalled before\b",
    r"\bcontacted support\b",
]


@dataclass
class OrchestratorDecision:
    decision: str
    reason: str
    confidence: float
    negative_score: float = 0.0
    urgency_score: float = 0.0
    legal_flag: bool = False
    repeat_contact: bool = False
    risk_signals: list[str] = field(default_factory=list)

    @property
    def escalated(self) -> bool:
        return self.decision == "escalate"

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "decision_reason": self.reason,
            "retrieval_confidence": self.confidence,
            "negative_score": self.negative_score,
            "urgency_score": self.urgency_score,
            "legal_flag": self.legal_flag,
            "repeat_contact": self.repeat_contact,
            "risk_signals": self.risk_signals,
        }


def decide(query: str, retrieved_chunks: list[dict]) -> OrchestratorDecision:
    """
    Decide whether to resolve the query automatically or escalate it.
    """
    confidence = _top_confidence(retrieved_chunks)
    negative_score, negative_signals = _weighted_matches(query, _NEGATIVE_PATTERNS)
    urgency_score, urgency_signals = _weighted_matches(query, _URGENCY_PATTERNS)
    legal_flag, legal_signals = _flag_matches(query, _LEGAL_PATTERNS)
    repeat_contact, repeat_signals = _flag_matches(query, _REPEAT_CONTACT_PATTERNS)
    risk_signals = negative_signals + urgency_signals + legal_signals + repeat_signals

    reasons = []
    if legal_flag:
        reasons.append("legal, fraud, or chargeback language detected")
    if repeat_contact:
        reasons.append("customer indicates repeated support contact")
    if negative_score >= NEGATIVE_SIGNAL_THRESHOLD:
        reasons.append(f"high negative tone score ({negative_score:.2f})")
    if urgency_score >= URGENT_SIGNAL_THRESHOLD:
        reasons.append(f"high urgency score ({urgency_score:.2f})")
    if confidence < LOW_CONFIDENCE_THRESHOLD and (negative_score > 0 or urgency_score > 0):
        reasons.append(f"low retrieval confidence ({confidence:.2f}) with risk signals")

    if reasons:
        return OrchestratorDecision(
            decision="escalate",
            reason="Escalated because " + "; ".join(reasons) + ".",
            confidence=confidence,
            negative_score=negative_score,
            urgency_score=urgency_score,
            legal_flag=legal_flag,
            repeat_contact=repeat_contact,
            risk_signals=risk_signals,
        )

    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return OrchestratorDecision(
            decision="escalate",
            reason=f"Escalated because retrieval confidence is low ({confidence:.2f}).",
            confidence=confidence,
            negative_score=negative_score,
            urgency_score=urgency_score,
            legal_flag=legal_flag,
            repeat_contact=repeat_contact,
            risk_signals=risk_signals,
        )

    return OrchestratorDecision(
        decision="resolve",
        reason=f"Resolved automatically because retrieval confidence is {confidence:.2f} and no high-risk signals were detected.",
        confidence=confidence,
        negative_score=negative_score,
        urgency_score=urgency_score,
        legal_flag=legal_flag,
        repeat_contact=repeat_contact,
        risk_signals=risk_signals,
    )


def _top_confidence(chunks: list[dict]) -> float:
    if not chunks:
        return 0.0
    return max(float(chunk.get("score") or 0.0) for chunk in chunks)


def _weighted_matches(text: str, patterns: list[tuple[str, float]]) -> tuple[float, list[str]]:
    score = 0.0
    signals = []
    for pattern, weight in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            score += weight
            signals.append(_clean_pattern_label(pattern))
    return min(score, 1.0), signals


def _flag_matches(text: str, patterns: list[str]) -> tuple[bool, list[str]]:
    signals = []
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            signals.append(_clean_pattern_label(pattern))
    return bool(signals), signals


def _clean_pattern_label(pattern: str) -> str:
    return (
        pattern.replace(r"\b", "")
        .replace("\\", "")
        .replace("(", "")
        .replace(")", "")
        .strip()
    )
