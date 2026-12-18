"""The guard: verify an agent answer against its tool-call trace.

Origin: in production at Guidix.ai, a WhatsApp assistant with 74 tools would
occasionally tell a student "I've booked your session" when no booking tool
had run. The fix was a deterministic check of the final answer against the
trace before sending. This library is that check, generalised.
"""
from __future__ import annotations

from typing import Any

from .extract import extract_claims
from .matching import _numbers_in, match_claim, trace_corpus
from .models import ClaimVerdict, GuardReport, Severity, ToolCall, Verdict

_SEVERITY_WEIGHT = {Severity.HIGH: 3.0, Severity.MEDIUM: 1.0, Severity.LOW: 0.25}
_VERDICT_CREDIT = {Verdict.SUPPORTED: 1.0, Verdict.NEEDS_REVIEW: 0.5,
                   Verdict.UNSUPPORTED: 0.0}


def verify(answer: str,
           trace: list[ToolCall] | list[dict[str, Any]],
           *,
           check_citations: bool = False,
           pass_threshold: float = 0.8) -> GuardReport:
    """Verify `answer` against `trace`.

    Returns a GuardReport with per-claim verdicts and a weighted score.
    `passed` is False if any HIGH-severity claim is unsupported (an action
    no successful tool performed), regardless of score — that failure mode
    is never acceptable to ship silently.
    """
    calls = [c if isinstance(c, ToolCall) else ToolCall.from_dict(c)
             for c in trace]
    corpus = trace_corpus(calls)
    corpus_numbers = _numbers_in(corpus)

    verdicts: list[ClaimVerdict] = [
        match_claim(claim, calls, corpus, corpus_numbers)
        for claim in extract_claims(answer, check_citations=check_citations)
    ]

    if verdicts:
        total_weight = sum(_SEVERITY_WEIGHT[v.severity] for v in verdicts)
        earned = sum(_SEVERITY_WEIGHT[v.severity] * _VERDICT_CREDIT[v.verdict]
                     for v in verdicts)
        score = earned / total_weight
    else:
        score = 1.0

    hard_fail = any(v.severity is Severity.HIGH
                    and v.verdict is Verdict.UNSUPPORTED for v in verdicts)
    passed = (not hard_fail) and score >= pass_threshold

    summary = {
        "claims": len(verdicts),
        "supported": sum(v.verdict is Verdict.SUPPORTED for v in verdicts),
        "unsupported": sum(v.verdict is Verdict.UNSUPPORTED for v in verdicts),
        "needs_review": sum(v.verdict is Verdict.NEEDS_REVIEW for v in verdicts),
        "hard_failures": sum(
            v.severity is Severity.HIGH and v.verdict is Verdict.UNSUPPORTED
            for v in verdicts),
    }
    return GuardReport(answer=answer, verdicts=verdicts, score=score,
                       passed=passed, summary=summary)
