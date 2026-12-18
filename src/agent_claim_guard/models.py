"""Data models for agent-claim-guard. Core has zero third-party dependencies."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class ClaimKind(str, Enum):
    ACTION = "action"          # "I sent the email", "Your refund was processed"
    NUMBER = "number"          # amounts, counts, percentages, dates-as-numbers
    ENTITY = "entity"          # quoted strings / proper-name sequences
    CITATION = "citation"      # factual sentence with no citation marker


class Verdict(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    NEEDS_REVIEW = "needs_review"


class Severity(str, Enum):
    HIGH = "high"      # claimed action no successful tool performed
    MEDIUM = "medium"  # unsupported number / entity
    LOW = "low"        # missing citation


@dataclass
class ToolCall:
    """One tool invocation from an agent trace."""
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    status: str = "success"  # success | error | timeout | ...

    @property
    def succeeded(self) -> bool:
        return self.status.lower() in {"success", "ok", "completed", "succeeded"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            name=str(data.get("name", "")),
            arguments=data.get("arguments") or {},
            result=data.get("result"),
            status=str(data.get("status", "success")),
        )


@dataclass
class Claim:
    text: str
    kind: ClaimKind
    detail: str = ""           # e.g. the verb, number, or entity found
    sentence: str = ""


@dataclass
class ClaimVerdict:
    claim: Claim
    verdict: Verdict
    severity: Severity
    reason: str
    matched_tool: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.claim.text,
            "kind": self.claim.kind.value,
            "detail": self.claim.detail,
            "sentence": self.claim.sentence,
            "verdict": self.verdict.value,
            "severity": self.severity.value,
            "reason": self.reason,
            "matched_tool": self.matched_tool,
        }


@dataclass
class GuardReport:
    answer: str
    verdicts: list[ClaimVerdict]
    score: float               # 0.0-1.0, weighted fraction supported
    passed: bool
    summary: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "score": round(self.score, 4),
            "passed": self.passed,
            "summary": self.summary,
            "claims": [v.to_dict() for v in self.verdicts],
        }
