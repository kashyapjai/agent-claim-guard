"""agent-claim-guard: verify an AI agent's answer against its tool trace.

>>> from agent_claim_guard import verify
>>> report = verify("I've sent the email.", [])
>>> report.passed
False
"""
from .guard import verify
from .models import (Claim, ClaimKind, ClaimVerdict, GuardReport, Severity,
                     ToolCall, Verdict)

__version__ = "0.1.0"
__all__ = ["verify", "ToolCall", "Claim", "ClaimKind", "ClaimVerdict",
           "GuardReport", "Severity", "Verdict", "__version__"]
