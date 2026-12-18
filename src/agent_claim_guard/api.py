"""FastAPI service: POST /verify, GET /health.

Run: uvicorn agent_claim_guard.api:app --port 8000
Requires the [api] extra: pip install "agent-claim-guard[api]"
"""
from __future__ import annotations

from typing import Any

try:
    from fastapi import FastAPI
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        'FastAPI service needs the api extra: '
        'pip install "agent-claim-guard[api]"') from exc

from .guard import verify

app = FastAPI(title="agent-claim-guard",
              description="Verify an AI agent's answer against its tool-call trace.",
              version="0.1.0")


class ToolCallIn(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    status: str = "success"


class VerifyIn(BaseModel):
    answer: str
    tool_calls: list[ToolCallIn] = Field(default_factory=list)
    check_citations: bool = False
    pass_threshold: float = 0.8


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/verify")
def verify_endpoint(payload: VerifyIn) -> dict[str, Any]:
    report = verify(
        payload.answer,
        [c.model_dump() for c in payload.tool_calls],
        check_citations=payload.check_citations,
        pass_threshold=payload.pass_threshold,
    )
    return report.to_dict()
