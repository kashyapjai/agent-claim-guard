"""Optional LLM judge (Gemini) for claims the deterministic core flags.

The deterministic core is the product: free, reproducible, CI-friendly.
This module is an optional second opinion for NEEDS_REVIEW claims, enabled
only when GEMINI_API_KEY is set. It uses the stdlib HTTP client so the
core package keeps zero required dependencies.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

_API = ("https://generativelanguage.googleapis.com/v1beta/models/"
        "{model}:generateContent")
_DEFAULT_MODEL = "gemini-2.5-flash"


class JudgeUnavailable(RuntimeError):
    pass


def judge_claim(claim_text: str, trace_summary: str, *,
                api_key: str | None = None,
                model: str = _DEFAULT_MODEL,
                timeout: float = 30.0) -> dict[str, Any]:
    """Ask Gemini whether `claim_text` is supported by the trace summary.

    Returns {"supported": bool, "reason": str}. Raises JudgeUnavailable
    when no API key is configured.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise JudgeUnavailable(
            "GEMINI_API_KEY is not set; the deterministic core does not "
            "need it, the optional judge does.")
    prompt = (
        "You are verifying one claim from an AI agent's answer against the "
        "tool calls it actually made.\n\n"
        f"Claim: {claim_text}\n\nTool trace:\n{trace_summary}\n\n"
        'Reply with JSON only: {"supported": true|false, "reason": "..."}'
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json",
                             "temperature": 0},
    }).encode()
    req = urllib.request.Request(
        _API.format(model=model), data=body, method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        payload = json.loads(resp.read())
    text = payload["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)
