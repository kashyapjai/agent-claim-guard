"""Match extracted claims against the tool-call trace."""
from __future__ import annotations

import json
import re
from typing import Any

from .extract import ACTION_LEXICON
from .models import Claim, ClaimKind, ClaimVerdict, Severity, ToolCall, Verdict


def _flatten(value: Any) -> str:
    """All scalar values in arguments/result as one searchable string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


def trace_corpus(trace: list[ToolCall]) -> str:
    """Lowercased text of every argument and result in the trace."""
    parts: list[str] = []
    for call in trace:
        parts.append(_flatten(call.arguments))
        parts.append(_flatten(call.result))
    return "\n".join(parts).lower()


def _numbers_in(text: str) -> set[str]:
    """Normalised numeric strings: '1,256' -> '1256', '40.00' -> '40'."""
    out: set[str] = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        norm = raw.replace(",", "")
        if "." in norm:
            norm = norm.rstrip("0").rstrip(".")
        out.add(norm)
        # Also accept the raw integer part (40.5 in trace supports "40"? No —
        # keep exact; only trailing-zero normalisation above.)
    return out


# Endings a tool-name word may add to a stem: "send" matches "sender" and
# "sends", "book" matches "booking", "pay" matches "payment". Anything else
# does not match, so "book" never matches "notebook" or "bookmark".
_STEM_SUFFIXES = ("", "s", "es", "ed", "d", "er", "ers", "ing", "ings",
                  "ment", "ments", "ion", "ions", "al")


def _name_tokens(tool_name: str) -> list[str]:
    """Split a tool name into lowercase words: snake_case, kebab-case, camelCase."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", tool_name)
    return [tok for tok in re.split(r"[^a-z]+", spaced.lower()) if tok]


def _token_matches_stem(token: str, stem: str) -> bool:
    return any(token == stem + suffix for suffix in _STEM_SUFFIXES)


def _tool_matches_action(tool_name: str, verb: str) -> bool:
    """True if a whole word of the tool name evidences the claimed verb.

    Multi-word stems ("create_event") must appear as consecutive words.
    """
    tokens = _name_tokens(tool_name)
    for stem in ACTION_LEXICON.get(verb, ()):
        parts = _name_tokens(stem)
        n = len(parts)
        for i in range(len(tokens) - n + 1):
            window = tokens[i:i + n]
            if window[:-1] == parts[:-1] and _token_matches_stem(window[-1], parts[-1]):
                return True
    return False


def match_claim(claim: Claim, trace: list[ToolCall], corpus: str,
                corpus_numbers: set[str]) -> ClaimVerdict:
    if claim.kind is ClaimKind.ACTION:
        candidates = [c for c in trace if _tool_matches_action(c.name, claim.detail)]
        succeeded = [c for c in candidates if c.succeeded]
        if succeeded:
            return ClaimVerdict(
                claim, Verdict.SUPPORTED, Severity.HIGH,
                f"Tool '{succeeded[0].name}' succeeded and evidences '{claim.detail}'.",
                matched_tool=succeeded[0].name)
        if candidates:
            return ClaimVerdict(
                claim, Verdict.UNSUPPORTED, Severity.HIGH,
                f"Answer claims '{claim.detail}' but matching tool "
                f"'{candidates[0].name}' did not succeed "
                f"(status: {candidates[0].status}).",
                matched_tool=candidates[0].name)
        return ClaimVerdict(
            claim, Verdict.UNSUPPORTED, Severity.HIGH,
            f"Answer claims '{claim.detail}' but no tool in the trace "
            f"performs that action.")

    if claim.kind is ClaimKind.NUMBER:
        norm = claim.detail
        if "." in norm:
            norm = norm.rstrip("0").rstrip(".")
        if norm in corpus_numbers:
            return ClaimVerdict(
                claim, Verdict.SUPPORTED, Severity.MEDIUM,
                f"Number {claim.text} appears in tool arguments/results.")
        return ClaimVerdict(
            claim, Verdict.UNSUPPORTED, Severity.MEDIUM,
            f"Number {claim.text} does not appear anywhere in the trace.")

    if claim.kind is ClaimKind.ENTITY:
        if claim.detail.lower() in corpus:
            return ClaimVerdict(
                claim, Verdict.SUPPORTED, Severity.MEDIUM,
                f"'{claim.detail}' appears in tool arguments/results.")
        return ClaimVerdict(
            claim, Verdict.NEEDS_REVIEW, Severity.MEDIUM,
            f"'{claim.detail}' does not appear in the trace; it may come "
            f"from the conversation or system prompt — review manually.")

    # CITATION
    return ClaimVerdict(
        claim, Verdict.NEEDS_REVIEW, Severity.LOW,
        "Factual-looking sentence with no citation marker.")
