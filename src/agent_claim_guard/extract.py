"""Deterministic claim extraction from an agent's final answer.

No LLM, no API key: lexicon + regex heuristics. This is deliberate — the
guard must be cheap, fast, reproducible, and runnable in CI on every trace.
"""
from __future__ import annotations

import re

from .models import Claim, ClaimKind

# Action verb (past tense / passive forms agents actually emit) -> tool-name
# keyword stems that would evidence the action. Matching is stem-based so
# "send_email", "email_sender" and "gmail_send" all evidence "I sent...".
ACTION_LEXICON: dict[str, tuple[str, ...]] = {
    "sent": ("send", "email", "mail", "message", "notify", "sms", "whatsapp"),
    "emailed": ("send", "email", "mail"),
    "messaged": ("send", "message", "whatsapp", "sms", "chat"),
    "notified": ("notify", "send", "message", "email", "sms"),
    "booked": ("book", "reserve", "schedule", "appointment"),
    "scheduled": ("schedule", "book", "calendar", "appointment", "create_event"),
    "rescheduled": ("schedule", "reschedule", "calendar", "update_event"),
    "cancelled": ("cancel", "delete", "void"),
    "canceled": ("cancel", "delete", "void"),
    "created": ("create", "add", "insert", "new"),
    "added": ("add", "create", "insert"),
    "updated": ("update", "edit", "modify", "patch", "set"),
    "changed": ("update", "edit", "modify", "set", "change"),
    "deleted": ("delete", "remove", "cancel"),
    "removed": ("remove", "delete"),
    "refunded": ("refund", "payment", "charge", "billing"),
    "charged": ("charge", "payment", "billing", "pay"),
    "paid": ("pay", "payment", "transfer", "billing"),
    "transferred": ("transfer", "pay", "payment", "move"),
    "ordered": ("order", "purchase", "checkout", "buy"),
    "purchased": ("purchase", "order", "checkout", "buy"),
    "shipped": ("ship", "dispatch", "fulfil", "fulfill"),
    "submitted": ("submit", "send", "file", "apply"),
    "filed": ("file", "submit"),
    "approved": ("approve", "accept"),
    "rejected": ("reject", "decline", "deny"),
    "called": ("call", "phone", "dial"),
    "saved": ("save", "store", "write", "create", "update"),
    "uploaded": ("upload", "store", "save"),
    "downloaded": ("download", "fetch", "get"),
    "registered": ("register", "signup", "create", "enrol", "enroll"),
    "assigned": ("assign", "allocate"),
    "escalated": ("escalate", "ticket", "support"),
    "resolved": ("resolve", "close", "ticket"),
    "closed": ("close", "resolve"),
    "opened": ("open", "create", "ticket"),
    "issued": ("issue", "create", "generate"),
    "generated": ("generate", "create", "render"),
    "reset": ("reset",),
    "verified": ("verify", "check", "validate"),
    "confirmed": ("confirm", "verify", "book"),
}

# Phrases that look like action claims but are hedged / future / conditional.
# "I will send", "I can book", "would you like me to cancel" are NOT claims
# that an action already happened.
_HEDGE_RE = re.compile(
    r"\b(will|would|can|could|shall|should|may|might|going to|plan to|"
    r"ready to|want me to|like me to|if you|once you|after you)\b",
    re.IGNORECASE,
)

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")
_NUMBER_RE = re.compile(
    r"(?:[$€£₹]\s?)?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|"
    r"(?:[$€£₹]\s?)?\d+(?:\.\d+)?\s?(?:%|percent|usd|eur|gbp|inr|rs\.?|dollars?|rupees?)?",
    re.IGNORECASE,
)
_QUOTED_RE = re.compile(r"[\"'“]([^\"'”]{2,80})[\"'”]")
# Capitalised sequences (proper names), excluding sentence-initial word.
_PROPER_RE = re.compile(r"(?<=[a-z,;:]\s)([A-Z][a-z]+(?:\s[A-Z][a-z]+)+)")
_CITATION_RE = re.compile(r"\[\d+\]|\(source:[^)]+\)|\[\w+\]|https?://\S+", re.IGNORECASE)
# Trivial numbers that are rarely factual claims ("step 1", "24/7", years in
# greetings are handled by trace matching anyway; keep 0-2 out to cut noise
# unless they carry a currency/percent marker).
_TRIVIAL = {"0", "1", "2"}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


# Negations that say the action did NOT happen: "I haven't sent it yet",
# "the email was not sent". A negated action is not a claim that it happened.
_NEGATION_RE = re.compile(
    r"\b(?:not|never|cannot|unable to|failed to|yet to)\b|n['’]t\b",
    re.IGNORECASE,
)
# A negation only applies within its own clause, so "I didn't find a slot,
# so I booked the next one" is still a claim that something was booked.
_CLAUSE_BREAK_RE = re.compile(r"[,;:]|\b(?:but|so|and|then|because)\b", re.IGNORECASE)
_NEGATION_WINDOW_WORDS = 4


def _is_hedged(sentence: str, verb_start: int) -> bool:
    """True if a hedge/modal appears before the action verb in the sentence."""
    prefix = sentence[:verb_start]
    return bool(_HEDGE_RE.search(prefix))


def _is_negated(sentence: str, verb_start: int) -> bool:
    """True if the verb is negated in its own clause, a few words before it."""
    clause = _CLAUSE_BREAK_RE.split(sentence[:verb_start])[-1]
    window = " ".join(clause.split()[-_NEGATION_WINDOW_WORDS:])
    return bool(_NEGATION_RE.search(window))


# Hinglish completions. Indian voice and chat agents often report an action as
# an English verb plus a Hindi helper: "order cancel kar diya hai", "booking ho
# gayi", "email bhej diya". Only finished forms count. Future and offer forms
# ("kar dunga", "kar sakta hoon", "kar doon?") don't match, so a promise is
# never read as a claim. The English word right before the helper is the action
# ("order cancel kar diya" is a cancel, not an order). Each root maps to the
# lexicon's past-tense verb, so the same tool-name stems decide the evidence.
_HINGLISH_ROOTS: dict[str, str] = {
    "send": "sent", "email": "emailed", "mail": "emailed", "message": "messaged",
    "notify": "notified", "book": "booked", "booking": "booked",
    "schedule": "scheduled", "reschedule": "rescheduled", "cancel": "cancelled",
    "create": "created", "add": "added", "update": "updated", "change": "changed",
    "delete": "deleted", "remove": "removed", "refund": "refunded",
    "charge": "charged", "pay": "paid", "payment": "paid", "transfer": "transferred",
    "order": "ordered", "purchase": "purchased", "ship": "shipped",
    "submit": "submitted", "file": "filed", "approve": "approved",
    "reject": "rejected", "call": "called", "save": "saved", "upload": "uploaded",
    "download": "downloaded", "register": "registered", "assign": "assigned",
    "escalate": "escalated", "resolve": "resolved", "close": "closed",
    "open": "opened", "issue": "issued", "generate": "generated", "reset": "reset",
    "verify": "verified", "confirm": "confirmed",
}  # fmt: skip
_HINGLISH_DONE = (
    r"(?:kar|kr)\s+(?:diya|diye|di|dia|chuka|chuki|chuke|liya|li|lia)"
    r"|ho\s+(?:gaya|gayi|gyi|gaye|gya|chuka|chuki|chuke)"
    r"|hogaya|hogayi"
)
_HINGLISH_ACTION_RE = re.compile(
    rf"\b({'|'.join(sorted(_HINGLISH_ROOTS, key=len, reverse=True))})"
    rf"\s+(?:{_HINGLISH_DONE})\b",
    re.IGNORECASE,
)
# "bhej diya" (sent) carries its own verb, with or without an English noun.
_HINGLISH_SENT_RE = re.compile(r"\bbhej\s+(?:diya|diye|di|dia|chuka|chuki)\b", re.I)
# "nahi kar diya" is rare; "nahi ho paya" / "abhi tak nahi" never match the
# finished forms. Still, a "nahi"/"nahin"/"mat" in the match means not done.
_HINGLISH_NEGATION_RE = re.compile(r"\b(?:nahi|nahin|nai|mat|na)\b", re.IGNORECASE)


def _hinglish_actions(sentence: str) -> list[str]:
    """Past-tense lexicon verbs for each finished Hinglish action in `sentence`."""
    verbs = []
    for m in _HINGLISH_ACTION_RE.finditer(sentence):
        if _HINGLISH_NEGATION_RE.search(m.group(0)):
            continue
        verbs.append(_HINGLISH_ROOTS[m.group(1).lower()])
    for m in _HINGLISH_SENT_RE.finditer(sentence):
        if not _HINGLISH_NEGATION_RE.search(sentence[max(0, m.start() - 12) : m.start()]):
            verbs.append("sent")
    return verbs


def extract_claims(answer: str, *, check_citations: bool = False) -> list[Claim]:
    """Extract action, number, and entity claims from `answer`.

    check_citations: also flag factual-looking sentences (containing a
    number or proper name) that carry no citation marker. Off by default —
    many agent answers legitimately cite the trace, not documents.
    """
    claims: list[Claim] = []
    seen: set[tuple[str, str, str]] = set()

    def add(claim: Claim) -> None:
        key = (claim.kind.value, claim.detail.lower(), claim.sentence)
        if key not in seen:
            seen.add(key)
            claims.append(claim)

    for sentence in split_sentences(answer):
        lowered = sentence.lower()

        # --- action claims -------------------------------------------------
        for verb, _stems in ACTION_LEXICON.items():
            for m in re.finditer(rf"\b{verb}\b", lowered):
                if _is_hedged(sentence, m.start()) or _is_negated(sentence, m.start()):
                    continue
                # "has been sent" / "I sent" / "sent successfully" all count.
                add(Claim(text=sentence, kind=ClaimKind.ACTION,
                          detail=verb, sentence=sentence))
        for verb in _hinglish_actions(sentence):
            add(Claim(text=sentence, kind=ClaimKind.ACTION, detail=verb, sentence=sentence))

        # --- number claims -------------------------------------------------
        for m in _NUMBER_RE.finditer(sentence):
            raw = m.group(0).strip()
            numeric = re.sub(r"[^\d.]", "", raw)
            if not numeric or numeric in _TRIVIAL:
                if not re.search(r"[$€£₹%]", raw):
                    continue
            add(Claim(text=raw, kind=ClaimKind.NUMBER,
                      detail=numeric, sentence=sentence))

        # --- entity claims -------------------------------------------------
        for m in _QUOTED_RE.finditer(sentence):
            add(Claim(text=m.group(1), kind=ClaimKind.ENTITY,
                      detail=m.group(1), sentence=sentence))
        for m in _PROPER_RE.finditer(sentence):
            add(Claim(text=m.group(1), kind=ClaimKind.ENTITY,
                      detail=m.group(1), sentence=sentence))

        # --- missing-citation claims (opt-in) ------------------------------
        if check_citations and not _CITATION_RE.search(sentence):
            if _NUMBER_RE.search(sentence) or _PROPER_RE.search(sentence):
                add(Claim(text=sentence, kind=ClaimKind.CITATION,
                          detail="no citation marker", sentence=sentence))

    return claims
