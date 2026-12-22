# agent-claim-guard

**Verify an AI agent's final answer against its tool-call trace — before the user sees it.**

Agents lie about actions. Not maliciously: a model with 74 tools will
occasionally say *"I've booked your session and sent the confirmation"* when
the booking tool errored and no email tool ran at all. I hit exactly this in
production building a WhatsApp assistant at Guidix.ai, and the fix that
worked was not a bigger model or a sterner prompt — it was a deterministic
check of the final answer against the trace, run on every reply.

`agent-claim-guard` is that check, as a small open-source library:

- **Action claims** — "I sent / booked / refunded / cancelled…" must be
  evidenced by a *successful* matching tool call. A failed tool or no tool
  at all is a hard failure.
- **Number claims** — amounts, counts, and percentages in the answer must
  appear in tool arguments or results. Invented prices get flagged.
- **Entity claims** — quoted strings and proper names absent from the trace
  are marked `needs_review` (they may legitimately come from conversation
  context).
- **Citations (opt-in)** — factual-looking sentences with no citation marker.

The core is **deterministic**: lexicon + regex heuristics, zero required
dependencies, no API key, reproducible in CI. An optional Gemini judge can
give a second opinion on flagged claims when `GEMINI_API_KEY` is set.

## Quickstart

```bash
pip install git+https://github.com/kashyapjai/agent-claim-guard          # core, zero dependencies
pip install "agent-claim-guard[api] @ git+https://github.com/kashyapjai/agent-claim-guard"   # + FastAPI service
```

```python
from agent_claim_guard import verify

report = verify(
    answer="Done! I've booked your session and refunded 1,499 rupees.",
    trace=[
        {"name": "book_session", "status": "error",
         "result": {"error": "slot unavailable"}},
    ],
)

report.passed          # False — hard failure
report.score           # weighted 0.0–1.0
for v in report.verdicts:
    print(v.verdict, v.reason)
# unsupported  Answer claims 'booked' but matching tool 'book_session'
#              did not succeed (status: error).
# unsupported  Answer claims 'refunded' but no tool in the trace
#              performs that action.
# unsupported  Number 1,499 does not appear anywhere in the trace.
```

In production you wire it as a gate: if `report.passed` is False, don't send
the answer — retry, fall back to a safe template, or escalate to a human.

### CLI (CI-friendly exit codes)

```bash
agent-claim-guard check examples/trace_hallucinated.json
# [FAIL] (action/high) Answer claims 'booked' but matching tool ...
# Score: 0.00 ... => FAIL        (exit code 1)

agent-claim-guard check examples/trace_ok.json --json
```

Input format: `{"answer": "...", "tool_calls": [{"name", "arguments",
"result", "status"}]}` — see [`examples/`](examples/).

### FastAPI service

```bash
uvicorn agent_claim_guard.api:app --port 8000
curl -X POST localhost:8000/verify -H 'content-type: application/json' -d '{
  "answer": "I'\''ve sent the email.",
  "tool_calls": [{"name": "send_email", "status": "success"}]
}'
```

## How it works

```mermaid
flowchart LR
    A[Agent final answer] --> B[Claim extraction<br/>action verbs · numbers · entities]
    T[Tool-call trace<br/>name · arguments · result · status] --> C[Trace corpus<br/>all args + results]
    B --> D{Match each claim}
    C --> D
    D -->|action + successful tool| S[supported]
    D -->|action, tool failed/absent| U[unsupported · HIGH<br/>hard failure]
    D -->|number not in trace| U2[unsupported · MEDIUM]
    D -->|entity not in trace| R[needs_review]
    S & U & U2 & R --> E[Weighted score + verdict report]
    E -->|passed| F[Send answer]
    E -->|failed| G[Retry / safe fallback / human]
```

Design choices worth noting:

- **Hedges are not claims.** "I will send…", "I can book…", "Would you like
  me to cancel?" extract no action claim. Only past-tense/passive assertions
  ("I sent", "has been booked") count.
- **A failed tool is worse than no tool.** If the booking tool errored and
  the answer still says "booked", that's the exact production bug this
  exists to catch, and the report says so explicitly.
- **Hard-fail semantics.** Any unsupported HIGH-severity (action) claim fails
  the report regardless of score. A mostly-good answer that invents one
  refund is not mostly good.
- **Tool-name matching is stem-based**, so `send_email`, `gmail_send`, and
  `email_sender` all evidence "I sent…". The lexicon in
  [`extract.py`](src/agent_claim_guard/extract.py) is plain data — extend it
  for your tool names.

## Optional Gemini judge

For `needs_review` claims where heuristics can't decide, an LLM second
opinion is available (never required):

```python
from agent_claim_guard.judge import judge_claim
judge_claim("Your counsellor is Priya Sharma", trace_summary="...")
# {"supported": false, "reason": "..."}   # needs GEMINI_API_KEY
```

## Limitations (honest list)

- **English and Hinglish only**, and action detection is a verb lexicon — novel phrasings
  ("all sorted on my end!") will be missed. This is a safety net, not a
  proof of truthfulness.
- **Numbers must match the trace literally** (after comma/decimal
  normalisation). "About fifteen hundred" or a correctly computed total that
  no tool returned will be flagged. If your agent does arithmetic, return
  the result from a tool or expect `unsupported` number flags.
- **Entities are review-only** by design: names from the system prompt or
  earlier conversation aren't in the trace, so absence isn't proof of
  invention.
- **It verifies grounding, not correctness.** If a tool returned wrong data
  and the answer faithfully repeats it, the claim is `supported`. Garbage
  trace, garbage verdict.
- No semantic entailment: "the email is on its way" contains no lexicon verb
  and won't be checked. Pair with an LLM judge if you need that layer.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).

Built by [Jai Kashyap](https://github.com/kashyapjai), from a guardrail that
runs in production on agent systems at Guidix.ai / CareerGuide.com.
