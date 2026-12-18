import json
from pathlib import Path

from agent_claim_guard import ToolCall, Verdict, verify
from agent_claim_guard.extract import extract_claims
from agent_claim_guard.models import ClaimKind

EXAMPLES = Path(__file__).parent.parent / "examples"


def load(name):
    return json.loads((EXAMPLES / name).read_text())


# --- the core failure mode ---------------------------------------------------

def test_claimed_action_with_empty_trace_fails():
    report = verify("I've sent the confirmation email.", [])
    assert not report.passed
    assert report.summary["hard_failures"] == 1


def test_claimed_action_with_successful_tool_passes():
    report = verify("I've sent the confirmation email.",
                    [{"name": "send_email", "status": "success"}])
    assert report.passed
    assert report.verdicts[0].matched_tool == "send_email"


def test_claimed_action_with_failed_tool_fails():
    report = verify("I've booked your session.",
                    [{"name": "book_session", "status": "error",
                      "result": {"error": "slot unavailable"}}])
    assert not report.passed
    assert "did not succeed" in report.verdicts[0].reason


def test_unrelated_tool_does_not_evidence_action():
    report = verify("I've refunded your payment.",
                    [{"name": "search_orders", "status": "success"}])
    assert not report.passed


def test_tool_name_variants_match():
    for tool in ["gmail_send", "email_sender", "send_whatsapp_message"]:
        report = verify("I sent it to you.", [{"name": tool}])
        assert report.passed, tool


# --- hedges are not claims ----------------------------------------------------

def test_future_and_conditional_are_not_claims():
    for answer in ["I will send the email shortly.",
                   "I can book that for you.",
                   "Would you like me to cancel the booking?",
                   "Once you confirm, I will charge the card."]:
        claims = [c for c in extract_claims(answer)
                  if c.kind is ClaimKind.ACTION]
        assert claims == [], answer


def test_passive_voice_action_claim():
    report = verify("Your refund has been processed and sent.", [])
    assert not report.passed


# --- numbers ------------------------------------------------------------------

def test_supported_number_in_result():
    report = verify("The fee is 499 rupees.",
                    [{"name": "get_fee", "result": {"amount": 499}}])
    assert report.passed


def test_unsupported_number_flagged():
    report = verify("The fee is 1,499 rupees.",
                    [{"name": "get_fee", "result": {"amount": 499}}])
    assert report.summary["unsupported"] == 1


def test_number_formatting_normalised():
    report = verify("We handled 1,256 conversations.",
                    [{"name": "stats", "result": {"conversations": 1256}}])
    assert report.passed


def test_trivial_numbers_ignored():
    report = verify("Here are 2 options for you.", [])
    assert report.summary["claims"] == 0
    assert report.passed


# --- entities -----------------------------------------------------------------

def test_entity_in_trace_supported():
    report = verify('Your counsellor is "Priya Sharma".',
                    [{"name": "assign", "result": {"counsellor": "Priya Sharma"}}])
    assert all(v.verdict is Verdict.SUPPORTED for v in report.verdicts)


def test_entity_not_in_trace_needs_review_not_fail():
    report = verify('Your counsellor is "Priya Sharma".', [])
    assert report.summary["needs_review"] >= 1
    assert report.summary["hard_failures"] == 0


# --- citations (opt-in) --------------------------------------------------------

def test_citation_check_opt_in():
    answer = "The course fee is 49999 rupees this year."
    assert verify(answer, [{"name": "x", "result": {"fee": 49999}}]).passed
    flagged = verify(answer, [{"name": "x", "result": {"fee": 49999}}],
                     check_citations=True)
    assert flagged.summary["needs_review"] == 1
    cited = verify(answer[:-1] + " [1].", [{"name": "x", "result": {"fee": 49999}}],
                   check_citations=True)
    assert cited.summary["needs_review"] == 0


# --- scoring / report -----------------------------------------------------------

def test_no_claims_scores_one():
    report = verify("Hello! How can I help you today?", [])
    assert report.score == 1.0 and report.passed


def test_report_serialises():
    report = verify("I've sent the email.", [])
    data = report.to_dict()
    assert data["passed"] is False
    assert data["claims"][0]["kind"] == "action"
    json.dumps(data)  # must be JSON-safe


def test_toolcall_objects_accepted():
    report = verify("I've booked it.", [ToolCall(name="book_session")])
    assert report.passed


# --- shipped examples -----------------------------------------------------------

def test_example_ok_passes():
    data = load("trace_ok.json")
    report = verify(data["answer"], data["tool_calls"])
    assert report.passed, report.to_dict()


def test_example_hallucinated_fails():
    data = load("trace_hallucinated.json")
    report = verify(data["answer"], data["tool_calls"])
    assert not report.passed
    # booked (tool errored), sent (no tool), refunded (no tool)
    assert report.summary["hard_failures"] >= 3


# --- negation -------------------------------------------------------------------

def test_negated_actions_are_not_claims():
    for answer in ["I haven't sent the email yet.",
                   "The email was not sent because the server was down.",
                   "Your booking has not been confirmed.",
                   "I was unable to cancel the order.",
                   "I never charged your card."]:
        claims = [c for c in extract_claims(answer)
                  if c.kind is ClaimKind.ACTION]
        assert claims == [], answer
        assert verify(answer, []).summary["hard_failures"] == 0, answer


def test_negation_only_applies_in_its_own_clause():
    answer = "I didn't find that slot, so I booked the next one."
    report = verify(answer, [])
    assert not report.passed
    assert [v.claim.detail for v in report.verdicts] == ["booked"]


def test_negation_far_before_the_verb_does_not_hide_a_claim():
    report = verify("Not a problem at all, the refund was sent to your account.", [])
    assert not report.passed


# --- tool-name matching is whole-word ---------------------------------------------

def test_stem_inside_another_word_does_not_evidence_action():
    cases = [("I've booked your session.", "notebook_lookup"),
             ("I've booked your session.", "bookmark_page"),
             ("I reset your password.", "set_reminder"),
             ("I've sent it.", "resend_queue_status")]
    for answer, tool in cases:
        report = verify(answer, [{"name": tool}])
        assert not report.passed, (answer, tool)


def test_tool_name_word_forms_and_casing_match():
    cases = [("I've booked your session.", "create_booking"),
             ("I've booked your session.", "bookSession"),
             ("I sent the email.", "EmailSender"),
             ("I paid the invoice.", "process-payment"),
             ("I scheduled the call.", "calendar.create_event")]
    for answer, tool in cases:
        report = verify(answer, [{"name": tool}])
        assert report.passed, (answer, tool)
