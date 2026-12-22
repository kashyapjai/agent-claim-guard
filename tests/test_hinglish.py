import pytest

from agent_claim_guard import verify
from agent_claim_guard.extract import extract_claims
from agent_claim_guard.models import ClaimKind


def actions(text: str) -> list[str]:
    return [c.detail for c in extract_claims(text) if c.kind is ClaimKind.ACTION]


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Maine aapka order cancel kar diya hai.", ["cancelled"]),
        ("Booking ho gayi hai, details SMS par bhej di.", ["booked", "sent"]),
        ("Payment ho gaya, receipt email kar di hai.", ["paid", "emailed"]),
        ("Aapka appointment schedule kar diya hai kal 4 baje.", ["scheduled"]),
        ("Ticket escalate kr diya hai.", ["escalated"]),
        ("Aapka refund process hogaya, refund kar diya.", ["refunded"]),
        ("Password reset ho chuka hai.", ["reset"]),
    ],
)
def test_finished_hinglish_actions_are_claims(answer: str, expected: list[str]) -> None:
    assert actions(answer) == expected


@pytest.mark.parametrize(
    "answer",
    [
        "Main abhi cancel kar dunga.",  # future
        "Kya main booking kar doon?",  # offer
        "Main cancel kar sakta hoon.",  # ability
        "Refund nahi ho paya.",  # failed
        "Email abhi tak nahi bheja.",  # not yet
        "Maine aapko mail nahi bhej diya.",  # negated
        "Cancel mat kar diya karo.",  # told not to
    ],
)
def test_promises_and_negations_are_not_claims(answer: str) -> None:
    assert actions(answer) == []


def test_hinglish_claim_without_a_tool_call_fails() -> None:
    report = verify("Maine aapka order cancel kar diya hai.", [])
    assert not report.passed
    assert report.summary["hard_failures"] == 1


def test_hinglish_claim_with_the_tool_call_passes() -> None:
    trace = [{"name": "cancel_order", "status": "success"}]
    report = verify("Maine aapka order cancel kar diya hai.", trace)
    assert report.passed
    assert report.verdicts[0].matched_tool == "cancel_order"


def test_english_answers_are_unchanged() -> None:
    assert actions("I cancelled your order and emailed the receipt.") == ["emailed", "cancelled"]
