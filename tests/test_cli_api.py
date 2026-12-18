import json
from pathlib import Path

import pytest

from agent_claim_guard.cli import main
from agent_claim_guard.judge import JudgeUnavailable, judge_claim

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_cli_ok_exit_zero(capsys):
    assert main(["check", str(EXAMPLES / "trace_ok.json")]) == 0
    assert "PASS" in capsys.readouterr().out


def test_cli_hallucinated_exit_one(capsys):
    assert main(["check", str(EXAMPLES / "trace_hallucinated.json")]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_json_output(capsys):
    main(["check", str(EXAMPLES / "trace_ok.json"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] is True and "claims" in data


def test_cli_missing_file_exit_two():
    assert main(["check", "does-not-exist.json"]) == 2


def test_judge_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(JudgeUnavailable):
        judge_claim("I sent it", "no tools")


def test_api_verify_and_health():
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from agent_claim_guard.api import app

    client = fastapi_testclient.TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}

    bad = client.post("/verify", json={
        "answer": "I've refunded 1499 rupees.", "tool_calls": []})
    assert bad.status_code == 200
    assert bad.json()["passed"] is False

    good = client.post("/verify", json={
        "answer": "I've sent the email.",
        "tool_calls": [{"name": "send_email", "status": "success"}]})
    assert good.json()["passed"] is True
