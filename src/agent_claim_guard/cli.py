"""CLI: agent-claim-guard check trace.json [--json] [--citations]

Input JSON: {"answer": "...", "tool_calls": [{"name": ..., "arguments": {},
"result": ..., "status": "success"}]}
Exit code 0 = passed, 1 = failed, 2 = usage/IO error. CI-friendly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .guard import verify
from .models import Verdict

_ICON = {Verdict.SUPPORTED: "OK  ", Verdict.UNSUPPORTED: "FAIL",
         Verdict.NEEDS_REVIEW: "WARN"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-claim-guard")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Verify an answer against a trace file")
    check.add_argument("file", help="JSON file with answer + tool_calls")
    check.add_argument("--json", action="store_true", help="Emit JSON report")
    check.add_argument("--citations", action="store_true",
                       help="Also flag factual sentences without citations")
    check.add_argument("--threshold", type=float, default=0.8,
                       help="Minimum score to pass (default 0.8)")
    args = parser.parse_args(argv)

    try:
        data = json.loads(Path(args.file).read_text())
        answer = data["answer"]
        trace = data.get("tool_calls", [])
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        print(f"error: cannot read trace file: {exc}", file=sys.stderr)
        return 2

    report = verify(answer, trace, check_citations=args.citations,
                    pass_threshold=args.threshold)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for v in report.verdicts:
            print(f"[{_ICON[v.verdict]}] ({v.claim.kind.value}/{v.severity.value}) "
                  f"{v.reason}")
        s = report.summary
        print(f"\nScore: {report.score:.2f}  "
              f"claims={s['claims']} supported={s['supported']} "
              f"unsupported={s['unsupported']} review={s['needs_review']}  "
              f"=> {'PASS' if report.passed else 'FAIL'}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
