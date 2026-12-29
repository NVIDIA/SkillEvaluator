# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 -- Harbor runs this grader as a standalone Python script.
"""Compare the saved audit with the verifier's expected JSON object."""

import json
import os
import sys
from pathlib import Path


def unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate field")
    return dict(pairs)


def main():
    entry = Path(os.environ.get("HARBOR_ENTRY_JSON", "/tests/entry.json"))
    reward = Path(os.environ.get("HARBOR_REWARD_JSON", "/logs/verifier/reward.json"))
    text = Path(os.environ.get("HARBOR_REWARD_TXT", "/logs/verifier/reward.txt"))
    report = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/audit.json")
    expected = json.loads(
        json.loads(entry.read_text(encoding="utf-8"))["expected_output"], object_pairs_hook=unique_fields
    )
    try:
        actual = json.loads(report.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
        score = float(actual == expected)
    except (OSError, ValueError, RecursionError):
        score = 0.0
    reward.write_text(json.dumps({"overall": score}), encoding="utf-8")
    text.write_text(str(score), encoding="utf-8")


if __name__ == "__main__":
    main()
