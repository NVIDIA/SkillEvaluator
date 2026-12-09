# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 -- Harbor runs these standalone programs by file path.

"""Deterministic verifier for the support-window evaluation. It only reads the final answer."""

import json
import os
from pathlib import Path

# Hand-checked answers are independent of both member skill implementations.
ANSWERS = {
    "overnight": ("T-101", "2026-02-02T07:50Z", "2026-02-02T08:15Z", 25, 5, "within"),
    "offset-handoff": ("T-102", "2026-05-03T03:25Z", "2026-05-03T04:55Z", 90, 0, "at_limit"),
    "overlapping-pauses": ("T-103", "2026-09-30T23:35Z", "2026-10-01T00:40Z", 30, 0, "at_limit"),
    "fall-back": ("T-104", "2026-11-01T05:40Z", "2026-11-01T09:45Z", 241, -1, "breached"),
    "boundary-clipping": ("T-105", "2026-12-31T23:10Z", "2027-01-01T01:10Z", 75, 15, "within"),
}
FIELDS = ("ticket", "opened_utc", "resolved_utc", "active_minutes", "margin_minutes", "status")


def grade(entry, output):
    target = dict(zip(FIELDS, ANSWERS[entry["id"]], strict=True))
    try:
        candidate = json.loads(output.read_text())
    except (OSError, ValueError, UnicodeError):
        candidate = {}
    if not isinstance(candidate, dict):
        candidate = {}
    matches = {
        key: type(candidate.get(key)) is type(value) and candidate.get(key) == value for key, value in target.items()
    }
    exact = float(all(matches.values()))
    return {
        "overall": exact,
        "custom_metrics": {
            "artifact_accuracy": sum(matches.values()) / len(matches),
            "utc_conversion": float(matches["opened_utc"] and matches["resolved_utc"]),
            "elapsed_accounting": float(matches["active_minutes"]),
            "sla_decision": float(matches["margin_minutes"] and matches["status"]),
        },
    }


if __name__ == "__main__":
    entry = json.loads((Path(__file__).parent / "entry.json").read_text())
    reward = grade(entry, Path("/workspace/output/decision.json"))
    path = Path(os.environ.get("HARBOR_REWARD_JSON", "/logs/verifier/reward.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reward))
