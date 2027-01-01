#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Grade the saved retention report with local, deterministic checks."""

import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path


def unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key")
    return value


def load(text):
    return json.loads(text, parse_float=Decimal, object_pairs_hook=unique_object)


def number(value):
    is_number = isinstance(value, (int, Decimal)) and not isinstance(value, bool)
    return Decimal(value) if is_number else None


def rate(value):
    """Return a percentage to one decimal place, "not assessed", or None."""
    try:
        if isinstance(value, str):
            text = value.strip()
            if re.sub(r"[\s_-]+", " ", text).lower() == "not assessed":
                return "not assessed"
            value = Decimal(text.removesuffix("%").strip())
        else:
            value = number(value)
        return None if value is None else value.quantize(Decimal("0.1"), ROUND_HALF_UP)
    except InvalidOperation:
        return None


def read_report(path):
    """Return the agent's saved value, or None when it is missing or malformed."""
    try:
        return load(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, InvalidOperation, RecursionError):
        return None


def main():
    report = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/retention.json")
    entry = Path(os.environ.get("HARBOR_ENTRY_JSON", "/tests/entry.json"))
    reward_json = Path(os.environ.get("HARBOR_REWARD_JSON", "/logs/verifier/reward.json"))
    reward_txt = Path(os.environ.get("HARBOR_REWARD_TXT", "/logs/verifier/reward.txt"))
    expected = load(json.loads(entry.read_text(encoding="utf-8"))["expected_output"])
    actual = read_report(report)
    if isinstance(expected, dict):
        wanted = {key: rate(value) for key, value in expected.items()}
        if not wanted or None in wanted.values():
            raise ValueError("expected_output holds an unreadable rate")  # A broken case is not a zero.
        saved = actual if isinstance(actual, dict) else {}
        checks = {key: float(rate(saved.get(key)) == value) for key, value in wanted.items()}
        reward = {"overall": min(checks.values()), "custom_metrics": checks}
    else:
        reward = {"overall": float(number(actual) == expected)}
    reward_json.write_text(json.dumps(reward))
    reward_txt.write_text(str(reward["overall"]))


if __name__ == "__main__":
    main()
