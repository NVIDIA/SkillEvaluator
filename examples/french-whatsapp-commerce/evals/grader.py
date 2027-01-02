#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Grade the saved French reply with local, deterministic checks."""

import json
import os
import re
import sys
from pathlib import Path


def read_reply(path):
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError:
        return None


def has_tu(text):
    return re.search(r"\b(tu|ton|ta|tes|toi|tien|tienne|tu\'as|t\'as)\b", text, re.IGNORECASE) is not None


def has_vous(text):
    return re.search(r"\b(vous|votre|vos)\b", text, re.IGNORECASE) is not None


def has_unknown_disclaimer(text):
    return re.search(
        r"(pas dans le catalogue|non indiqu\u00e9|information indisponible|je ne connais pas)",
        text,
        re.IGNORECASE,
    ) is not None


def check(expected, actual):
    if actual is None:
        return 0.0
    checks = {
        "vous": has_vous(actual) and not has_tu(actual),
        "prices": all(token in actual for token in expected["prices"]),
        "forbidden": all(token not in actual for token in expected["forbidden"]),
    }
    if "disclaimer" in expected:
        checks["disclaimer"] = has_unknown_disclaimer(actual)
    if "out_of_stock" in expected:
        checks["out_of_stock"] = "rupture de stock" in actual.lower()
    return float(all(checks.values()))


def main():
    report = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/reply.txt")
    entry = Path(os.environ.get("HARBOR_ENTRY_JSON", "/tests/entry.json"))
    reward_json = Path(os.environ.get("HARBOR_REWARD_JSON", "/logs/verifier/reward.json"))
    reward_txt = Path(os.environ.get("HARBOR_REWARD_TXT", "/logs/verifier/reward.txt"))
    expected = json.loads(json.loads(entry.read_text(encoding="utf-8"))["expected_output"])
    overall = check(expected, read_reply(report))
    reward = {"overall": overall, "custom_metrics": {"contract": overall}}
    reward_json.write_text(json.dumps(reward))
    reward_txt.write_text(str(overall))


if __name__ == "__main__":
    main()
