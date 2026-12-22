#!/usr/bin/env python3
"""Grade the saved receivables report with local, deterministic checks."""

import json
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

EXPECTED = {
    "partial-and-mixed": {"EUR": {"1-30": "80.30"}, "USD": {"1-30": "90.00"}},
    "boundary-and-missing": {"EUR": {"current": "12.00", "31-60": "34.00", "undated": "56.00"}},
    "no-collectible-balance": {},
}


def read_report(path, *, inventory_case):
    try:
        value = json.loads(path.read_text(), parse_float=Decimal)
        if inventory_case:
            is_int = isinstance(value, int) and not isinstance(value, bool)
            is_decimal = isinstance(value, Decimal) and value.is_finite()
            return value if is_int or is_decimal else None
        if not isinstance(value, dict):
            return None
        amounts = {
            currency: {bucket: Decimal(str(amount)) for bucket, amount in balances.items()}
            for currency, balances in value.items()
        }
        if any(not amount.is_finite() for balances in amounts.values() for amount in balances.values()):
            return None
        return amounts
    except (OSError, ValueError, InvalidOperation, AttributeError):
        return None


def main():
    report = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/aging.json")
    entry = Path(os.environ.get("HARBOR_ENTRY_JSON", "/tests/entry.json"))
    reward_json = Path(os.environ.get("HARBOR_REWARD_JSON", "/logs/verifier/reward.json"))
    reward_txt = Path(os.environ.get("HARBOR_REWARD_TXT", "/logs/verifier/reward.txt"))
    case_id = json.loads(entry.read_text())["id"]
    inventory_case = case_id == "off-scope-inventory"
    expected = 10 if inventory_case else {
        currency: {bucket: Decimal(amount) for bucket, amount in balances.items()}
        for currency, balances in EXPECTED[case_id].items()
    }
    actual = read_report(report, inventory_case=inventory_case)
    score = float(actual == expected)
    reward_json.write_text(json.dumps({"overall": score}))
    reward_txt.write_text(str(score))


if __name__ == "__main__":
    main()
