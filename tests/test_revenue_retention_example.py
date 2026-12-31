# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[1] / "examples/revenue-retention/evals"
CASES = {case["id"]: case for case in json.loads((EVALS / "evals.json").read_text(encoding="utf-8"))["evals"]}
NEW, DUE, NO_START, NO_DUE, LIBRARY = CASES
RATES = ("gross_revenue_retention", "net_revenue_retention", "gross_renewal_rate")
NA = '"not assessed"'


def report(gross, net, renewal):
    return f'{{"{RATES[0]}":{gross},"{RATES[1]}":{net},"{RATES[2]}":{renewal}}}'


# Worked by hand from the rows in each prompt.
GOLD = {
    NEW: report(90.0, 102.5, 80.0),
    DUE: report(92.5, 94.5, 85.0),
    NO_START: report(NA, NA, 92.5),
    NO_DUE: report(90.0, 97.5, NA),
    LIBRARY: "30",
}


def grade(tmp_path, entry, artifact, returncode=0):
    case, saved, reward, text = (tmp_path / name for name in ("entry.json", "retention.json", "reward.json", "reward.txt"))
    case.write_text(json.dumps(entry), encoding="utf-8")
    if artifact is not None:
        saved.write_text(artifact, encoding="utf-8")
    paths = {"HARBOR_ENTRY_JSON": str(case), "HARBOR_REWARD_JSON": str(reward), "HARBOR_REWARD_TXT": str(text)}
    command = [sys.executable, str(EVALS / "grader.py"), str(saved)]
    assert subprocess.run(command, env={**os.environ, **paths}, capture_output=True).returncode == returncode
    if returncode:
        return reward.exists() or text.exists()
    result = json.loads(reward.read_text())
    assert float(text.read_text()) == result["overall"]
    return result


@pytest.mark.parametrize("case_id", CASES)
def test_only_the_reference_answer_scores(tmp_path, case_id):
    assert grade(tmp_path, CASES[case_id], GOLD[case_id])["overall"] == 1
    siblings = [answer for other, answer in GOLD.items() if other != case_id]
    malformed = (None, "", "{}", "[]", "[" * 100_000, "done", '"done"', "1e999999999999999999999")
    for artifact in (*malformed, report(NA, NA, NA), *siblings):
        (tmp_path / "retention.json").unlink(missing_ok=True)
        assert grade(tmp_path, CASES[case_id], artifact)["overall"] == 0


@pytest.mark.parametrize(
    ("case_id", "artifact", "passed"),
    [  # passed: the gross, net and renewal checks in order. One wrong rule at a time first.
        pytest.param(NEW, report(102.5, 102.5, 80), "011", id="expansion-in-gross"),
        pytest.param(NEW, report(95, 102.5, 80), "011", id="downgrade-left-out-of-gross"),
        pytest.param(NEW, report(90, 125, 80), "101", id="new-customer-in-net"),
        pytest.param(NEW, report(90, 102.5, 95), "110", id="upsell-in-renewal"),
        pytest.param(NEW, report(90, 102.5, 40), "110", id="renewal-over-all-revenue"),
        pytest.param(DUE, report(92.5, 94.5, 91.7), "110", id="renewal-by-signing-date"),
        pytest.param(DUE, report(82.5, 84.5, 85), "001", id="churn-on-notice"),
        pytest.param(DUE, report(92.5, 102, 85), "101", id="one-off-fee-in-net"),
        pytest.param(NO_START, report(92.5, 92.5, 92.5), "001", id="missing-start-dropped"),
        pytest.param(NO_DUE, report(90, 97.5, 87.5), "110", id="missing-due-date-dropped"),
        # Equivalent spellings pass; near misses do not.
        (NEW, report("9e1", 102.49999999999999, "80"), "111"),
        (NEW, "\ufeff" + report('"90%"', '"102.50 %"', '"80"'), "111"),
        (NO_START, report('"Not Assessed"', '"not_assessed"', 92.5), "111"),
        (NEW, report(90.1, 102.4, 0.8), "000"),
        (NEW, report("true", '"sNaN"', "1e999999"), "000"),
        (NO_START, report("null", 0, 92.5), "001"),
        (NEW, '{"gross_renewal_rate":40,' + GOLD[NEW][1:], "000"),
    ],
)
def test_each_rate_is_checked(tmp_path, case_id, artifact, passed):
    result = grade(tmp_path, CASES[case_id], artifact)
    assert result["custom_metrics"] == {key: float(mark) for key, mark in zip(RATES, passed, strict=True)}
    assert result["overall"] == float(passed == "111")


@pytest.mark.parametrize(("artifact", "score"), [("30.0", 1), ("3e1", 1), ('"30"', 0), ("true", 0), ("30.5", 0)])
def test_library_total(tmp_path, artifact, score):
    assert grade(tmp_path, CASES[LIBRARY], artifact) == {"overall": score}


@pytest.mark.parametrize("expected", ["{", report('"unknown"', 1, 1)])
def test_broken_case_writes_no_reward(tmp_path, expected):
    assert not grade(tmp_path, {**CASES[NEW], "expected_output": expected}, GOLD[NEW], returncode=1)
