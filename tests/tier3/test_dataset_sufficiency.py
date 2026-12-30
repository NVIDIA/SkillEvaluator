# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from skillevaluator.tier3.dataset_sufficiency import assess_dataset_sufficiency, generation_coverage_summary


def test_dataset_generation_coverage_summary():
    assert generation_coverage_summary(4, 0) == (
        "Dataset size: provisional — 4 cases (policy needs 10), "
        "0 negative cases (needs 1) (policy dataset-sufficiency-v1)"
    )
    assert generation_coverage_summary(10, 1) == (
        "Dataset size: sufficient — 10 cases (policy needs 10), "
        "1 negative case (needs 1) (policy dataset-sufficiency-v1)"
    )


def test_small_dataset_is_provisional():
    result = assess_dataset_sufficiency(
        distinct_cases=3,
        negative_cases=0,
        pass_rate_interval={"lower": 0.1, "upper": 0.9},
        paired_cases=3,
    )

    assert result["status"] == "provisional"
    assert [check["met"] for check in result["checks"]] == [False, False, False]
    assert result["coverage_summary"] == (
        "Dataset size: provisional — 3 cases (policy needs 10), 0 negative cases (needs 1); "
        "pass-rate interval ±0.40 is wider than ±0.20 (policy dataset-sufficiency-v1)"
    )


@pytest.mark.parametrize(
    ("upper", "met", "summary_reason", "check_reason"),
    [
        pytest.param(
            0.800000002,
            False,
            "; pass-rate interval ±0.21 is wider than ±0.20",
            "95% Wilson interval half-width 0.21 exceeds 0.20",
            id="just_over_limit",
        ),
        pytest.param(0.8, True, "", "Enough cases for this policy", id="at_limit"),
    ],
)
def test_interval_width_at_the_limit_reads_on_its_side(upper, met, summary_reason, check_reason):
    result = assess_dataset_sufficiency(
        distinct_cases=12,
        negative_cases=2,
        pass_rate_interval={"lower": 0.4, "upper": upper},
        paired_cases=12,
    )

    assert result["checks"][1]["met"] is met
    assert result["checks"][1]["reason"] == check_reason
    status = "sufficient" if met else "provisional"
    assert result["coverage_summary"] == (
        f"Dataset size: {status} — 12 cases (policy needs 10), 2 negative cases (needs 1)"
        f"{summary_reason} (policy dataset-sufficiency-v1)"
    )


def test_failing_interval_width_rounds_to_the_nearest_hundredth():
    # 5 of 10 cases passed: the 95% Wilson interval is about 24%-76%, a half-width of 0.2634.
    result = assess_dataset_sufficiency(
        distinct_cases=12,
        negative_cases=2,
        pass_rate_interval={"lower": 0.2366, "upper": 0.7634},
        paired_cases=12,
    )

    assert result["checks"][1]["met"] is False
    assert result["checks"][1]["reason"] == "95% Wilson interval half-width 0.26 exceeds 0.20"
    assert result["coverage_summary"].endswith(
        "; pass-rate interval ±0.26 is wider than ±0.20 (policy dataset-sufficiency-v1)"
    )


@pytest.mark.parametrize(
    "interval",
    [
        pytest.param({"lower": 0.8, "upper": 0.4}, id="reversed"),
        pytest.param({"lower": True, "upper": True}, id="boolean"),
        pytest.param({"lower": -0.5, "upper": 1.5}, id="outside_0_1"),
        pytest.param({"lower": 0, "upper": float("nan")}, id="nan"),
        pytest.param({"lower": 0, "upper": float("inf")}, id="infinite"),
        pytest.param({"lower": "0.4", "upper": "0.6"}, id="strings"),
    ],
)
def test_malformed_interval_makes_pass_rate_reliability_unavailable(interval):
    result = assess_dataset_sufficiency(
        distinct_cases=12,
        negative_cases=2,
        pass_rate_interval=interval,
        paired_cases=12,
    )

    assert result["status"] == "provisional"
    assert result["checks"][1]["met"] is None
    assert result["checks"][1]["observed"]["interval_half_width"] is None
    assert result["checks"][1]["reason"] == "95% Wilson interval is unavailable"
    assert result["coverage_summary"] == (
        "Dataset size: provisional — 12 cases (policy needs 10), 2 negative cases (needs 1); "
        "pass-rate interval unavailable (policy dataset-sufficiency-v1)"
    )


def test_dataset_meeting_policy_thresholds_is_sufficient():
    result = assess_dataset_sufficiency(
        distinct_cases=12,
        negative_cases=2,
        pass_rate_interval={"lower": 0.45, "upper": 0.55},
        paired_cases=12,
    )

    assert result["status"] == "sufficient"
    assert result["reason"] == "Enough cases for this policy"
    assert result["coverage_summary"] == (
        "Dataset size: sufficient — 12 cases (policy needs 10), "
        "2 negative cases (needs 1) (policy dataset-sufficiency-v1)"
    )


def test_incomplete_pairing_is_provisional():
    result = assess_dataset_sufficiency(
        distinct_cases=12,
        negative_cases=2,
        pass_rate_interval={"lower": 0.45, "upper": 0.55},
        paired_cases=8,
    )

    assert result["checks"][2]["met"] is False
    assert "8 paired cases" in result["reason"]
    assert result["coverage_summary"] == (
        "Dataset size: provisional — 12 cases (policy needs 10), 2 negative cases (needs 1); "
        "lift has 8 paired cases (needs 10) (policy dataset-sufficiency-v1)"
    )


def test_repeated_attempts_do_not_change_distinct_case_count():
    result = assess_dataset_sufficiency(
        distinct_cases=3,
        negative_cases=1,
        pass_rate_interval={"lower": 0.45, "upper": 0.55},
        paired_cases=3,
    )

    assert result["checks"][0]["observed"]["distinct_cases"] == 3
    assert result["checks"][0]["met"] is False


def test_skipped_baseline_makes_lift_comparison_unavailable():
    result = assess_dataset_sufficiency(
        distinct_cases=12,
        negative_cases=2,
        pass_rate_interval={"lower": 0.45, "upper": 0.55},
        paired_cases=None,
        baseline_skipped=True,
    )

    assert result["checks"][2]["met"] is None
    assert result["checks"][2]["reason"] == "baseline not run, so lift has no paired cases"
    assert result["coverage_summary"] == (
        "Dataset size: provisional — 12 cases (policy needs 10), 2 negative cases (needs 1); "
        "baseline not run, so lift has no paired cases (policy dataset-sufficiency-v1)"
    )


def test_unclassified_cases_make_negative_coverage_unknown():
    result = assess_dataset_sufficiency(
        distinct_cases=12,
        negative_cases=None,
        pass_rate_interval={"lower": 0.45, "upper": 0.55},
        paired_cases=12,
    )

    assert result["checks"][0]["met"] is None
    assert result["checks"][0]["observed"]["negative_cases"] is None
    assert "negative cases not recorded" in result["coverage_summary"]
