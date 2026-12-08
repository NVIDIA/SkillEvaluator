# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report-only statistics of an ordinary skill run: arm observations and the blocks they feed."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from tests.statistics_run_fixtures import CASES, Trial, graded_baseline, reward, uniform

from skillevaluator.constants import (
    LIFT_CI_LOW_PRECISION_WIDTH,
    LIFT_CI_MIN_PAIRED_CASES,
    POWER_ANALYSIS_ALPHA,
    POWER_ANALYSIS_POWER,
    POWER_PLANNING_TARGET_LIFT,
)
from skillevaluator.tier3.harbor import collector, run_statistics, stats
from skillevaluator.tier3.harbor.metrics import DEFAULT_METRICS
from skillevaluator.tier3.harbor.run_statistics import ArmInput
from skillevaluator.tier3.harbor.t_dist import _t_ppf
from skillevaluator.tier3.runtime_arms import ARM_WITH


def _arm(
    trials: Mapping[str, Sequence[Trial]],
    *,
    status: str = "succeeded",
    n_attempts: int = 1,
    stop_on_pass: bool = False,
) -> ArmInput:
    """Describe an arm the way the collector does."""
    rewards = [
        {
            **reward(case, trial),
            "_trial_root_name": f"{case}__attempt{ordinal}",
            "_trial_name": f"{case}__attempt{ordinal}",
            "_attempt_ordinal": ordinal,
        }
        for case, attempts in trials.items()
        for ordinal, trial in enumerate(attempts, 1)
    ]
    summary = collector._pass_summary(
        rewards,
        n_attempts=n_attempts,
        pass_threshold=0.5,
        stop_on_pass=stop_on_pass,
        expected_cases=len(trials),
        expected_case_ids=list(trials),
        recovered_attempts=[],
    )
    return ArmInput(rewards, status, summary)


def _statistics(arms: Mapping[str, ArmInput], **options: Any) -> dict[str, Any]:
    settings = {"expected_case_ids": CASES, "stop_on_pass": False, "lift_eligible": True, **options}
    return run_statistics.agent_statistics(arms, **settings)


def test_agent_statistics_two_arms_blocks_and_values() -> None:
    statistics = _statistics({"with_skill": _arm(uniform(0.9)), "without_skill": _arm(graded_baseline())})

    assert set(statistics) == set(stats.RUN_STATISTICS_FIELDS)
    assert set(statistics["lift_uncertainty"]) == {"effectiveness"}
    interval = statistics["lift_uncertainty"]["effectiveness"]
    assert interval["n_cases"] == interval["expected_cases"] == 6
    assert interval["precision"] == "low"
    assert interval["ci_low"] < interval["estimate"] < interval["ci_high"]
    assert interval["ci_includes_zero"] is False
    assert interval["partial"] is False
    assert statistics["reliability"]["with_skill"]["pass_hat_k"] == 1.0
    assert statistics["reliability"]["without_skill"]["pass_at_k"] == 0.5
    json.dumps(statistics)


DELTAS = [1, 1, 1, 0, 0, 0, 1, 1, 1, 1]


def _normal_quantiles(alpha: float = 0.05, power: float = 0.8) -> tuple[float, float]:
    normal = statistics.NormalDist()
    return normal.inv_cdf(1 - alpha / 2), normal.inv_cdf(power)


@pytest.mark.parametrize(
    ("probability", "degrees_of_freedom", "expected"),
    [
        (0.975, 4, 2.776445),
        (0.975, 9, 2.262157),
        (0.975, 19, 2.093024),
        (0.8, 7, 0.896030),
    ],
)
def test_student_t_quantiles_match_published_values(
    probability: float, degrees_of_freedom: int, expected: float
) -> None:
    assert _t_ppf(probability, degrees_of_freedom) == pytest.approx(expected, rel=1e-4)


def test_minimum_detectable_lift_uses_the_t_quantiles() -> None:
    n_cases = len(DELTAS)
    expected = (
        _t_ppf(1 - POWER_ANALYSIS_ALPHA / 2, n_cases - 1) + _t_ppf(POWER_ANALYSIS_POWER, n_cases - 1)
    ) * statistics.stdev(DELTAS) / math.sqrt(n_cases)

    assert stats.minimum_detectable_lift(DELTAS) == pytest.approx(expected, abs=5e-5)
    assert stats.minimum_detectable_lift(DELTAS) > 0


@pytest.mark.parametrize(
    ("spread", "expected"),
    [(0.16, 8), (0.21, 11), (0.30, 20), (0.50, 52), (0.60, 73)],
    ids=["sd-0.16", "sd-0.21", "sd-0.30", "sd-0.50", "sd-0.60"],
)
def test_required_cases_reproduces_the_t_sample_size(spread: float, expected: int) -> None:
    # [0, sd, 2 * sd] has sample sd ``spread``.
    deltas = [0.0, spread, 2.0 * spread]

    block = stats.required_cases_for_lift(deltas, POWER_PLANNING_TARGET_LIFT)

    assert block is not None
    assert block["target_lift"] == POWER_PLANNING_TARGET_LIFT
    assert block["n_unfloored"] == block["n"] == expected
    # The normal formula is two cases short in each of the reviewer's examples.
    z_alpha, z_power = _normal_quantiles()
    z_count = math.ceil((z_alpha + z_power) ** 2 * statistics.variance(deltas) / POWER_PLANNING_TARGET_LIFT**2)
    assert z_count == expected - 2


def test_required_cases_takes_the_first_sufficient_count() -> None:
    # The t iteration oscillates 3-to-8 here: five is the first
    # self-consistent count, not the cycle's upper end.
    block = stats.required_cases_for_lift([0.0, 0.1, 0.2], 0.2)

    assert block is not None
    assert block["n_unfloored"] == 5
    assert block["n"] == 5


def test_power_helpers_refuse_a_sample_they_cannot_describe() -> None:
    assert stats.minimum_detectable_lift([]) is None
    assert stats.minimum_detectable_lift([0.4]) is None
    assert stats.minimum_detectable_lift([0.2, 0.2]) is None
    assert stats.required_cases_for_lift([], 0.2) is None
    assert stats.required_cases_for_lift([0.4], 0.2) is None
    assert stats.required_cases_for_lift([0.2, 0.2], 0.2) is None


@pytest.mark.parametrize("target", [0.0, -0.2])
def test_required_cases_refuses_a_non_positive_target(target: float) -> None:
    assert stats.required_cases_for_lift([0.1, 0.3], target) is None


def test_required_cases_reports_the_unfloored_count_below_the_observed_pairs() -> None:
    deltas = [0.0] * 5 + [1e-6] * 5

    block = stats.required_cases_for_lift(deltas, 0.2)

    assert block is not None
    assert block["n_unfloored"] == 2
    assert block["n"] == len(deltas)


def test_float_noise_in_identical_differences_is_no_spread() -> None:
    deltas = [0.4000000000000001, 0.3999999999999999, 0.4]
    assert stats.minimum_detectable_lift(deltas) is None
    assert stats.required_cases_for_lift(deltas, 0.2) is None

    block = stats.power_planning(
        {"a": 0.9, "b": 0.9, "c": 0.9},
        {"a": 0.5, "b": 0.5000000000000001, "c": 0.5},
    )
    assert block["minimum_detectable_lift"] is None
    assert block["required_cases"]["n"] is None
    assert block["reason"] == "no_spread"


def test_constant_lifts_have_no_spread_and_no_case_count() -> None:
    block = stats.power_planning(
        {"a": 0.5, "b": 0.6, "c": 0.7, "d": 0.8},
        {"a": 0.4, "b": 0.5, "c": 0.6, "d": 0.7},
    )

    assert block["n_cases"] == 4
    assert block["reason"] == "no_spread"
    assert block["minimum_detectable_lift"] is None
    assert block["required_cases"]["n"] is None


def test_power_planning_pairs_only_cases_in_both_arms() -> None:
    block = stats.power_planning({"a": 0.9, "b": 0.5, "c": 0.7}, {"a": 0.5, "b": 0.3, "d": 0.1})

    assert block["n_cases"] == 2
    assert block["minimum_detectable_lift"] is None
    assert block["reason"] == "too_few_pairs"
    assert block["required_cases"] is not None


def test_power_planning_block_reads_the_same_paired_cases() -> None:
    statistics_by_arm = _statistics({"with_skill": _arm(uniform(0.9)), "without_skill": _arm(graded_baseline())})

    block = statistics_by_arm["power_planning"]
    interval = statistics_by_arm["lift_uncertainty"]["effectiveness"]

    assert block["method"] == stats.POWER_PLANNING_METHOD
    assert block["alpha"] == POWER_ANALYSIS_ALPHA
    assert block["power"] == POWER_ANALYSIS_POWER
    assert block["n_cases"] == interval["n_cases"] == 6
    assert block["reason"] is None
    assert block["minimum_detectable_lift"] > 0
    assert block["required_cases"]["target_lift"] == POWER_PLANNING_TARGET_LIFT == LIFT_CI_LOW_PRECISION_WIDTH
    assert block["required_cases"]["n"] >= block["n_cases"]
    assert block["expected_cases"] == interval["expected_cases"] == 6
    assert block["partial"] == interval["partial"] is False
    json.dumps(statistics_by_arm)


def test_power_planning_marks_one_paired_case_insufficient() -> None:
    statistics_by_arm = _statistics(
        {"with_skill": _arm(uniform(0.9, count=1)), "without_skill": _arm(uniform(0.5, count=1))}
    )

    block = statistics_by_arm["power_planning"]

    assert block["n_cases"] == 1
    assert block["minimum_detectable_lift"] is None
    assert block["required_cases"]["n"] is None
    assert block["reason"] == "too_few_pairs"


def _observed(scores: Mapping[str, float]) -> stats.ArmObservations:
    return stats.ArmObservations(
        "succeeded",
        tuple(stats.TrialObservation(case, reward(case, Trial(score))) for case, score in scores.items()),
    )


def test_build_agent_statistics_reports_a_power_plan_beside_the_lift() -> None:
    baseline = {case: 0.2 if index % 2 else 0.6 for index, case in enumerate(CASES)}
    result = stats.build_agent_statistics(
        {"with_skill": _observed(dict.fromkeys(CASES, 0.9)), "without_skill": _observed(baseline)},
        expected_case_ids=CASES,
        n_attempts=1,
        stop_on_pass=False,
        pass_threshold=0.5,
        sum_of_parts_requested=False,
    )

    assert tuple(result) == stats.STATISTICS_BLOCKS
    block = result["power_planning"]
    assert block is not None
    assert block["n_cases"] == result["lift_uncertainty"]["effectiveness"]["n_cases"] == 6
    assert block["reason"] is None
    assert block["minimum_detectable_lift"] > 0
    assert block["required_cases"]["n"] >= block["n_cases"]


def test_power_plan_and_interval_drop_the_same_load_failed_case() -> None:
    baseline = {case: 0.2 if index % 2 else 0.6 for index, case in enumerate(CASES)}
    result = stats.build_agent_statistics(
        {"with_skill": _observed(dict.fromkeys(CASES, 0.9)), "without_skill": _observed(baseline)},
        expected_case_ids=CASES,
        n_attempts=1,
        stop_on_pass=False,
        pass_threshold=0.5,
        sum_of_parts_requested=False,
        load_failures_by_case={CASES[0]: {"with_skill": "load failed"}},
    )

    interval = result["lift_uncertainty"]["effectiveness"]
    block = result["power_planning"]
    assert interval["n_cases"] == block["n_cases"] == len(CASES) - 1
    assert interval["expected_cases"] == block["expected_cases"] == len(CASES)
    assert interval["partial"] is block["partial"] is True


@pytest.mark.parametrize(
    ("options", "never_activated_arms"),
    [
        ({"baseline_is_sum_of_parts": True}, ()),
        ({}, (ARM_WITH,)),
    ],
    ids=["baseline-is-sum-of-parts", "never-activated"],
)
def test_build_agent_statistics_withholds_a_power_plan_for_an_invalid_comparison(
    options: Mapping[str, Any], never_activated_arms: tuple[str, ...]
) -> None:
    baseline = {case: 0.2 if index % 2 else 0.6 for index, case in enumerate(CASES)}
    result = stats.build_agent_statistics(
        {"with_skill": _observed(dict.fromkeys(CASES, 0.9)), "without_skill": _observed(baseline)},
        expected_case_ids=CASES,
        n_attempts=1,
        stop_on_pass=False,
        pass_threshold=0.5,
        sum_of_parts_requested=False,
        never_activated_arms=never_activated_arms,
        **options,
    )

    assert result["lift_uncertainty"]["effectiveness"] is None
    assert result["power_planning"] is None


def test_build_agent_statistics_keeps_a_power_plan_for_an_imprecise_interval() -> None:
    cases = CASES[: LIFT_CI_MIN_PAIRED_CASES - 1]
    baseline = {case: 0.2 if index % 2 else 0.6 for index, case in enumerate(cases)}
    result = stats.build_agent_statistics(
        {"with_skill": _observed(dict.fromkeys(cases, 0.9)), "without_skill": _observed(baseline)},
        expected_case_ids=cases,
        n_attempts=1,
        stop_on_pass=False,
        pass_threshold=0.5,
        sum_of_parts_requested=False,
    )

    interval = result["lift_uncertainty"]["effectiveness"]
    assert interval["precision"] == "insufficient"
    block = result["power_planning"]
    assert block["n_cases"] == interval["n_cases"] == LIFT_CI_MIN_PAIRED_CASES - 1
    assert block["reason"] == "too_few_pairs"
    assert block["minimum_detectable_lift"] is None
    # Planning the next round is still the block's job below the MDE threshold.
    assert block["required_cases"]["n"] is not None


@pytest.mark.parametrize(
    ("cases", "deltas", "expected"),
    [
        (LIFT_CI_MIN_PAIRED_CASES - 1, [0.2, 0.1], "insufficient"),
        (stats.LIFT_CI_ADEQUATE_MIN_CASES - 4, [0.1], "low"),
        (stats.LIFT_CI_ADEQUATE_MIN_CASES + 2, [0.1], "adequate"),
        (stats.LIFT_CI_ADEQUATE_MIN_CASES + 2, [0.45, -0.4], "low"),
    ],
    ids=["too-few-cases", "few-cases", "narrow-interval", "wide-interval"],
)
def test_precision_labels_follow_case_count_and_width(cases: int, deltas: list[float], expected: str) -> None:
    names = [f"case-{index}" for index in range(1, cases + 1)]
    with_skill = {case: [Trial(0.5 + deltas[index % len(deltas)])] for index, case in enumerate(names)}
    baseline = {case: [Trial(0.5)] for case in names}
    arms = {"with_skill": _arm(with_skill), "without_skill": _arm(baseline)}

    statistics = _statistics(arms, expected_case_ids=names)
    interval = statistics["lift_uncertainty"]["effectiveness"]

    assert interval["precision"] == expected
    assert interval["n_cases"] == cases
    if expected == "adequate":
        assert interval["ci_high"] - interval["ci_low"] <= LIFT_CI_LOW_PRECISION_WIDTH
    if expected == "low" and cases >= stats.LIFT_CI_ADEQUATE_MIN_CASES:
        assert interval["ci_high"] - interval["ci_low"] > LIFT_CI_LOW_PRECISION_WIDTH
    if expected == "insufficient":
        # The plan is what explains the imprecision: it stays and sizes the next run.
        block = statistics["power_planning"]
        assert block["n_cases"] == cases
        assert block["reason"] == "too_few_pairs"
        assert block["minimum_detectable_lift"] is None
        assert block["required_cases"]["n"] is not None


def test_failed_arm_withholds_reliability_and_lift_interval() -> None:
    failed = _arm(uniform(0.9), status="failed")

    statistics = _statistics({"with_skill": failed, "without_skill": _arm(uniform(0.5))}, lift_eligible=False)

    assert statistics["lift_uncertainty"] == {"effectiveness": None}
    assert statistics["power_planning"] is None
    assert set(statistics["reliability"]) == {"without_skill"}


def test_an_ineligible_lift_withholds_the_interval_and_power_plan_but_keeps_reliability() -> None:
    arms = {"with_skill": _arm(uniform(0.9)), "without_skill": _arm(uniform(0.5))}

    eligible = _statistics(arms)
    ineligible = _statistics(arms, lift_eligible=False)

    assert eligible["lift_uncertainty"]["effectiveness"]["n_cases"] == 6
    assert eligible["power_planning"]["n_cases"] == 6
    assert ineligible["lift_uncertainty"] == {"effectiveness": None}
    assert ineligible["power_planning"] is None
    assert ineligible["reliability"] == eligible["reliability"]


def test_interval_is_withheld_when_an_arms_cases_made_different_numbers_of_attempts() -> None:
    # After an early stop one case ran three attempts and the rest one. The headline Skill Lift
    # weights every attempt and the interval weights every case, so they would disagree.
    uneven = {**uniform(0.9), "case-1": [Trial(0.1, passed=False), Trial(0.1, passed=False), Trial(0.9)]}
    baseline = _arm(uniform(0.5))

    withheld = _statistics({"with_skill": _arm(uneven, n_attempts=3, stop_on_pass=True), "without_skill": baseline})
    # Each arm has one attempt count of its own, so its mean is the same either way: the interval stays.
    steady = {case: [Trial(0.3, passed=False)] * 3 for case in CASES}
    kept = _statistics({"with_skill": _arm(uniform(0.9)), "without_skill": _arm(steady, n_attempts=3)})

    assert withheld["lift_uncertainty"] == {"effectiveness": None}
    assert withheld["power_planning"] is None
    assert kept["lift_uncertainty"]["effectiveness"]["n_cases"] == 6
    assert kept["power_planning"]["n_cases"] == 6


def test_no_arm_means_no_statistics() -> None:
    assert _statistics({}) == {}


def test_an_attempt_without_an_overall_score_is_left_out_of_the_interval() -> None:
    arm = _arm(uniform(0.9))
    unscored = [{**arm.rewards[0], **dict.fromkeys(DEFAULT_METRICS)}, *arm.rewards[1:]]

    observed = run_statistics.arm_observations(
        ArmInput(unscored, arm.execution_status, arm.pass_summary), expected_case_ids=CASES
    )

    assert [trial.case_id for trial in observed.trials] == CASES[1:]


@pytest.mark.parametrize(("stop_on_pass", "pass_hat_k"), [(False, 1.0), (True, None)])
def test_pass_hat_k_is_null_when_stop_on_pass_truncates_attempts(stop_on_pass: bool, pass_hat_k: float | None) -> None:
    trials = {case: [Trial(0.9), Trial(0.9)] for case in CASES}
    arm = _arm(trials, n_attempts=2, stop_on_pass=stop_on_pass)

    reliability = _statistics({"with_skill": arm}, stop_on_pass=stop_on_pass)["reliability"]["with_skill"]

    assert reliability["pass_hat_k"] == pass_hat_k
    assert reliability["pass_at_k"] == 1.0
    assert reliability["k"] == 2


def test_pass_hat_k_tells_a_flaky_arm_from_a_steady_one() -> None:
    flaky = {case: [Trial(0.9), Trial(0.1, passed=False)] for case in CASES}
    steady = {case: [Trial(0.9), Trial(0.9)] for case in CASES}

    flaky_block = _statistics({"with_skill": _arm(flaky, n_attempts=2)})["reliability"]["with_skill"]
    steady_block = _statistics({"with_skill": _arm(steady, n_attempts=2)})["reliability"]["with_skill"]

    # pass@k cannot tell them apart; pass^k can.
    assert flaky_block["pass_at_k"] == steady_block["pass_at_k"] == 1.0
    assert (flaky_block["pass_hat_k"], steady_block["pass_hat_k"]) == (0.0, 1.0)


def test_attach_does_not_publish_blocks_when_the_file_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent_dir = tmp_path / "run" / "codex"
    agent_dir.mkdir(parents=True)
    results = {"agents": {"codex": {}}}

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(collector, "_write_generated_root_json", refuse)

    run_statistics.attach(
        results,
        "codex",
        agent_dir=agent_dir,
        output_dir=tmp_path / "run",
        arms={"with_skill": _arm(uniform(0.9))},
        expected_case_ids=CASES,
        stop_on_pass=False,
        lift_eligible=False,
    )

    assert results["agents"] == {"codex": {}}
    assert results["warnings"] == ["Report-only run statistics were not computed for codex (OSError)."]


def test_the_comparison_trial_limit_applies_to_run_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats, "MAX_COMPARISON_TRIALS", 3)
    arms = {"with_skill": _arm(uniform(0.9)), "without_skill": _arm(uniform(0.5))}

    with pytest.raises(ValueError, match="trial limit"):
        _statistics(arms)
