# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection writes report-only statistics beside the scores and never changes the scores."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from tests.statistics_run_fixtures import AGENT, CASES, SKILL, Trial, collect, graded_baseline, uniform

from skillevaluator.tier3.harbor.collector import _compute_lift, collect_harbor_results
from skillevaluator.tier3.harbor.stats import RUN_STATISTICS_FIELDS
from skillevaluator.tier3.result_display import render_evaluation_result

# The blocks a skill run adds to each agent's results.
FIELDS = RUN_STATISTICS_FIELDS


def _agent(collected: dict[str, Any]) -> dict[str, Any]:
    return collected["agents"][AGENT]


def _bytes(run: Path, relative: str) -> bytes:
    return (run / AGENT / relative).read_bytes()


def test_collect_writes_statistics_json_and_agent_blocks(tmp_path: Path) -> None:
    collected, run = collect(tmp_path, uniform(0.9), graded_baseline())

    assert collected["execution_status"] == "succeeded"
    assert "warnings" not in collected
    written = json.loads((run / AGENT / "statistics.json").read_text(encoding="utf-8"))
    assert set(written) == set(FIELDS)
    agent = _agent(collected)
    assert {field: agent[field] for field in FIELDS} == written
    interval = agent["lift_uncertainty"]["effectiveness"]
    assert interval["n_cases"] == 6
    assert interval["precision"] == "low"
    assert agent["reliability"]["with_skill"]["pass_hat_k"] == 1.0
    assert agent["reliability"]["without_skill"]["pass_hat_k"] == 0.5


def test_statistics_do_not_change_scores_lift_pass_at_k_or_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3.harbor import run_statistics

    with_skill, baseline = uniform(0.9), graded_baseline()
    first, run = collect(tmp_path, with_skill, baseline)
    held = {
        name: _bytes(run, name)
        for name in ("lift.json", "pass_at_k_lift.json", "with-skill/summary.json", "without-skill/summary.json")
    }
    assert (run / AGENT / "statistics.json").exists()

    def explode(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("do not leak this")

    monkeypatch.setattr(run_statistics, "agent_statistics", explode)
    second, run_again = collect(tmp_path, with_skill, baseline)

    assert run_again == run
    stripped = [
        {key: value for key, value in _agent(result).items() if key not in FIELDS} for result in (first, second)
    ]
    assert stripped[0] == stripped[1]
    assert {key for key in _agent(first) if key in FIELDS} == set(FIELDS)
    assert not {key for key in _agent(second) if key in FIELDS}
    assert {name: _bytes(run, name) for name in held} == held
    assert not (run / AGENT / "statistics.json").exists()
    for key in ("execution_status", "score_policy", "attempt_policy", "metrics", "metric_set"):
        assert second[key] == first[key]
    assert second["warnings"] == ["Report-only run statistics were not computed for codex (RuntimeError)."]
    assert "warnings" not in first


def test_estimate_matches_headline_lift_on_fully_paired_cases(tmp_path: Path) -> None:
    collected, _run = collect(tmp_path, uniform(0.9), graded_baseline())

    agent = _agent(collected)
    interval = agent["lift_uncertainty"]["effectiveness"]
    overall = agent["lift"]["overall"]
    assert interval["estimate"] == pytest.approx(overall["delta"], abs=1e-4)
    assert interval["treatment_score"] == pytest.approx(overall["with_skill"], abs=1e-4)
    assert interval["control_score"] == pytest.approx(overall["without_skill"], abs=1e-4)
    assert interval["ci_low"] < interval["estimate"] < interval["ci_high"]


def test_judge_mixed_case_is_left_out_of_the_interval(tmp_path: Path) -> None:
    # case-1 is judged by a different model in each arm and its accuracy differs; with that
    # judge metric left out, no case differs between the arms.
    with_skill = {case: [Trial(0.8, judge="primary")] for case in CASES}
    with_skill["case-1"] = [Trial(0.8, accuracy=0.0, judge="fallback")]
    baseline = {case: [Trial(0.8, judge="primary")] for case in CASES}

    collected, _run = collect(tmp_path, with_skill, baseline)

    agent = _agent(collected)
    assert agent["lift"]["judge_mixed_cases"] == {"accuracy": 1}
    interval = agent["lift_uncertainty"]["effectiveness"]
    assert interval["n_cases"] == 6
    assert (interval["estimate"], interval["ci_low"], interval["ci_high"]) == (0.0, 0.0, 0.0)
    assert interval["ci_includes_zero"] is True
    assert agent["lift"]["overall"]["delta"] == 0.0


def test_statistics_json_is_removed_when_a_rerun_produces_none(tmp_path: Path) -> None:
    _collected, run = collect(tmp_path, uniform(0.9), uniform(0.5))
    assert (run / AGENT / "statistics.json").exists()

    # An agent left out of a later collection into the same directory loses its stale file.
    collected = collect_harbor_results(SKILL, ["other"], run, tmp_path / "jobs", expected_case_ids=CASES)

    assert not (run / AGENT / "statistics.json").exists()
    assert AGENT not in collected["agents"]


def test_reused_baseline_collection_reports_both_arms(tmp_path: Path) -> None:
    _fresh, source = collect(tmp_path, uniform(0.9), graded_baseline(), run_name="source")

    collected, run = collect(tmp_path, uniform(0.9), None, reused_baseline_dir=source)

    agent = _agent(collected)
    assert agent["execution_status"] == "succeeded"
    assert agent["reliability"]["without_skill"]["pass_hat_k"] == 0.5
    assert agent["reliability"]["with_skill"]["pass_hat_k"] == 1.0
    assert agent["lift_uncertainty"]["effectiveness"]["n_cases"] == 6
    assert (run / AGENT / "statistics.json").exists()


def test_baseline_only_and_skill_only_runs_report_their_own_arm(tmp_path: Path) -> None:
    skill_only, _run = collect(tmp_path, uniform(0.9), None, skip_baseline=True, run_name="skill")
    baseline_only, _run = collect(tmp_path, None, uniform(0.5), skip_with_skill=True, run_name="baseline")

    assert set(_agent(skill_only)["reliability"]) == {"with_skill"}
    assert _agent(skill_only)["lift_uncertainty"] == {"effectiveness": None}
    assert set(_agent(baseline_only)["reliability"]) == {"without_skill"}
    assert _agent(baseline_only)["lift_uncertainty"] == {"effectiveness": None}


def test_a_never_activated_skill_has_no_interval_but_keeps_reliability(tmp_path: Path) -> None:
    with_skill = {case: [Trial(0.9, activated=False)] for case in CASES}

    collected, _run = collect(tmp_path, with_skill, uniform(0.5))

    agent = _agent(collected)
    assert agent["skill_activation"]["status"] == "never_activated"
    assert agent["lift"] == {}
    assert agent["lift_uncertainty"] == {"effectiveness": None}
    assert agent["power_planning"] is None
    assert agent["reliability"]["with_skill"]["pass_hat_k"] == 1.0


def test_a_failed_arm_has_no_interval_or_reliability(tmp_path: Path) -> None:
    jobs_without = uniform(0.5)

    collected, _run = collect(tmp_path, uniform(0.9), jobs_without, expected_trials=7)

    agent = _agent(collected)
    assert agent["execution_status"] == "failed"
    assert agent["lift_uncertainty"] == {"effectiveness": None}
    assert agent["power_planning"] is None
    assert agent["reliability"] == {}


def test_stop_on_pass_with_uneven_attempts_has_no_interval_to_disagree_with_the_headline(tmp_path: Path) -> None:
    # case-1 needed three attempts and case-2 two in the with-skill arm, case-3 and case-4 in the baseline.
    with_skill = {**uniform(0.9), "case-1": [Trial(0.1, False), Trial(0.1, False), Trial(0.9)]}
    with_skill["case-2"] = [Trial(0.2, False), Trial(0.9)]
    baseline = {**uniform(0.5), "case-3": [Trial(0.3, False), Trial(0.3, False), Trial(0.5)]}
    baseline["case-4"] = [Trial(0.3, False), Trial(0.5)]

    collected, _run = collect(tmp_path, with_skill, baseline, n_attempts=3, stop_on_pass=True, expected_trials=9)

    agent = _agent(collected)
    assert agent["execution_status"] == "succeeded"
    assert agent["lift"]["overall"]["delta"] > 0
    assert agent["lift_uncertainty"] == {"effectiveness": None}
    assert agent["power_planning"] is None
    assert agent["reliability"]["with_skill"]["pass_hat_k"] is None


@pytest.mark.parametrize("reverse", [False, True])
def test_stop_on_pass_reverses_accuracy_with_equal_total_attempts(tmp_path: Path, reverse: bool) -> None:
    def attempts(accuracy: float, count: int) -> list[Trial]:
        return [Trial(0.2, False, accuracy=accuracy)] * (count - 1) + [Trial(0.9, accuracy=accuracy)]

    # Each case gains 0.1, but the lower-scoring case gets three times the weight with the skill.
    treatment = {"case-1": attempts(0.2, 3), "case-2": attempts(1.0, 1)}
    control = {"case-1": attempts(0.1, 1), "case-2": attempts(0.9, 3)}
    if reverse:
        treatment, control = control, treatment
    result, run = collect(tmp_path, treatment, control, n_attempts=3, stop_on_pass=True, expected_trials=4)
    agent = _agent(result)
    assert agent["execution_status"] == "succeeded"
    lift = agent["lift"]
    assert json.loads(_bytes(run, "lift.json")) == lift
    assert lift["basis"]["metrics"]["accuracy"] == {"cases": 2, "trials": {"with_skill": 4, "without_skill": 4}}
    sign = -1 if reverse else 1
    assert lift["overall"]["delta"] == -0.06 * sign
    assert lift["accuracy"]["delta"] == -0.3 * sign
    assert lift["accuracy"]["weighting"] == {
        "per_attempt_delta": -0.3 * sign,
        "per_case_delta": 0.1 * sign,
        "direction_reversal": True,
    }
    # A reversal is specific to the metric. Both arms have identical goal pass rates per attempt and per case.
    assert lift["goal_accuracy"]["weighting"]["direction_reversal"] is False
    assert agent["lift_uncertainty"]["effectiveness"] is None
    # A second agent has an ordinary gap, a tie at zero and identical deltas.
    result["agents"]["opencode"] = {
        **agent,
        "lift": {
            "overall": lift["overall"],
            "accuracy": {"delta": -0.0032, "weighting": {"per_case_delta": -0.0142}},
            "security": {"delta": 0.0, "weighting": {"per_case_delta": 0.25}},
            "goal_accuracy": {"delta": 0.2, "weighting": {"per_case_delta": 0.2}},
        },
    }
    for verbose in (False, True):
        stream = io.StringIO()
        render_evaluation_result(result, console=Console(file=stream, width=180), verbose=verbose)
        text = stream.getvalue()
        assert text.count("lift reverses") == 1
        assert f"Accuracy lift reverses ({AGENT})" in text
        assert ("Accuracy lift (opencode) · -0.0032 per attempt, -0.0142 per case" in text) is verbose
        assert ("Security lift (opencode) · +0.0000 per attempt, +0.2500 per case" in text) is verbose
        assert "Goal Accuracy lift (opencode)" not in text
        assert f"{-0.3 * sign:+.4f} per attempt" in text
        assert f"{0.1 * sign:+.4f} per case" in text


@pytest.mark.parametrize(
    "baseline,attempt_delta,case_delta",
    [(0.1, 0.15, 0.4), (0.25, 0.0, 0.25), (0.5, -0.25, 0.0), (0.49999, -0.25, 0.0)],
)
def test_weighting_uses_only_scored_shared_cases_and_requires_opposite_signs(baseline, attempt_delta, case_delta):
    def row(case, score, judge="same"):
        return {"entry_id": case, "accuracy": score, "details": {"accuracy": {"judge_model_used": judge}}}

    treatment = [row("a", 0.0), row("a", 0.0), row("a", 0.0), row("b", 1.0), row("b", None), row("c", 1.0)]
    control = [row("b", baseline), row("a", baseline), row("d", 0.0)]
    treatment.append(row("e", 1.0, "fallback"))
    control.append(row("e", 0.0))
    for rows in (treatment, treatment[::-1]):
        lift = _compute_lift({}, {}, rows, control)
        assert lift["judge_mixed_cases"] == {"accuracy": 1}
        assert lift["accuracy"]["weighting"] == {
            "per_attempt_delta": attempt_delta,
            "per_case_delta": case_delta,
            "direction_reversal": False,
        }


def test_equal_attempt_counts_per_case_preserve_metric_rows_and_unpaired_lift_stays_absent():
    rows = [{"entry_id": case, "accuracy": value} for case, value in (("a", 0.1), ("b", 0.5))]
    assert "weighting" not in _compute_lift({}, {}, rows * 2, rows)["accuracy"]
    assert "accuracy" not in _compute_lift({}, {}, rows[:1], rows[1:])
