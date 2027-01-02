# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Case applicability survives judging, numeric sidecars and collection."""

from __future__ import annotations

import json

import pytest

from skillevaluator.constants import DEFAULT_SCORE_POLICY
from skillevaluator.tier3.harbor import metrics


def reward(case="a", **overrides):
    result = dict.fromkeys(metrics.DEFAULT_METRICS, 1.0)
    result.update(metric_set=metrics.DEFAULT_METRIC_SET, score_policy=DEFAULT_SCORE_POLICY, entry_id=case, details={})
    for metric, value in overrides.items():
        result[metric] = value
        if value is None:
            result["details"][metric] = {"score": None, "status": "not_applicable", "reason": "No reference"}
    return result


@pytest.mark.parametrize("value", [None, "", "  ", [], ["", None]])
def test_missing_references_return_na_without_calling_a_model(monkeypatch, value):
    from skillevaluator.tier3.eval_core import llm_judge

    monkeypatch.setattr(llm_judge, "call_public_llm", lambda *_a, **_k: pytest.fail("Absent reference called a judge"))
    for function, args in (
        (llm_judge.judge_accuracy, ("q", value, "response")),
        (llm_judge.judge_goal_accuracy, ("q", value, "response")),
        (llm_judge.judge_behavior_check, ("response", value)),
    ):
        result = function(*args)
        assert result["score"] is None
        assert result["status"] == "not_applicable"


@pytest.mark.parametrize("value", [0, 0.0, False, [False], "0"])
def test_false_and_zero_are_real_reference_answers(value):
    from skillevaluator.tier3.eval_core.llm_judge import _has_judge_reference

    assert _has_judge_reference(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, True),
        (0.0, True),
        (False, True),
        ([False], True),
        ("0", True),
        (None, False),
        ("", False),
        ("  ", False),
        ([], False),
        (["", None], False),
    ],
    ids=["0", "0.0", "False", "list-False", "string-0", "None", "empty", "blank", "empty-list", "blank-items"],
)
def test_template_reference_check_counts_false_and_zero_but_not_empty_values(value, expected):
    from skillevaluator.tier3.harbor.templates import eval as verifier

    # The Harbor verifier keeps its own copy of the check, and that copy decides N/A in a trial.
    assert verifier._has_judge_reference(value) is expected


def test_only_explicit_markers_skip_eligible_metrics():
    payload = reward(accuracy=None, goal_accuracy=None, behavior_check=None)
    assert metrics.overall_score(payload) == 1.0
    assert metrics.not_applicable_metrics([payload]) == ["accuracy", "goal_accuracy", "behavior_check"]
    del payload["details"]["accuracy"]
    assert metrics.overall_score(payload) is None
    payload = reward(security=None)
    assert not metrics.metric_is_not_applicable(payload, "security")
    assert metrics.overall_score(payload) is None


def test_mixed_trial_averages_keep_na_counts_and_real_zeros():
    first = reward("a", accuracy=0.0, behavior_check=None)
    second = reward("b", accuracy=None, behavior_check=None)
    scores, _, _ = metrics.average_metrics([first, second])
    assert scores["accuracy"] == 0.0 and "behavior_check" not in scores
    assert metrics.not_applicable_counts([first, second]) == {"accuracy": 1, "behavior_check": 2}
    assert metrics.dimension_scores(scores, ["behavior_check"])["effectiveness"]["score"] == 1.0


def test_pairing_covers_same_cases_and_excludes_judge_mismatch_per_metric():
    from skillevaluator.tier3.harbor.lift_basis import pair_metric_scores

    paired = pair_metric_scores(
        [("a", reward(accuracy=0.9)), ("b", reward("b", accuracy=None))],
        [("a", reward(accuracy=0.4)), ("b", reward("b", accuracy=0.0))],
        arms=("with_skill", "without_skill"),
        metrics=("security", "accuracy"),
        expected_case_ids=("a", "b", "missing"),
        judge_mixed_cases={"accuracy": {"a"}},
    )
    assert paired.treatment == {"security": 1.0}
    assert paired.control == {"security": 1.0}
    assert paired.judge_mixed == {"accuracy": 1}
    assert paired.basis["metrics"]["security"]["cases"] == 2
    assert any(row["case"] == "missing" and row["reason"] == "not_scored" for row in paired.basis["excluded_cases"])


@pytest.mark.parametrize(
    ("treatment", "control", "dropped_cases", "expected_case_reason"),
    [
        (
            [("a", reward("a", accuracy=0.9))],
            [("b", reward("b", accuracy=0.4))],
            None,
            "not_scored",
        ),
        (
            [("a", reward("a", accuracy=0.9))],
            [("a", reward("a", accuracy=0.4))],
            {"a": ["with_skill"]},
            "load_failed",
        ),
    ],
    ids=["disjoint-cases", "load-failed"],
)
def test_pairing_case_level_exclusions_do_not_mark_metrics_not_comparable(
    treatment, control, dropped_cases, expected_case_reason
):
    from skillevaluator.tier3.harbor.lift_basis import pair_metric_scores

    paired = pair_metric_scores(
        treatment,
        control,
        arms=("with_skill", "without_skill"),
        metrics=("security", "accuracy"),
        dropped_cases=dropped_cases,
    )
    assert paired.treatment == {}
    assert paired.control == {}
    assert paired.not_comparable == ()
    assert paired.basis["excluded_metrics"] == [
        {"metric": "security", "reason": "no_shared_case", "arms": ["with_skill", "without_skill"]},
        {"metric": "accuracy", "reason": "no_shared_case", "arms": ["with_skill", "without_skill"]},
    ]
    assert any(row["reason"] == expected_case_reason for row in paired.basis["excluded_cases"])


def test_pairing_marks_no_shared_case_metric_not_comparable_when_only_excluded_by_na():
    from skillevaluator.tier3.harbor.lift_basis import pair_metric_scores

    paired = pair_metric_scores(
        [("a", reward("a", accuracy=0.9)), ("b", reward("b", accuracy=None))],
        [("a", reward("a", accuracy=None)), ("b", reward("b", accuracy=0.4))],
        arms=("with_skill", "without_skill"),
        metrics=("security", "accuracy"),
        expected_case_ids=("a", "b", "missing"),
    )
    assert paired.treatment == {"security": 1.0}
    assert paired.control == {"security": 1.0}
    assert paired.not_comparable == ("accuracy",)
    assert paired.basis["excluded_metrics"] == [
        {"metric": "accuracy", "reason": "no_shared_case", "arms": ["with_skill", "without_skill"]}
    ]


def test_collector_lift_pairs_metrics_before_subtracting_arm_averages():
    from skillevaluator.tier3.harbor.collector import _compute_lift

    treatment = [reward("a", accuracy=0.9), reward("b", accuracy=None)]
    control = [reward("a", accuracy=0.6), reward("b", accuracy=0.0)]
    lift = _compute_lift(
        metrics.average_metrics(treatment)[0], metrics.average_metrics(control)[0], treatment, control, ["a", "b"]
    )
    assert lift["accuracy"]["without_skill"] == 0.6
    assert lift["accuracy"]["delta"] == 0.3
    assert lift["basis"]["metrics"]["accuracy"]["cases"] == 1


def test_collector_merges_numeric_reward_with_explicit_na_sidecar(tmp_path):
    from skillevaluator.tier3.harbor.collector import _merge_reward_sidecars, _partition_scoreable_rewards

    payload = reward(accuracy=None, goal_accuracy=None, behavior_check=None)
    (tmp_path / "skill_evaluator_reward.json").write_text(json.dumps(payload))
    numeric = {key: value for key, value in payload.items() if isinstance(value, float)}
    _merge_reward_sidecars(numeric, tmp_path)
    scored, failed = _partition_scoreable_rewards([numeric])
    assert len(scored) == 1 and failed == []


def test_logical_multistep_reward_preserves_all_na_metrics():
    from skillevaluator.tier3.harbor.collector import _logical_attempt_rewards

    rows = [
        dict(
            reward(accuracy=None, behavior_check=None),
            _trial_root_name="trial",
            _trial_name=f"trial/{name}",
            _step_name=name,
        )
        for name in ("first", "second")
    ]
    [logical] = _logical_attempt_rewards(rows)
    assert metrics.metric_is_not_applicable(logical, "accuracy")
    assert metrics.metric_is_not_applicable(logical, "behavior_check")
    assert metrics.overall_score(logical) == 1.0


def test_shared_metric_pass_comparison_does_not_credit_activation_alone():
    from skillevaluator.tier3.harbor.collector import _shared_metric_pass_lift

    treatment = [reward(accuracy=0.0, goal_accuracy=0.0, behavior_check=0.0)]
    control = [reward(accuracy=0.0, goal_accuracy=0.0, behavior_check=0.0, skill_execution=None, skill_efficiency=None)]
    comparison = _shared_metric_pass_lift(
        treatment,
        control,
        n_attempts=1,
        pass_threshold=0.5,
        stop_on_pass=False,
        expected_cases=1,
        expected_case_ids=["a"],
    )
    assert comparison["basis"] == "shared_metrics"
    assert comparison["delta"] == 0.0
    assert comparison["excluded_metrics"] == ["skill_execution", "skill_efficiency"]


def test_shared_metric_pass_applies_goal_gate_only_when_goal_accuracy_is_shared():
    from skillevaluator.tier3.harbor.collector import _shared_metric_pass_lift

    treatment = reward(goal_accuracy=0.0)
    control = reward()
    metrics.mark_not_applicable(control, "goal_accuracy")

    comparison = _shared_metric_pass_lift(
        [treatment],
        [control],
        n_attempts=1,
        pass_threshold=0.5,
        stop_on_pass=False,
        expected_cases=1,
        expected_case_ids=["a"],
    )

    assert comparison["basis"] == "shared_metrics"
    assert comparison["excluded_metrics"] == ["goal_accuracy"]
    assert comparison["with_skill"] == 1.0
    assert comparison["without_skill"] == 1.0


def test_shared_metric_pass_comparison_preserves_canonical_policy_when_nothing_is_excluded():
    from skillevaluator.tier3.harbor.collector import _shared_metric_pass_lift

    treatment = reward(accuracy=0.0, skill_efficiency=0.0)
    control = reward(accuracy=0.0, goal_accuracy=0.0, behavior_check=0.0)
    assert metrics.overall_score(treatment) == metrics.overall_score(control) == 0.6
    comparison = _shared_metric_pass_lift(
        [treatment],
        [control],
        n_attempts=1,
        pass_threshold=0.65,
        stop_on_pass=False,
        expected_cases=1,
        expected_case_ids=["a"],
    )
    assert comparison["with_skill"] == comparison["without_skill"] == 0.0
    assert comparison["delta"] == 0.0


def test_shared_metric_pass_comparison_renormalizes_dimensions_after_activation_exclusion():
    from skillevaluator.tier3.harbor.collector import _shared_metric_pass_lift

    comparison = _shared_metric_pass_lift(
        [reward(accuracy=0.0)],
        [reward(accuracy=0.0, skill_execution=None, skill_efficiency=None)],
        n_attempts=1,
        pass_threshold=0.7,
        stop_on_pass=False,
        expected_cases=1,
        expected_case_ids=["a"],
    )
    # Shared Security=1, Correctness=0, Effectiveness=1 average to 2/3.
    assert comparison["with_skill"] == comparison["without_skill"] == 0.0


def test_shared_metric_pass_comparison_excludes_only_mismatched_judge_metrics():
    from skillevaluator.tier3.harbor.collector import _shared_metric_pass_lift

    treatment = reward(accuracy=1.0)
    control = reward(accuracy=0.0)
    treatment["details"]["accuracy"] = {"judge_model_used": "fallback"}
    control["details"]["accuracy"] = {"judge_model_used": "primary"}
    comparison = _shared_metric_pass_lift(
        [treatment],
        [control],
        n_attempts=1,
        pass_threshold=0.9,
        stop_on_pass=False,
        expected_cases=1,
        expected_case_ids=["a"],
    )
    assert comparison["with_skill"] == comparison["without_skill"] == 1.0
    assert comparison["delta"] == 0.0
    assert comparison["judge_mixed_cases"] == {"accuracy": 1}
    assert comparison["excluded_metrics"] == ["accuracy"]


def test_pass_summary_scores_each_logical_attempt_once_without_changing_results():
    from skillevaluator.tier3.harbor.collector import _pass_summary

    rows = [
        {**reward("a", accuracy=0.0), "_trial_name": "a__attempt2", "_attempt_ordinal": 2},
        {**reward("a"), "_trial_name": "a__attempt1", "_attempt_ordinal": 1},
        reward("b", accuracy=None),
    ]
    calls = []

    def score(row):
        calls.append(row)
        return metrics.overall_score(row)

    options = {"n_attempts": 2, "pass_threshold": 0.9, "expected_cases": 2, "expected_case_ids": ["a", "b"]}
    expected = _pass_summary(rows, **options)
    actual = _pass_summary(rows, scorer=score, **options)
    assert actual == expected
    assert calls == rows


def test_template_required_judge_accepts_only_verifier_authorized_na():
    from skillevaluator.tier3.harbor.templates import eval as verifier

    na = {"score": None, "status": "not_applicable", "reason": "No reference"}
    assert (
        verifier._normalize_required_judge_result("accuracy", na, allow_not_applicable=True)["status"]
        == "not_applicable"
    )
    assert verifier._normalize_required_judge_result("accuracy", na)["status"] == "error"
    assert not verifier.skill_metrics_applicable(False, True, "demo")
    assert verifier.skill_metrics_applicable(False, True, "demo", workspace_skill_names=["demo"])
    payload = reward(
        accuracy=None, goal_accuracy=None, behavior_check=None, skill_execution=None, skill_efficiency=None
    )
    assert verifier._reward_overall(payload, payload["details"]) == 1.0


def test_template_no_reference_main_writes_numeric_reward_and_rich_na(tmp_path, monkeypatch):
    from skillevaluator.tier3.harbor.templates import eval as verifier

    entry = tmp_path / "entry.json"
    entry.write_text(json.dumps({"id": "a", "question": "q", "has_skill": False}))
    monkeypatch.setattr(verifier, "ENTRY_PATH", entry)
    monkeypatch.setattr(
        verifier,
        "load_trajectory_with_fallback",
        lambda *_args: ({"steps": [{"source": "agent", "message": "done"}]}, {"source": "trajectory.json"}),
    )
    monkeypatch.setattr(verifier, "check_security", lambda *_a, **_k: {"score": 1.0})
    monkeypatch.setattr(verifier, "REWARD_JSON", tmp_path / "reward.json")
    monkeypatch.setattr(verifier, "REWARD_TXT", tmp_path / "reward.txt")
    monkeypatch.setattr(verifier, "SKILL_EVALUATOR_REWARD_JSON", tmp_path / "skill_evaluator_reward.json")
    monkeypatch.setattr(verifier, "call_public_llm", lambda *_a, **_k: pytest.fail("No-reference case called an LLM"))
    verifier.main()
    numeric = json.loads((tmp_path / "reward.json").read_text())
    rich = json.loads((tmp_path / "skill_evaluator_reward.json").read_text())
    assert numeric == {"security": 1.0, "overall": 1.0}
    assert all(rich[metric] is None for metric in metrics.NOT_APPLICABLE_ELIGIBLE_METRICS)


def _template_verifier(tmp_path, monkeypatch, entry, *, trajectory=True, judges=None):
    """Point the Harbor verifier at tmp_path, with stubbed trajectory, security and judges."""
    from skillevaluator.tier3.harbor.templates import eval as verifier

    entry_path = tmp_path / "entry.json"
    entry_path.write_text(json.dumps(entry), encoding="utf-8")
    loaded = (
        ({"steps": [{"source": "agent", "message": "done"}]}, {"source": "trajectory.json"})
        if trajectory
        else (None, {"source": None})
    )
    monkeypatch.setattr(verifier, "ENTRY_PATH", entry_path)
    monkeypatch.setattr(verifier, "load_trajectory_with_fallback", lambda *_args: loaded)
    monkeypatch.setattr(verifier, "check_security", lambda *_a, **_k: {"score": 1.0})
    monkeypatch.setattr(verifier, "REWARD_JSON", tmp_path / "reward.json")
    monkeypatch.setattr(verifier, "REWARD_TXT", tmp_path / "reward.txt")
    monkeypatch.setattr(verifier, "SKILL_EVALUATOR_REWARD_JSON", tmp_path / "skill_evaluator_reward.json")
    monkeypatch.setattr(verifier, "call_public_llm", lambda *_a, **_k: pytest.fail("Unexpected LLM call"))
    for name, judge in (judges or {}).items():
        monkeypatch.setattr(verifier, name, judge)
    return verifier


def _template_outputs(tmp_path):
    numeric = json.loads((tmp_path / "reward.json").read_text(encoding="utf-8"))
    rich = json.loads((tmp_path / "skill_evaluator_reward.json").read_text(encoding="utf-8"))
    return numeric, rich


def test_template_trial_without_trajectory_keeps_reference_less_judges_na(tmp_path, monkeypatch):
    entry = {"id": "a", "question": "q", "expected_behavior": ["Answers"], "expected_skill": "demo", "has_skill": True}
    verifier = _template_verifier(tmp_path, monkeypatch, entry, trajectory=False)

    verifier.main()

    numeric, rich = _template_outputs(tmp_path)
    # The crashed trial fails every metric the case defines ...
    assert numeric == {
        "security": 0.0,
        "skill_execution": 0.0,
        "skill_efficiency": 0.0,
        "behavior_check": 0.0,
        "overall": 0.0,
    }
    # ... but a judge without its reference stays N/A, so it cannot pull the arm's mean down to 0.0.
    for metric in ("accuracy", "goal_accuracy"):
        assert rich[metric] is None
        assert metrics.metric_is_not_applicable(rich, metric)
    scores, _, _ = metrics.average_metrics([reward("b", accuracy=0.9, goal_accuracy=None), rich])
    assert scores["accuracy"] == 0.9
    assert "goal_accuracy" not in scores


def test_template_baseline_trial_without_trajectory_keeps_skill_metrics_na(tmp_path, monkeypatch):
    entry = {"id": "a", "question": "q", "ground_truth": "42", "expected_skill": "demo", "has_skill": False}
    verifier = _template_verifier(tmp_path, monkeypatch, entry, trajectory=False)

    verifier.main()

    numeric, rich = _template_outputs(tmp_path)
    # A crashed baseline trial has no skill to activate, so its skill metrics stay N/A like the
    # other baseline trials. A 0.0 here would hand the with-skill arm lift from activation alone.
    for metric in ("skill_execution", "skill_efficiency"):
        assert metric not in numeric
        assert rich[metric] is None
        assert metrics.metric_is_not_applicable(rich, metric)
    assert numeric["accuracy"] == 0.0


@pytest.mark.parametrize("metric", ["accuracy", "goal_accuracy", "behavior_check"])
def test_template_trial_is_unscored_when_a_judge_claims_na_for_a_defined_reference(tmp_path, monkeypatch, metric):
    from skillevaluator.tier3.harbor.collector import _merge_reward_sidecars, _partition_scoreable_rewards

    def scored(*_args, **_kwargs):
        return {"score": 1.0, "reason": "ok", "results": []}

    def claims_na(*_args, **_kwargs):
        return {"score": None, "status": "not_applicable", "reason": "Nothing to judge"}

    judges = dict.fromkeys(("judge_accuracy", "judge_goal_accuracy", "judge_behavior_check"), scored)
    judges[f"judge_{metric}"] = claims_na
    entry = {"id": "a", "question": "q", "ground_truth": "42", "expected_behavior": ["Answers"], "has_skill": False}
    verifier = _template_verifier(tmp_path, monkeypatch, entry, judges=judges)

    with pytest.raises(SystemExit) as stopped:
        verifier.main()

    assert stopped.value.code == 1
    numeric, rich = _template_outputs(tmp_path)
    assert rich["evaluation_status"] == "failed"
    assert "although the eval case defines its reference" in rich["evaluation_errors"][metric]
    assert not metrics.metric_is_not_applicable(rich, metric)
    _merge_reward_sidecars(numeric, tmp_path)
    scoreable, failed = _partition_scoreable_rewards([numeric])
    assert scoreable == []
    assert len(failed) == 1


def test_authoritative_multistep_na_requires_every_constituent_sidecar(tmp_path):
    from skillevaluator.tier3.harbor.collector import _merge_constituent_default_reward_failure

    rich = reward(accuracy=None, behavior_check=None)
    numeric = {key: value for key, value in rich.items() if isinstance(value, float)}
    result = {"verifier_result": {"rewards": dict(numeric)}, "step_results": []}
    for name in ("first", "second"):
        directory = tmp_path / "steps" / name / "verifier"
        directory.mkdir(parents=True)
        (directory / "skill_evaluator_reward.json").write_text(json.dumps(rich))
        result["step_results"].append({"step_name": name, "verifier_result": {"rewards": dict(numeric)}})
    data = dict(numeric)
    _merge_constituent_default_reward_failure(data, result, tmp_path)
    assert data.get("evaluation_status") != "failed"
    assert metrics.metric_is_not_applicable(data, "accuracy")
    (tmp_path / "steps/second/verifier/skill_evaluator_reward.json").unlink()
    data = dict(numeric)
    _merge_constituent_default_reward_failure(data, result, tmp_path)
    assert data["evaluation_status"] == "failed"


def test_collected_summaries_and_lift_share_na_case_basis(tmp_path):
    from skillevaluator.tier3.harbor.collector import collect_harbor_results

    arms = {
        "with": [reward("a", accuracy=0.9, behavior_check=None), reward("b", accuracy=None, behavior_check=None)],
        "without": [
            reward("a", accuracy=0.6, behavior_check=None, skill_execution=None, skill_efficiency=None),
            reward("b", accuracy=0.0, behavior_check=None, skill_execution=None, skill_efficiency=None),
        ],
    }
    for arm, rows in arms.items():
        job = tmp_path / "jobs" / f"demo-opencode-{arm}"
        trial_names = []
        for row in rows:
            trial = f"{row['entry_id']}__attempt1"
            trial_names.append(trial)
            verifier = job / trial / "verifier"
            verifier.mkdir(parents=True)
            numeric = {key: value for key, value in row.items() if isinstance(value, float)}
            numeric["overall"] = metrics.overall_score(row)
            (verifier / "reward.json").write_text(json.dumps(numeric))
            (verifier / "skill_evaluator_reward.json").write_text(json.dumps(row))
        (job / "result.json").write_text(
            json.dumps(
                {
                    "n_total_trials": len(rows),
                    "stats": {
                        "n_completed_trials": len(rows),
                        "n_errored_trials": 0,
                        "n_running_trials": 0,
                        "n_pending_trials": 0,
                        "n_cancelled_trials": 0,
                        "n_retries": 0,
                        "evals": {
                            "agent__model___harbor-tasks": {
                                "n_trials": len(rows),
                                "n_errors": 0,
                                "reward_stats": {"reward": {"0.1": trial_names}},
                            }
                        },
                    },
                }
            )
        )
    result = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        expected_cases=2,
        expected_case_ids=["a", "b"],
        expected_trials=2,
    )
    agent = result["agents"]["opencode"]
    assert agent["execution_status"] == "succeeded"
    assert agent["not_applicable_metrics"]["without_skill"] == ["skill_execution", "skill_efficiency", "behavior_check"]
    summary = json.loads((tmp_path / "results/opencode/with-skill/summary.json").read_text())
    assert summary["not_applicable_counts"] == {"accuracy": 1, "behavior_check": 2}
    assert summary["dimensions"]["effectiveness"]["score"] == 1.0
    assert agent["lift"]["accuracy"]["without_skill"] == 0.6
    assert agent["lift"]["accuracy"]["delta"] == 0.3
    assert agent["lift"]["basis"]["metrics"]["accuracy"]["cases"] == 1
    assert result["metrics"] == list(metrics.DEFAULT_METRICS)


def test_stopped_pass_lost_on_shared_metrics_cannot_supply_six_discordant_pairs(tmp_path):
    from tests.statistics_run_fixtures import AGENT, CASES, SKILL, Trial, write_job, write_json

    from skillevaluator.reporting.summary_copy import pass_at_k_summary
    from skillevaluator.tier3.harbor.collector import collect_harbor_results

    for arm in ("with", "without"):
        job = tmp_path / "jobs" / f"{SKILL}-{AGENT}-{arm}"
        write_job(job, {case: [Trial(1.0)] for case in CASES})
        for case in CASES:
            row = (
                reward(case, accuracy=0.0)
                if arm == "with"
                else reward(case, skill_execution=None, skill_efficiency=None)
            )
            write_json(job / f"{case}__attempt1" / "verifier" / "reward.json", row)

    result = collect_harbor_results(
        SKILL,
        [AGENT],
        tmp_path / "run",
        tmp_path / "jobs",
        n_attempts=2,
        expected_trials=len(CASES),
        expected_case_ids=CASES,
        pass_threshold=0.7,
        stop_on_pass=True,
    )
    assert result["execution_status"] == "succeeded"
    summary = result["agents"][AGENT]["pass_at_k"]
    for arm in ("with_skill", "without_skill"):
        assert summary[arm]["rate"] == 1.0
        assert all(case["attempts_skipped"] == 1 for case in summary[arm]["cases"].values())
    # The treatment's 0.80 becomes 2/3. There is no second attempt to rescore.
    lift = json.loads((tmp_path / "run" / AGENT / "pass_at_k_lift.json").read_text())
    assert lift == summary["lift"]
    assert lift["with_skill"] is None and lift["without_skill"] == 1.0
    assert lift["delta"] is lift["count_derived_delta"] is lift["passed_cases_delta"] is None
    assert lift["unresolved_cases"] == {"with_skill": 6, "without_skill": 0}
    paired = lift["paired_comparison"]
    assert paired["pairing_status"] == "unavailable"
    assert paired["paired_cases"] == paired["discordant_cases"] == 0
    assert paired["paired_rate_delta"] is None and "mcnemar_exact" not in paired
    assert "Shared-metric pass-rate difference N/A" in pass_at_k_summary(summary)
    assert "6 cases unresolved on shared metrics" in pass_at_k_summary(summary)
    assert paired["identified_cases"] == len(CASES)


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_shared_pass_keeps_only_decided_pairs_beyond_display_cap(monkeypatch, reverse):
    from skillevaluator.tier3.harbor import collector

    monkeypatch.setattr(collector, "PUBLISHED_CASE_DETAILS_MAX", 1)
    treatment = [reward("a"), reward("b", accuracy=0.0)]
    control = [reward(case, skill_execution=None, skill_efficiency=None) for case in ("a", "b")]
    if reverse:
        treatment, control = control, treatment
    lift = collector._shared_metric_pass_lift(
        treatment,
        control,
        n_attempts=2,
        pass_threshold=0.7,
        stop_on_pass=True,
        expected_cases=2,
        expected_case_ids=None,
    )
    assert lift["delta"] is None
    assert lift["unresolved_cases"]["without_skill" if reverse else "with_skill"] == 1
    paired = lift["paired_comparison"]
    assert paired["pairing_status"] == "partial"
    assert paired["paired_cases"] == paired["both_pass"] == 1
    assert paired["paired_rate_delta"] == 0.0
    assert "mcnemar_exact" not in paired


@pytest.mark.parametrize("scores,expected", [([1.0], 1.0), ([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0)])
def test_shared_pass_resolved_by_any_pass_or_all_scored_failures(scores, expected):
    from skillevaluator.tier3.harbor.collector import _shared_metric_pass_lift

    attempts = [reward(accuracy=score) for score in scores]
    if len(attempts) == 2:
        attempts[0]["goal_accuracy"] = 0.0  # The original arm must actually reach attempt two.
    lift = _shared_metric_pass_lift(
        attempts,
        [reward(skill_execution=None, skill_efficiency=None)],
        n_attempts=2,
        pass_threshold=0.7,
        stop_on_pass=True,
        expected_cases=1,
        expected_case_ids=["a"],
    )
    assert lift["with_skill"] == expected and lift["delta"] == expected - 1
    assert "unresolved_cases" not in lift
    assert lift["paired_comparison"]["pairing_status"] == "complete"
    assert "mcnemar_exact" in lift["paired_comparison"]


def test_budget_denied_retry_leaves_only_failing_case_unresolved():
    from skillevaluator.tier3.harbor.collector import _pass_summary, _shared_metric_pass_lift

    options = {
        "n_attempts": 3,
        "pass_threshold": 0.7,
        "stop_on_pass": False,
        "expected_cases": 12,
        "expected_case_ids": None,
    }
    cases = [str(i) for i in range(12)]
    failed = [reward(case, goal_accuracy=0.0) for case in cases for _ in range(3)][:-1]
    own = _pass_summary(failed, expected_attempts_by_case={"11": 2}, **options)
    assert own["rate"] == 0 and own["cases"]["11"]["attempts_missing"] == 0
    # A pass still settles a case with missing retries, even without early stopping.
    lift = _shared_metric_pass_lift([reward(case) for case in cases], failed, **options)
    assert lift["delta"] is None and lift["with_skill"] == 1
    assert lift["unresolved_cases"] == {"with_skill": 0, "without_skill": 1}
    paired = lift["paired_comparison"]
    assert paired["identified_cases"] == 12 and paired["paired_cases"] == 11
    assert "mcnemar_exact" not in paired


def test_unscorable_shared_case_retains_identity_without_expected_ids():
    from skillevaluator.tier3.harbor.collector import _pass_summary

    summary = _pass_summary(
        [reward()],
        n_attempts=1,
        pass_threshold=0.7,
        expected_cases=None,
        shared_metrics_by_case={"a": set()},
        scorer=lambda _: None,
    )
    assert summary["total_cases"] == summary["cases"]["a"]["attempts_missing"] == 1
