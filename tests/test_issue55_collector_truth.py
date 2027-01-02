# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end collector truthfulness regressions for issue #55."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from skillevaluator.evaluation.tier3_report import (
    agent_eval_result_from_directory,
    build_agent_eval_payload,
    render_agent_eval_html_report,
)
from skillevaluator.tier3.harbor import collector as collector_module
from skillevaluator.tier3.harbor import report, report_data
from skillevaluator.tier3.harbor.collector import (
    _copy_trial_artifacts,
    _extract_rewards,
    _mask_exact_text,
    _mask_exact_values,
    _redacted_artifact_text,
    _write_redacted_text_copy,
    collect_harbor_results,
)
from skillevaluator.tier3.harbor.metrics import (
    CUSTOM_ONLY_METRIC_SET,
    CUSTOM_SCORE_POLICY,
    DEFAULT_METRIC_SET,
    DEFAULT_METRICS,
    DEFAULT_SCORE_POLICY,
    LEGACY_METRIC_SET,
    LEGACY_METRICS,
    LEGACY_SCORE_POLICY,
    MAX_CUSTOM_METRIC_NAME_BYTES,
    MAX_CUSTOM_METRICS,
    extract_custom_metrics,
    overall_score,
)

FIFO_SUBPROCESS_TIMEOUT_SECONDS = 10


def _write_complete_job_result(job_dir: Path, trial_names: list[str]) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": len(trial_names),
                "stats": {
                    "n_completed_trials": len(trial_names),
                    "n_errored_trials": 0,
                    "n_running_trials": 0,
                    "n_pending_trials": 0,
                    "n_cancelled_trials": 0,
                    "n_retries": 0,
                    "evals": {
                        "agent__model___harbor-tasks": {
                            "n_trials": len(trial_names),
                            "n_errors": 0,
                            "reward_stats": {"reward": {"0.1": trial_names}},
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )


def _default_reward(entry_id: str, score: float) -> dict[str, object]:
    return {
        "entry_id": entry_id,
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, score),
        "overall": score,
        "details": {
            "goal_accuracy": {
                "score": score,
                "reason": "the requested result was not produced" if score < 0.8 else "goal completed",
            }
        },
    }


def _write_reward(
    job_dir: Path,
    trial_name: str,
    reward: dict[str, object],
    *,
    sidecar: dict[str, object] | None = None,
    custom: dict[str, object] | None = None,
) -> None:
    verifier = job_dir / trial_name / "verifier"
    verifier.mkdir(parents=True, exist_ok=True)
    (verifier / "reward.json").write_text(json.dumps(reward), encoding="utf-8")
    if sidecar is not None:
        (verifier / "skill_evaluator_reward.json").write_text(json.dumps(sidecar), encoding="utf-8")
    if custom is not None:
        (verifier / "custom_reward.json").write_text(json.dumps(custom), encoding="utf-8")


def _failed_judge_artifacts(entry_id: str, *, reason: str = "judge request returned HTTP 401") -> tuple[dict, dict]:
    numeric = {
        "security": 1.0,
        "skill_execution": 1.0,
        "skill_efficiency": 1.0,
        "overall": 0.0,
    }
    rich = {
        "entry_id": entry_id,
        "metric_set": DEFAULT_METRIC_SET,
        "security": 1.0,
        "skill_execution": 1.0,
        "skill_efficiency": 1.0,
        "accuracy": None,
        "goal_accuracy": None,
        "behavior_check": None,
        "evaluation_status": "failed",
        "evaluation_errors": {
            "accuracy": reason,
            "goal_accuracy": "judge response was malformed",
            "behavior_check": "judge timed out",
        },
    }
    return numeric, rich


def _write_authoritative_multistep_result(
    job_dir: Path,
    trial_name: str,
    *,
    aggregate: dict[str, object],
    step_rewards: list[dict[str, object]],
) -> Path:
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "verifier_result": {"rewards": aggregate},
                "step_results": [
                    {"step_name": f"step-{index}", "verifier_result": {"rewards": rewards}}
                    for index, rewards in enumerate(step_rewards, start=1)
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])
    return trial_dir


def _collect(
    tmp_path: Path,
    *,
    skip_baseline: bool,
    case_ids: list[str],
    pass_threshold: float = 0.50,
) -> dict[str, object]:
    return collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=skip_baseline,
        pass_threshold=pass_threshold,
        expected_cases=len(case_ids),
        expected_case_ids=case_ids,
        expected_trials=len(case_ids),
    )


def test_collection_and_canonical_report_share_one_versioned_overall_score_policy(tmp_path: Path) -> None:
    skill_path = tmp_path / "demo"
    skill_path.mkdir()
    baseline = {"entry_id": "case-001", "metric_set": DEFAULT_METRIC_SET, **dict.fromkeys(DEFAULT_METRICS, 0.5)}
    with_skill = {
        "entry_id": "case-001",
        "metric_set": DEFAULT_METRIC_SET,
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }
    for variant, reward in (("with", with_skill), ("without", baseline)):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        _write_reward(job_dir, "case-001__attempt", reward)
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])
    agent = result["agents"]["opencode"]
    payload = build_agent_eval_payload(
        "demo",
        result["agents"],
        attempt_policy=result["attempt_policy"],
        use_llm_judge=False,
    )

    assert result["score_policy"] == DEFAULT_SCORE_POLICY
    assert result["attempt_policy"]["score_policy"] == DEFAULT_SCORE_POLICY
    assert agent["lift"]["overall"] == {"with_skill": 0.49, "without_skill": 0.5, "delta": -0.01}
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.49
    with_summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert with_summary["overall_score"] == 0.49
    assert with_summary["score_policy"] == DEFAULT_SCORE_POLICY
    assert payload is not None
    assert payload["score_policy"] == DEFAULT_SCORE_POLICY
    assert payload["summary"]["score_policy"] == DEFAULT_SCORE_POLICY
    assert payload["overall_score"] == 0.49
    assert payload["overall_lift"] == -0.01

    report_path = render_agent_eval_html_report(skill_path, tmp_path / "results", use_llm_judge=False)
    report_html = report_path.read_text(encoding="utf-8")
    assert DEFAULT_SCORE_POLICY in report_html
    assert "-0.01" in report_html

    persisted_policy = json.loads((tmp_path / "results" / "attempt_policy.json").read_text(encoding="utf-8"))
    assert persisted_policy["score_policy"] == DEFAULT_SCORE_POLICY
    assert DEFAULT_SCORE_POLICY in persisted_policy["score_definition"]


def test_recollecting_historical_rewards_keeps_pass_summary_and_report_consistent(tmp_path: Path) -> None:
    skill_path = tmp_path / "demo"
    skill_path.mkdir()
    with_skill = {
        "entry_id": "case-001",
        "metric_set": DEFAULT_METRIC_SET,
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
        "overall": 0.5583,
    }
    baseline = {
        "entry_id": "case-001",
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 0.5),
        "overall": 0.5,
    }
    for variant, reward in (("with", with_skill), ("without", baseline)):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        _write_reward(job_dir, "case-001__attempt", reward)
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])
    with_summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    report = build_agent_eval_payload(
        "demo", result["agents"], attempt_policy=result["attempt_policy"], use_llm_judge=False
    )

    assert result["score_policy"] == LEGACY_SCORE_POLICY
    assert with_summary["score_policy"] == LEGACY_SCORE_POLICY
    assert with_summary["overall_score"] == 0.5583
    assert result["agents"]["opencode"]["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.5583
    assert result["agents"]["opencode"]["lift"]["overall"]["delta"] == 0.0583
    assert report is not None
    assert report["overall_score"] == 0.5583


def test_historical_condition_accepts_cases_where_both_formulas_agree(tmp_path: Path) -> None:
    historical = {
        "entry_id": "case-001",
        "metric_set": DEFAULT_METRIC_SET,
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
        "overall": 0.5583,
    }
    equal_formulas = {
        "entry_id": "case-002",
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 0.5),
        "overall": 0.5,
    }
    for variant, rewards in (
        ("with", [historical, equal_formulas]),
        ("without", [dict(equal_formulas, entry_id="case-001"), equal_formulas]),
    ):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        for index, reward in enumerate(rewards, start=1):
            _write_reward(job_dir, f"case-{index:03d}__attempt", reward)
        _write_complete_job_result(job_dir, ["case-001__attempt", "case-002__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001", "case-002"])

    assert result["execution_status"] == "succeeded"
    assert result["score_policy"] == LEGACY_SCORE_POLICY
    assert result["agents"]["opencode"]["lift"]["overall"]["delta"] == 0.0292


def test_mixed_explicit_reward_policies_fail_the_condition(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    for index, policy in enumerate((DEFAULT_SCORE_POLICY, LEGACY_SCORE_POLICY), start=1):
        _write_reward(
            job_dir,
            f"case-{index:03d}__attempt",
            {
                "entry_id": f"case-{index:03d}",
                "metric_set": DEFAULT_METRIC_SET,
                "score_policy": policy,
                **dict.fromkeys(DEFAULT_METRICS, 0.5),
                "overall": 0.5,
            },
        )
    _write_complete_job_result(job_dir, ["case-001__attempt", "case-002__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001", "case-002"])
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )

    assert result["execution_status"] == "failed"
    assert summary["execution_status"] == "failed"
    assert summary["overall_score"] is None
    assert any("score policies" in error.lower() for error in result["execution_errors"])


def test_paired_conditions_with_different_policies_have_no_publishable_scores(tmp_path: Path) -> None:
    for variant, policy, score in (
        ("with", DEFAULT_SCORE_POLICY, 0.8),
        ("without", LEGACY_SCORE_POLICY, 0.2),
    ):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        _write_reward(
            job_dir,
            "case-001__attempt",
            {
                "entry_id": "case-001",
                "metric_set": DEFAULT_METRIC_SET,
                "score_policy": policy,
                **dict.fromkeys(DEFAULT_METRICS, score),
                "overall": score,
            },
        )
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])
    agent = result["agents"]["opencode"]
    with_summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    without_summary = json.loads(
        (tmp_path / "results" / "opencode" / "without-skill" / "summary.json").read_text(encoding="utf-8")
    )

    assert result["execution_status"] == "failed"
    assert agent["lift"] == {}
    assert with_summary["execution_status"] == "failed"
    assert without_summary["execution_status"] == "failed"
    assert with_summary["scores"] == without_summary["scores"] == {}


def test_multi_agent_collection_rejects_incomparable_score_policies(tmp_path: Path) -> None:
    for agent, policy in (("opencode", DEFAULT_SCORE_POLICY), ("codex", LEGACY_SCORE_POLICY)):
        job_dir = tmp_path / "jobs" / f"demo-{agent}-with"
        _write_reward(
            job_dir,
            "case-001__attempt",
            {
                "entry_id": "case-001",
                "metric_set": DEFAULT_METRIC_SET,
                "score_policy": policy,
                **dict.fromkeys(DEFAULT_METRICS, 0.5),
                "overall": 0.5,
            },
        )
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = collect_harbor_results(
        skill_name="demo",
        agents=["opencode", "codex"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert result["execution_status"] == "failed"
    assert result["score_policy"] == "mixed-score-policies"
    assert "comparison" not in result
    assert any("score policies" in error.lower() for error in result["execution_errors"])


def test_multi_agent_collection_ranks_custom_only_agent_against_standard_agent(tmp_path: Path) -> None:
    rewards = {
        "opencode": {
            "entry_id": "case-001",
            "metric_set": DEFAULT_METRIC_SET,
            "score_policy": DEFAULT_SCORE_POLICY,
            **dict.fromkeys(DEFAULT_METRICS, 0.8),
            "overall": 0.8,
        },
        "codex": {
            "entry_id": "case-001",
            "metric_set": CUSTOM_ONLY_METRIC_SET,
            "overall": 0.9,
            "domain_quality": 0.9,
        },
    }
    for agent, reward in rewards.items():
        job_dir = tmp_path / "jobs" / f"demo-{agent}-with"
        _write_reward(job_dir, "case-001__attempt", reward)
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = collect_harbor_results(
        skill_name="demo",
        agents=list(rewards),
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert result["execution_status"] == "succeeded"
    assert result["score_policy"] == result["attempt_policy"]["score_policy"] == DEFAULT_SCORE_POLICY
    assert result["agents"]["codex"]["score_policy_with_skill"] == CUSTOM_SCORE_POLICY
    assert "comparison" in result
    for agents in (result["agents"], report_data.load_agent_data(tmp_path / "results")):
        payload = build_agent_eval_payload("demo", agents, attempt_policy=result["attempt_policy"], use_llm_judge=False)
        assert payload is not None
        assert payload["execution_status"] == "succeeded"
        assert payload["agents"]["opencode"]["with_skill"] == 0.8
        assert payload["agents"]["codex"]["with_skill"] == 0.9
        assert payload["best_agent"] == "codex"
        assert report._pick_best_agent(agents) == "codex"


def test_failed_later_agent_does_not_relabel_a_successful_legacy_agent(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_reward(
        job_dir,
        "case-001__attempt",
        {
            "entry_id": "case-001",
            "metric_set": DEFAULT_METRIC_SET,
            "score_policy": LEGACY_SCORE_POLICY,
            **dict.fromkeys(DEFAULT_METRICS, 0.5),
            "overall": 0.5,
        },
    )
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = collect_harbor_results(
        skill_name="demo",
        agents=["opencode", "codex"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert result["execution_status"] == "failed"
    assert result["score_policy"] == LEGACY_SCORE_POLICY
    assert LEGACY_SCORE_POLICY in result["attempt_policy"]["score_definition"]


@pytest.mark.parametrize("reverse_conditions", [False, True])
def test_different_condition_metric_sets_preserve_scores_without_overall_lift(
    tmp_path: Path, reverse_conditions: bool
) -> None:
    legacy = {
        "entry_id": "case-001",
        "metric_set": LEGACY_METRIC_SET,
        "score_policy": LEGACY_SCORE_POLICY,
        **dict.fromkeys(LEGACY_METRICS, 0.8),
        "overall": 0.8,
    }
    historical = {**legacy, "metric_set": DEFAULT_METRIC_SET, "security": 0.0, "overall": 0.6667}
    conditions = [legacy, historical]
    if reverse_conditions:
        conditions.reverse()
    for variant, reward in zip(("with", "without"), conditions, strict=True):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        _write_reward(job_dir, "case-001__attempt", reward)
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])
    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["overall_with_skill"] == conditions[0]["overall"]
    assert agent["overall_without_skill"] == conditions[1]["overall"]
    assert "overall" not in agent["lift"]
    assert all(agent["lift"][metric]["delta"] == 0.0 for metric in LEGACY_METRICS)
    assert agent["pass_at_k"]["lift"] == {}
    persisted_lift = json.loads((tmp_path / "results/opencode/lift.json").read_text(encoding="utf-8"))
    assert "overall" not in persisted_lift
    assert not (tmp_path / "results/opencode/pass_at_k_lift.json").exists()

    # Rendering older artifacts must not revive the invalid comparisons either.
    persisted_lift["overall"] = {"with_skill": 0.8, "without_skill": 0.6667, "delta": 0.1333}
    (tmp_path / "results/opencode/lift.json").write_text(json.dumps(persisted_lift), encoding="utf-8")
    (tmp_path / "results/opencode/pass_at_k_lift.json").write_text(
        json.dumps({"with_skill": 1.0, "without_skill": 0.0, "delta": 1.0}), encoding="utf-8"
    )
    for agents in (result["agents"], report_data.load_agent_data(tmp_path / "results")):
        payload = build_agent_eval_payload("demo", agents, attempt_policy=result["attempt_policy"], use_llm_judge=False)
        assert payload is not None
        assert payload["overall_score"] == conditions[0]["overall"]
        assert payload["agents"]["opencode"]["baseline"] == conditions[1]["overall"]
        assert payload["agents"]["opencode"]["lift"] is None
        assert payload["overall_lift"] is None
        assert payload["pass_at_k"]["lift"] == {}
        assert all("baseline_overall" not in trial for trial in payload["trials"])


@pytest.mark.parametrize("reverse_agents", [False, True])
@pytest.mark.parametrize("same_metric_set", [False, True])
def test_multi_agent_legacy_reports_preserve_each_agents_metric_set(
    tmp_path: Path, reverse_agents: bool, same_metric_set: bool
) -> None:
    agents = ["opencode", "codex"]
    for agent, score in zip(agents, (0.9, 0.7), strict=True):
        use_legacy = agent == "opencode" or same_metric_set
        metrics = LEGACY_METRICS if use_legacy else DEFAULT_METRICS
        job_dir = tmp_path / "jobs" / f"demo-{agent}-with"
        _write_reward(
            job_dir,
            "case-001__attempt",
            {
                "entry_id": "case-001",
                "metric_set": LEGACY_METRIC_SET if use_legacy else DEFAULT_METRIC_SET,
                "score_policy": LEGACY_SCORE_POLICY,
                **dict.fromkeys(metrics, score),
                "overall": score,
            },
        )
        _write_complete_job_result(job_dir, ["case-001__attempt"])
    if reverse_agents:
        agents.reverse()
    result = collect_harbor_results(
        skill_name="demo",
        agents=agents,
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    for data in (result["agents"], report_data.load_agent_data(tmp_path / "results")):
        payload = build_agent_eval_payload("demo", data, attempt_policy=result["attempt_policy"], use_llm_judge=False)
        assert payload is not None
        assert payload["agents"]["opencode"]["with_skill"] == 0.9
        assert payload["agents"]["codex"]["with_skill"] == 0.7
        if same_metric_set:
            assert payload["execution_status"] == "succeeded"
            assert payload["best_agent"] == "opencode"
            assert payload["overall_score"] == 0.9
            assert report._pick_best_agent(data) == "opencode"
        else:
            assert payload["best_agent"] == ""
            assert payload["overall_score"] is None
            assert payload["execution_status"] == "failed"
            assert any("metric sets" in error.lower() for error in payload["execution_errors"])
            assert report._pick_best_agent(data) == ""


def test_failed_judge_sidecar_is_merged_but_never_scored_and_reason_is_safe(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    redaction_marker = "synthetic-redaction-marker-123456"
    numeric, rich = _failed_judge_artifacts(
        "case-001",
        reason=f"Authorization: Bearer {redaction_marker}; \x00\x1b" + ("upstream unavailable " * 100),
    )
    _write_reward(job_dir, trial_name, numeric, sidecar=rich)
    _write_complete_job_result(job_dir, [trial_name])

    extracted = _extract_rewards(job_dir)
    assert extracted[0]["evaluation_status"] == "failed"
    assert extracted[0]["evaluation_errors"]["accuracy"].startswith("Authorization:")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["with_skill"] == {}
    assert agent["custom_with_skill"] == {}
    [failure] = agent["trial_failures"]["with_skill"]
    assert failure["trial"] == trial_name
    assert "Required judge evaluation failed" in failure["reason"]
    assert "accuracy" in failure["reason"]
    assert redaction_marker not in failure["reason"]
    assert "<redacted>" in failure["reason"]
    assert len(failure["reason"]) <= 2048
    persisted_files = [path for path in (tmp_path / "results").rglob("*") if path.is_file()]
    assert persisted_files
    assert all(redaction_marker not in path.read_text(encoding="utf-8") for path in persisted_files)
    persisted_reward = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json").read_text(
            encoding="utf-8"
        )
    )
    saved_reason = persisted_reward["evaluation_errors"]["accuracy"]
    assert "<redacted>" in saved_reason
    assert len(saved_reason) <= 512
    assert not any(ord(character) < 32 or ord(character) == 127 for character in saved_reason)


@pytest.mark.parametrize("verifier_relative", [Path("verifier"), Path("steps/finish/verifier")])
def test_failed_harbor_trial_preserves_redacted_judge_diagnostics(
    tmp_path: Path,
    verifier_relative: Path,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    verifier_dir = trial_dir / verifier_relative
    redaction_marker = "".join(("AKIA", "IOSFODNN7", "EXAMPLE"))  # noqa: FLY002 - keep scanners quiet
    numeric, rich = _failed_judge_artifacts(
        "case-001",
        reason=f"judge returned HTTP 401 with {redaction_marker}",
    )
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "reward.json").write_text(json.dumps(numeric), encoding="utf-8")
    (verifier_dir / "skill_evaluator_reward.json").write_text(json.dumps(rich), encoding="utf-8")
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "exception_info": {
                    "exception_type": "VerifierError",
                    "exception_message": "verifier exited nonzero",
                },
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "exception.txt").write_text("VerifierError: verifier exited nonzero\n", encoding="utf-8")
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    [failure] = result["agents"]["opencode"]["trial_failures"]["with_skill"]
    assert "HTTP 401" in failure["reason"]
    assert redaction_marker not in failure["reason"]
    assert "<redacted>" in failure["reason"]
    persisted_reward_path = tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json"
    persisted_reward = json.loads(persisted_reward_path.read_text(encoding="utf-8"))
    assert persisted_reward["evaluation_status"] == "failed"
    assert overall_score(persisted_reward) is None
    persisted_text = json.dumps(persisted_reward)
    assert "HTTP 401" in persisted_text
    assert redaction_marker not in persisted_text
    assert "<redacted>" in persisted_text


def test_failed_judge_without_sidecar_still_fails_closed_with_generic_reason(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    numeric, _rich = _failed_judge_artifacts("case-001")
    _write_reward(job_dir, trial_name, numeric)
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["trial_failures"]["with_skill"] == [
        {
            "trial": trial_name,
            "reason": "Reward metrics are incomplete or non-finite; trial was not scored",
        }
    ]


def test_failed_judge_does_not_depend_on_expected_coverage_options(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    numeric, rich = _failed_judge_artifacts("case-001")
    _write_reward(job_dir, trial_name, numeric, sidecar=rich)
    _write_complete_job_result(job_dir, [trial_name])

    result = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
    )

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "Required judge evaluation failed" in " ".join(result["execution_errors"])


def test_incomplete_reward_does_not_depend_on_expected_coverage_options(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    numeric, _rich = _failed_judge_artifacts("case-001")
    secret = "sk-incompletejudgecredential"
    numeric["error"] = f"provider echoed {secret} " + ("unavailable " * 1000)
    _write_reward(job_dir, trial_name, numeric)
    _write_complete_job_result(job_dir, [trial_name])

    result = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
    )

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "Reward metrics are incomplete or non-finite" in " ".join(result["execution_errors"])
    persisted = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json").read_text(
            encoding="utf-8"
        )
    )
    assert secret not in persisted["error"]
    assert "<redacted>" in persisted["error"]
    assert len(persisted["error"]) <= 8192


def test_authoritative_multistep_reward_honors_failed_step_sidecar(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    numeric, rich = _failed_judge_artifacts("case-001")
    # A complete aggregate must not hide a failed judge from one constituent step.
    aggregate = _default_reward("case-001", 1.0)
    (trial_dir / "result.json").parent.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "verifier_result": {"rewards": aggregate},
                "step_results": [
                    {"step_name": "prepare", "verifier_result": {"rewards": aggregate}},
                    {"step_name": "finish", "verifier_result": {"rewards": numeric}},
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_reward(job_dir, trial_name + "/steps/finish", numeric, sidecar=rich)
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "Required judge evaluation failed" in agent["trial_failures"]["with_skill"][0]["reason"]


@pytest.mark.parametrize(
    ("invalid_step", "case_name"),
    [
        (
            {
                "security": 1.0,
                "skill_execution": 1.0,
                "skill_efficiency": 1.0,
                "overall": 0.0,
            },
            "incomplete",
        ),
        ({**_default_reward("case-001", 1.0), "accuracy": float("nan")}, "non-finite"),
        ({**dict.fromkeys(DEFAULT_METRICS, float("nan")), "overall": 0.0}, "all-non-finite-unversioned"),
        ({**_default_reward("case-001", 1.0), "evaluation_status": "failed"}, "failed-status"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_authoritative_multistep_reward_rejects_invalid_default_constituent_without_sidecar(
    tmp_path: Path,
    invalid_step: dict[str, object],
    case_name: str,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    _write_authoritative_multistep_result(
        job_dir,
        trial_name,
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0), invalid_step],
    )

    [extracted] = _extract_rewards(job_dir)
    assert extracted["evaluation_status"] == "failed", case_name

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["with_skill"] == {}
    [failure] = agent["trial_failures"]["with_skill"]
    assert "constituent" in failure["reason"].casefold()
    assert len(failure["reason"]) <= 2048


def test_authoritative_final_strategy_accepts_incomplete_intermediate_standard_reward(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    _write_authoritative_multistep_result(
        job_dir,
        trial_name,
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[
            {"metric_set": DEFAULT_METRIC_SET, "accuracy": 0.2},
            _default_reward("case-001", 1.0),
        ],
    )

    [extracted] = _extract_rewards(job_dir)
    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert extracted.get("evaluation_status") != "failed"
    assert result["execution_status"] == "succeeded"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 1


def test_authoritative_mean_strategy_treats_missing_step_metric_keys_as_zero(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    aggregate = _default_reward("case-001", 0.5)
    aggregate["accuracy"] = 0.6
    _write_authoritative_multistep_result(
        job_dir,
        trial_name,
        aggregate=aggregate,
        step_rewards=[
            {"metric_set": DEFAULT_METRIC_SET, "accuracy": 0.2},
            _default_reward("case-001", 1.0),
        ],
    )

    [extracted] = _extract_rewards(job_dir)
    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert extracted.get("evaluation_status") != "failed"
    assert result["execution_status"] == "succeeded"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 1


@pytest.mark.parametrize(("strategy", "aggregate_score"), [("final", 1.0), ("mean", 0.5)])
@pytest.mark.parametrize("empty_rewards", [None, {}], ids=["missing", "empty"])
def test_authoritative_strategies_accept_successful_empty_intermediate_verifier_rewards(
    tmp_path: Path,
    strategy: str,
    aggregate_score: float,
    empty_rewards: dict[str, object] | None,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        trial_name,
        aggregate=_default_reward("case-001", aggregate_score),
        step_rewards=[{}, _default_reward("case-001", 1.0)],
    )
    payload = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    payload["step_results"][0]["verifier_result"] = {} if empty_rewards is None else {"rewards": empty_rewards}
    (trial_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded", strategy
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 1


@pytest.mark.parametrize("status_location", ["result", "verifier", "reward"])
def test_authoritative_root_failed_status_is_never_scored(tmp_path: Path, status_location: str) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    result_path = trial_dir / "result.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if status_location == "result":
        payload["evaluation_status"] = "failed"
    elif status_location == "verifier":
        payload["verifier_result"]["evaluation_status"] = "failed"
    else:
        payload["verifier_result"]["rewards"]["evaluation_status"] = "failed"
    result_path.write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "authoritative" in " ".join(result["execution_errors"]).casefold()


@pytest.mark.parametrize(
    "verifier_result",
    [
        {"evaluation_status": "failed"},
        {"evaluation_status": "failed", "rewards": {}},
        {"rewards": {}},
    ],
    ids=("missing-failed-reward", "empty-failed-reward", "empty-default-reward"),
)
def test_authoritative_default_aggregate_rejects_missing_or_empty_step_verifier_reward(
    tmp_path: Path,
    verifier_result: dict[str, object],
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    payload = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    payload["step_results"].append({"step_name": "hidden-failure", "verifier_result": verifier_result})
    (trial_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "constituent" in " ".join(result["execution_errors"]).casefold()


def test_authoritative_default_aggregate_allows_agent_only_step_without_verifier_result(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 0.8),
        step_rewards=[_default_reward("case-001", 0.8)],
    )
    payload = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    payload["step_results"].append({"step_name": "agent-only", "verifier_result": None})
    (trial_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 1


def test_authoritative_default_aggregate_rejects_real_harbor_step_exception_without_reward(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    payload = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    payload["step_results"].append(
        {
            "step_name": "judge-crashed",
            "agent_result": {},
            "verifier_result": None,
            "exception_info": {
                "exception_type": "RuntimeError",
                "exception_message": "judge unavailable",
            },
        }
    )
    (trial_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "Constituent step judge-crashed: RuntimeError: judge unavailable" in " ".join(result["execution_errors"])


def test_authoritative_default_aggregate_rejects_present_empty_step_exception(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    payload = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    payload["step_results"].append(
        {"step_name": "invalid-exception", "agent_result": {}, "verifier_result": None, "exception_info": {}}
    )
    (trial_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0


@pytest.mark.parametrize("invalid_step", [None, "malformed-step"], ids=("null", "string"))
def test_authoritative_default_aggregate_rejects_malformed_step_entry(
    tmp_path: Path,
    invalid_step: object,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    payload = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    payload["step_results"].append(invalid_step)
    (trial_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "constituent" in " ".join(result["execution_errors"]).casefold()


def test_single_step_harbor_null_step_results_keeps_custom_reward_scoreable(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    reward = {"overall": 0.75, "domain_quality": 0.9}
    (trial_dir / "result.json").parent.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "nvidia/case-001",
                "verifier_result": {"rewards": reward},
                "step_results": None,
            }
        ),
        encoding="utf-8",
    )
    _write_reward(job_dir, trial_name, reward)
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 1
    assert agent["custom_with_skill"] == {"domain_quality": 0.9}
    assert agent["pass_at_k"]["with_skill"]["rate"] == 1.0


@pytest.mark.parametrize("invalid_steps", [{}, "malformed-steps"], ids=("mapping", "string"))
def test_authoritative_default_aggregate_rejects_malformed_step_results_container(
    tmp_path: Path,
    invalid_steps: object,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    payload = json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))
    payload["step_results"] = invalid_steps
    (trial_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "authoritative" in " ".join(result["execution_errors"]).casefold()


def test_v2_root_aggregate_does_not_reclassify_constituent_missing_security_as_legacy(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    undeclared_five_metric_step = dict.fromkeys(LEGACY_METRICS, 1.0)
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0), undeclared_five_metric_step],
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    assert "constituent" in " ".join(result["execution_errors"]).casefold()


@pytest.mark.parametrize(
    ("metric_set", "metrics"),
    [(DEFAULT_METRIC_SET, DEFAULT_METRICS), (LEGACY_METRIC_SET, LEGACY_METRICS)],
    ids=("default-v2", "legacy-v1"),
)
def test_nested_standard_step_fallback_preserves_metrics_instead_of_trusting_overall(
    tmp_path: Path,
    metric_set: str,
    metrics: tuple[str, ...],
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    nested_metrics = {metric: {"score": 0.0} for metric in metrics}
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "step_results": [
                    {
                        "step_name": "nested-default",
                        "verifier_result": {
                            "rewards": {
                                "metric_set": metric_set,
                                "metrics": nested_metrics,
                                "overall": 1.0,
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["with_skill"] == dict.fromkeys(metrics, 0.0)
    assert agent["custom_with_skill"] == {}
    assert agent["pass_at_k"]["with_skill"]["rate"] == 0.0
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.0


def test_custom_only_step_fallback_remains_scoreable(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "step_results": [
                    {
                        "step_name": "custom",
                        "verifier_result": {"rewards": {"overall": 0.75, "domain_quality": 0.9}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["with_skill"] == {}
    assert agent["custom_with_skill"] == {"domain_quality": 0.9}
    assert agent["pass_at_k"]["with_skill"]["rate"] == 1.0


def test_legacy_reward_alias_step_fallback_remains_custom_only_and_scoreable(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "step_results": [
                    {
                        "step_name": "custom",
                        "verifier_result": {"rewards": {"reward": 0.8}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["with_skill"] == {}
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.8


def test_custom_only_authoritative_reward_ignores_standard_judge_sidecar_scan_bound(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate={"overall": 0.75, "domain_quality": 0.8},
        step_rewards=[{"overall": 0.75, "domain_quality": 0.8}],
    )
    steps_dir = trial_dir / "steps"
    for index in range(collector_module._MAX_FAILED_JUDGE_SIDECARS):
        (steps_dir / f"custom-{index:03d}" / "verifier").mkdir(parents=True)

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 1
    assert agent["custom_with_skill"] == {"domain_quality": 0.8}


def test_flat_custom_only_step_fallback_preserves_custom_metrics(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "step_results": [
                    {
                        "step_name": "custom",
                        "verifier_result": {
                            "rewards": {
                                "metric_set": CUSTOM_ONLY_METRIC_SET,
                                "domain_quality": 0.9,
                                "overall": 0.75,
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["with_skill"] == {}
    assert agent["custom_with_skill"] == {"domain_quality": 0.9}
    assert agent["pass_at_k"]["with_skill"]["rate"] == 1.0


def test_rootless_multistep_custom_metric_average_zero_fills_missing_keys(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "step_results": [
                    {
                        "step_name": "first",
                        "verifier_result": {"rewards": {"overall": 1.0, "quality": 1.0}},
                    },
                    {
                        "step_name": "second",
                        "verifier_result": {"rewards": {"overall": 1.0}},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["custom_with_skill"] == {"quality": 0.5}
    assert agent["pass_at_k"]["with_skill"]["rate"] == 1.0


def test_declared_custom_only_step_fallback_cannot_spoof_reserved_metrics(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "step_results": [
                    {
                        "step_name": "custom",
                        "verifier_result": {
                            "rewards": {
                                "metric_set": CUSTOM_ONLY_METRIC_SET,
                                **dict.fromkeys(DEFAULT_METRICS, 1.0),
                                "overall": 0.1,
                                "domain_quality": 0.2,
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["with_skill"] == {}
    assert agent["custom_with_skill"] == {"domain_quality": 0.2}
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.1


def test_mixed_step_fallback_uses_one_overall_across_collector_and_report(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    step_rewards = [
        {
            "entry_id": "case-001",
            "metric_set": DEFAULT_METRIC_SET,
            **dict.fromkeys(DEFAULT_METRICS, 1.0),
        },
        {
            "entry_id": "case-001",
            "metric_set": CUSTOM_ONLY_METRIC_SET,
            "overall": 0.2,
            "domain_quality": 0.4,
        },
    ]
    step_results: list[dict[str, object]] = []
    for index, reward in enumerate(step_rewards, start=1):
        step_name = f"step-{index}"
        verifier_dir = trial_dir / "steps" / step_name / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.json").write_text(json.dumps(reward), encoding="utf-8")
        step_results.append({"step_name": step_name, "verifier_result": {"rewards": reward}})
    (trial_dir / "result.json").write_text(
        json.dumps({"trial_name": trial_name, "task_name": "case-001", "step_results": step_results}),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    loaded = report_data.load_agent_data(tmp_path / "results")["opencode"]
    from skillevaluator.evaluation.tier3_report import _normalize_trials

    [trial] = _normalize_trials(loaded["rewards"], list(DEFAULT_METRICS))
    assert result["execution_status"] == "succeeded"
    assert agent["with_skill"] == dict.fromkeys(DEFAULT_METRICS, 1.0)
    assert summary["overall_score"] == 0.6
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.6
    assert trial["overall"] == 0.6


@pytest.mark.parametrize("reverse_rows", [False, True])
def test_paired_mixed_step_fallback_keeps_report_and_html_aligned_with_logical_overall(
    tmp_path: Path,
    reverse_rows: bool,
) -> None:
    def write_job(condition: str, standard_score: float, custom_score: float) -> None:
        job_dir = tmp_path / "jobs" / f"demo-opencode-{condition}"
        trial_name = "case-001__attempt"
        trial_dir = job_dir / trial_name
        rows = [
            {
                "entry_id": "case-001",
                "metric_set": DEFAULT_METRIC_SET,
                **dict.fromkeys(DEFAULT_METRICS, standard_score),
            },
            {
                "entry_id": "case-001",
                "metric_set": CUSTOM_ONLY_METRIC_SET,
                "overall": custom_score,
                "domain_quality": custom_score,
            },
        ]
        if reverse_rows:
            rows.reverse()
        step_results: list[dict[str, object]] = []
        for index, reward in enumerate(rows, start=1):
            step_name = f"step-{index}"
            verifier_dir = trial_dir / "steps" / step_name / "verifier"
            verifier_dir.mkdir(parents=True)
            (verifier_dir / "reward.json").write_text(json.dumps(reward), encoding="utf-8")
            step_results.append({"step_name": step_name, "verifier_result": {"rewards": reward}})
        (trial_dir / "result.json").write_text(
            json.dumps({"trial_name": trial_name, "task_name": "case-001", "step_results": step_results}),
            encoding="utf-8",
        )
        _write_complete_job_result(job_dir, [trial_name])

    write_job("with", 1.0, 0.2)
    write_job("without", 0.6, 0.2)
    result = _collect(
        tmp_path,
        skip_baseline=False,
        case_ids=["case-001"],
        pass_threshold=0.75,
    )

    agent = result["agents"]["opencode"]
    assert agent["pass_at_k"]["with_skill"]["rate"] == 0.0
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.6
    assert agent["pass_at_k"]["without_skill"]["rate"] == 0.0
    assert agent["pass_at_k"]["without_skill"]["cases"]["case-001"]["best_score"] == 0.4

    skill_dir = tmp_path / "demo-skill"
    skill_dir.mkdir()
    report_result = agent_eval_result_from_directory(
        skill_dir,
        tmp_path / "results",
        use_llm_judge=False,
    )
    assert report_result is not None
    report_payload = report_result.metadata["agent_eval"]
    assert report_payload["overall_score"] == 0.6
    assert report_payload["overall_lift"] == 0.2
    # The report verdict remains the documented dimension-only quality gate;
    # pass@k independently applies the configured per-attempt threshold.
    assert report_payload["verdict"] == "pass"
    assert report_payload["agents"]["opencode"]["with_skill"] == 0.6
    assert report_payload["agents"]["opencode"]["baseline"] == 0.4
    assert report_payload["agents"]["opencode"]["lift"] == 0.2

    html_path = render_agent_eval_html_report(
        skill_dir,
        tmp_path / "results",
        use_llm_judge=False,
    )
    payload_match = re.search(
        r'<script type="application/json" id="tier3-full">(.*?)</script>',
        html_path.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert payload_match is not None
    html_payload = json.loads(payload_match.group(1))
    assert html_payload["overall_score"] == 0.6
    assert html_payload["overall_lift"] == 0.2
    assert html_payload["verdict"] == "pass"
    assert html_payload["pass_at_k"]["with_skill"]["rate"] == 0.0


@pytest.mark.parametrize("reverse_trials", [False, True])
def test_paired_mixed_contracts_across_logical_trials_keep_report_aligned_with_collector_overall(
    tmp_path: Path,
    reverse_trials: bool,
) -> None:
    def write_job(condition: str, standard_score: float, custom_score: float) -> None:
        job_dir = tmp_path / "jobs" / f"demo-opencode-{condition}"
        trials = [
            (
                "case-001",
                {
                    "entry_id": "case-001",
                    "metric_set": DEFAULT_METRIC_SET,
                    **dict.fromkeys(DEFAULT_METRICS, standard_score),
                    "overall": standard_score,
                },
            ),
            (
                "case-002",
                {
                    "entry_id": "case-002",
                    "metric_set": CUSTOM_ONLY_METRIC_SET,
                    "overall": custom_score,
                    "domain_quality": custom_score,
                },
            ),
        ]
        if reverse_trials:
            trials.reverse()
        trial_names: list[str] = []
        for entry_id, reward in trials:
            trial_name = f"{entry_id}__attempt"
            trial_names.append(trial_name)
            trial_dir = job_dir / trial_name
            trial_dir.mkdir(parents=True)
            (trial_dir / "result.json").write_text(
                json.dumps(
                    {
                        "trial_name": trial_name,
                        "task_name": entry_id,
                        "verifier_result": {"rewards": reward},
                    }
                ),
                encoding="utf-8",
            )
            _write_reward(job_dir, trial_name, reward)
        _write_complete_job_result(job_dir, trial_names)

    write_job("with", 1.0, 0.0)
    write_job("without", 0.6, 0.0)
    result = _collect(
        tmp_path,
        skip_baseline=False,
        case_ids=["case-001", "case-002"],
        pass_threshold=0.75,
    )

    agent = result["agents"]["opencode"]
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 1.0
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-002"]["best_score"] == 0.0
    with_summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    without_summary = json.loads(
        (tmp_path / "results" / "opencode" / "without-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert with_summary["overall_score"] == 0.5
    assert without_summary["overall_score"] == 0.3
    assert with_summary["mixed_metric_contracts"] is True
    assert without_summary["mixed_metric_contracts"] is True

    skill_dir = tmp_path / "demo-skill"
    skill_dir.mkdir()
    report_result = agent_eval_result_from_directory(
        skill_dir,
        tmp_path / "results",
        use_llm_judge=False,
    )
    assert report_result is not None
    report_payload = report_result.metadata["agent_eval"]
    assert report_payload["overall_score"] == 0.5
    assert report_payload["overall_lift"] == 0.2
    # Verdicts remain the documented dimension-only quality gate even though
    # the headline score spans both standard and custom logical trials.
    assert report_payload["verdict"] == "pass"
    assert report_payload["agents"]["opencode"]["with_skill"] == 0.5
    assert report_payload["agents"]["opencode"]["baseline"] == 0.3
    assert report_payload["agents"]["opencode"]["lift"] == 0.2

    html_path = render_agent_eval_html_report(
        skill_dir,
        tmp_path / "results",
        use_llm_judge=False,
    )
    payload_match = re.search(
        r'<script type="application/json" id="tier3-full">(.*?)</script>',
        html_path.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert payload_match is not None
    html_payload = json.loads(payload_match.group(1))
    assert html_payload["overall_score"] == 0.5
    assert html_payload["overall_lift"] == 0.2
    assert html_payload["verdict"] == "pass"


@pytest.mark.parametrize("reverse_trials", [False, True])
def test_default_v1_v2_mix_keeps_collector_and_report_aligned_with_logical_overall(
    tmp_path: Path,
    reverse_trials: bool,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trials: list[tuple[str, dict[str, object]]] = [
        (
            "case-v2",
            {
                "entry_id": "case-v2",
                "metric_set": DEFAULT_METRIC_SET,
                **dict.fromkeys(DEFAULT_METRICS, 0.0),
            },
        ),
        (
            "case-v1",
            {
                "entry_id": "case-v1",
                "metric_set": LEGACY_METRIC_SET,
                **dict.fromkeys(LEGACY_METRICS, 1.0),
            },
        ),
    ]
    if reverse_trials:
        trials.reverse()
    trial_names = []
    for entry_id, reward in trials:
        trial_name = f"{entry_id}__attempt"
        trial_names.append(trial_name)
        _write_reward(job_dir, trial_name, reward)
    _write_complete_job_result(job_dir, trial_names)

    result = _collect(
        tmp_path,
        skip_baseline=True,
        case_ids=["case-v2", "case-v1"],
    )

    agent = result["agents"]["opencode"]
    assert agent["pass_at_k"]["with_skill"]["rate"] == 0.5
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["mixed_metric_contracts"] is True
    assert summary["overall_score"] == 0.5
    assert summary["scores"] == {
        "security": 0.0,
        "skill_execution": 0.5,
        "skill_efficiency": 0.5,
        "accuracy": 0.5,
        "goal_accuracy": 0.5,
        "behavior_check": 0.5,
    }
    assert summary["dimensions"]["security"] == {
        "score": 0.0,
        "sources": {"security": 1.0},
    }

    loaded = report_data.load_agent_data(tmp_path / "results")["opencode"]
    assert loaded["mixed_metric_contracts_with_skill"] is True
    skill_dir = tmp_path / "demo-skill"
    skill_dir.mkdir()
    report_result = agent_eval_result_from_directory(
        skill_dir,
        tmp_path / "results",
        use_llm_judge=False,
    )
    assert report_result is not None
    report_payload = report_result.metadata["agent_eval"]
    assert report_payload["overall_score"] == 0.5
    assert report_payload["agents"]["opencode"]["with_skill"] == 0.5
    assert report_payload["verdict"] == "fail"
    dimensions = {
        dimension["id"]: dimension["with_skill"] for dimension in report_payload["agents"]["opencode"]["dimensions"]
    }
    assert dimensions == {
        "security": 0.0,
        "correctness": 0.5,
        "discoverability": 0.5,
        "effectiveness": 0.5,
        "efficiency": 0.5,
    }
    trials_by_case = {trial["entry_id"]: trial for trial in report_payload["agents"]["opencode"]["trials"]}
    assert "security" not in trials_by_case["case-v1"]["scores"]
    assert trials_by_case["case-v1"]["overall"] == 1.0

    html_path = render_agent_eval_html_report(
        skill_dir,
        tmp_path / "results",
        use_llm_judge=False,
    )
    payload_match = re.search(
        r'<script type="application/json" id="tier3-full">(.*?)</script>',
        html_path.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert payload_match is not None
    html_payload = json.loads(payload_match.group(1))
    assert html_payload["overall_score"] == 0.5
    assert html_payload["dimensions"] == report_payload["dimensions"]


def test_standard_contract_with_custom_metrics_is_not_marked_as_mixed(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    reward = {
        **_default_reward("case-001", 1.0),
        "custom_metrics": {"domain_quality": 0.4},
    }
    _write_reward(job_dir, trial_name, reward)
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["custom_scores"] == {"domain_quality": 0.4}
    assert summary["mixed_metric_contracts"] is False
    loaded = report_data.load_agent_data(tmp_path / "results")["opencode"]
    assert loaded["mixed_metric_contracts_with_skill"] is False


def test_result_only_mixed_step_fallback_keeps_rows_for_consistent_overall(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    step_rewards = [
        {
            "entry_id": "case-001",
            "metric_set": DEFAULT_METRIC_SET,
            **dict.fromkeys(DEFAULT_METRICS, 1.0),
        },
        {
            "entry_id": "case-001",
            "metric_set": CUSTOM_ONLY_METRIC_SET,
            "overall": 0.2,
            "domain_quality": 0.4,
        },
    ]
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "step_results": [
                    {
                        "step_name": f"step-{index}",
                        "verifier_result": {"rewards": reward},
                    }
                    for index, reward in enumerate(step_rewards, start=1)
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    loaded = report_data.load_agent_data(tmp_path / "results")["opencode"]
    from skillevaluator.evaluation.tier3_report import _normalize_trials

    [trial] = _normalize_trials(loaded["rewards"], list(DEFAULT_METRICS))
    assert result["execution_status"] == "succeeded"
    assert summary["num_reward_rows"] == 2
    assert summary["overall_score"] == 0.6
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-001"]["best_score"] == 0.6
    assert trial["overall"] == 0.6


def test_step_fallback_aggregates_each_logical_trial_before_cross_trial_average(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_scores = {
        "case-a__attempt": ("case-a", [0.4, 0.4, 1.0]),
        "case-b__attempt": ("case-b", [1.0]),
    }
    for trial_name, (case_id, scores) in trial_scores.items():
        trial_dir = job_dir / trial_name
        trial_dir.mkdir(parents=True)
        step_results: list[dict[str, object]] = []
        for index, score in enumerate(scores, start=1):
            step_name = f"step-{index}"
            reward = _default_reward(case_id, score)
            reward["details"] = {"accuracy": {"reason": "accuracy missed" if score < 0.8 else "accurate result"}}
            verifier_dir = trial_dir / "steps" / step_name / "verifier"
            verifier_dir.mkdir(parents=True)
            (verifier_dir / "reward.json").write_text(json.dumps(reward), encoding="utf-8")
            step_results.append({"step_name": step_name, "verifier_result": {"rewards": reward}})
        (trial_dir / "result.json").write_text(
            json.dumps({"trial_name": trial_name, "task_name": case_id, "step_results": step_results}),
            encoding="utf-8",
        )
    _write_complete_job_result(job_dir, list(trial_scores))

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-a", "case-b"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 2
    # Public denominators and scoring both count Harbor attempts rather than
    # physical verifier rows.  The raw row count remains in the private summary
    # so bounded report loading can still detect truncation or missing files.
    assert agent["num_trials_with"] == 2
    assert agent["with_skill"] == dict.fromkeys(DEFAULT_METRICS, 0.8)
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["num_trials"] == 2
    assert summary["num_reward_rows"] == 4
    assert len(list((tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json"))) == 4

    # Findings use bounded raw rows for evidence, but their score must remain
    # the complete collector summary even when an entire logical trial is past
    # the report-loader limit.
    monkeypatch.setattr(report_data, "_MAX_TRIALS_PER_CONDITION", 3)
    monkeypatch.setattr(report, "_generate_suggestions_structured", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(report, "_passing_skill_suggestions", lambda *_args, **_kwargs: [])
    assert report.display_findings_report(result, "demo", ["opencode"], tmp_path / "results")
    findings_payload = json.loads((tmp_path / "results" / "opencode" / "findings.json").read_text(encoding="utf-8"))
    [accuracy_finding] = [finding for finding in findings_payload["findings"] if finding["metric"] == "accuracy"]
    assert accuracy_finding["score"] == agent["with_skill"]["accuracy"]
    assert accuracy_finding["severity"] == "ok"


def test_saved_fallback_steps_keep_logical_trial_weight_in_findings_and_html(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with_trial_scores = {
        "case-a__attempt": ("case-a", [0.4, 0.4, 1.0]),
        "case-b__attempt": ("case-b", [1.0]),
    }
    without_trial_scores = {
        "case-a__attempt": ("case-a", [0.6]),
        "case-b__attempt": ("case-b", [0.8, 0.8, 0.8]),
    }

    def write_job(variant: str, trial_scores: dict[str, tuple[str, list[float]]]) -> None:
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        for trial_name, (case_id, scores) in trial_scores.items():
            trial_dir = job_dir / trial_name
            trial_dir.mkdir(parents=True)
            step_results: list[dict[str, object]] = []
            for index, score in enumerate(scores, start=1):
                step_name = f"step-{index}"
                reward = {
                    "entry_id": case_id,
                    "metric_set": CUSTOM_ONLY_METRIC_SET,
                    "domain_quality": score,
                    "overall": score,
                }
                if case_id == "case-a":
                    reward["custom_details"] = {
                        "domain_quality": {
                            "reason": "needs improvement" if score < 0.8 else "quality target met",
                        }
                    }
                verifier_dir = trial_dir / "steps" / step_name / "verifier"
                verifier_dir.mkdir(parents=True)
                (verifier_dir / "reward.json").write_text(json.dumps(reward), encoding="utf-8")
                step_results.append({"step_name": step_name, "verifier_result": {"rewards": reward}})
            (trial_dir / "result.json").write_text(
                json.dumps({"trial_name": trial_name, "task_name": case_id, "step_results": step_results}),
                encoding="utf-8",
            )
        _write_complete_job_result(job_dir, list(trial_scores))

    write_job("with", with_trial_scores)
    write_job("without", without_trial_scores)

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-a", "case-b"])

    agent = result["agents"]["opencode"]
    assert agent["custom_with_skill"] == {"domain_quality": 0.8}
    assert agent["custom_without_skill"] == {"domain_quality": 0.7}
    assert agent["custom_lift"]["overall"] == {
        "with_skill": 0.8,
        "without_skill": 0.7,
        "delta": 0.1,
        "direction": "up",
    }
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-a"]["best_score"] == 0.6
    assert agent["pass_at_k"]["with_skill"]["cases"]["case-b"]["best_score"] == 1.0
    # Keep all four step artifacts for diagnostics; only their score weighting
    # is logical-trial based.
    reward_paths = list((tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json"))
    assert len(reward_paths) == 4
    persisted_rewards = [json.loads(path.read_text(encoding="utf-8")) for path in reward_paths]
    assert len({reward["trial_id"] for reward in persisted_rewards}) == 2

    monkeypatch.setattr(report_data, "_MAX_TRIALS_PER_CONDITION", 3)
    monkeypatch.setattr(report, "_generate_suggestions_structured", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(report, "_passing_skill_suggestions", lambda *_args, **_kwargs: [])
    assert report.display_findings_report(result, "demo", ["opencode"], tmp_path / "results")
    findings_payload = json.loads((tmp_path / "results" / "opencode" / "findings.json").read_text(encoding="utf-8"))
    [domain_finding] = [finding for finding in findings_payload["findings"] if finding["metric"] == "domain_quality"]
    assert domain_finding["score"] == agent["custom_with_skill"]["domain_quality"]
    assert domain_finding["severity"] == "ok"

    monkeypatch.setattr(report_data, "_MAX_TRIALS_PER_CONDITION", 512)
    skill_dir = tmp_path / "demo-skill"
    skill_dir.mkdir()
    report_path = render_agent_eval_html_report(
        skill_dir,
        tmp_path / "results",
        use_llm_judge=False,
    )
    output = report_path.read_text(encoding="utf-8")
    payload_match = re.search(
        r'<script type="application/json" id="tier3-full">(.*?)</script>',
        output,
        re.DOTALL,
    )
    assert payload_match is not None
    report_payload = json.loads(payload_match.group(1))
    assert report_payload["overall_score"] == 0.8
    assert report_payload["overall_lift"] == 0.1
    # Custom-only metrics retain their score and lift, but they do not satisfy
    # the canonical five-dimension publication gate introduced on main.
    assert report_payload["verdict"] == "neutral"
    assert report_payload["agents"]["opencode"]["with_skill"] == 0.8
    assert report_payload["agents"]["opencode"]["baseline"] == 0.7
    assert report_payload["agents"]["opencode"]["lift"] == 0.1
    assert report_payload["agents"]["opencode"]["num_trials"] == 2
    assert report_payload["agents"]["opencode"]["num_trials_baseline"] == 2
    assert len(report_payload["agents"]["opencode"]["trials"]) == 2
    assert len(report_payload["agents"]["opencode"]["trials_baseline"]) == 2

    # A legacy summary has no canonical overall. When its raw rows are
    # truncated, the report must show unavailable rather than publish the
    # partial first logical trial as a numeric headline.
    monkeypatch.setattr(report_data, "_MAX_TRIALS_PER_CONDITION", 3)
    for variant in ("with-skill", "without-skill"):
        summary_path = tmp_path / "results" / "opencode" / variant / "summary.json"
        legacy_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        legacy_summary.pop("overall_score")
        summary_path.write_text(json.dumps(legacy_summary), encoding="utf-8")
    legacy_report = render_agent_eval_html_report(
        skill_dir,
        tmp_path / "results",
        output_path=tmp_path / "results" / "legacy-report.html",
        use_llm_judge=False,
    )
    legacy_output = legacy_report.read_text(encoding="utf-8")
    legacy_payload_match = re.search(
        r'<script type="application/json" id="tier3-full">(.*?)</script>',
        legacy_output,
        re.DOTALL,
    )
    assert legacy_payload_match is not None
    legacy_payload = json.loads(legacy_payload_match.group(1))
    assert legacy_payload["overall_score"] is None
    assert legacy_payload["overall_lift"] is None
    assert legacy_payload["agents"]["opencode"]["with_skill"] is None
    assert legacy_payload["agents"]["opencode"]["baseline"] is None

    # The same fail-closed rule applies below the row cap when a whole saved
    # trial directory is missing: summary count and loaded row count disagree.
    monkeypatch.setattr(report_data, "_MAX_TRIALS_PER_CONDITION", 512)
    reward_paths[0].parent.rename(tmp_path / "removed-saved-trial")
    missing_trial_report = render_agent_eval_html_report(
        skill_dir,
        tmp_path / "results",
        output_path=tmp_path / "results" / "legacy-missing-trial-report.html",
        use_llm_judge=False,
    )
    missing_trial_output = missing_trial_report.read_text(encoding="utf-8")
    missing_trial_payload_match = re.search(
        r'<script type="application/json" id="tier3-full">(.*?)</script>',
        missing_trial_output,
        re.DOTALL,
    )
    assert missing_trial_payload_match is not None
    missing_trial_payload = json.loads(missing_trial_payload_match.group(1))
    assert missing_trial_payload["overall_score"] is None
    assert missing_trial_payload["agents"]["opencode"]["with_skill"] is None


@pytest.mark.parametrize(
    ("aggregate", "step_rewards", "expected_custom_scores", "expected_pass_rate"),
    [
        (
            {"overall": 0.75, "domain_quality": 0.8},
            [{"overall": 0.5, "domain_quality": 0.6}, {"overall": 1.0, "domain_quality": 1.0}],
            {"domain_quality": 0.8},
            1.0,
        ),
        (
            _default_reward("case-001", 0.8),
            [
                _default_reward("case-001", 0.7),
                {**_default_reward("case-001", 0.8), "domain_quality": 1.0},
            ],
            {},
            0.0,
        ),
        (
            _default_reward("case-001", 0.8),
            [_default_reward("case-001", 0.7), _default_reward("case-001", 0.9)],
            {},
            0.0,
        ),
    ],
    ids=("custom-only", "default-with-custom-metric", "complete-default"),
)
def test_authoritative_multistep_reward_preserves_complete_custom_topologies(
    tmp_path: Path,
    aggregate: dict[str, object],
    step_rewards: list[dict[str, object]],
    expected_custom_scores: dict[str, float],
    expected_pass_rate: float,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=aggregate,
        step_rewards=step_rewards,
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 1
    assert agent["custom_with_skill"] == expected_custom_scores
    assert agent["pass_at_k"]["with_skill"]["rate"] == expected_pass_rate


def test_authoritative_root_preserves_flat_numeric_custom_metric(tmp_path: Path) -> None:
    aggregate: dict[str, object] = {"overall": 0.75, "quality": 0.8}
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=aggregate,
        step_rewards=[dict(aggregate)],
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 1
    assert agent["custom_with_skill"] == {"quality": 0.8}


@pytest.mark.parametrize(
    "invalid_surface",
    [
        {"custom_metrics": {"quality": 0.8}},
        {"metrics": {"quality": 0.8}},
        {"quality": {"score": 0.8}},
    ],
    ids=("custom-metrics-container", "metrics-container", "dict-score"),
)
def test_authoritative_root_rejects_nonnumeric_reward_shapes(
    tmp_path: Path,
    invalid_surface: dict[str, object],
) -> None:
    aggregate = {"overall": 0.75, **invalid_surface}
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=aggregate,
        step_rewards=[dict(aggregate)],
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["custom_with_skill"] == {}


@pytest.mark.parametrize("surface", ["custom_metrics", "metrics"])
def test_authoritative_root_omits_unsafe_names_from_nested_harbor_reward_details(
    tmp_path: Path,
    surface: str,
) -> None:
    credential = "ghp_" + ("a" * 36)
    oversized = "x" * (MAX_CUSTOM_METRIC_NAME_BYTES + 1)
    invalid = "invalid_quality"
    raw_metrics: dict[str, object] = {
        credential: 0.6,
        oversized: 0.7,
        invalid: 1.1,
        "quality": 0.8,
    }
    aggregate: dict[str, object] = {"overall": 0.75}
    aggregate[surface] = (
        raw_metrics if surface == "custom_metrics" else {name: {"score": score} for name, score in raw_metrics.items()}
    )
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=aggregate,
        step_rewards=[dict(aggregate)],
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    reward_path = next((tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json"))
    persisted_text = reward_path.read_text(encoding="utf-8")
    json.loads(persisted_text)
    assert credential not in persisted_text
    assert oversized not in persisted_text
    assert invalid not in persisted_text


@pytest.mark.parametrize("root_kind", ["custom-only", "default"])
def test_authoritative_root_rejects_invalid_constituent_custom_metric_contract(
    tmp_path: Path,
    root_kind: str,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    if root_kind == "default":
        aggregate = _default_reward("case-001", 1.0)
        step_reward = _default_reward("case-001", 1.0)
    else:
        aggregate = {"overall": 0.75, "domain_quality": 0.8}
        step_reward = {"overall": 0.75}
    step_reward.update({f"metric_{index:03d}": 1.0 for index in range(MAX_CUSTOM_METRICS + 1)})
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=aggregate,
        step_rewards=[step_reward],
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    reward_path = next((tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json"))
    persisted = json.loads(reward_path.read_text(encoding="utf-8"))
    assert persisted["evaluation_status"] == "failed"
    assert "custom metric" in json.dumps(persisted["evaluation_errors"]).casefold()


def test_authoritative_root_rejects_union_of_valid_constituent_custom_metrics(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    left_count = MAX_CUSTOM_METRICS // 2 + 1
    right_count = MAX_CUSTOM_METRICS - left_count + 1
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate={"overall": 0.75},
        step_rewards=[
            {
                "overall": 0.75,
                **{f"left_{index:03d}": 1.0 for index in range(left_count)},
            },
            {
                "overall": 0.75,
                **{f"right_{index:03d}": 1.0 for index in range(right_count)},
            },
        ],
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["custom_with_skill"] == {}


def test_authoritative_root_rejects_reserved_constituent_custom_metric_name(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate={"overall": 0.75},
        step_rewards=[
            {
                "overall": 0.75,
                "custom_metrics": {"security": 0.5, "quality": 0.8},
            }
        ],
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["custom_with_skill"] == {}


def _create_step_entries(trial_dir: Path, names: list[str], *, directories: bool) -> None:
    steps_dir = trial_dir / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    # Intentionally avoid lexical creation order so correctness cannot depend on
    # whichever directory entry happens to be returned first by the filesystem.
    shuffled_names = names[::2] + list(reversed(names[1::2]))
    for name in shuffled_names:
        path = steps_dir / name
        if directories:
            (path / "verifier").mkdir(parents=True)
        else:
            path.write_text("not a step directory", encoding="utf-8")


@pytest.mark.parametrize(
    ("total_candidate_count", "expected_status"),
    [
        (collector_module._MAX_FAILED_JUDGE_SIDECARS, "succeeded"),
        (collector_module._MAX_FAILED_JUDGE_SIDECARS + 1, "failed"),
    ],
    ids=("exact-candidate-limit", "beyond-candidate-limit"),
)
def test_public_collection_fails_closed_when_sidecar_candidate_limit_is_exceeded(
    tmp_path: Path,
    total_candidate_count: int,
    expected_status: str,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    # Only sidecars that actually exist consume the sidecar bound. Empty
    # verifier directories remain compatible with large native step graphs.
    step_count = total_candidate_count
    _create_step_entries(
        trial_dir,
        [f"candidate-{index:04d}" for index in range(step_count)],
        directories=True,
    )
    for index in range(step_count):
        sidecar = trial_dir / "steps" / f"candidate-{index:04d}" / "verifier" / "skill_evaluator_reward.json"
        sidecar.write_text('{"evaluation_status":"succeeded"}', encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == expected_status
    condition = result["agents"]["opencode"]["conditions"]["with_skill"]
    if expected_status == "succeeded":
        assert condition["scored_attempts"] == 1
    else:
        assert condition["scored_attempts"] == 0
        errors = " ".join(result["execution_errors"])
        assert "sidecar" in errors.casefold()
        assert "limit" in errors.casefold()
        assert len(errors) <= 2048


@pytest.mark.parametrize(
    ("entry_count", "expected_status"),
    [
        (collector_module._MAX_FAILED_JUDGE_STEP_PATHS_SCANNED, "succeeded"),
        (collector_module._MAX_FAILED_JUDGE_STEP_PATHS_SCANNED + 1, "failed"),
    ],
    ids=("exact-scan-limit", "beyond-scan-limit"),
)
def test_public_collection_fails_closed_when_step_entry_scan_limit_is_exceeded(
    tmp_path: Path,
    entry_count: int,
    expected_status: str,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    _create_step_entries(
        trial_dir,
        [f"entry-{index:04d}" for index in range(entry_count)],
        directories=False,
    )

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == expected_status
    condition = result["agents"]["opencode"]["conditions"]["with_skill"]
    if expected_status == "succeeded":
        assert condition["scored_attempts"] == 1
    else:
        assert condition["scored_attempts"] == 0
        errors = " ".join(result["execution_errors"])
        assert "sidecar" in errors.casefold()
        assert "limit" in errors.casefold()
        assert len(errors) <= 2048


def test_public_collection_fails_closed_when_step_sidecars_cannot_be_scanned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    steps_dir = trial_dir / "steps"
    steps_dir.mkdir()
    original_scandir = os.scandir

    def deny_step_scan(path: os.PathLike[str] | str):
        if Path(path) == steps_dir:
            raise PermissionError("synthetic sensitive filesystem detail")
        return original_scandir(path)

    monkeypatch.setattr(collector_module.os, "scandir", deny_step_scan)

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    errors = " ".join(result["execution_errors"])
    assert "could not inspect step artifacts" in errors.casefold()
    assert "sensitive filesystem detail" not in errors
    assert len(errors) <= 2048


@pytest.mark.parametrize("sidecar_kind", ["malformed", "oversized", "symlink"])
def test_public_collection_fails_closed_when_present_sidecar_cannot_be_read(
    tmp_path: Path,
    sidecar_kind: str,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    sidecar = trial_dir / "verifier" / "skill_evaluator_reward.json"
    sidecar.parent.mkdir()
    external_marker = "external-unreadable-sidecar-marker"
    if sidecar_kind == "malformed":
        sidecar.write_text('{"evaluation_status":', encoding="utf-8")
    elif sidecar_kind == "oversized":
        sidecar.write_bytes(b" " * (collector_module.DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES + 1))
    else:
        external = tmp_path / "external-sidecar.json"
        _numeric, rich = _failed_judge_artifacts("case-001", reason=external_marker)
        external.write_text(json.dumps(rich), encoding="utf-8")
        sidecar.symlink_to(external)

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    errors = " ".join(result["execution_errors"])
    assert "sidecar" in errors.casefold()
    assert "could not be read" in errors.casefold()
    assert external_marker not in errors
    assert len(errors) <= 2048


def test_sidecar_scan_limit_diagnostic_precedes_existing_reward_errors(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    reward = {
        **_default_reward("case-001", 1.0),
        "evaluation_status": "failed",
        "evaluation_errors": {f"existing-{index}": f"existing error {index}" for index in range(len(DEFAULT_METRICS))},
    }
    _write_reward(job_dir, trial_name, reward)
    _write_complete_job_result(job_dir, [trial_name])
    trial_dir = job_dir / trial_name
    _create_step_entries(
        trial_dir,
        [f"candidate-{index:04d}" for index in range(collector_module._MAX_FAILED_JUDGE_SIDECARS + 1)],
        directories=True,
    )
    for index in range(collector_module._MAX_FAILED_JUDGE_SIDECARS + 1):
        sidecar = trial_dir / "steps" / f"candidate-{index:04d}" / "verifier" / "skill_evaluator_reward.json"
        sidecar.write_text('{"evaluation_status":"succeeded"}', encoding="utf-8")

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    errors = " ".join(result["execution_errors"])
    assert "sidecar" in errors.casefold()
    assert "limit" in errors.casefold()
    assert len(errors) <= 2048


@pytest.mark.parametrize("linked_component", ["steps", "step-verifier"])
def test_public_collection_fails_closed_on_linked_step_sidecar_boundaries(
    tmp_path: Path,
    linked_component: str,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_dir = _write_authoritative_multistep_result(
        job_dir,
        "case-001__attempt",
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    external_marker = "external-linked-sidecar-must-not-be-read"
    trajectory_marker = "external-linked-trajectory-must-not-be-read"
    _numeric, rich = _failed_judge_artifacts("case-001", reason=external_marker)
    external = tmp_path / "external-step-boundary"
    if linked_component == "steps":
        external_verifier = external / "finish" / "verifier"
        external_verifier.mkdir(parents=True)
        (external_verifier / "skill_evaluator_reward.json").write_text(json.dumps(rich), encoding="utf-8")
        external_agent = external / "finish" / "agent"
        external_agent.mkdir()
        (external_agent / "trajectory.json").write_text(
            json.dumps({"steps": [{"message": trajectory_marker}]}),
            encoding="utf-8",
        )
        (trial_dir / "steps").symlink_to(external, target_is_directory=True)
    else:
        external.mkdir()
        (external / "skill_evaluator_reward.json").write_text(json.dumps(rich), encoding="utf-8")
        verifier_dir = trial_dir / "steps" / "finish" / "verifier"
        verifier_dir.parent.mkdir(parents=True)
        verifier_dir.symlink_to(external, target_is_directory=True)

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0
    errors = " ".join(result["execution_errors"])
    assert "symlink" in errors.casefold()
    assert external_marker not in errors
    assert trajectory_marker not in json.dumps(result)
    persisted_trials = tmp_path / "results" / "opencode" / "with-skill" / "trials"
    assert all(trajectory_marker not in path.read_text(encoding="utf-8") for path in persisted_trials.rglob("*.json"))
    assert len(errors) <= 2048


@pytest.mark.parametrize("verifier_relative", [Path("verifier"), Path("steps/finish/verifier")])
def test_authoritative_reward_fails_closed_on_symlinked_external_judge_sidecar(
    tmp_path: Path,
    verifier_relative: Path,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    aggregate = _default_reward("case-001", 1.0)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "verifier_result": {"rewards": aggregate},
                "step_results": [],
            }
        ),
        encoding="utf-8",
    )
    external_verifier = tmp_path / "outside-verifier"
    external_verifier.mkdir()
    _numeric, rich = _failed_judge_artifacts("case-001", reason="external sidecar marker")
    (external_verifier / "skill_evaluator_reward.json").write_text(json.dumps(rich), encoding="utf-8")
    verifier_dir = trial_dir / verifier_relative
    verifier_dir.parent.mkdir(parents=True, exist_ok=True)
    verifier_dir.symlink_to(external_verifier, target_is_directory=True)

    [extracted] = _extract_rewards(job_dir)

    assert extracted["evaluation_status"] == "failed"
    assert "external sidecar marker" not in json.dumps(extracted)


def test_discovered_step_sidecar_cannot_be_swapped_to_external_ancestor(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    verifier_dir = trial_dir / "steps" / "step-a" / "verifier"
    verifier_dir.mkdir(parents=True)
    sidecar_path = verifier_dir / "skill_evaluator_reward.json"
    sidecar_path.write_text('{"evaluation_status":"succeeded"}', encoding="utf-8")

    candidates, failure = collector_module._failed_judge_sidecar_paths(trial_dir)
    assert failure == ""
    [(step_name, discovered_path, expected)] = candidates
    assert step_name == "step-a"

    original_step = trial_dir / "steps" / "step-a"
    original_step.rename(trial_dir / "steps" / "step-a-original")
    external_step = tmp_path / "external-step"
    external_verifier = external_step / "verifier"
    external_verifier.mkdir(parents=True)
    external_marker = "EXTERNAL-RACE-MARKER"
    (external_verifier / "skill_evaluator_reward.json").write_text(
        json.dumps({"evaluation_status": "failed", "evaluation_errors": {"accuracy": external_marker}}),
        encoding="utf-8",
    )
    original_step.symlink_to(external_step, target_is_directory=True)

    sidecar, read_failure = collector_module._read_failed_judge_sidecar(
        discovered_path,
        trial_dir=trial_dir,
        expected=expected,
    )

    assert sidecar is None
    assert "could not be read" in read_failure
    assert external_marker not in read_failure


def test_public_collection_rejects_symlinked_trial_root_without_reading_external_artifacts(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    job_dir.mkdir(parents=True)
    trial_name = "case-001__attempt"
    external_trial = tmp_path / "outside-trial"
    _write_authoritative_multistep_result(
        tmp_path / "outside-job",
        external_trial.name,
        aggregate=_default_reward("case-001", 1.0),
        step_rewards=[_default_reward("case-001", 1.0)],
    )
    # Move the generated result into the exact external target while keeping
    # the public job path as a directory link.
    generated = tmp_path / "outside-job" / external_trial.name
    generated.rename(external_trial)
    marker = "EXTERNAL-TRIAL-DIAGNOSTIC-MARKER"
    (external_trial / "trial.log").write_text(marker, encoding="utf-8")
    (job_dir / trial_name).symlink_to(external_trial, target_is_directory=True)
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    condition = result["agents"]["opencode"]["conditions"]["with_skill"]
    assert result["execution_status"] == "failed"
    assert condition["scored_attempts"] == 0
    assert result["agents"]["opencode"]["with_skill"] == {}
    assert "symlink" in " ".join(result["execution_errors"]).casefold()
    copied = tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "trial.log"
    assert not copied.exists()
    assert marker not in json.dumps(result)


def test_single_step_result_fallback_honors_failed_top_level_sidecar(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    _numeric, rich = _failed_judge_artifacts("case-001")
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_name,
                "task_name": "case-001",
                "verifier_result": {"rewards": _default_reward("case-001", 1.0)},
            }
        ),
        encoding="utf-8",
    )
    verifier_dir = trial_dir / "verifier"
    verifier_dir.mkdir()
    (verifier_dir / "skill_evaluator_reward.json").write_text(json.dumps(rich), encoding="utf-8")
    _write_complete_job_result(job_dir, [trial_name])

    [extracted] = _extract_rewards(job_dir)
    assert extracted["evaluation_status"] == "failed"

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])
    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["with_skill"] == {}


def test_failed_sidecar_overrides_conflicting_reward_status_and_errors(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    secret = "sk-authoritativesidecar123"
    reward = {
        **_default_reward("case-001", 1.0),
        "evaluation_status": "succeeded",
        "evaluation_errors": {"accuracy": "stale reward error"},
    }
    _numeric, rich = _failed_judge_artifacts("case-001", reason=f"provider echoed {secret}")
    rich["evaluation_status"] = "error"
    _write_reward(job_dir, trial_name, reward, sidecar=rich)
    _write_complete_job_result(job_dir, [trial_name])

    [extracted] = _extract_rewards(job_dir)
    assert extracted["evaluation_status"] == "failed"
    assert extracted["evaluation_errors"]["accuracy"] == "provider echoed sk-<redacted>"

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])
    assert result["execution_status"] == "failed"
    assert secret not in " ".join(result["execution_errors"])


def test_default_plus_custom_cannot_rescue_an_incomplete_default_reward(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    numeric, rich = _failed_judge_artifacts("case-001")
    _write_reward(
        job_dir,
        trial_name,
        numeric,
        sidecar=rich,
        custom={"overall": 1.0, "domain_quality": 1.0, "details": {"domain_quality": {"reason": "perfect"}}},
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["with_skill"] == {}
    assert agent["custom_with_skill"] == {}
    assert agent["pass_at_k"]["with_skill"] == {}


def test_custom_only_overall_reward_remains_scoreable(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    _write_reward(
        job_dir,
        trial_name,
        {"entry_id": "case-001", "overall": 0.75, "domain_quality": 0.9, "token_efficiency": 0.8},
    )
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["with_skill"] == {}
    assert agent["custom_with_skill"] == {"domain_quality": 0.9, "token_efficiency": 0.8}
    assert agent["pass_at_k"]["with_skill"]["rate"] == 1.0
    assert agent["conditions"]["without_skill"]["execution_status"] == "skipped"
    persisted = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json").read_text(
            encoding="utf-8"
        )
    )
    assert persisted["token_efficiency"] == 0.8


def test_mixed_failed_condition_suppresses_published_quality_and_paired_artifacts(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    with_job = jobs_dir / "demo-opencode-with"
    without_job = jobs_dir / "demo-opencode-without"

    _write_reward(with_job, "case-001__attempt", _default_reward("case-001", 0.9))
    numeric, rich = _failed_judge_artifacts("case-002")
    _write_reward(with_job, "case-002__attempt", numeric, sidecar=rich)
    _write_complete_job_result(with_job, ["case-001__attempt", "case-002__attempt"])

    for case_id in ("case-001", "case-002"):
        _write_reward(without_job, f"{case_id}__attempt", _default_reward(case_id, 0.2))
    _write_complete_job_result(without_job, ["case-001__attempt", "case-002__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001", "case-002"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 1
    assert agent["conditions"]["without_skill"]["execution_status"] == "succeeded"
    assert agent["with_skill"] == dict.fromkeys(DEFAULT_METRICS, 0.9)
    assert agent["custom_with_skill"] == {}
    assert agent["dimensions_with_skill"]
    assert agent["overall_with_skill"] is None
    partial = agent["pass_at_k"]["with_skill"]
    assert partial["attempts_used"] == 1 and partial["rate"] is None
    assert partial["cases"]["case-001"]["attempts"][0]["score"] == 0.9
    assert partial["cases"]["case-002"]["attempts"] == []
    assert agent["without_skill"] == dict.fromkeys(DEFAULT_METRICS, 0.2)
    assert agent["dimensions_without_skill"]
    assert agent["pass_at_k"]["without_skill"]["rate"] == 0.0
    assert agent["lift"] == {}
    assert agent["custom_lift"] == {}
    assert agent["pass_at_k"]["lift"] == {}
    assert agent["security_attribution"] == {}

    results_dir = tmp_path / "results" / "opencode"
    persisted = json.loads((results_dir / "with-skill" / "summary.json").read_text(encoding="utf-8"))
    assert persisted["scores"] == agent["with_skill"]
    assert persisted["custom_scores"] == {}
    assert persisted["dimensions"] == agent["dimensions_with_skill"]
    assert persisted["pass_at_k"] == partial
    assert not (results_dir / "lift.json").exists()
    assert not (results_dir / "custom_lift.json").exists()
    assert not (results_dir / "pass_at_k_lift.json").exists()
    assert not (results_dir / "security_attribution.json").exists()
    # Both source artifacts remain available as redacted trial diagnostics.
    assert (results_dir / "with-skill" / "trials" / "case-001__attempt" / "reward.json").exists()
    failed_reward = results_dir / "with-skill" / "trials" / "case-002__attempt" / "reward.json"
    assert json.loads(failed_reward.read_text(encoding="utf-8"))["evaluation_status"] == "failed"

    skill_dir = tmp_path / "demo"
    skill_dir.mkdir()
    html = render_agent_eval_html_report(skill_dir, tmp_path / "results", use_llm_judge=False).read_text(
        encoding="utf-8"
    )
    assert "Evaluation incomplete" in html
    assert "Required judge evaluation failed" in html
    assert re.findall(r'class="t3-dim-score"[^>]*>([^<]+)</span>', html) == ["N/A"] * 5
    assert "return raw === null || raw === undefined ? null : Number(raw);" in html
    payload_match = re.search(
        r'<script type="application/json" id="tier3-full">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert payload_match is not None
    report_payload = json.loads(payload_match.group(1))
    for dimension in report_payload["agents"]["opencode"]["dimensions"]:
        assert dimension["with_skill"] is None
        assert dimension["score"] is None
        assert dimension["verdict"] is None
        assert "0.00" not in str(dimension["explanation"])
        assert all("0.00" not in bullet for bullet in dimension["reasoning_bullets"])


def test_missing_with_job_never_aliases_without_skill_job(tmp_path: Path) -> None:
    without_job = tmp_path / "jobs" / "demo-opencode-without"
    trial_name = "case-001__attempt"
    _write_reward(without_job, trial_name, _default_reward("case-001", 0.2))
    _write_complete_job_result(without_job, [trial_name])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["with_skill"] == {}
    assert agent["job_failures"]["with_skill"] == ("Harbor job directory was not created: demo-opencode-with")
    assert agent["conditions"]["without_skill"]["execution_status"] == "succeeded"
    assert agent["conditions"]["without_skill"]["scored_attempts"] == 1
    assert agent["without_skill"] == dict.fromkeys(DEFAULT_METRICS, 0.2)
    assert not (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name).exists()
    assert (tmp_path / "results" / "opencode" / "without-skill" / "trials" / trial_name).exists()


@pytest.mark.parametrize("physical_trial_root", ["case-a__x", "CASE-A__x"])
def test_persisted_step_trial_name_never_collides_with_physical_trial_root(
    tmp_path: Path,
    physical_trial_root: str,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_reward(job_dir, "case-a/steps/x", _default_reward("case-a", 0.2))
    _write_reward(job_dir, physical_trial_root, _default_reward("case-b", 0.8))
    _write_complete_job_result(job_dir, ["case-a", physical_trial_root])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-a", "case-b"])

    assert result["execution_status"] == "succeeded"
    trials_dir = tmp_path / "results" / "opencode" / "with-skill" / "trials"
    reward_paths = sorted(trials_dir.glob("*/reward.json"))
    persisted_rewards = [json.loads(path.read_text(encoding="utf-8")) for path in reward_paths]
    assert len(persisted_rewards) == 2
    assert len({path.parent.name.rstrip(" .").casefold() for path in reward_paths}) == 2
    assert {reward["entry_id"] for reward in persisted_rewards} == {"case-a", "case-b"}
    assert {reward["trial_id"] for reward in persisted_rewards} == {"case-a", physical_trial_root}

    loaded_agent = report_data.load_agent_data(tmp_path / "results")["opencode"]
    assert loaded_agent["rewards_complete"] is True
    assert len(loaded_agent["rewards"]) == 2


def test_persisted_trial_alias_keeps_exact_source_identity_with_trailing_space(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs"
    rewards: list[dict[str, object]] = []
    for index, trial_root_name in enumerate(("case", "case "), start=1):
        agent_dir = job_dir / trial_root_name / "agent"
        agent_dir.mkdir(parents=True)
        trajectory = {
            "schema_version": "ATIF-v1.2",
            "agent": {"name": "opencode", "version": "test"},
            "steps": [
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": f"source-{index}",
                    "tool_calls": [],
                    "observation": {"results": []},
                }
            ],
        }
        (agent_dir / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
        rewards.append(
            {
                **_default_reward(f"case-{index}", 1.0),
                "_trial_name": trial_root_name,
                "_trial_root_name": trial_root_name,
            }
        )

    trials_dir = tmp_path / "results" / "trials"
    collector_module._save_trials(
        rewards,
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    persisted = [
        (
            json.loads((path / "reward.json").read_text(encoding="utf-8")),
            json.loads((path / "trajectory.json").read_text(encoding="utf-8")),
        )
        for path in sorted(trials_dir.iterdir())
    ]
    assert {reward["trial_id"] for reward, _trajectory in persisted} == {"case", "case "}
    assert {trajectory["steps"][0]["message"] for _reward, trajectory in persisted} == {
        "source-1",
        "source-2",
    }


def test_distinct_unsafe_trial_roots_receive_distinct_published_identities(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs"
    trial_root_names = ("ghp_" + ("a" * 36), "ghp_" + ("b" * 36))
    rewards: list[dict[str, object]] = []
    for index, trial_root_name in enumerate(trial_root_names, start=1):
        (job_dir / trial_root_name).mkdir(parents=True)
        rewards.append(
            {
                **_default_reward(f"case-{index}", 1.0),
                "_trial_name": trial_root_name,
                "_trial_root_name": trial_root_name,
            }
        )

    trials_dir = tmp_path / "results" / "trials"
    collector_module._save_trials(
        rewards,
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    persisted_rewards = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(trials_dir.glob("*/reward.json"))
    ]
    published_ids = {reward["trial_id"] for reward in persisted_rewards}
    assert len(published_ids) == 2
    assert all(str(trial_id).startswith("redacted-or-invalid-trial-") for trial_id in published_ids)
    assert published_ids.isdisjoint(trial_root_names)
    assert sorted(len(group) for group in report_data.logical_trial_reward_groups(persisted_rewards)) == [1, 1]


def test_unsafe_multistep_trial_rows_share_one_published_identity(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs"
    trial_root_name = "ghp_" + ("c" * 36)
    (job_dir / trial_root_name).mkdir(parents=True)
    rewards = [
        {
            **_default_reward("case-1", score),
            "_trial_name": trial_root_name,
            "_trial_root_name": trial_root_name,
            "_step_name": step_name,
        }
        for step_name, score in (("prepare", 0.5), ("finish", 1.0))
    ]

    trials_dir = tmp_path / "results" / "trials"
    collector_module._save_trials(
        rewards,
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    persisted_rewards = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(trials_dir.glob("*/reward.json"))
    ]
    assert len(persisted_rewards) == 2
    assert {reward["trial_id"] for reward in persisted_rewards} == {"redacted-or-invalid-trial-000001"}
    assert [len(group) for group in report_data.logical_trial_reward_groups(persisted_rewards)] == [2]


def test_scored_and_unscored_portable_name_collision_persists_distinct_trials(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs"
    scored_source = job_dir / "foo "
    scored_source.mkdir(parents=True)
    unscored_source = job_dir / "foo"
    unscored_source.mkdir(parents=True)
    (unscored_source / "exception.txt").write_text("unscored-source", encoding="utf-8")
    rewards = [
        {
            **_default_reward("case-scored", 1.0),
            "_trial_name": "foo ",
            "_trial_root_name": "foo ",
        }
    ]
    trials_dir = tmp_path / "results" / "trials"

    collector_module._save_trials(
        rewards,
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    trial_dirs = sorted(path for path in trials_dir.iterdir() if path.is_dir())
    assert len(trial_dirs) == 2
    assert len({path.name.rstrip(" .").casefold() for path in trial_dirs}) == 2
    [scored_out] = [path for path in trial_dirs if (path / "reward.json").exists()]
    [unscored_out] = [path for path in trial_dirs if (path / "failure.json").exists()]
    assert json.loads((scored_out / "reward.json").read_text(encoding="utf-8"))["entry_id"] == "case-scored"
    assert json.loads((unscored_out / "failure.json").read_text(encoding="utf-8"))["trial"] == "foo"
    assert (unscored_out / "exception.txt").read_text(encoding="utf-8") == "unscored-source"


def test_unscored_failure_metadata_is_bounded_and_report_readable(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs"
    trial_source = job_dir / "unscored-trial"
    trial_source.mkdir(parents=True)
    private_tail = "private-task-name-tail"
    (trial_source / "result.json").write_text(
        json.dumps(
            {
                "task_name": ("x" * (3 * 1024 * 1024)) + private_tail,
                "exception_info": {
                    "exception_type": "HarborTrialError",
                    "exception_message": "the trial did not produce a reward",
                },
            }
        ),
        encoding="utf-8",
    )
    trials_dir = tmp_path / "results" / "trials"

    collector_module._save_trials(
        [],
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    failure_path = trials_dir / "unscored-trial" / "failure.json"
    assert failure_path.stat().st_size <= 2 * 1024 * 1024
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["status"] == "unscored"
    assert len(failure["task_name"]) <= collector_module.REWARD_METADATA_TEXT_MAX_CHARS
    assert failure["task_name"].endswith("...<truncated>")
    assert private_tail not in failure_path.read_text(encoding="utf-8")
    diagnostics: list[dict[str, object]] = []
    assert report_data._load_bounded_json(failure_path, diagnostics, artifact="failure") == failure
    assert diagnostics == []


@pytest.mark.skipif(os.name == "nt", reason="colon and backslash are not literal Windows child names")
@pytest.mark.parametrize("trial_root_name", [r"foo\bar", "foo:bar"])
def test_persisted_trial_alias_keeps_exact_posix_source_name(
    tmp_path: Path,
    trial_root_name: str,
) -> None:
    job_dir = tmp_path / "jobs"
    trial_source = job_dir / trial_root_name
    trial_source.mkdir(parents=True)
    (trial_source / "trial.log").write_text("actual-source", encoding="utf-8")
    trials_dir = tmp_path / "results" / "trials"

    collector_module._save_trials(
        [
            {
                **_default_reward("case-scored", 1.0),
                "_trial_name": trial_root_name,
                "_trial_root_name": trial_root_name,
            }
        ],
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    [trial_out] = list(trials_dir.iterdir())
    assert (trial_out / "trial.log").read_text(encoding="utf-8") == "actual-source"
    assert json.loads((trial_out / "reward.json").read_text(encoding="utf-8"))["trial_id"] == trial_root_name


def test_long_multistep_output_name_uses_portable_collision_alias(tmp_path: Path) -> None:
    trial_root_name = "r" * 200
    step_name = "s" * 100
    job_dir = tmp_path / "jobs"
    (job_dir / trial_root_name).mkdir(parents=True)
    trials_dir = tmp_path / "results" / "trials"

    collector_module._save_trials(
        [
            {
                **_default_reward("case-scored", 1.0),
                "_trial_name": trial_root_name,
                "_trial_root_name": trial_root_name,
                "_step_name": step_name,
            }
        ],
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    [trial_out] = list(trials_dir.iterdir())
    assert trial_out.name.startswith("skillevaluator-trial-collision-")
    assert len(trial_out.name.encode("utf-8")) <= 240
    assert (trial_out / "reward.json").is_file()


@pytest.mark.parametrize("reserved_name", ["CON", "nul.txt", "COM1"])
def test_windows_reserved_trial_root_uses_portable_collision_alias(reserved_name: str) -> None:
    [(output_name, source_name)] = collector_module._persisted_trial_names(
        [{"_trial_root_name": reserved_name}],
        None,
    )

    assert output_name.startswith("skillevaluator-trial-collision-")
    assert source_name == reserved_name


@pytest.mark.parametrize("trailing_dot_name", ["foo.", "foo.."])
def test_windows_trailing_dot_trial_root_uses_portable_collision_alias(trailing_dot_name: str) -> None:
    [(output_name, source_name)] = collector_module._persisted_trial_names(
        [{"_trial_root_name": trailing_dot_name}],
        None,
    )

    assert output_name.startswith("skillevaluator-trial-collision-")
    assert source_name == trailing_dot_name


def test_saved_reward_drops_credential_shaped_custom_metric_key(tmp_path: Path) -> None:
    credential = "sk-abcdefghijk"
    job_dir = tmp_path / "jobs"
    (job_dir / "case-001").mkdir(parents=True)
    trials_dir = tmp_path / "results" / "trials"
    reward = {
        **_default_reward("case-001", 1.0),
        "custom_metrics": {credential: 0.5, "quality": 0.7},
        "_trial_name": "case-001",
        "_trial_root_name": "case-001",
    }

    collector_module._save_trials(
        [reward],
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    persisted_text = (trials_dir / "case-001" / "reward.json").read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert credential not in persisted_text
    assert persisted["custom_metrics"] == {"quality": 0.7}


@pytest.mark.parametrize("surface", ["top_level", "custom_metrics", "metrics"])
def test_saved_reward_preserves_allowlisted_sensitive_custom_metrics_and_safe_details(
    tmp_path: Path,
    surface: str,
) -> None:
    job_dir = tmp_path / "jobs"
    (job_dir / "case-001").mkdir(parents=True)
    trials_dir = tmp_path / "results" / "trials"
    scores = {"secret_handling": 0.9, "auth_quality": 0.8, "token_efficiency": 0.7}
    reward: dict[str, object] = {
        "entry_id": "case-001",
        "metric_set": CUSTOM_ONLY_METRIC_SET,
        "overall": 0.8,
        "custom_details": {
            name: {
                "reason": f"Evidence retained for {name}",
                "api_key": "sk-abcdefghijk",
            }
            for name in scores
        },
        "_trial_name": "case-001",
        "_trial_root_name": "case-001",
    }
    if surface == "top_level":
        reward.update(scores)
    elif surface == "custom_metrics":
        reward["custom_metrics"] = scores
    else:
        reward["metrics"] = {name: {"score": score} for name, score in scores.items()}

    collector_module._save_trials(
        [reward],
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    persisted_text = (trials_dir / "case-001" / "reward.json").read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert "sk-abcdefghijk" not in persisted_text
    assert extract_custom_metrics(persisted) == scores
    for name in scores:
        assert persisted["custom_details"][name] == {
            "reason": f"Evidence retained for {name}",
            "api_key": "<redacted>",
        }


@pytest.mark.parametrize("surface", ["top_level", "custom_metrics", "metrics"])
def test_saved_reward_omits_rejected_metric_names_from_ordinary_details(
    tmp_path: Path,
    surface: str,
) -> None:
    job_dir = tmp_path / "jobs"
    (job_dir / "case-001").mkdir(parents=True)
    trials_dir = tmp_path / "results" / "trials"
    rejected_name = "api_key_quality"
    reward: dict[str, object] = {
        "entry_id": "case-001",
        "metric_set": CUSTOM_ONLY_METRIC_SET,
        "overall": 0.8,
        "details": {
            rejected_name: {"reason": "must not become a redaction alias"},
            "quality": {"reason": "bounded evidence"},
        },
        "_trial_name": "case-001",
        "_trial_root_name": "case-001",
    }
    scores: dict[str, object] = {rejected_name: 0.9, "quality": 0.8}
    if surface == "top_level":
        reward.update(scores)
    elif surface == "custom_metrics":
        reward["custom_metrics"] = scores
    else:
        reward["metrics"] = {name: {"score": score} for name, score in scores.items()}

    collector_module._save_trials(
        [reward],
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    persisted_text = (trials_dir / "case-001" / "reward.json").read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert rejected_name not in persisted_text
    assert persisted["details"] == {"quality": {"reason": "bounded evidence"}}


@pytest.mark.parametrize(
    "rejected_value",
    [{"reason": "nonnumeric"}, "nonnumeric", None],
    ids=("dict", "string", "null"),
)
def test_saved_reward_omits_nonnumeric_unpublishable_top_level_and_detail_keys(
    tmp_path: Path,
    rejected_value: object,
) -> None:
    job_dir = tmp_path / "jobs"
    (job_dir / "case-001").mkdir(parents=True)
    trials_dir = tmp_path / "results" / "trials"
    rejected_names = [
        "api_key_quality",
        "tokens_quality",
        "quality_sk-abcdefghijk",
        "x" * (MAX_CUSTOM_METRIC_NAME_BYTES + 1),
    ]
    reward: dict[str, object] = {
        "entry_id": "case-001",
        "metric_set": CUSTOM_ONLY_METRIC_SET,
        "overall": 0.8,
        "quality": 0.8,
        "details": {
            **dict.fromkeys(rejected_names, rejected_value),
            "quality": {"reason": "bounded evidence"},
        },
        **dict.fromkeys(rejected_names, rejected_value),
        "_trial_name": "case-001",
        "_trial_root_name": "case-001",
    }

    collector_module._save_trials(
        [reward],
        trials_dir,
        job_dir,
        skill_name="demo",
        agent="opencode",
        variant="with_skill",
    )

    persisted_text = (trials_dir / "case-001" / "reward.json").read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert all(name not in persisted_text for name in rejected_names)
    assert persisted["quality"] == 0.8
    assert persisted["details"] == {"quality": {"reason": "bounded evidence"}}


@pytest.mark.parametrize("surface", ["custom_metrics", "metrics", "top_level"])
def test_credential_custom_metric_names_never_reach_aggregates_or_paired_artifacts(
    tmp_path: Path,
    surface: str,
) -> None:
    credentials = [
        "sk-abcdefghijk",
        "ghp_" + ("a" * 36),
        "gho_" + ("a" * 36),
        "ghu_" + ("a" * 36),
        "ghs_" + ("a" * 36),
        "ghr_" + ("a" * 36),
        "ghs_123456789_" + ("a" * 32) + "." + ("b" * 32) + "." + ("c" * 32),
        "github_pat_" + ("a" * 30),
        "".join(("xoxb-", "1234567890-abcdefghijklmnopqrstuvwx")),  # noqa: FLY002
        "AIza" + ("A" * 35),
        "glpat-" + ("a" * 20),
    ]
    for variant, quality in (("with", 0.8), ("without", 0.3)):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        reward = _default_reward("case-001", quality)
        custom = {**dict.fromkeys(credentials, 0.5), "quality": quality}
        if surface == "top_level":
            reward.update(custom)
        else:
            reward[surface] = custom
        _write_reward(job_dir, "case-001__attempt", reward)
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["custom_with_skill"] == {"quality": 0.8}
    assert agent["custom_without_skill"] == {"quality": 0.3}
    assert set(agent["custom_lift"]) == {"quality"}
    assert all(credential not in json.dumps(result) for credential in credentials)
    assert "<redacted>" not in json.dumps(agent["custom_lift"])

    for artifact in (tmp_path / "results").rglob("*.json"):
        text = artifact.read_text(encoding="utf-8")
        json.loads(text)
        assert all(credential not in text for credential in credentials)
    loaded = report_data.load_agent_data(tmp_path / "results")["opencode"]
    assert loaded["rewards_complete"] is True


@pytest.mark.parametrize("surface", ["custom_metrics", "metrics"])
def test_invalid_claimed_custom_metric_values_are_omitted_without_score_drift(
    tmp_path: Path,
    surface: str,
) -> None:
    invalid_entries: dict[str, object] = {
        "negative_scalar": -0.1,
        "above_one_scalar": 1.1,
        "string_scalar": "not-a-score",
        "null_scalar": None,
        "boolean_scalar": True,
        "negative_dict": {"score": -0.1},
        "above_one_dict": {"score": 1.1},
        "string_dict": {"score": "not-a-score"},
        "null_dict": {"score": None},
        "boolean_dict": {"score": False},
    }
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    reward = _default_reward("case-001", 1.0)
    reward[surface] = {**invalid_entries, "quality": 0.8}
    _write_reward(job_dir, "case-001__attempt", reward)
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    assert result["agents"]["opencode"]["custom_with_skill"] == {"quality": 0.8}
    reward_path = next((tmp_path / "results/opencode/with-skill/trials").glob("*/reward.json"))
    persisted = json.loads(reward_path.read_text(encoding="utf-8"))
    assert persisted[surface] == {"quality": 0.8}
    for artifact in (tmp_path / "results").rglob("*.json"):
        text = artifact.read_text(encoding="utf-8")
        json.loads(text)
        assert all(name not in text for name in invalid_entries)


@pytest.mark.parametrize("surface", ["custom_metrics", "metrics"])
def test_invalid_custom_metric_cardinality_is_stripped_before_publication(
    tmp_path: Path,
    surface: str,
) -> None:
    invalid_entries = {f"invalid_{index:03d}": None for index in range(MAX_CUSTOM_METRICS + 1)}
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    reward = _default_reward("case-001", 1.0)
    reward[surface] = {**invalid_entries, "quality": 0.8}
    _write_reward(job_dir, "case-001__attempt", reward)
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    assert result["agents"]["opencode"]["custom_with_skill"] == {"quality": 0.8}
    summary_path = tmp_path / "results/opencode/with-skill/summary.json"
    assert summary_path.stat().st_size <= report_data._MAX_JSON_BYTES
    reward_path = next((summary_path.parent / "trials").glob("*/reward.json"))
    persisted_text = reward_path.read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert persisted[surface] == {"quality": 0.8}
    assert all(name not in persisted_text for name in invalid_entries)


def test_custom_metric_cardinality_fails_before_aggregation_and_stays_report_readable(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    reward = _default_reward("case-001", 1.0)
    reward["custom_metrics"] = {f"metric_{index:03d}": 1.0 for index in range(MAX_CUSTOM_METRICS + 1)}
    _write_reward(job_dir, "case-001__attempt", reward)
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["custom_with_skill"] == {}
    summary_path = tmp_path / "results" / "opencode" / "with-skill" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_path.stat().st_size <= report_data._MAX_JSON_BYTES
    assert summary["execution_status"] == "failed"
    [reward_path] = (summary_path.parent / "trials").glob("*/reward.json")
    persisted = json.loads(reward_path.read_text(encoding="utf-8"))
    assert persisted["evaluation_status"] == "failed"
    assert "custom metric" in json.dumps(persisted["evaluation_errors"]).casefold()


def test_condition_custom_metric_union_fails_before_summary_or_custom_lift(tmp_path: Path) -> None:
    per_reward = MAX_CUSTOM_METRICS // 2 + 1
    case_ids = ["case-a", "case-b"]
    for variant in ("with", "without"):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        for case_index, case_id in enumerate(case_ids):
            reward = _default_reward(case_id, 1.0)
            reward["custom_metrics"] = {f"{variant}_{case_index}_{index:03d}": 1.0 for index in range(per_reward)}
            _write_reward(job_dir, f"{case_id}__attempt", reward)
        _write_complete_job_result(job_dir, [f"{case_id}__attempt" for case_id in case_ids])

    result = _collect(tmp_path, skip_baseline=False, case_ids=case_ids)

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["conditions"]["without_skill"]["scored_attempts"] == 0
    assert agent["custom_with_skill"] == {}
    assert agent["custom_without_skill"] == {}
    assert agent["custom_lift"] == {}
    assert not (tmp_path / "results" / "opencode" / "custom_lift.json").exists()
    for summary_path in (tmp_path / "results" / "opencode").glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary_path.stat().st_size <= report_data._MAX_JSON_BYTES
        assert summary["execution_status"] == "failed"


def test_oversized_custom_metric_name_is_rejected_without_published_alias(tmp_path: Path) -> None:
    oversized_name = "x" * (MAX_CUSTOM_METRIC_NAME_BYTES + 1)
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    reward = _default_reward("case-001", 1.0)
    reward["custom_metrics"] = {oversized_name: 1.0, "quality": 0.8}
    _write_reward(job_dir, "case-001__attempt", reward)
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["custom_with_skill"] == {}
    for artifact in (tmp_path / "results").rglob("*.json"):
        text = artifact.read_text(encoding="utf-8")
        json.loads(text)
        assert oversized_name not in text


def test_oversized_custom_metric_in_custom_sidecar_fails_standard_reward(tmp_path: Path) -> None:
    oversized_name = "x" * (MAX_CUSTOM_METRIC_NAME_BYTES + 1)
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_reward(
        job_dir,
        "case-001__attempt",
        _default_reward("case-001", 1.0),
        custom={"custom_metrics": {oversized_name: 0.5}},
    )
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 0
    assert agent["custom_with_skill"] == {}
    [reward_path] = (tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json")
    persisted_text = reward_path.read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert oversized_name not in persisted_text
    assert persisted["evaluation_status"] == "failed"
    assert "custom metric" in json.dumps(persisted["evaluation_errors"]).casefold()


def test_custom_sidecar_details_are_limited_to_numeric_custom_metric_names(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    custom_details = {f"detail_only_{index:05d}": "unused" for index in range(10_000)}
    custom_details.update(
        {
            "quality": {"reason": "bounded evidence"},
            "api_key_quality": {"reason": "must not become a redaction alias"},
        }
    )
    _write_reward(
        job_dir,
        "case-001__attempt",
        _default_reward("case-001", 1.0),
        custom={
            "custom_metrics": {"quality": 0.8, "api_key_quality": 0.9},
            "details": custom_details,
        },
    )
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    assert result["agents"]["opencode"]["custom_with_skill"] == {"quality": 0.8}
    reward_path = next((tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json"))
    persisted_text = reward_path.read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert persisted["custom_details"] == {"quality": {"reason": "bounded evidence"}}
    assert "detail_only_" not in persisted_text
    assert "api_key_quality" not in persisted_text

    findings = report._extract_findings(
        [persisted],
        canonical_scores={"quality": 0.8},
    )
    finding_metrics = {finding["metric"] for finding in findings}
    assert "quality" in finding_metrics
    assert not any(metric.startswith("detail_only_") for metric in finding_metrics)
    assert "api_key_quality" not in finding_metrics


def test_safe_sensitive_custom_metric_details_survive_with_nested_secrets_redacted(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    credential = "sk-abcdefghijk"
    _write_reward(
        job_dir,
        "case-001__attempt",
        _default_reward("case-001", 1.0),
        custom={
            "custom_metrics": {"secret_handling": 0.9, "token_efficiency": 0.8},
            "details": {
                "secret_handling": {
                    "reason": f"Handled {credential} without disclosure",
                    "api_key": credential,
                },
                "token_efficiency": {
                    "reason": "Used the token budget efficiently",
                    "authorization": "Bearer abcdefghijklmnop",
                },
            },
        },
    )
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    reward_path = next((tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json"))
    persisted_text = reward_path.read_text(encoding="utf-8")
    persisted = json.loads(persisted_text)
    assert credential not in persisted_text
    assert persisted["custom_details"]["secret_handling"] == {
        "reason": "Handled sk-<redacted> without disclosure",
        "api_key": "<redacted>",
    }
    assert persisted["custom_details"]["token_efficiency"] == {
        "reason": "Used the token budget efficiently",
        "authorization": "<redacted>",
    }

    findings = report._extract_findings(
        [persisted],
        canonical_scores={"secret_handling": 0.9, "token_efficiency": 0.8},
    )
    findings_by_metric = {finding["metric"]: finding for finding in findings}
    assert "Handled sk-<redacted> without disclosure" in findings_by_metric["secret_handling"]["reasons"], findings
    assert "Used the token budget efficiently" in findings_by_metric["token_efficiency"]["reasons"], findings


def test_unpublishable_detail_key_amplification_is_removed_before_scoring(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    reward = _default_reward("case-001", 1.0)
    reward["details"] = {f"api_key_{index:020d}": "" for index in range(49_000)}
    _write_reward(job_dir, "case-001__attempt", reward)
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 1
    reward_path = next((tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json"))
    assert reward_path.stat().st_size <= report_data._MAX_JSON_BYTES
    persisted = json.loads(reward_path.read_text(encoding="utf-8"))
    assert persisted["details"] == {}
    assert "api_key_" not in reward_path.read_text(encoding="utf-8")


def test_security_attribution_cannot_make_persisted_reward_disagree_with_score(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    reward = _default_reward("case-001", 1.0)
    reward["details"] = {
        "security": {
            "findings": [{"score_impact": True} for _ in range(10_000)],
        }
    }
    _write_reward(job_dir, "case-001__attempt", reward)
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "succeeded"
    assert agent["conditions"]["with_skill"]["scored_attempts"] == 1
    summary_path = tmp_path / "results" / "opencode" / "with-skill" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["execution_status"] == "succeeded"
    assert summary["scored_attempts"] == 1
    reward_path = next((summary_path.parent / "trials").glob("*/reward.json"))
    persisted = json.loads(reward_path.read_text(encoding="utf-8"))
    assert reward_path.stat().st_size <= report_data._MAX_JSON_BYTES
    assert persisted.get("evaluation_status") != "failed"
    assert all(persisted[metric] == 1.0 for metric in DEFAULT_METRICS)


def test_security_improvement_projection_keeps_paired_artifacts_scoreable_and_bounded(tmp_path: Path) -> None:
    padding = "x" * 1_500_000
    with_reward = _default_reward("case-001", 1.0)
    with_reward["details"] = {
        "padding": padding,
        "security": {"score": 1.0, "findings": []},
    }
    baseline_reward = _default_reward("case-001", 1.0)
    baseline_reward["details"] = {
        "security": {
            "score": 0.0,
            "findings": [
                {
                    "type": "unsafe_action",
                    "message": padding,
                    "score_impact": True,
                }
            ],
        }
    }
    for variant, reward in (("with", with_reward), ("without", baseline_reward)):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        _write_reward(job_dir, "case-001__attempt", reward)
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    with_summary = json.loads((tmp_path / "results/opencode/with-skill/summary.json").read_text(encoding="utf-8"))
    assert with_summary["execution_status"] == "succeeded"
    with_reward_path = next((tmp_path / "results/opencode/with-skill/trials").glob("*/reward.json"))
    persisted = json.loads(with_reward_path.read_text(encoding="utf-8"))
    derived = persisted["details"]["security"]["findings"][0]
    assert persisted.get("evaluation_status") != "failed"
    assert derived["type"] == "skill_reduced_unsafe_behavior"
    assert derived["evidence"].startswith("Without-skill baseline contained 1")
    assert len(derived["evidence"]) < 256
    assert with_reward_path.stat().st_size <= report_data._MAX_JSON_BYTES


def test_duplicate_physical_reward_rows_are_preserved_and_fail_closed() -> None:
    reward = {
        **_default_reward("case-a", 0.5),
        "_trial_name": "case-a__attempt",
        "_trial_root_name": "case-a__attempt",
    }
    rewards = [dict(reward), dict(reward)]

    persisted_names = collector_module._persisted_trial_names(rewards, None)
    assert len({name for name, _trial_root in persisted_names}) == 2
    assert {trial_root for _name, trial_root in persisted_names} == {"case-a__attempt"}

    execution = collector_module._condition_execution_summary(
        rewards,
        expected_case_ids=["case-a"],
        expected_cases=1,
        n_attempts=1,
        job_failure="",
    )
    assert execution["execution_status"] == "failed"
    assert "duplicate reward rows" in " ".join(execution["execution_errors"])


def test_collision_names_do_not_encode_rejected_raw_identifiers() -> None:
    first_marker = "synthetic-private-one"
    second_marker = "synthetic-private-two"
    rewards = [
        {"_trial_root_name": f"token={first_marker}:invalid"},
        {"_trial_root_name": f"token={second_marker}:invalid"},
    ]

    persisted_names = collector_module._persisted_trial_names(rewards, None)

    assert persisted_names == [
        ("skillevaluator-trial-collision-000001", f"token={first_marker}:invalid"),
        ("skillevaluator-trial-collision-000002", f"token={second_marker}:invalid"),
    ]
    rendered_names = " ".join(name for name, _trial_root in persisted_names)
    assert first_marker not in rendered_names
    assert second_marker not in rendered_names
    assert collector_module._persisted_trial_names(rewards, None) == persisted_names
    assert collector_module._persisted_trial_names([{"_trial_root_name": "case-a", "_step_name": "x"}], None) == [
        ("case-a__x", "case-a")
    ]


def test_reused_results_remove_stale_generated_quality_but_preserve_unrelated_files(
    tmp_path: Path, monkeypatch
) -> None:
    jobs_dir = tmp_path / "jobs"
    with_job = jobs_dir / "demo-opencode-with"
    without_job = jobs_dir / "demo-opencode-without"
    trial_name = "case-001__attempt"
    with_reward = {**_default_reward("case-001", 0.2), "domain_quality": 0.4}
    without_reward = {**_default_reward("case-001", 0.1), "domain_quality": 0.2}
    _write_reward(with_job, trial_name, with_reward)
    _write_reward(without_job, trial_name, without_reward)
    _write_complete_job_result(with_job, [trial_name])
    _write_complete_job_result(without_job, [trial_name])

    first = _collect(tmp_path, skip_baseline=False, case_ids=["case-001"])
    agent_dir = tmp_path / "results" / "opencode"
    monkeypatch.setattr(report, "_generate_suggestions_structured", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(report, "_passing_skill_suggestions", lambda *_args, **_kwargs: [])
    assert report.display_findings_report(first, "demo", ["opencode"], tmp_path / "results")
    stale_trial = agent_dir / "with-skill" / "trials" / "case-stale__attempt"
    stale_trial.mkdir(parents=True)
    (stale_trial / "reward.json").write_text(json.dumps(_default_reward("case-stale", 1.0)), encoding="utf-8")
    unrelated_agent_file = agent_dir / "user-note.txt"
    unrelated_condition_file = agent_dir / "with-skill" / "user-note.txt"
    unrelated_agent_file.write_text("keep", encoding="utf-8")
    unrelated_condition_file.write_text("keep", encoding="utf-8")
    for artifact in (
        "lift.json",
        "custom_lift.json",
        "pass_at_k_lift.json",
        "security_attribution.json",
        "findings.json",
    ):
        assert (agent_dir / artifact).exists()

    numeric, rich = _failed_judge_artifacts("case-001")
    _write_reward(with_job, trial_name, numeric, sidecar=rich)
    _write_complete_job_result(with_job, [trial_name])
    failed = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert failed["execution_status"] == "failed"
    for artifact in (
        "lift.json",
        "custom_lift.json",
        "pass_at_k_lift.json",
        "security_attribution.json",
        "findings.json",
    ):
        assert not (agent_dir / artifact).exists()
    assert not stale_trial.exists()
    assert not (agent_dir / "without-skill" / "trials").exists()
    assert not (agent_dir / "without-skill" / "summary.json").exists()
    assert unrelated_agent_file.read_text(encoding="utf-8") == "keep"
    assert unrelated_condition_file.read_text(encoding="utf-8") == "keep"


def test_generated_output_cleanup_refuses_symlink_escape(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    outside = tmp_path / "outside"
    results_dir.mkdir()
    outside.mkdir()
    (tmp_path / "jobs").mkdir()
    sentinel = outside / "lift.json"
    sentinel.write_text("do not delete", encoding="utf-8")
    (results_dir / "opencode").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="generated output"):
        collect_harbor_results(
            skill_name="demo",
            agents=["opencode"],
            output_dir=results_dir,
            jobs_dir=tmp_path / "jobs",
            skip_baseline=True,
        )

    assert sentinel.read_text(encoding="utf-8") == "do not delete"


def test_reused_results_remove_omitted_agent_from_report_discovery(tmp_path: Path, monkeypatch) -> None:
    for agent, score in (("opencode", 0.2), ("claude-code", 0.1)):
        job_dir = tmp_path / "jobs" / f"demo-{agent}-with"
        _write_reward(job_dir, "case-001__attempt", _default_reward("case-001", score))
        _write_complete_job_result(job_dir, ["case-001__attempt"])

    first = collect_harbor_results(
        skill_name="demo",
        agents=["opencode", "claude-code"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )
    monkeypatch.setattr(report, "_generate_suggestions_structured", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(report, "_passing_skill_suggestions", lambda *_args, **_kwargs: [])
    assert report.display_findings_report(first, "demo", ["opencode", "claude-code"], tmp_path / "results")
    results_dir = tmp_path / "results"
    omitted_dir = results_dir / "claude-code"
    omitted_note = omitted_dir / "user-note.txt"
    omitted_note.write_text("keep", encoding="utf-8")
    unrelated_dir = results_dir / "user-content"
    unrelated_summary = unrelated_dir / "with-skill" / "summary.json"
    unrelated_summary.parent.mkdir(parents=True)
    unrelated_summary.write_text('{"notes": "not a collector summary"}', encoding="utf-8")
    unrelated_note = unrelated_dir / "notes.txt"
    unrelated_note.write_text("keep", encoding="utf-8")
    outside_agent = tmp_path / "outside-agent"
    outside_summary = outside_agent / "with-skill" / "summary.json"
    outside_summary.parent.mkdir(parents=True)
    outside_summary.write_text(
        json.dumps(
            {
                "scores": dict.fromkeys(DEFAULT_METRICS, 1.0),
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
            }
        ),
        encoding="utf-8",
    )
    stale_agent_link = results_dir / "stale"
    stale_agent_link.symlink_to(outside_agent, target_is_directory=True)
    assert (results_dir / "comparison.json").exists()
    assert (omitted_dir / "findings.json").exists()

    second = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=results_dir,
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert second["execution_status"] == "succeeded"
    assert set(report_data.load_agent_data(results_dir)) == {"opencode"}
    assert not (results_dir / "comparison.json").exists()
    assert not (omitted_dir / "with-skill" / "summary.json").exists()
    assert not (omitted_dir / "with-skill" / "trials").exists()
    assert not (omitted_dir / "findings.json").exists()
    assert omitted_note.read_text(encoding="utf-8") == "keep"
    assert unrelated_note.read_text(encoding="utf-8") == "keep"
    assert unrelated_summary.read_text(encoding="utf-8") == '{"notes": "not a collector summary"}'
    assert stale_agent_link.is_symlink()
    assert outside_summary.exists()


@pytest.mark.parametrize("summary_kind", ["deep", "huge-integer", "malformed", "unicode-invalid"])
def test_unrelated_invalid_summary_does_not_block_collection(tmp_path: Path, summary_kind: str) -> None:
    unrelated_dir = tmp_path / "results" / "user-content"
    summary = unrelated_dir / "with-skill" / "summary.json"
    summary.parent.mkdir(parents=True)
    if summary_kind == "deep":
        summary.write_text("[" * 10_000 + "]" * 10_000, encoding="utf-8")
    elif summary_kind == "huge-integer":
        summary.write_text('{"value": ' + "1" * 10_000 + "}", encoding="utf-8")
    elif summary_kind == "malformed":
        summary.write_text('{"scores": ', encoding="utf-8")
    else:
        summary.write_bytes(b"\xff\xfe\x00")
    note = unrelated_dir / "notes.txt"
    note.write_text("keep", encoding="utf-8")
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    _write_reward(job_dir, "case-001__attempt", _default_reward("case-001", 0.8))
    _write_complete_job_result(job_dir, ["case-001__attempt"])

    result = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert result["execution_status"] == "succeeded"
    assert note.read_text(encoding="utf-8") == "keep"
    assert summary.exists()


@pytest.mark.parametrize("reward_kind", ["deep", "huge-integer", "unicode-invalid"])
def test_invalid_verifier_reward_fails_collection_without_crashing(tmp_path: Path, reward_kind: str) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    verifier_dir = job_dir / trial_name / "verifier"
    verifier_dir.mkdir(parents=True)
    reward_path = verifier_dir / "reward.json"
    if reward_kind == "deep":
        reward_path.write_text("[" * 10_000 + "]" * 10_000, encoding="utf-8")
    elif reward_kind == "huge-integer":
        reward_path.write_text('{"security": ' + "1" * 10_000 + "}", encoding="utf-8")
    else:
        reward_path.write_bytes(b"\xff\xfe\x00")
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["with_skill"] == {}
    assert result["agents"]["opencode"]["conditions"]["with_skill"]["scored_attempts"] == 0


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO paths are not available on this platform")
def test_fifo_reward_is_rejected_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "reward.json"
    os.mkfifo(fifo)
    script = (
        "from pathlib import Path; "
        "from skillevaluator.tier3.harbor.collector import _read_json; "
        f"assert _read_json(Path({str(fifo)!r})) is None"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=FIFO_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("artifact", ["exception", "agent-log"])
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO paths are not available on this platform")
def test_fifo_diagnostic_text_is_rejected_without_blocking(tmp_path: Path, artifact: str) -> None:
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    if artifact == "exception":
        os.mkfifo(trial_dir / "exception.txt")
        expression = f"_trial_failure_reason(Path({str(trial_dir)!r})) == ''"
        imports = "_trial_failure_reason"
    else:
        (trial_dir / "agent").mkdir()
        os.mkfifo(trial_dir / "agent" / "codex.txt")
        expression = f"_agent_log_runtime_failure_reason(Path({str(trial_dir)!r})) == ''"
        imports = "_agent_log_runtime_failure_reason"
    script = (
        f"from pathlib import Path; from skillevaluator.tier3.harbor.collector import {imports}; assert {expression}"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=FIFO_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode == 0, completed.stderr


def test_diagnostic_copy_rejects_final_symlink_and_records_manifest(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_out = tmp_path / "collected"
    trial_dir.mkdir()
    external_marker = "external-diagnostic-marker-must-not-be-copied"
    external = tmp_path / "external.log"
    external.write_text(external_marker, encoding="utf-8")
    (trial_dir / "trial.log").symlink_to(external)
    (trial_dir / "result.json").write_text('{"safe": true}', encoding="utf-8")

    copied = _copy_trial_artifacts(trial_dir, trial_out)

    assert copied == ["result.json"]
    assert json.loads((trial_out / "result.json").read_text(encoding="utf-8")) == {"safe": True}
    assert not (trial_out / "trial.log").exists()
    assert external.read_text(encoding="utf-8") == external_marker
    manifest = json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["copied"] == [{"name": "result.json", "size_bytes": 14}]
    assert manifest["skipped"][0]["name"] == "trial.log"
    assert "regular" in manifest["skipped"][0]["reason"]
    assert external_marker not in json.dumps(manifest)


def test_diagnostic_copy_records_dangling_final_symlink_in_manifest(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_out = tmp_path / "collected"
    trial_dir.mkdir()
    trial_out.mkdir()
    (trial_dir / "trial.log").symlink_to(tmp_path / "missing-external.log")

    copied = _copy_trial_artifacts(trial_dir, trial_out)

    assert copied == []
    manifest = json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["copied"] == []
    assert manifest["skipped"] == [{"name": "trial.log", "reason": "not_regular_file"}]


@pytest.mark.parametrize(
    ("layout", "expected"),
    (
        ({"agent/codex.txt": "from agent"}, "from agent"),
        ({"codex.txt": "from trial root"}, "from trial root"),
        ({"agent/codex.txt": "from agent", "codex.txt": "from trial root"}, "from agent"),
    ),
    ids=("agent-dir", "trial-root", "both-prefers-agent-dir"),
)
@pytest.mark.parametrize("include_root_trajectory", (True, False), ids=("root-trajectory-on", "root-trajectory-off"))
def test_agent_log_copy_reads_agent_dir_then_trial_root(
    tmp_path: Path, layout: dict[str, str], expected: str, include_root_trajectory: bool
) -> None:
    trial_dir = tmp_path / "trial"
    trial_out = tmp_path / "collected"
    for name, text in layout.items():
        (trial_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (trial_dir / name).write_text(f"{text}\nAuthorization: Bearer sk-diagnosticcopysecret123\n", encoding="utf-8")
    (trial_dir / "opencode.txt").write_text("another agent's root log", encoding="utf-8")
    (trial_dir / "notes.txt").write_text("not an agent log", encoding="utf-8")
    (trial_dir / "trajectory.json").write_text('{"steps": []}', encoding="utf-8")

    copied = _copy_trial_artifacts(trial_dir, trial_out, include_root_trajectory=include_root_trajectory)

    assert copied == ["codex.txt", "opencode.txt"]
    log = (trial_out / "codex.txt").read_text(encoding="utf-8")
    assert log.startswith(expected + "\n")
    assert "sk-diagnosticcopysecret123" not in log
    assert (trial_out / "opencode.txt").read_text(encoding="utf-8") == "another agent's root log"
    assert not (trial_out / "notes.txt").exists()
    assert not (trial_out / "trajectory.json").exists()
    assert not (trial_out / "artifact_manifest.json").exists()


@pytest.mark.parametrize("target_exists", (True, False), ids=("live-link", "dangling-link"))
def test_agent_log_copy_rejects_symlinked_trial_root_log(tmp_path: Path, target_exists: bool) -> None:
    trial_dir = tmp_path / "trial"
    trial_out = tmp_path / "collected"
    trial_dir.mkdir()
    trial_out.mkdir()
    external = tmp_path / "external.txt"
    if target_exists:
        external.write_text("external-root-log-marker-must-not-be-copied", encoding="utf-8")
    (trial_dir / "codex.txt").symlink_to(external)

    copied = _copy_trial_artifacts(trial_dir, trial_out)

    assert copied == []
    assert not (trial_out / "codex.txt").exists()
    manifest = json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["skipped"] == [{"name": "codex.txt", "reason": "not_regular_file"}]


@pytest.mark.parametrize(
    ("agent_entry", "copied_names", "reason"),
    (
        ("log-link", [], "not_regular_file"),
        ("dangling-log-link", [], "not_regular_file"),
        ("log-over-bound", [], "exceeds_max_bytes"),
        ("log-not-utf8", [], "read_failed"),
        ("unsearchable-dir", [], "stat_failed"),
        ("directory-link", ["codex.txt"], "not_regular_directory"),
        ("regular-file", ["codex.txt"], "not_regular_directory"),
    ),
    ids=(
        "log-link",
        "dangling-log-link",
        "log-over-bound",
        "log-not-utf8",
        "unsearchable-dir",
        "directory-link",
        "regular-file",
    ),
)
def test_agent_log_copy_with_an_unusable_agent_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_entry: str, copied_names: list[str], reason: str
) -> None:
    """A skipped ``agent/`` log is recorded and not replaced by the trial-root log; an unusable ``agent`` is."""
    trial_dir = tmp_path / "trial"
    trial_out = tmp_path / "collected"
    external = tmp_path / "external"
    for directory in (trial_dir, trial_out, external):
        directory.mkdir()
    (external / "codex.txt").write_text("external-agent-log-marker-must-not-be-copied", encoding="utf-8")
    (trial_dir / "codex.txt").write_text("from trial root", encoding="utf-8")
    agent_dir = trial_dir / "agent"
    if agent_entry == "directory-link":
        agent_dir.symlink_to(external, target_is_directory=True)
    elif agent_entry == "regular-file":
        agent_dir.write_text("not a directory", encoding="utf-8")
    else:
        agent_dir.mkdir()
        agent_log = agent_dir / "codex.txt"
        if agent_entry == "log-link":
            agent_log.symlink_to(external / "codex.txt")
        elif agent_entry == "dangling-log-link":
            agent_log.symlink_to(external / "missing.txt")
        elif agent_entry == "log-over-bound":
            monkeypatch.setenv("SKILLEVALUATOR_HARBOR_DIAGNOSTIC_ARTIFACT_MAX_BYTES", "32")
            agent_log.write_text("x" * 64, encoding="utf-8")
        elif agent_entry == "log-not-utf8":
            agent_log.write_bytes(b"\xff\xfe")
        elif agent_entry == "unsearchable-dir":
            agent_log.write_text("from agent", encoding="utf-8")
            agent_dir.chmod(0)

    try:
        if agent_entry == "unsearchable-dir":
            try:
                agent_log.lstat()
            except OSError:
                pass
            else:
                pytest.skip("directory permissions do not bind this user")
        copied = _copy_trial_artifacts(trial_dir, trial_out)
    finally:
        if agent_entry == "unsearchable-dir":
            agent_dir.chmod(0o700)

    assert copied == copied_names
    assert [p.name for p in trial_out.glob("codex.txt")] == copied_names
    if copied_names:
        assert (trial_out / "codex.txt").read_text(encoding="utf-8") == "from trial root"
    manifest = json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8"))
    skipped = manifest["skipped"]
    assert {record["reason"] for record in skipped} == {reason}
    assert ("agent" if copied_names else "codex.txt") in {record["name"] for record in skipped}
    assert "external-agent-log-marker" not in json.dumps(manifest)


def test_diagnostic_copy_rejects_symlinked_agent_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trial_dir = tmp_path / "trial"
    trial_out = tmp_path / "collected"
    external_agent_dir = tmp_path / "external-agent"
    trial_dir.mkdir()
    trial_out.mkdir()
    external_agent_dir.mkdir()
    external_marker = "external-agent-marker-must-not-be-copied"
    (external_agent_dir / "codex.txt").write_text(external_marker, encoding="utf-8")
    (trial_dir / "agent").symlink_to(external_agent_dir, target_is_directory=True)
    # Windows junctions/reparse points are not reliably reported by
    # Path.is_symlink(); force that observable shape while preserving lstat.
    monkeypatch.setattr(Path, "is_symlink", lambda _path: False)

    copied = _copy_trial_artifacts(trial_dir, trial_out)

    assert copied == []
    assert not (trial_out / "codex.txt").exists()
    assert (external_agent_dir / "codex.txt").read_text(encoding="utf-8") == external_marker
    manifest = json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["copied"] == []
    assert manifest["skipped"] == [{"name": "agent", "reason": "not_regular_directory"}]
    assert external_marker not in json.dumps(manifest)


@pytest.mark.parametrize("scored", (True, False), ids=("scored", "unscored"))
def test_collection_masks_exact_run_secret_values_in_persisted_trial_copies(tmp_path: Path, scored: bool) -> None:
    plain = "svc-live-aaaabbbbcccc-1111"  # no known key shape: only its exact value identifies it
    longer = plain + "-xxxxxxxx"  # a value that extends another: no tail of either may stay in a trajectory
    eight = "tok-4321"  # exactly the eight-character floor
    first, second = "ovl-aaaabbbb", "aabbbb-cccc1111"  # overlap on "aabbbb": one match, whichever is tried first
    quoted = 'pa"ss\\w\u00f6rd-pa"ss\\w\u00f6rd'  # JSON escapes its quote, backslash and non-ASCII letter
    short_values = {"true", "abc1234"}  # under the floor
    digits = "12345678678"  # all digits: in a JSON copy it is a number, which is no string and stays as it is
    placeholders = {"anything", "password"}  # placeholder keys for a local server: ordinary words in text

    def step(number: int, message: str) -> dict[str, Any]:
        return {"step_id": number, "source": "agent", "message": message}

    def collect(root: Path, secret_values: set[str]) -> dict[str, object]:
        for variant in ("with", "without"):
            job_dir = root / "jobs" / f"demo-opencode-{variant}"
            trial = job_dir / "case-001__attempt"
            (trial / "agent").mkdir(parents=True)
            # The log ends in the start of a value, which may still be completed, so it must be kept.
            (trial / "trial.log").write_text(
                f"start\ninvalid credential {plain}\nsaw {eight}\nenabled=true value abc1234\n"
                f"pid {digits}\ndid not find anything to do\nexport OPENAI_API_KEY=anything\n"
                f"overlap {first}-cccc1111 end\nsvc-l",
                encoding="utf-8",
            )
            # A JSON copy is masked after parsing, so a value is found however its file spells it (`\u002D` here).
            result = {"task_name": "case-001", "trial_name": trial.name, "note": f"{plain} {quoted} {longer}"}
            written = json.dumps({**result, "pid": int(digits)}).replace(plain, plain.replace("-", "\\u002D"))
            (trial / "result.json").write_text(written, encoding="utf-8")
            stream = {"type": "user", "message": {"content": f"echo {quoted} and {plain}"}}
            lines = [json.dumps(stream, ensure_ascii=ascii_only) for ascii_only in (True, False)]
            (trial / "agent" / "claude-code.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            # Each string is scanned alone: the start of a value that ends the step before is not completed.
            steps = [
                step(1, f"used {plain}, {eight}, {quoted} and {longer}, then {first}-cccc1111 svc-l"),
                step(2, f"ive-aaaabbbbcccc-1111 stays, {eight} goes"),
            ]
            trajectory = {"schema_version": "ATIF-v1.4", "session_id": "session-1", "steps": steps}
            trajectory["agent"] = {"name": "opencode", "version": "1"}
            (trial / "agent" / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
            if scored:
                reward = _default_reward("case-001", 0.4)
                reward["details"] = {"accuracy": {"reason": f"the agent printed {plain}"}}  # judge evidence
                reward["security_message"] = f"saw {plain}"  # any text a verifier writes, not only the known keys
                _write_reward(job_dir, trial.name, reward)
            _write_complete_job_result(job_dir, [trial.name])
        return collect_harbor_results(
            "demo",
            ["opencode"],
            root / "results",
            root / "jobs",
            expected_case_ids=["case-001"],
            expected_trials=1,
            secret_values=secret_values,
        )

    run_secrets = {plain, longer, eight, quoted, first, second}
    masked = collect(tmp_path / "masked", run_secrets | short_values | placeholders | {digits})
    control = collect(tmp_path / "control", short_values)  # nothing is long enough to mask

    forms = run_secrets | {json.dumps(s, ensure_ascii=a)[1:-1] for s in run_secrets for a in (True, False)}
    results = tmp_path / "masked" / "results"

    def holds(text: str) -> bool:
        return any(form in text for form in forms)

    for arm in ("with-skill", "without-skill"):
        trial_out = results / "opencode" / arm / "trials" / "case-001__attempt"
        for name in ("trial.log", "claude-code.txt", "trajectory.json"):
            assert "<redact" in (trial_out / name).read_text(encoding="utf-8"), (arm, name)
        log = (trial_out / "trial.log").read_text(encoding="utf-8")
        assert log.startswith("start\ninvalid credential ") and log.endswith(" end\nsvc-l")
        assert "enabled=true value abc1234" in log  # values under the floor are never masked
        # Placeholders stay words in text, while an assignment to a credential name is still masked by its shape.
        assert "did not find anything to do\nexport OPENAI_API_KEY=<redacted>\n" in log
        assert re.search(r"\npid \S*<redact\S*>\S*\n", log) and digits not in log
        copied = json.loads((trial_out / "result.json").read_text(encoding="utf-8"))
        assert copied["pid"] == int(digits) and "<redact" in copied["note"]
        steps = json.loads((trial_out / "trajectory.json").read_text(encoding="utf-8"))["steps"]
        message = steps[0]["message"]
        assert steps[1]["message"].startswith("ive-aaaabbbbcccc-1111 stays, ") and "<redact" in steps[1]["message"]
        assert message.startswith("used ") and " and " in message
        for text in (log, message):  # no tail of an extended value, no leftover of an overlapped one
            assert not {"xxxxxxxx", "ovl", "aaaa", "cccc", "1111"} & set(re.findall(r"[A-Za-z0-9]+", text)), text
    assert not [p.name for p in results.rglob("*") if p.is_file() and holds(p.read_text(encoding="utf-8"))]
    assert not holds(json.dumps(masked, default=str))  # nor in the returned results
    untouched = "nothing to mask in these ordinary words"
    assert _mask_exact_text(untouched, run_secrets) is untouched  # a text without a value is not scanned
    # A trajectory handed to the text copy as a plain artifact (a root one, copied by default) is masked as well.
    raw = tmp_path / "control" / "results" / "opencode" / "with-skill" / "trials" / "case-001__attempt"
    raw_trajectory = (raw / "trajectory.json").read_text(encoding="utf-8")
    plain_copy = _redacted_artifact_text(Path("trajectory.json"), raw_trajectory, run_secrets)
    assert plain_copy is not None and "<redact" in plain_copy and not holds(plain_copy)
    # Only the digests of rows whose published text changed should differ.
    left, right = masked["agents"]["opencode"], control["agents"]["opencode"]
    for arm in ("with_skill", "without_skill"):
        a, b = (agent["conditions"][arm].pop("reward_rows_digest") for agent in (left, right))
        assert (a != b) == scored
    assert {k: v for k, v in left.items() if k != "output_dir"} == {k: v for k, v in right.items() if k != "output_dir"}
    rewards = sorted(p.relative_to(results) for p in results.rglob("reward.json"))
    assert bool(rewards) == scored
    for reward in rewards:
        masked_reward = json.loads((results / reward).read_bytes())
        control_reward = json.loads((tmp_path / "control" / "results" / reward).read_bytes())
        for text, record in ((masked_reward, "<redact"), (control_reward, plain)):
            assert record in text["details"]["accuracy"].pop("reason") and record in text.pop("security_message")
        assert masked_reward == control_reward


def test_collection_masks_exact_run_secret_values_in_failure_text(tmp_path: Path) -> None:
    secret = "svc-live-aaaabbbbcccc-1111"  # no known key shape: only its exact value identifies it
    composite = "corp:sk-ddddddddeeee-2222:tail-222"  # holds a key shape, which alone would leave its two ends
    secrets, marker = {secret, composite}, "<redacted>"
    tmp_path = tmp_path / secret  # the value is in every path too: the real output_dir is not rewritten
    tmp_path.mkdir()

    def straddling(lead: str, cut: int = 600) -> str:
        """Return text that puts the first 12 characters of the value before offset ``cut`` after ``lead``."""
        return "." * (cut - 12 - len(lead)) + secret + "." * 20

    def long_text(lead: str, cut: int = 600) -> str:
        """Return text that holds both values early, and the first again across offset ``cut`` of ``lead`` plus it."""
        early = f"bad credential {secret} {composite} "
        return early + straddling(lead + early, cut)

    def exception(kind: str, message: str) -> dict[str, Any]:
        return {"exception_info": {"exception_type": kind, "exception_message": message}}

    def collect(name: str, trials: dict[str, dict[str, Any]], *, errored: int = 0, accounted: int = -1) -> Any:
        """Write both arms' jobs under ``name`` (per trial: result fields, files by path) and collect them."""
        for variant in ("with", "without"):
            job = tmp_path / f"{name}-jobs" / f"demo-opencode-{variant}"
            for case, spec in trials.items():
                trial = job / f"{case}__attempt"
                base = {"task_name": case, "trial_name": trial.name, "agent_info": {"model_name": f"model-{secret}"}}
                files = {"result.json": {**base, **spec.get("result", {})}, **spec.get("files", {})}
                for path, data in files.items():
                    (trial / path).parent.mkdir(parents=True, exist_ok=True)
                    (trial / path).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
                (trial / "agent").mkdir(exist_ok=True)
            _write_complete_job_result(job, [f"{case}__attempt" for case in trials])
            stats = json.loads((job / "result.json").read_text(encoding="utf-8"))
            stats["stats"]["n_errored_trials"] = errored
            stats["stats"]["evals"]["agent__model___harbor-tasks"]["n_trials"] = (
                len(trials) if accounted < 0 else accounted
            )
            (job / "result.json").write_text(json.dumps(stats), encoding="utf-8")
        jobs, results = tmp_path / f"{name}-jobs", tmp_path / f"{name}-results"
        cases = list(trials)
        return collect_harbor_results(
            "demo",
            ["opencode"],
            results,
            jobs,
            expected_case_ids=cases,
            expected_trials=len(cases),
            secret_values=secrets,
        )

    def arm_summary(name: str, arm: str) -> dict[str, Any]:
        return json.loads((tmp_path / f"{name}-results/opencode/{arm}/summary.json").read_text(encoding="utf-8"))

    def leaked(name: str, aggregate: dict[str, Any]) -> list[str]:
        """Name every file of the run ``name`` and the aggregate that keeps six or more characters of a value."""
        root = tmp_path / f"{name}-results"
        texts = {str(path): path.read_text(encoding="utf-8") for path in root.rglob("*") if path.is_file()}
        shown = json.loads(json.dumps(aggregate))
        for agent_results in shown["agents"].values():
            assert agent_results.pop("output_dir") == str(root / "opencode")  # the real path, which holds the value
        texts["aggregate"] = json.dumps(shown)
        return [file for file, text in texts.items() if any(value[:6] in text for value in secrets)]

    api_error = f"API Error: 401 {straddling('API Error: 401 ')}"
    numeric, rich = _failed_judge_artifacts("case-008", reason=f"judge saw {secret}")
    atif = {"schema_version": "ATIF-v1.4", "session_id": "session-1", "agent": {"name": "opencode", "version": "1"}}
    tokenless = {**atif, "steps": [{"step_id": 1, "source": "agent", "message": api_error}]}
    timeout = exception("AgentTimeoutError", straddling("AgentTimeoutError: "))
    exit_failure = exception("NonZeroAgentExitCodeError", "exit 1")
    nested = json.loads("[" * 3000 + json.dumps(f"leak {secret}") + "]" * 3000)  # far deeper than the collector walks
    judge_failure = {"entry_id": "case-003", "evaluation_status": "failed"}
    judge_failure["evaluation_errors"] = {"accuracy": long_text("", cut=498), f"tool {secret}": "no answer"}
    copied = {"task_id": f"id-{secret}", "started_at": f"at-{secret}"}  # fields copied from result.json
    copied["exception_info"] = {
        "exception_type": f"Type{secret}",
        "exception_message": "x",
        "occurred_at": copied["started_at"],
    }
    # One failure of each kind, every one holding the value across a length bound (600 or 512 characters).
    trials: dict[str, dict[str, Any]] = {
        "case-001": {
            "result": exception("RuntimeError", long_text("RuntimeError: ")),
            "files": {"exception.txt": "x\n"},
        },
        "case-002": {"files": {"exception.txt": f"x\nRuntimeError: {long_text('HarborTrialError: RuntimeError: ')}\n"}},
        "case-003": {
            "result": exception("RuntimeError", f"bad {secret}"),
            "files": {"verifier/skill_evaluator_reward.json": judge_failure},
        },
        "case-004": {"result": timeout},
        "case-005": {
            "result": exit_failure,
            "files": {"agent/opencode.txt": json.dumps({"type": "error", "message": api_error})},
        },
        "case-006": {"result": exit_failure, "files": {"agent/trajectory.json": tokenless}},
        "case-007": {"result": {"step_results": [{"step_name": f"step {secret}", **timeout}]}},
        # A failed judge beside a numeric reward and no exception: the collector reads it as an invalid reward.
        "case-008": {"files": {"verifier/reward.json": numeric, "verifier/skill_evaluator_reward.json": rich}},
        "case-009": {"result": copied},  # the value in the fields that failure.json copies besides the message
        "case-010": {"result": {**copied, "task_id": nested}},  # one of them too deeply nested to walk
        "case-deep": {
            "files": {"verifier/reward.json": {**_default_reward("case-deep", 0.5), "details": {"x": nested}}}
        },
    }
    errored = len(trials) - 2  # every trial but case-008 and the one that is scored
    # A value that straddles the 512-character bound of the judge's error text, at two offsets near it, must not
    # leave its start behind, whichever way the collector reads the judge: from a reward file, from the rewards
    # in Harbor's result.json (plain, per step, or as a root aggregate), from a sidecar next to a scored reward,
    # or in a scored reward itself.
    rewards = {"security": 1.0, "skill_execution": 1.0, "skill_efficiency": 1.0, "overall": 0.0}
    step = {"step_name": "one", "verifier_result": {"rewards": rewards}}
    routes = {"file": {}, "plain": {"verifier_result": {"rewards": rewards}}, "steps": {"step_results": [step]}}
    routes |= {"aggregate": {"step_results": [step], "verifier_result": {"rewards": rewards}}, "ok": {}}
    for at in (473, 492):
        text = "." * at + secret + "." * 30
        for route, result in routes.items():
            numeric, rich = _failed_judge_artifacts(f"case-{route}{at}", reason=text)
            rich["evaluation_errors"][f"tool {secret}"] = "no answer"  # a metric name that holds the value
            rich["evaluation_status"] = "ok" if route == "ok" else "failed"  # "ok": a sidecar that did not fail
            files = {"verifier/skill_evaluator_reward.json": rich}
            if route in ("file", "ok"):  # next to a numeric reward file; the other routes read Harbor's result.json
                files["verifier/reward.json"] = numeric
            trials[f"case-{route}{at}"] = {"result": result, "files": files}
        scored = {**_default_reward(f"case-scored{at}", 0.5), "evaluation_errors": {"accuracy": text}}
        scored["evaluation_errors"][f"tool {secret}"] = "no answer"
        trials[f"case-scored{at}"] = {"files": {"verifier/reward.json": scored}}
    collected = collect("main", trials, errored=errored)

    for arm in ("with-skill", "without-skill"):
        trials_dir = tmp_path / "main-results" / "opencode" / arm / "trials"
        failure = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in trials_dir.glob("*/failure.json")}
        for case, error_type in (
            ("case-001", "RuntimeError"),
            ("case-002", "HarborTrialError"),
            ("case-003", "RuntimeError"),
        ):
            error = failure[f"{case}__attempt"]["error"]
            assert error["type"] == error_type and marker in error["message"]
            assert error["message"].startswith(("bad ", "RuntimeError: bad "))
        assert (
            failure["case-001__attempt"]["model"].startswith("model-")
            and marker in failure["case-001__attempt"]["model"]
        )
        # The failed judge sidecar is masked in failure.json and in the diagnostic reward.json.
        assert marker in failure["case-003__attempt"]["evaluation_errors"]["accuracy"]
        assert marker in (trials_dir / "case-003__attempt" / "reward.json").read_text(encoding="utf-8")
        planted = failure["case-009__attempt"]  # the whole record is masked, not only the model and the message
        assert all(marker in v for v in (planted["task_id"], planted["started_at"], planted["error"]["occurred_at"]))
        # The record of the nested field is cut down to its shallow fields, with the type masked as well.
        cut = failure["case-010__attempt"]
        assert cut["diagnostic_truncated"] and "task_id" not in cut and cut["error"]["type"].startswith("Type")
        assert marker in cut["error"]["type"]
    # Each failure stays reported, with the value masked in the aggregate the run publishes next to the files.
    errors = collected["agents"]["opencode"]["execution_errors"]
    for case, prefix in (
        ("case-001", "Unscoreable reward in case-001__attempt: RuntimeError: bad credential "),
        ("case-004", "Agent runtime failed in case-004__attempt: AgentTimeoutError: "),
        ("case-005", "Agent runtime failed in case-005__attempt: API Error: 401 "),
        ("case-006", "Agent runtime failed in case-006__attempt: API Error: 401 "),
        ("case-007", "Agent runtime failed in case-007__attempt: AgentTimeoutError: "),
        ("case-008", "Unscoreable reward in case-008__attempt: Required judge evaluation failed: accuracy: judge saw "),
    ):
        assert any(error.startswith(prefix) and marker in error for error in errors), case
    # Neither value nor any prefix of six or more characters of it is kept in a file or in the aggregate.
    assert leaked("main", collected) == []

    # A security finding that quotes the value is repeated by the verdict in summary.json and in the returned
    # results, whether it comes from the reward file or from the sidecar next to a numeric reward file.
    flagged = {"security": 0.0, "details": {"security": {"reason": f"leaked {secret}"}}}
    full = {**_default_reward("case-002", 0.9), **flagged}
    flagged_run = collect(
        "flagged",
        {
            "case-001": {"files": {"verifier/reward.json": {**_default_reward("case-001", 0.9), **flagged}}},
            "case-002": {
                "files": {
                    "verifier/reward.json": {k: full[k] for k in rewards},
                    "verifier/skill_evaluator_reward.json": full,
                }
            },
        },
    )
    cases = flagged_run["agents"]["opencode"]["pass_at_k"]["with_skill"]["cases"]
    messages = [a["security_message"] for case in cases.values() for a in case["attempts"]]
    assert len(messages) == 2 and all(marker in message for message in messages)
    assert leaked("flagged", flagged_run) == []

    # A job whose statistics do not account for its trial names the trial's recorded exception, cut at 600
    # characters after the trial's label: the value crosses that cut, not the cut of the exception text itself.
    recorded = "." * (600 - 12 - len("trial case-001__attempt recorded RuntimeError: ")) + secret + "." * 20
    mismatched = collect("recorded", {"case-001": {"result": exception("RuntimeError", recorded)}}, accounted=0)
    for arm in ("with-skill", "without-skill"):
        job_failure = arm_summary("recorded", arm)["job_failure"]
        assert job_failure.startswith("Harbor evaluation statistics account for 0/1 completed trials; trial ")
        assert " recorded RuntimeError: " in job_failure and marker in job_failure
    assert leaked("recorded", mismatched) == []

    # A run whose jobs never started reports the launch error in each arm's summary, also when it is long.
    (tmp_path / "launch-jobs").mkdir()
    launch_errors = [
        f"opencode {arm}-skill Harbor run failed: bad credential {straddling('bad credential ', cut=4082)}"
        for arm in ("with", "without")
    ]
    launched = collect_harbor_results(
        "demo",
        ["opencode"],
        tmp_path / "launch-results",
        tmp_path / "launch-jobs",
        expected_case_ids=["case-001"],
        launch_errors=launch_errors,
        secret_values=secrets,
    )
    for arm in ("with-skill", "without-skill"):
        assert marker in arm_summary("launch", arm)["job_failure"]
    assert leaked("launch", launched) == []


@pytest.mark.parametrize("name", ("config.json", "result.json"))
def test_json_copy_masks_a_run_value_that_is_an_object_key(name: str) -> None:
    first, second = "svc-live-aaaabbbbcccc-1111", "ovl-aaaabbbbcccc-2222"  # no known key shape
    values = {first, second}
    marker = _mask_exact_text(first, values)
    document = {
        "task_name": "case-001",
        first: "top level",
        f"header {second} tail": ["x", {"deeper": {second: 2, "other": {first: [1, {f"x{first}": None}]}}}],
        "agent": {"env": {first: "on"}, "version": "1.2"},
        "note": f"text holding {first}",
    }

    copy = _redacted_artifact_text(Path(name), json.dumps(document), values)

    assert copy is not None
    assert not any(value in copy for value in values)
    # The copy is valid JSON that keeps every entry in its place, with the key masked wherever it holds a value;
    # the keys that hold none, and every other value, are as written.
    expected = {
        "task_name": "case-001",
        marker: "top level",
        f"header {marker} tail": ["x", {"deeper": {marker: 2, "other": {marker: [1, {f"x{marker}": None}]}}}],
        "agent": {"env": {marker: "on"}, "version": "1.2"},
        "note": f"text holding {marker}",
    }
    assert json.loads(copy) == expected
    assert list(json.loads(copy)) == list(expected)
    # A value that is a key survives only where nothing masks keys, so a caller that does not ask keeps them.
    assert _mask_exact_values({first: [first, {first: first}]}, values) == {first: [marker, {first: marker}]}
    assert _mask_exact_values({first: [first, {first: first}]}, values, keys=True) == {
        marker: [marker, {marker: marker}]
    }


def test_json_copy_keeps_every_entry_when_masked_keys_collide() -> None:
    first, second = "svc-live-aaaabbbbcccc-1111", "ovl-aaaabbbbcccc-2222"  # no known key shape
    values = {first, second}
    marker = _mask_exact_text(first, values)
    # Two values, and the same prefix before each, mask to one key. Keys that already read as the marker, or as
    # the marker with a number after it, are not values and keep their names.
    document = {first: 1, second: 2, marker: 3, f"{marker}#2": 4, f"a {first}": 5, f"a {second}": 6, "plain": 7}

    copy = _redacted_artifact_text(Path("result.json"), json.dumps(document), values)

    assert copy is not None
    expected = {
        f"{marker}#3": 1,
        f"{marker}#4": 2,
        marker: 3,
        f"{marker}#2": 4,
        f"a {marker}": 5,
        f"a {marker}#2": 6,
        "plain": 7,
    }
    assert json.loads(copy) == expected and list(json.loads(copy)) == list(expected)
    assert _redacted_artifact_text(Path("result.json"), json.dumps(document), values) == copy  # the same every time
    assert sorted(json.loads(copy).values()) == list(range(1, 8))  # no entry is lost


def test_collection_masks_a_run_value_that_is_a_key_in_the_trial_json_copies(tmp_path: Path) -> None:
    secret = "svc-live-aaaabbbbcccc-1111"  # no known key shape: only its exact value identifies it
    marker = _mask_exact_text(secret, {secret})
    for variant in ("with", "without"):
        job_dir = tmp_path / "jobs" / f"demo-opencode-{variant}"
        trial = job_dir / "case-001__attempt"
        (trial / "agent").mkdir(parents=True)
        result = {"task_name": "case-001", "trial_name": trial.name, "env": {secret: "set"}, "retries": {"n": 1}}
        (trial / "result.json").write_text(json.dumps(result), encoding="utf-8")
        config = {"agent": {"name": "opencode", "env": {secret: "x", "MODE": "fast"}}}
        (trial / "config.json").write_text(json.dumps(config), encoding="utf-8")
        trajectory = {"schema_version": "ATIF-v1.4", "session_id": "session-1"}
        trajectory["agent"] = {"name": "opencode", "version": "1", "extra": {secret: "dropped", "kept": "stays"}}
        trajectory["steps"] = [{"step_id": 1, "source": "agent", "message": "done"}]
        (trial / "agent" / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
        _write_reward(job_dir, trial.name, _default_reward("case-001", 0.5))
        _write_complete_job_result(job_dir, [trial.name])

    collect_harbor_results(
        "demo",
        ["opencode"],
        tmp_path / "results",
        tmp_path / "jobs",
        expected_case_ids=["case-001"],
        expected_trials=1,
        secret_values={secret},
    )

    for arm in ("with-skill", "without-skill"):
        trial_out = tmp_path / "results" / "opencode" / arm / "trials" / "case-001__attempt"
        copied = {
            name: json.loads((trial_out / name).read_text(encoding="utf-8"))
            for name in ("result.json", "config.json", "trajectory.json", "reward.json")
        }
        assert copied["result.json"]["env"] == {marker: "set"} and copied["result.json"]["retries"] == {"n": 1}
        assert copied["config.json"] == {"agent": {"name": "opencode", "env": {marker: "x", "MODE": "fast"}}}
        # A trajectory drops an entry whose key is a value instead of renaming it, and keeps the others.
        assert copied["trajectory.json"]["agent"]["extra"] == {"kept": "stays"}
        assert "details" in copied["reward.json"] and "overall" in copied["reward.json"]
    assert not [
        path.name for path in (tmp_path / "results").rglob("*.json") if secret in path.read_text(encoding="utf-8")
    ]


def test_diagnostic_copy_preserves_bounded_redacted_regular_file(tmp_path: Path) -> None:
    source = tmp_path / "trial.log"
    destination = tmp_path / "out" / "trial.log"
    secret = "sk-diagnosticcopysecret123"
    source.write_text(f"Authorization: Bearer {secret}\nordinary output\n", encoding="utf-8")

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is True
    assert record == {"name": "trial.log", "size_bytes": source.stat().st_size}
    copied = destination.read_text(encoding="utf-8")
    assert "ordinary output" in copied
    assert secret not in copied
    assert "<redacted>" in copied


@pytest.mark.parametrize(
    "payload",
    (
        "[" * 2_000 + "0" + "]" * 2_000,
        '{"value":' + "9" * 10_000 + "}",
        '{"api_key":"SUPERSECRET12345", broken',
    ),
    ids=("deep", "huge-integer", "malformed-secret"),
)
def test_diagnostic_copy_rejects_invalid_json_without_crashing(tmp_path: Path, payload: str) -> None:
    source = tmp_path / "result.json"
    destination = tmp_path / "out" / "result.json"
    source.write_text(payload, encoding="utf-8")

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is False
    assert record == {"name": "result.json", "reason": "invalid_json", "size_bytes": len(payload)}
    assert not destination.exists()
    assert "SUPERSECRET12345" not in json.dumps(record)


def test_diagnostic_copy_does_not_pretty_print_amplify_nested_json(tmp_path: Path) -> None:
    source = tmp_path / "result.json"
    destination = tmp_path / "out" / "result.json"
    source.write_text("[" * 200 + "0" + "]" * 200, encoding="utf-8")

    ok, _record = _write_redacted_text_copy(source, destination)

    assert ok is True
    assert destination.stat().st_size <= source.stat().st_size


def test_diagnostic_copy_rejects_hard_linked_artifact(tmp_path: Path) -> None:
    outside = tmp_path / "outside.log"
    source = tmp_path / "trial.log"
    destination = tmp_path / "out" / "trial.log"
    outside.write_text("outside-marker", encoding="utf-8")
    os.link(outside, source)

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is False
    assert not destination.exists()
    assert record == {"name": "trial.log", "reason": "not_regular_file"}


@pytest.mark.parametrize("destination_kind", ["symlink", "hardlink"])
def test_diagnostic_copy_never_follows_or_replaces_unsafe_destination(
    tmp_path: Path,
    destination_kind: str,
) -> None:
    source = tmp_path / "trial.log"
    destination = tmp_path / "out" / "trial.log"
    external = tmp_path / "external.log"
    source.write_text("safe-source", encoding="utf-8")
    external.write_text("outside-sentinel", encoding="utf-8")
    destination.parent.mkdir()
    if destination_kind == "symlink":
        destination.symlink_to(external)
    else:
        os.link(external, destination)

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is False
    assert record == {"name": "trial.log", "reason": "write_failed", "size_bytes": 11}
    assert external.read_text(encoding="utf-8") == "outside-sentinel"


@pytest.mark.parametrize(("size_bytes", "expected_ok"), [(4, True), (5, False)], ids=("exact", "beyond"))
def test_diagnostic_copy_honors_lower_configured_byte_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size_bytes: int,
    expected_ok: bool,
) -> None:
    source = tmp_path / "trial.log"
    destination = tmp_path / "out" / "trial.log"
    source.write_text("x" * size_bytes, encoding="utf-8")
    monkeypatch.setenv("SKILLEVALUATOR_HARBOR_DIAGNOSTIC_ARTIFACT_MAX_BYTES", "4")

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is expected_ok
    if expected_ok:
        assert destination.read_text(encoding="utf-8") == "x" * size_bytes
        assert record == {"name": "trial.log", "size_bytes": size_bytes}
    else:
        assert not destination.exists()
        assert record == {
            "name": "trial.log",
            "reason": "exceeds_max_bytes",
            "size_bytes": size_bytes,
            "max_bytes": 4,
        }


def test_diagnostic_copy_zero_bound_rejects_nonempty_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "trial.log"
    destination = tmp_path / "out" / "trial.log"
    source.write_text("x", encoding="utf-8")
    monkeypatch.setenv("SKILLEVALUATOR_HARBOR_DIAGNOSTIC_ARTIFACT_MAX_BYTES", "0")

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is False
    assert not destination.exists()
    assert record == {
        "name": "trial.log",
        "reason": "exceeds_max_bytes",
        "size_bytes": 1,
        "max_bytes": 0,
    }


def test_diagnostic_copy_clamps_extreme_configured_byte_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "trial.log"
    destination = tmp_path / "out" / "trial.log"
    source.write_text("ok", encoding="utf-8")
    monkeypatch.setenv("SKILLEVALUATOR_HARBOR_DIAGNOSTIC_ARTIFACT_MAX_BYTES", "1" + "0" * 100)

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is True
    assert record == {"name": "trial.log", "size_bytes": 2}
    assert destination.read_text(encoding="utf-8") == "ok"
    assert collector_module._diagnostic_artifact_max_bytes() == collector_module.DIAGNOSTIC_ARTIFACT_HARD_MAX_BYTES


def test_diagnostic_copy_allows_moderate_configured_bound_above_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "trial.log"
    destination = tmp_path / "out" / "trial.log"
    size_bytes = collector_module.DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES + 1
    configured_max = size_bytes + 1024
    source.write_bytes(b"x" * size_bytes)
    monkeypatch.setenv("SKILLEVALUATOR_HARBOR_DIAGNOSTIC_ARTIFACT_MAX_BYTES", str(configured_max))

    ok, record = _write_redacted_text_copy(source, destination)

    assert ok is True
    assert collector_module._diagnostic_artifact_max_bytes() == configured_max
    assert record == {"name": "trial.log", "size_bytes": size_bytes}
    assert destination.stat().st_size == size_bytes


def test_successful_collection_does_not_materialize_job_result_as_a_trial(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = "case-001__attempt"
    _write_reward(job_dir, trial_name, _default_reward("case-001", 0.8))
    _write_complete_job_result(job_dir, [trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    trials_dir = tmp_path / "results" / "opencode" / "with-skill" / "trials"
    assert {path.name for path in trials_dir.iterdir()} == {trial_name}


def _create_windows_junction(link: Path, target: Path) -> None:
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows junction semantics")
def test_diagnostic_copy_rejects_native_windows_trial_root_junction(tmp_path: Path) -> None:
    external_trial = tmp_path / "external-trial"
    external_trial.mkdir()
    marker = "external-windows-trial-marker"
    (external_trial / "trial.log").write_text(marker, encoding="utf-8")
    trial_junction = tmp_path / "trial-junction"
    _create_windows_junction(trial_junction, external_trial)
    trial_out = tmp_path / "collected"
    trial_out.mkdir()

    copied = _copy_trial_artifacts(trial_junction, trial_out)

    assert copied == []
    assert not (trial_out / "trial.log").exists()
    assert marker not in json.dumps(json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8")))


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows junction semantics")
def test_diagnostic_copy_rejects_native_windows_agent_junction(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    external_agent = tmp_path / "external-agent"
    external_agent.mkdir()
    marker = "external-windows-agent-marker"
    (external_agent / "codex.txt").write_text(marker, encoding="utf-8")
    _create_windows_junction(trial_dir / "agent", external_agent)
    trial_out = tmp_path / "collected"
    trial_out.mkdir()

    copied = _copy_trial_artifacts(trial_dir, trial_out)

    assert copied == []
    assert not (trial_out / "codex.txt").exists()
    assert marker not in json.dumps(json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8")))


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows junction semantics")
def test_diagnostic_copy_rejects_native_windows_destination_parent_junction(tmp_path: Path) -> None:
    source = tmp_path / "trial.log"
    source.write_text("safe-source", encoding="utf-8")
    external_output = tmp_path / "external-output"
    external_output.mkdir()
    output_junction = tmp_path / "output-junction"
    _create_windows_junction(output_junction, external_output)

    ok, record = _write_redacted_text_copy(source, output_junction / "trial.log")

    assert ok is False
    assert record == {"name": "trial.log", "reason": "write_failed", "size_bytes": 11}
    assert not (external_output / "trial.log").exists()


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows junction semantics")
def test_judge_sidecar_scan_rejects_native_windows_verifier_junction(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    external_verifier = tmp_path / "external-verifier"
    external_verifier.mkdir()
    marker = "external-windows-sidecar-marker"
    (external_verifier / "skill_evaluator_reward.json").write_text(
        json.dumps({"evaluation_status": "failed", "evaluation_errors": {"accuracy": marker}}),
        encoding="utf-8",
    )
    _create_windows_junction(trial_dir / "verifier", external_verifier)

    diagnostic = collector_module._failed_judge_diagnostic(trial_dir)

    assert diagnostic is not None
    assert diagnostic["evaluation_status"] == "failed"
    assert "symlink" in json.dumps(diagnostic).casefold()
    assert marker not in json.dumps(diagnostic)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO paths are not available on this platform")
def test_diagnostic_copy_rejects_fifo_without_blocking_and_records_manifest(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_out = tmp_path / "collected"
    trial_dir.mkdir()
    trial_out.mkdir()
    os.mkfifo(trial_dir / "trial.log")
    script = (
        "from pathlib import Path; "
        "from skillevaluator.tier3.harbor.collector import _copy_trial_artifacts; "
        f"assert _copy_trial_artifacts(Path({str(trial_dir)!r}), Path({str(trial_out)!r})) == []"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=FIFO_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert completed.returncode == 0, completed.stderr
    assert not (trial_out / "trial.log").exists()
    manifest = json.loads((trial_out / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["copied"] == []
    assert manifest["skipped"][0]["name"] == "trial.log"
    assert "regular" in manifest["skipped"][0]["reason"]


def test_harbor_trial_name_cannot_escape_results_directory(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    physical_trial_name = "case-001__attempt"
    trial_dir = job_dir / physical_trial_name
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "../../../../escaped",
                "task_name": "case-001",
                "verifier_result": {"rewards": _default_reward("case-001", 0.8)},
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [physical_trial_name])

    result = _collect(tmp_path, skip_baseline=True, case_ids=["case-001"])

    assert result["execution_status"] == "succeeded"
    assert not (tmp_path / "escaped" / "reward.json").exists()
    persisted = tmp_path / "results" / "opencode" / "with-skill" / "trials" / physical_trial_name / "reward.json"
    assert persisted.exists()


@pytest.mark.parametrize(
    ("artifact", "agents"),
    (("attempt_policy.json", ["opencode"]), ("comparison.json", ["opencode", "claude-code"])),
)
def test_root_generated_artifact_write_unlinks_symlink_without_following(
    tmp_path: Path,
    artifact: str,
    agents: list[str],
) -> None:
    for agent in agents:
        job_dir = tmp_path / "jobs" / f"demo-{agent}-with"
        _write_reward(job_dir, "case-001__attempt", _default_reward("case-001", 0.8))
        _write_complete_job_result(job_dir, ["case-001__attempt"])
    results_dir = tmp_path / "results"
    outside = tmp_path / "outside"
    results_dir.mkdir()
    outside.mkdir()
    sentinel = outside / artifact
    sentinel.write_text("outside sentinel", encoding="utf-8")
    generated = results_dir / artifact
    generated.symlink_to(sentinel)

    collect_harbor_results(
        skill_name="demo",
        agents=agents,
        output_dir=results_dir,
        jobs_dir=tmp_path / "jobs",
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert sentinel.read_text(encoding="utf-8") == "outside sentinel"
    assert generated.is_file()
    assert not generated.is_symlink()


@pytest.mark.parametrize(
    ("artifact", "agents"),
    (("attempt_policy.json", ["opencode"]), ("comparison.json", ["opencode", "claude-code"])),
)
def test_root_generated_artifact_write_rejects_hard_link_replacement_after_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
    agents: list[str],
) -> None:
    for agent in agents:
        job_dir = tmp_path / "jobs" / f"demo-{agent}-with"
        _write_reward(job_dir, "case-001__attempt", _default_reward("case-001", 0.8))
        _write_complete_job_result(job_dir, ["case-001__attempt"])
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    sentinel = tmp_path / f"outside-{artifact}"
    sentinel.write_text("outside sentinel", encoding="utf-8")
    generated = results_dir / artifact
    original_prepare = collector_module._prepare_generated_outputs

    def prepare_then_replace(output_root: Path, selected_agents: list[str]) -> None:
        original_prepare(output_root, selected_agents)
        os.link(sentinel, generated)

    monkeypatch.setattr(collector_module, "_prepare_generated_outputs", prepare_then_replace)

    with pytest.raises(ValueError, match="single-link regular file"):
        collect_harbor_results(
            skill_name="demo",
            agents=agents,
            output_dir=results_dir,
            jobs_dir=tmp_path / "jobs",
            skip_baseline=True,
            expected_cases=1,
            expected_case_ids=["case-001"],
            expected_trials=1,
        )

    assert sentinel.read_text(encoding="utf-8") == "outside sentinel"
    assert generated.samefile(sentinel)
    assert generated.stat().st_nlink == 2
    assert not list(results_dir.glob(f".{artifact}.*.tmp"))


def test_findings_skip_failed_single_agent_even_when_stale_rewards_exist(tmp_path: Path, capsys) -> None:
    trial_dir = tmp_path / "opencode" / "with-skill" / "trials" / "case-001__attempt"
    trial_dir.mkdir(parents=True)
    (trial_dir / "reward.json").write_text(json.dumps(_default_reward("case-001", 0.1)), encoding="utf-8")
    stale_findings = tmp_path / "opencode" / "findings.json"
    stale_findings.write_text('{"stale": true}', encoding="utf-8")

    rendered = report.display_findings_report(
        {
            "agents": {
                "opencode": {
                    "execution_status": "failed",
                    "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.1),
                    "conditions": {"with_skill": {"execution_status": "failed"}},
                }
            }
        },
        "demo",
        ["opencode"],
        tmp_path,
    )

    assert rendered == set()
    assert capsys.readouterr().out == ""
    assert not stale_findings.exists()


def test_findings_keep_succeeded_with_skill_when_only_baseline_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "opencode"
    condition_dir = agent_dir / "with-skill"
    trial_dir = condition_dir / "trials" / "case-001__attempt"
    trial_dir.mkdir(parents=True)
    score = 0.1
    (condition_dir / "summary.json").write_text(
        json.dumps(
            {
                "agent": "opencode",
                "scores": dict.fromkeys(DEFAULT_METRICS, score),
                "metrics": list(DEFAULT_METRICS),
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "reward.json").write_text(json.dumps(_default_reward("case-001", score)), encoding="utf-8")
    monkeypatch.setattr(report, "_generate_suggestions_structured", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(report, "_passing_skill_suggestions", lambda *_args, **_kwargs: [])

    rendered = report.display_findings_report(
        {
            "agents": {
                "opencode": {
                    "execution_status": "failed",
                    "with_skill": dict.fromkeys(DEFAULT_METRICS, score),
                    "conditions": {
                        "with_skill": {"execution_status": "succeeded"},
                        "without_skill": {"execution_status": "failed"},
                    },
                }
            }
        },
        "demo",
        ["opencode"],
        tmp_path,
    )

    assert rendered
    assert (agent_dir / "findings.json").exists()


def test_findings_do_not_follow_external_reward_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_dir = tmp_path / "opencode"
    condition_dir = agent_dir / "with-skill"
    trial_dir = condition_dir / "trials" / "case-001__attempt"
    trial_dir.mkdir(parents=True)
    score = 0.1
    (condition_dir / "summary.json").write_text(
        json.dumps(
            {
                "agent": "opencode",
                "scores": dict.fromkeys(DEFAULT_METRICS, score),
                "metrics": list(DEFAULT_METRICS),
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
            }
        ),
        encoding="utf-8",
    )
    external_marker = "outside-reward-must-not-reach-suggestion-model"
    outside_reward = tmp_path / "outside-reward.json"
    payload = _default_reward("case-001", score)
    payload["details"]["goal_accuracy"]["reason"] = external_marker
    outside_reward.write_text(json.dumps(payload), encoding="utf-8")
    (trial_dir / "reward.json").symlink_to(outside_reward)
    suggestion_called = False

    def capture_suggestions(*_args, **_kwargs):
        nonlocal suggestion_called
        suggestion_called = True
        return []

    monkeypatch.setattr(report, "_generate_suggestions_structured", capture_suggestions)
    monkeypatch.setattr(report, "_passing_skill_suggestions", lambda *_args, **_kwargs: [])

    rendered = report.display_findings_report(
        {
            "agents": {
                "opencode": {
                    "execution_status": "succeeded",
                    "with_skill": dict.fromkeys(DEFAULT_METRICS, score),
                    "conditions": {"with_skill": {"execution_status": "succeeded"}},
                }
            }
        },
        "demo",
        ["opencode"],
        tmp_path,
    )

    assert rendered == set()
    assert suggestion_called is False
    assert not (agent_dir / "findings.json").exists()


@pytest.mark.parametrize(
    ("agent_specs", "expected_best"),
    [
        ([("standard", "standard", 0.8), ("custom", "custom", 0.9)], "custom"),
        ([("custom-low", "custom", 0.6), ("custom-high", "custom", 0.9)], "custom-high"),
    ],
    ids=("standard-and-custom", "custom-only"),
)
def test_findings_multi_agent_ranks_persisted_condition_overall_across_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_specs: list[tuple[str, str, float]],
    expected_best: str,
) -> None:
    agents: dict[str, dict[str, object]] = {}
    for agent, contract, score in agent_specs:
        condition_dir = tmp_path / agent / "with-skill"
        trial_dir = condition_dir / "trials" / "case-001__attempt"
        trial_dir.mkdir(parents=True)
        if contract == "standard":
            scores = dict.fromkeys(DEFAULT_METRICS, score)
            custom_scores: dict[str, float] = {}
            metrics = list(DEFAULT_METRICS)
            reward: dict[str, object] = _default_reward("case-001", score)
        else:
            scores = {}
            custom_scores = {"domain_quality": score}
            metrics = []
            reward = {
                "entry_id": "case-001",
                "metric_set": CUSTOM_ONLY_METRIC_SET,
                "overall": score,
                "custom_metrics": {"domain_quality": score},
                "custom_details": {"domain_quality": {"reason": "contract-grounded evidence"}},
            }
        (condition_dir / "summary.json").write_text(
            json.dumps(
                {
                    "agent": agent,
                    "scores": scores,
                    "custom_scores": custom_scores,
                    "overall_score": score,
                    "metrics": metrics,
                    "execution_status": "succeeded",
                    "execution_errors": [],
                    "expected_attempts": 1,
                    "scored_attempts": 1,
                    "num_trials": 1,
                    "num_reward_rows": 1,
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "reward.json").write_text(json.dumps(reward), encoding="utf-8")
        agents[agent] = {
            "execution_status": "succeeded",
            "with_skill": scores,
            "custom_with_skill": custom_scores,
            "conditions": {"with_skill": {"execution_status": "succeeded"}},
        }

    monkeypatch.setattr(report, "_generate_suggestions_structured", lambda *_args, **_kwargs: [])

    rendered = report.display_findings_report(
        {"agents": agents},
        "demo",
        [agent for agent, _contract, _score in agent_specs],
        tmp_path,
    )

    assert rendered
    for agent, _contract, _score in agent_specs:
        artifact = json.loads((tmp_path / agent / "findings.json").read_text(encoding="utf-8"))
        expected_mode = "passing_next_steps" if agent == expected_best else "not_generated"
        assert artifact["suggestion_mode"] == expected_mode


def test_findings_multi_agent_selects_and_writes_only_successful_agent(tmp_path: Path, monkeypatch) -> None:
    for agent, score in (("failed", 1.0), ("succeeded", 0.8)):
        condition_dir = tmp_path / agent / "with-skill"
        trial_dir = condition_dir / "trials" / "case-001__attempt"
        trial_dir.mkdir(parents=True)
        status = "failed" if agent == "failed" else "succeeded"
        (condition_dir / "summary.json").write_text(
            json.dumps(
                {
                    "agent": agent,
                    "scores": dict.fromkeys(DEFAULT_METRICS, score),
                    "metrics": list(DEFAULT_METRICS),
                    "execution_status": status,
                    "execution_errors": ["agent failed"] if status == "failed" else [],
                    "expected_attempts": 1,
                    "scored_attempts": 0 if status == "failed" else 1,
                }
            ),
            encoding="utf-8",
        )
        (trial_dir / "reward.json").write_text(json.dumps(_default_reward("case-001", score)), encoding="utf-8")
    monkeypatch.setattr(report, "_generate_suggestions_structured", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(report, "_passing_skill_suggestions", lambda *_args, **_kwargs: [])

    rendered = report.display_findings_report(
        {
            "agents": {
                "failed": {
                    "execution_status": "failed",
                    "with_skill": dict.fromkeys(DEFAULT_METRICS, 1.0),
                    "conditions": {"with_skill": {"execution_status": "failed"}},
                },
                "succeeded": {
                    "execution_status": "succeeded",
                    "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.8),
                    "conditions": {"with_skill": {"execution_status": "succeeded"}},
                },
            }
        },
        "demo",
        ["failed", "succeeded"],
        tmp_path,
    )

    assert rendered
    assert not (tmp_path / "failed" / "findings.json").exists()
    assert (tmp_path / "succeeded" / "findings.json").exists()
