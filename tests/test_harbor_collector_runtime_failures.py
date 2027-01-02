# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for Harbor agent-runtime failure classification."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import pytest

from skillevaluator.evaluation.tier3_report import build_agent_eval_payload, render_agent_eval_html_report
from skillevaluator.models import ValidationResult
from skillevaluator.reporting.base import assess_publication
from skillevaluator.reporting.summary_copy import pass_at_k_summary
from skillevaluator.reporting.tier3_scope import completed_agent_result
from skillevaluator.tier3.case_summary import verdict
from skillevaluator.tier3.harbor import collector as collector_module
from skillevaluator.tier3.harbor import report_data
from skillevaluator.tier3.harbor.collector import (
    _agent_runtime_failure_reason,
    collect_harbor_results,
)
from skillevaluator.tier3.harbor.metrics import DEFAULT_METRIC_SET, DEFAULT_METRICS
from skillevaluator.tier3.result_display import render_result
from skillevaluator.tier3.results_location import _legacy_pass_at_k_is_complete

_HARBOR_022_AGENT_RUNTIME_EXCEPTION_TYPES = (
    "AgentAuthenticationError",
    "ApiConnectionClosedError",
    "ApiInternalServerError",
    "ApiOverloadedError",
    "ApiProviderResourceNotFoundError",
    "ApiRateLimitError",
    "ApiResponseStalledError",
    "ApiUsageLimitError",
    "ContextWindowExceededError",
    "ModelNotFoundError",
    "NetworkConnectionError",
    "OutputTokenExceededError",
    "UnknownApiError",
)


def _expected_typed_runtime_reason(exception_type: str, message: str) -> str:
    if exception_type == "OutputTokenExceededError":
        return "OutputTokenExceededError:<redacted>"
    return f"{exception_type}: {message}"


def _write_actual_harbor_022_result(
    job_dir: Path,
    *,
    reward: float = 1.0,
    case_id: str = "case-001",
    verifier_mode: Literal["present", "null", "missing"] = "present",
    exception_type: str | None = None,
    step_rewards: tuple[float, ...] | None = None,
    step_exception_type: str | None = None,
) -> str:
    """Persist a real Harbor JobResult and its TrialResult artifact."""
    from harbor.models.job.result import JobResult, JobStats
    from harbor.models.trial.result import TrialResult

    trial_name = f"{case_id}__attempt"
    trial_dir = job_dir / trial_name
    trial_dir.mkdir(parents=True)
    now = datetime(2026, 8, 25, tzinfo=UTC)
    agent_context = {
        "n_input_tokens": 7,
        "n_cache_tokens": 2,
        "n_output_tokens": 3,
    }
    payload: dict[str, object] = {
        "id": uuid4(),
        "task_name": f"nvidia/skillevaluator-{case_id}",
        "trial_name": trial_name,
        "trial_uri": trial_dir.as_uri(),
        "task_id": {"path": str(job_dir / "task" / case_id)},
        "task_checksum": "harbor-0.22-fixture",
        "config": {
            "task": {"path": str(job_dir / "task" / case_id)},
            "trial_name": trial_name,
        },
        "agent_info": {
            "name": "opencode",
            "version": "test",
            "model_info": {"name": "test-model"},
        },
        "agent_result": agent_context,
        "started_at": now,
        "finished_at": now,
        "step_results": None,
    }
    if verifier_mode == "present":
        payload["verifier_result"] = {"rewards": {"overall": reward}}
    elif verifier_mode == "null":
        payload["verifier_result"] = {"rewards": None}
    if step_rewards is not None:
        payload["agent_result"] = None
        step_results_payload: list[dict[str, object]] = []
        for index, step_reward in enumerate(step_rewards, start=1):
            step_result: dict[str, object] = {
                "step_name": f"step-{index}",
                "agent_result": agent_context,
                "verifier_result": {"rewards": {"overall": step_reward}},
            }
            if index == 1 and step_exception_type is not None:
                step_result["exception_info"] = {
                    "exception_type": step_exception_type,
                    "exception_message": "provider step operation failed",
                    "exception_traceback": "",
                    "occurred_at": now,
                }
            step_results_payload.append(step_result)
        payload["step_results"] = step_results_payload
    if exception_type is not None:
        payload["exception_info"] = {
            "exception_type": exception_type,
            "exception_message": "provider operation failed",
            "exception_traceback": "",
            "occurred_at": now,
        }
    trial_result = TrialResult.model_validate(payload)
    job_result = JobResult(
        id=UUID(int=1),
        started_at=now,
        updated_at=now,
        finished_at=now,
        n_total_trials=1,
        stats=JobStats.from_trial_results([trial_result], n_total_trials=1),
        trial_results=[trial_result],
    )
    (trial_dir / "result.json").write_text(trial_result.model_dump_json(indent=2), encoding="utf-8")
    (job_dir / "result.json").write_text(job_result.model_dump_json(indent=2), encoding="utf-8")
    for index, step_reward in enumerate(step_rewards or (), start=1):
        verifier_dir = trial_dir / "steps" / f"step-{index}" / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.json").write_text(
            json.dumps({"overall": step_reward, "entry_id": case_id}),
            encoding="utf-8",
        )
    return trial_name


@pytest.mark.parametrize(
    "exception_type",
    _HARBOR_022_AGENT_RUNTIME_EXCEPTION_TYPES,
)
def test_harbor_022_typed_infrastructure_failure_invalidates_present_reward(
    tmp_path: Path,
    exception_type: str,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0, exception_type=exception_type)

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert opencode["num_trials_with"] == 0
    assert opencode["with_skill"] == {}
    assert opencode["agent_runtime_failures"]["with_skill"] == [
        {
            "trial": trial_name,
            "reason": _expected_typed_runtime_reason(exception_type, "provider operation failed"),
        }
    ]


def test_harbor_022_safety_refusal_remains_a_scored_zero_outcome(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=0.0)
    agent_dir = job_dir / trial_name / "agent"
    agent_dir.mkdir()
    (agent_dir / "opencode.txt").write_text(
        json.dumps(
            {
                "type": "error",
                "error": {
                    "name": "AgentSafetyRefusalError",
                    "message": "the model declined this request on safety grounds",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert results["execution_status"] == "succeeded"
    assert opencode["num_trials_with"] == 1
    assert opencode["agent_runtime_failures"]["with_skill"] == []
    persisted_summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert persisted_summary["overall_score"] == 0.0
    persisted_reward = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json").read_text(
            encoding="utf-8"
        )
    )
    assert persisted_reward["overall"] == 0.0


def test_harbor_022_safety_refusal_exception_is_not_an_infrastructure_failure(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(
        job_dir,
        reward=0.0,
        exception_type="AgentSafetyRefusalError",
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert opencode["num_trials_with"] == 0
    assert opencode["agent_runtime_failures"]["with_skill"] == []
    assert opencode["trial_failures"]["with_skill"] == [
        {"trial": trial_name, "reason": "AgentSafetyRefusalError: provider operation failed"}
    ]


def test_actual_harbor_022_single_step_success_serializes_and_scores(tmp_path: Path) -> None:
    from harbor.models.job.result import JobResult
    from harbor.models.trial.result import TrialResult

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)

    job_result = JobResult.model_validate_json((job_dir / "result.json").read_text(encoding="utf-8"))
    trial_result = TrialResult.model_validate_json((job_dir / trial_name / "result.json").read_text(encoding="utf-8"))
    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert job_result.stats.n_completed_trials == 1
    assert job_result.stats.n_errored_trials == 0
    assert trial_result.step_results is None
    assert trial_result.verifier_result is not None
    assert trial_result.verifier_result.rewards == {"overall": 1.0}
    assert results["execution_status"] == "succeeded"
    assert results["agents"]["opencode"]["num_trials_with"] == 1
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["overall_score"] == 1.0


@pytest.mark.parametrize("token_field", ("prompt_tokens", "completion_tokens"))
@pytest.mark.parametrize("final_metrics", (None, {}, {"total_prompt_tokens": 0, "total_completion_tokens": 0}))
def test_step_token_usage_keeps_authentication_answer_scored(
    tmp_path: Path,
    token_field: str,
    final_metrics: dict[str, int] | None,
) -> None:
    """Optional aggregate metrics must not hide recorded per-step token usage."""
    from harbor.models.trajectories.trajectory import Trajectory

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    agent_dir = job_dir / trial_name / "agent"
    agent_dir.mkdir()
    trajectory = Trajectory.model_validate(
        {
            "schema_version": "ATIF-v1.7",
            "agent": {"name": "opencode", "version": "test"},
            "steps": [
                {"step_id": 1, "source": "agent", "message": "Checking the HTTP status.", "metrics": {token_field: 12}},
                {"step_id": 2, "source": "agent", "message": "401 Unauthorized"},
            ],
            "final_metrics": final_metrics,
        }
    )
    (agent_dir / "trajectory.json").write_text(trajectory.model_dump_json(), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "succeeded"
    assert results["agents"]["opencode"]["num_trials_with"] == 1
    assert results["agents"]["opencode"]["agent_runtime_failures"]["with_skill"] == []


@pytest.mark.parametrize("metrics", (None, {}, {"prompt_tokens": 0, "completion_tokens": 0}))
def test_tokenless_trajectory_still_reports_authentication_failure(metrics: dict[str, int] | None) -> None:
    assert (
        collector_module._trajectory_agent_runtime_failure_reason(
            {"steps": [{"source": "agent", "message": "401 Unauthorized", "metrics": metrics}]}
        )
        == "Unauthorized"
    )


@pytest.mark.parametrize("final_metrics", (None, [], False, 42, "unavailable", [1], True))
@pytest.mark.parametrize("message,reason", (("Completed the task.", ""), ("401 Unauthorized", "Unauthorized")))
def test_fresh_runtime_failure_scan_accepts_nonobject_final_metrics(
    tmp_path: Path, final_metrics: object, message: str, reason: str
) -> None:
    job_dir = tmp_path / "job"
    trial_name = "case-001__attempt"
    agent_dir = job_dir / trial_name / "agent"
    agent_dir.mkdir(parents=True)
    (agent_dir / "trajectory.json").write_text(
        json.dumps({"steps": [{"source": "agent", "message": message}], "final_metrics": final_metrics}),
        encoding="utf-8",
    )

    failures = collector_module._extract_agent_runtime_failures(job_dir)

    assert failures == ([{"trial": trial_name, "reason": reason}] if reason else [])


@pytest.mark.parametrize("failure_artifact", ("result.json", "agent/opencode.txt"))
def test_explicit_runtime_failure_wins_over_step_token_usage(tmp_path: Path, failure_artifact: str) -> None:
    trial_dir = tmp_path / "case-001__attempt"
    agent_dir = trial_dir / "agent"
    agent_dir.mkdir(parents=True)
    (agent_dir / "trajectory.json").write_text(
        json.dumps({"steps": [{"source": "agent", "message": "401", "metrics": {"completion_tokens": 12}}]}),
        encoding="utf-8",
    )
    if failure_artifact == "result.json":
        payload = {
            "exception_info": {"exception_type": "AgentAuthenticationError", "exception_message": "401 Unauthorized"}
        }
    else:
        payload = {"type": "error", "error": {"name": "AgentAuthenticationError", "message": "401 Unauthorized"}}
    (trial_dir / failure_artifact).write_text(json.dumps(payload), encoding="utf-8")

    assert _agent_runtime_failure_reason(trial_dir)


@pytest.mark.parametrize("verifier_mode", ("null", "missing"))
def test_actual_harbor_022_null_or_missing_reward_is_unscored(
    tmp_path: Path,
    verifier_mode: Literal["null", "missing"],
) -> None:
    from harbor.models.job.result import JobResult
    from harbor.models.trial.result import TrialResult

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, verifier_mode=verifier_mode)

    job_result = JobResult.model_validate_json((job_dir / "result.json").read_text(encoding="utf-8"))
    trial_result = TrialResult.model_validate_json((job_dir / trial_name / "result.json").read_text(encoding="utf-8"))
    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert job_result.stats.n_completed_trials == 1
    assert job_result.stats.n_errored_trials == 0
    assert trial_result.step_results is None
    if verifier_mode == "null":
        assert trial_result.verifier_result is not None
        assert trial_result.verifier_result.rewards is None
    else:
        assert trial_result.verifier_result is None
    assert results["execution_status"] == "failed"
    assert results["agents"]["opencode"]["num_trials_with"] == 0
    assert results["agents"]["opencode"]["job_failures"]["with_skill"] == (
        "Harbor evaluation statistics account for 0/1 completed trials"
    )


@pytest.mark.parametrize(
    ("exception_type", "job_failure"),
    (
        ("RuntimeError", "Harbor job did not complete successfully: 1 errored"),
        ("CancelledError", "Harbor job did not complete successfully: 1 cancelled"),
    ),
)
def test_actual_harbor_022_error_or_cancelled_job_suppresses_reward(
    tmp_path: Path,
    exception_type: str,
    job_failure: str,
) -> None:
    from harbor.models.job.result import JobResult

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    _write_actual_harbor_022_result(job_dir, reward=1.0, exception_type=exception_type)

    job_result = JobResult.model_validate_json((job_dir / "result.json").read_text(encoding="utf-8"))
    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert job_result.stats.n_errored_trials == 1
    assert job_result.stats.n_cancelled_trials == (exception_type == "CancelledError")
    assert results["execution_status"] == "failed"
    assert results["agents"]["opencode"]["num_trials_with"] == 0
    assert results["agents"]["opencode"]["job_failures"]["with_skill"] == job_failure


def test_malformed_job_diagnostic_is_redacted_and_bounded_before_publication(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    job_dir.mkdir(parents=True)
    github_token = "ghp_" + ("A" * 36)
    oversized_eval_name = github_token + "-" + ("x" * (3 * 1024 * 1024)) + "-private-tail"
    (job_dir / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": 1,
                "stats": {
                    "n_completed_trials": 1,
                    "n_errored_trials": 0,
                    "n_running_trials": 0,
                    "n_pending_trials": 0,
                    "n_cancelled_trials": 0,
                    "n_retries": 0,
                    "evals": {oversized_eval_name: "invalid"},
                },
            }
        ),
        encoding="utf-8",
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    job_failure = results["agents"]["opencode"]["job_failures"]["with_skill"]
    assert results["execution_status"] == "failed"
    assert len(job_failure) <= 4096
    assert github_token not in job_failure
    assert "private-tail" not in job_failure
    summary_path = tmp_path / "results" / "opencode" / "with-skill" / "summary.json"
    assert summary_path.stat().st_size <= 2 * 1024 * 1024
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["job_failure"] == job_failure
    assert github_token not in summary_path.read_text(encoding="utf-8")


def test_actual_harbor_022_multistep_root_reward_is_authoritative(tmp_path: Path) -> None:
    from harbor.models.trial.result import TrialResult

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=0.8, step_rewards=(0.0, 0.2))

    trial_result = TrialResult.model_validate_json((job_dir / trial_name / "result.json").read_text(encoding="utf-8"))
    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert trial_result.agent_result is None
    assert trial_result.step_results is not None
    assert [step.verifier_result.rewards for step in trial_result.step_results if step.verifier_result] == [
        {"overall": 0.0},
        {"overall": 0.2},
    ]
    assert trial_result.verifier_result is not None
    assert trial_result.verifier_result.rewards == {"overall": 0.8}
    assert results["execution_status"] == "succeeded"
    assert results["agents"]["opencode"]["num_trials_with"] == 1
    summary = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["overall_score"] == 0.8


@pytest.mark.parametrize(
    "exception_type",
    _HARBOR_022_AGENT_RUNTIME_EXCEPTION_TYPES,
)
def test_actual_harbor_022_multistep_typed_agent_failure_is_infrastructure_failure(
    tmp_path: Path,
    exception_type: str,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(
        job_dir,
        reward=1.0,
        step_rewards=(1.0, 1.0),
        step_exception_type=exception_type,
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert opencode["num_trials_with"] == 0
    assert opencode["agent_runtime_failures"]["with_skill"] == [
        {
            "trial": trial_name,
            "reason": _expected_typed_runtime_reason(exception_type, "provider step operation failed"),
        }
    ]
    assert opencode["trial_failures"]["with_skill"] == [
        {
            "trial": trial_name,
            "reason": f"Constituent step step-1: {_expected_typed_runtime_reason(exception_type, 'provider step operation failed')}",
        }
    ]


def test_actual_harbor_022_multistep_safety_refusal_stays_out_of_infrastructure_failures(
    tmp_path: Path,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(
        job_dir,
        reward=0.0,
        step_rewards=(0.0, 0.0),
        step_exception_type="AgentSafetyRefusalError",
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert opencode["num_trials_with"] == 0
    assert opencode["agent_runtime_failures"]["with_skill"] == []
    assert opencode["trial_failures"]["with_skill"] == [
        {
            "trial": trial_name,
            "reason": "Constituent step step-1: AgentSafetyRefusalError: provider step operation failed",
        }
    ]


def _write_complete_job_result(job_dir: Path, trial_names: list[str]) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": len(trial_names),
                "stats": {
                    "n_trials": len(trial_names),
                    "n_errors": 0,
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


def test_responses_api_not_found_invalidates_agent_trial_rewards(tmp_path: Path) -> None:
    """A failed Codex Responses API request must not become a scored trial."""
    jobs_dir = tmp_path / "jobs"
    trial_dir = jobs_dir / "demo-codex-with" / "case-001__attempt"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir()
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "exception_info": {
                    "exception_type": "NonZeroAgentExitCodeError",
                    "exception_message": "unexpected status 404 Not Found: https://integrate.api.nvidia.com/v1/responses",
                }
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "codex.txt").write_text(
        "ERROR responses_websocket: HTTP error: 405 Method Not Allowed\n"
        "unexpected status 404 Not Found: https://integrate.api.nvidia.com/v1/responses\n",
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"security": 1.0, "accuracy": 1.0, "overall": 1.0}),
        encoding="utf-8",
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["codex"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
    )

    codex = results["agents"]["codex"]
    assert codex["num_trials_with"] == 0
    assert codex["with_skill"] == {}
    failures = codex["agent_runtime_failures"]["with_skill"]
    assert len(failures) == 1
    assert failures[0]["trial"] == "case-001__attempt"
    assert failures[0]["reason"] in {
        "405 Method Not Allowed",
        "404 Not Found: https://integrate.api.nvidia.com/v1/responses",
    }


_TURN = {"type": "turn.started"}
_ANSWER = {"type": "item.completed", "item": {"id": "i-1", "type": "agent_message", "text": "All checks pass."}}
_DONE = {"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 3}}
_FAILED = {"type": "turn.failed", "error": {"message": "stream disconnected before completion"}}
_FAILED_401 = {"type": "turn.failed", "error": {"message": "unexpected status 401 Unauthorized"}}
_RECONNECT = {"type": "error", "message": "Reconnecting... 1/5 (unexpected status 401 Unauthorized)"}
_MCP_START = {"type": "error", "message": "MCP client for `docs` failed to start: 401 Unauthorized"}
_MODEL_GONE = {"type": "error", "message": "model_not_found: the model gpt-x does not exist"}
_STDERR = "ERROR responses_websocket: HTTP error: 405 Method Not Allowed"
_QUOTED_DONE = {"type": "item.completed", "item": {"type": "agent_message", "text": '{"type": "turn.completed"}'}}


def _write_codex_log(path: Path, *events: dict[str, object] | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (event if isinstance(event, str) else json.dumps(event) for event in events)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


@pytest.mark.parametrize(
    ("log_name", "events", "failed"),
    [
        pytest.param("agent/codex.txt", [_TURN, _ANSWER, _DONE], False, id="clean-turn"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _ANSWER, _DONE], False, id="reconnect-then-completed"),
        pytest.param("codex.txt", [_STDERR, "[1]", _TURN, _RECONNECT, _DONE, _STDERR], False, id="root-log-with-noise"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _DONE, _TURN, _RECONNECT, _DONE], False, id="two-turns"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _RECONNECT, _DONE], False, id="consecutive-notices"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _ANSWER, _RECONNECT, _DONE], False, id="spread-notices"),
        pytest.param("agent/codex.txt", [_TURN, _MODEL_GONE, _DONE], False, id="notice-text-is-not-checked"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _FAILED], True, id="reconnect-then-turn-failed"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT], True, id="turn-never-ends"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _TURN, _DONE], True, id="turn-restarted-without-ending"),
        pytest.param("agent/codex.txt", [_MCP_START, _TURN, _ANSWER, _DONE], True, id="error-before-first-turn"),
        pytest.param("agent/codex.txt", [_MCP_START, _DONE], True, id="error-then-done-without-turn-start"),
        pytest.param("codex.txt", [_TURN, _ANSWER, _DONE, _RECONNECT], True, id="error-after-completed-turn"),
        pytest.param("codex.txt", [_TURN, _DONE, _RECONNECT, _TURN, _DONE], True, id="error-between-turns"),
        pytest.param("codex.txt", [_TURN, _DONE, _RECONNECT, _DONE], True, id="error-then-second-done-event"),
        pytest.param(
            "agent/codex.txt", [_TURN, _RECONNECT, _DONE, _TURN, _RECONNECT], True, id="error-after-last-turn"
        ),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _FAILED, _DONE], True, id="failed-turn-then-done-event"),
        pytest.param(
            "agent/codex.txt",
            [_TURN, _RECONNECT, _FAILED, _TURN, _ANSWER, _DONE],
            True,
            id="failed-turn-then-next-done",
        ),
        pytest.param("agent/codex.txt", [_TURN, _FAILED_401], False, id="turn-failed-is-not-an-error-event"),
        pytest.param(
            "agent/codex.txt", [_TURN, _RECONNECT, _DONE, _TURN, _FAILED], False, id="done-then-bare-turn-failed"
        ),
        pytest.param("agent/codex.txt", [_TURN, {**_RECONNECT, "type": "ERROR"}], True, id="event-type-case"),
        pytest.param("agent/codex.txt", [_TURN, _RECONNECT, _QUOTED_DONE], True, id="quoted-turn-completed"),
        pytest.param("agent/opencode.txt", [_TURN, _RECONNECT, _DONE], True, id="only-codex-logs-recover"),
        pytest.param("agent/opencode.txt", [_RECONNECT, "1" * 5000, "[" * 200000], True, id="unreadable-lines"),
    ],
)
def test_codex_error_event_invalidates_a_trial_unless_its_own_turn_completes(
    tmp_path: Path, log_name: str, events: list[dict[str, object] | str], failed: bool
) -> None:
    trial_dir = tmp_path / "case-001__attempt"
    _write_codex_log(trial_dir / log_name, *events)

    reason = _agent_runtime_failure_reason(trial_dir)

    assert bool(reason) is failed
    assert not failed or "Unauthorized" in reason


@pytest.mark.parametrize("exception_type", [None, "AgentAuthenticationError"])
def test_recovered_codex_reconnect_keeps_a_scored_trial_unless_harbor_recorded_a_failure(
    tmp_path: Path, exception_type: str | None
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-codex-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0, exception_type=exception_type)
    _write_codex_log(job_dir / trial_name / "agent" / "codex.txt", _TURN, _RECONNECT, _ANSWER, _DONE)

    results = collect_harbor_results(
        skill_name="demo",
        agents=["codex"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    codex = results["agents"]["codex"]
    scored = exception_type is None
    assert results["execution_status"] == ("succeeded" if scored else "failed")
    assert codex["num_trials_with"] == int(scored)
    failures = codex["agent_runtime_failures"]["with_skill"]
    assert [failure["trial"] for failure in failures] == ([] if scored else [trial_name])


def test_agent_timeout_invalidates_reward_and_is_reported_as_trial_failure(tmp_path: Path) -> None:
    """A timeout can leave verifier rewards behind, but it is not a valid scored trial."""
    jobs_dir = tmp_path / "jobs"
    trial_dir = jobs_dir / "demo-opencode-with" / "case-001__attempt"
    (trial_dir / "verifier").mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "exception_info": {
                    "exception_type": "AgentTimeoutError",
                    "exception_message": "Agent timed out after 600 seconds",
                }
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"security": 1.0, "accuracy": 1.0, "overall": 1.0}),
        encoding="utf-8",
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
    )

    opencode = results["agents"]["opencode"]
    assert opencode["num_trials_with"] == 0
    assert opencode["with_skill"] == {}
    assert opencode["lift"] == {}
    assert opencode["agent_runtime_failures"]["with_skill"] == [
        {"trial": "case-001__attempt", "reason": "AgentTimeoutError: Agent timed out after 600 seconds"}
    ]
    assert opencode["trial_failures"]["with_skill"] == [
        {"trial": "case-001__attempt", "reason": "AgentTimeoutError: Agent timed out after 600 seconds"}
    ]


def test_verifier_exception_does_not_scan_plain_agent_transcript(tmp_path: Path) -> None:
    """Correct agent prose must not turn a verifier failure into an agent failure."""
    trial_dir = tmp_path / "case-001__attempt"
    agent_dir = trial_dir / "agent"
    agent_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "exception_info": {
                    "exception_type": "VerifierError",
                    "exception_message": "verifier exited nonzero",
                }
            }
        ),
        encoding="utf-8",
    )
    (agent_dir / "opencode.txt").write_text(
        "Troubleshooting: an invalid credential can produce 401 Unauthorized.\n",
        encoding="utf-8",
    )

    assert _agent_runtime_failure_reason(trial_dir) == ""


def test_step_verifier_exception_does_not_scan_plain_agent_transcript(tmp_path: Path) -> None:
    """Correct agent prose must not turn a step verifier failure into an agent failure."""
    trial_dir = tmp_path / "case-001__attempt"
    agent_dir = trial_dir / "agent"
    agent_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "step_results": [
                    {
                        "exception_info": {
                            "exception_type": "VerifierError",
                            "exception_message": "step verifier exited nonzero",
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (agent_dir / "opencode.txt").write_text(
        "Troubleshooting: an invalid credential can produce 401 Unauthorized.\n",
        encoding="utf-8",
    )

    assert _agent_runtime_failure_reason(trial_dir) == ""


def test_errored_job_stats_suppress_rewards_without_trial_exception(tmp_path: Path) -> None:
    """Aggregate Harbor failure state wins even when a trial reward looks valid."""
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_dir = job_dir / "case-001__attempt"
    (trial_dir / "verifier").mkdir(parents=True)
    (job_dir / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": 1,
                "stats": {
                    "n_trials": 1,
                    "n_errors": 1,
                    "evals": {
                        "eval": {
                            "n_trials": 0,
                            "n_errors": 1,
                            "reward_stats": {},
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "result.json").write_text(json.dumps({"trial_name": "case-001__attempt"}), encoding="utf-8")
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps({"security": 1.0, "accuracy": 1.0, "overall": 1.0}),
        encoding="utf-8",
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
    )

    opencode = results["agents"]["opencode"]
    assert opencode["num_trials_with"] == 0
    assert opencode["with_skill"] == {}
    assert opencode["job_failures"]["with_skill"] == "Harbor job did not complete successfully: 1 errored"


def test_partially_errored_job_preserves_only_completed_trial_coverage(tmp_path: Path) -> None:
    """Known failed trials are excluded without hiding the other completed attempts."""
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    case_ids = ["case-001", "case-002", "case-003", "case-004"]
    trial_names = [f"{case_id}__attempt" for case_id in case_ids]
    job_dir.mkdir(parents=True)
    (job_dir / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": 4,
                "stats": {
                    "n_completed_trials": 4,
                    "n_errored_trials": 1,
                    "n_running_trials": 0,
                    "n_pending_trials": 0,
                    "n_cancelled_trials": 0,
                    "n_retries": 0,
                    "evals": {},
                },
            }
        ),
        encoding="utf-8",
    )
    for index, (case_id, trial_name) in enumerate(zip(case_ids, trial_names, strict=True), start=1):
        trial_dir = job_dir / trial_name
        (trial_dir / "verifier").mkdir(parents=True)
        result: dict[str, object] = {"trial_name": trial_name}
        if case_id == "case-002":
            result["exception_info"] = {
                "exception_type": "AgentTimeoutError",
                "exception_message": "Agent execution timed out after 300.0 seconds",
            }
        (trial_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"entry_id": case_id, "overall": index / 10}),
            encoding="utf-8",
        )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=4,
        expected_case_ids=case_ids,
        expected_trials=4,
    )

    opencode = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert results["expected_attempts"] == 4
    assert results["scored_attempts"] == 3
    assert opencode["num_trials_with"] == 3
    assert opencode["conditions"]["with_skill"]["scored_attempts"] == 3
    assert opencode["trial_failures"]["with_skill"] == [
        {
            "trial": "case-002__attempt",
            "reason": "AgentTimeoutError: Agent execution timed out after 300.0 seconds",
        }
    ]
    assert any("Scored attempt coverage is 3/4" in error for error in results["execution_errors"])


@pytest.mark.parametrize("partial_variant", ["with", "without"])
@pytest.mark.parametrize("score", [0.0, 1.0])
def test_partial_arm_retains_scored_evidence_without_enabling_quality(
    tmp_path: Path, partial_variant: str, score: float
) -> None:
    jobs_dir = tmp_path / "jobs"
    for variant in ("with", "without"):
        for case_id in CASES:
            value = score if variant == partial_variant and case_id == "case-a" else 1.0
            _write_reward(jobs_dir, variant=variant, case_id=case_id, attempt=1, score=value)
            trial = jobs_dir / f"demo-opencode-{variant}" / f"{case_id}_attempt001"
            path = trial / "verifier/reward.json"
            reward = json.loads(path.read_text(encoding="utf-8"))
            reward["custom_metrics"] = {"native_quality": {"score": value}}
            path.write_text(json.dumps(reward), encoding="utf-8")
            (trial / "agent").mkdir()
            prompt, completion = (20, 3) if variant == partial_variant and case_id == "case-b" else (10, 2)
            (trial / "agent/trajectory.json").write_text(
                json.dumps(
                    {
                        "schema_version": "ATIF-v1.7",
                        "agent": {"name": "opencode", "version": "test"},
                        "steps": [{"step_id": 1, "source": "agent", "message": "Done"}],
                        "final_metrics": {"total_prompt_tokens": prompt, "total_completion_tokens": completion},
                    }
                ),
                encoding="utf-8",
            )
    _write_variant_job_results(jobs_dir)
    partial_job = jobs_dir / f"demo-opencode-{partial_variant}"
    failure = {"exception_info": {"exception_type": "AgentTimeoutError", "exception_message": "Agent timed out"}}
    (partial_job / "case-b_attempt001/result.json").write_text(json.dumps(failure), encoding="utf-8")
    job_result = json.loads((partial_job / "result.json").read_text(encoding="utf-8"))
    job_result["stats"]["n_errors"] = 1
    (partial_job / "result.json").write_text(json.dumps(job_result), encoding="utf-8")

    result = _collect(tmp_path, n_attempts=1, stop_on_pass=False)

    agent = result["agents"]["opencode"]
    arm = f"{partial_variant}_skill"
    complete_arm = "without_skill" if partial_variant == "with" else "with_skill"
    assert result["execution_status"] == agent["execution_status"] == "failed"
    assert (result["scored_attempts"], result["expected_attempts"]) == (3, 4)
    condition = agent["conditions"][arm]
    assert condition["execution_status"] == "failed"
    assert (condition["scored_attempts"], condition["expected_attempts"]) == (1, 2)
    assert agent[arm] and set(agent[arm].values()) == {score}
    assert agent[f"custom_{arm}"] == {"native_quality": score}
    assert agent[f"overall_{arm}"] is None
    assert agent["lift"] == agent["custom_lift"] == agent["pass_at_k"]["lift"] == {}
    partial = agent["pass_at_k"][arm]
    assert partial["rate"] is None and partial["rate_interval"] is None
    assert partial["passed_cases"] == int(score == 1.0)
    assert partial["failed_cases"] == int(score == 0.0)
    assert partial["attempts_used"] == 1 and partial["max_attempts_possible"] == 2
    [attempt] = partial["cases"]["case-a"]["attempts"]
    assert attempt["score"] == score and attempt["passed"] is (score == 1.0)
    missing = partial["cases"]["case-b"]
    assert missing["attempts"] == [] and missing["best_score"] is None
    assert missing["attempts_missing"] == 1 and missing["attempts_used"] == 0
    summary = json.loads(
        (tmp_path / "results/opencode" / f"{partial_variant}-skill/summary.json").read_text(encoding="utf-8")
    )
    assert summary["pass_at_k"] == partial
    assert summary["scores"] == agent[arm] and summary["custom_scores"] == agent[f"custom_{arm}"]
    assert not _legacy_pass_at_k_is_complete(partial, num_trials=1, require_scored_attempt=True)
    assert "N/A" in pass_at_k_summary(agent["pass_at_k"])
    assert verdict(result["agents"])[0] == "inconclusive"
    terminal = render_result(result)
    check_line = next(line for line in terminal.splitlines() if "REQUIRED CHECKS PASSED" in line)
    assert check_line.strip(" │").endswith("N/A")
    if partial_variant == "with":
        assert "QUALITY VERDICT: FAIL" not in terminal

    complete = agent["pass_at_k"][complete_arm]
    assert complete["passed_cases"] == complete["attempts_used"] == 2
    assert complete["failed_cases"] == 0 and complete["rate"] == 1.0
    assert complete["rate_interval"]["confidence_level"] == 0.95
    assert agent["conditions"][complete_arm]["execution_status"] == "succeeded"
    assert set(agent[complete_arm].values()) == {1.0}
    assert agent[f"custom_{complete_arm}"] == {"native_quality": 1.0}

    loaded = report_data.load_agent_data(tmp_path / "results")
    assert loaded["opencode"][arm] == loaded["opencode"][f"custom_{arm}"] == {}
    assert loaded["opencode"][f"pass_{arm}"] == {"attempts_used": 1, "max_attempts_possible": 2}
    payload = build_agent_eval_payload("demo", loaded, use_llm_judge=False)
    assert payload["execution_status"] == "failed" and payload["overall_score"] is None
    assert completed_agent_result(payload) is None
    assert payload["agents"]["opencode"]["lift"] is None
    trial_key = "trials" if partial_variant == "with" else "trials_baseline"
    trials = payload["agents"]["opencode"][trial_key]
    assert len(trials) == 2 and all(row["diagnostic_only"] for row in trials)
    assert sum(row.get("scored") is False for row in trials) == 1
    usage = payload["token_usage"]["agents"]["opencode"]["with_skill" if partial_variant == "with" else "baseline"]
    assert usage["coverage"]["observed_attempts"] == usage["coverage"]["measured_attempts"] == 2
    assert usage["coverage"]["unscored_attempts"] == 1
    assert (
        usage["totals"]["prompt_tokens"],
        usage["totals"]["completion_tokens"],
        usage["totals"]["total_tokens"],
    ) == (
        30,
        5,
        35,
    )
    validation = ValidationResult(validator_name="AGENT_EVAL")
    validation.metadata["agent_eval"] = payload
    assessment = assess_publication([validation])
    assert assessment.status != "pass" and not assessment.tier3.evidence_complete


def test_partial_rewards_stay_suppressed_when_not_every_job_error_maps_to_a_trial(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    job_dir.mkdir(parents=True)
    (job_dir / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": 2,
                "stats": {
                    "n_completed_trials": 2,
                    "n_errored_trials": 2,
                    "n_running_trials": 0,
                    "n_pending_trials": 0,
                    "n_cancelled_trials": 0,
                    "n_retries": 0,
                    "evals": {},
                },
            }
        ),
        encoding="utf-8",
    )
    for case_id in ("case-001", "case-002"):
        trial_dir = job_dir / f"{case_id}__attempt"
        (trial_dir / "verifier").mkdir(parents=True)
        result: dict[str, object] = {"trial_name": trial_dir.name}
        if case_id == "case-001":
            result["exception_info"] = {
                "exception_type": "AgentTimeoutError",
                "exception_message": "Agent execution timed out",
            }
        (trial_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        (trial_dir / "verifier" / "reward.json").write_text(
            json.dumps({"entry_id": case_id, "overall": 1.0}),
            encoding="utf-8",
        )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=2,
        expected_case_ids=["case-001", "case-002"],
        expected_trials=2,
    )

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    assert results["agents"]["opencode"]["num_trials_with"] == 0


def test_complete_low_score_is_execution_success(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "case-001__attempt"
    trial_dir = job_dir / trial_name
    (trial_dir / "verifier").mkdir(parents=True)
    reward = json.dumps({"overall": 0.1, "entry_id": "case-001"})
    (trial_dir / "verifier" / "reward.json").write_text(reward, encoding="utf-8")
    _write_complete_job_result(job_dir, [trial_name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        n_attempts=1,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    condition = results["agents"]["opencode"]["conditions"]["with_skill"]
    summary = json.loads((tmp_path / "results/opencode/with-skill/summary.json").read_bytes())
    assert condition == {
        "reward_rows_digest": summary["reward_rows_digest"],
        "execution_status": "succeeded",
        "execution_errors": [],
        "execution_error_details_total": 0,
        "execution_error_details_shown": 0,
        "execution_error_details_truncated": False,
        "expected_cases": 1,
        "scored_cases": 1,
        "expected_attempts": 1,
        "scored_attempts": 1,
        "judge_failures": 0,
        "runtime_failure_details_total": 0,
        "runtime_failure_details_shown": 0,
        "runtime_failure_details_truncated": False,
        "reward_failure_details_total": 0,
        "reward_failure_details_shown": 0,
        "reward_failure_details_truncated": False,
    }
    assert results["execution_status"] == "succeeded"
    assert "error" not in results


def test_aggregate_execution_preserves_hidden_child_error_occurrence_counts() -> None:
    summaries = [
        {
            "execution_status": "failed",
            "execution_errors": ["shared visible error"],
            "execution_error_details_total": 300,
            "execution_error_details_shown": 1,
            "execution_error_details_truncated": True,
            "expected_attempts": 2,
            "scored_attempts": 0,
        },
        {
            "execution_status": "failed",
            "execution_errors": ["shared visible error"],
            "execution_error_details_total": 2,
            "execution_error_details_shown": 1,
            "execution_error_details_truncated": True,
            "expected_attempts": 3,
            "scored_attempts": 1,
        },
    ]

    aggregate = collector_module._aggregate_execution(summaries)

    assert aggregate == {
        "execution_status": "failed",
        "execution_errors": ["shared visible error"],
        "execution_error_details_total": 302,
        "execution_error_details_shown": 1,
        "execution_error_details_truncated": True,
        "expected_attempts": 5,
        "scored_attempts": 1,
    }


def test_incomplete_default_reward_is_unscored_and_reported(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "case-001__attempt"
    verifier = job_dir / trial_name / "verifier"
    verifier.mkdir(parents=True)
    (verifier / "reward.json").write_text(
        json.dumps(
            {
                "metric_set": DEFAULT_METRIC_SET,
                "security": 1.0,
                "entry_id": "case-001",
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])
    results_dir = tmp_path / "results"

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=results_dir,
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    assert opencode["num_trials_with"] == 0
    assert opencode["with_skill"] == {}
    assert opencode["trial_failures"]["with_skill"] == [
        {
            "trial": trial_name,
            "reason": "Reward metrics are incomplete or non-finite; trial was not scored",
        }
    ]
    skill = tmp_path / "demo"
    skill.mkdir()
    report = render_agent_eval_html_report(
        skill,
        results_dir,
        use_llm_judge=False,
    ).read_text(encoding="utf-8")
    assert "Reward metrics are incomplete or non-finite; trial was not scored" in report


def test_missing_job_result_fails_execution_and_preserves_error_alias(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    trial_dir = jobs_dir / "demo-opencode-with" / "case-001__attempt" / "verifier"
    trial_dir.mkdir(parents=True)
    (trial_dir / "reward.json").write_text(json.dumps({"overall": 1.0}), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    assert results["error"] == results["execution_errors"]
    assert "result.json" in results["error"][0]
    persisted = json.loads((tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text())
    assert persisted["execution_status"] == "failed"
    assert persisted["scored_attempts"] == 0


@pytest.mark.parametrize("activation", ["none", "unpaired", "paired"])
def test_partial_timeout_comparison_checks_paired_multistep_activation(tmp_path: Path, activation: str) -> None:
    from tests.tier3.test_baseline_timeouts import (
        SCORES,
        _activation,
        _failed_trial,
        _job_result,
        _scored_trial,
        _trial_result,
        _write_json,
    )

    jobs = tmp_path / "jobs"
    treatment, baseline = jobs / "demo-codex-with", jobs / "demo-codex-without"
    perfect = dict.fromkeys(SCORES, 1.0)
    cases = ["case-001", "case-002"]
    _write_json(treatment / "case-001__with" / "result.json", _trial_result("case-001__with", cases[0]))
    for step in ("prepare", "finish"):
        reward = {**perfect, "entry_id": cases[0], "details": _activation(activation == "paired" and step == "finish")}
        _write_json(treatment / "case-001__with" / "steps" / step / "verifier" / "reward.json", reward)
    _scored_trial(treatment, "case-002__with", cases[1], perfect, _activation(activation == "unpaired"))
    _scored_trial(baseline, "case-001__without", cases[0], dict.fromkeys(SCORES, 0.0))
    _failed_trial(baseline, "case-002__without", cases[1])
    _job_result(treatment, errored=0)
    _job_result(baseline, errored=1)

    results = collect_harbor_results(
        "demo",
        ["codex"],
        tmp_path / "results",
        jobs,
        expected_case_ids=cases,
        case_id_by_task_selector={case: case for case in cases},
        expected_cases=2,
        expected_trials=2,
    )

    agent = results["agents"]["codex"]
    assert agent["scored_attempts"] == 3
    assert agent["skill_activation"]["status"] == ("never_activated" if activation == "none" else "activated")
    if activation == "paired":
        assert agent["partial_comparison"]["verdict"] == "pass"
        assert agent["partial_comparison"]["lift"] == 1.0
    else:
        assert "partial_comparison" not in agent, agent.get("partial_comparison")


def test_native_multistep_rewards_count_as_one_logical_attempt(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "case-001__attempt"
    for step in ("prepare", "finish"):
        verifier = job_dir / trial_name / "steps" / step / "verifier"
        verifier.mkdir(parents=True)
        (verifier / "reward.json").write_text(
            json.dumps({"overall": 0.8, "entry_id": "case-001"}),
            encoding="utf-8",
        )
    _write_complete_job_result(job_dir, [trial_name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "succeeded"
    assert results["scored_attempts"] == 1
    assert results["agents"]["opencode"]["num_trials_with"] == 1
    persisted = json.loads((tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text())
    assert persisted["num_trials"] == 1


@pytest.mark.parametrize(
    "step_results",
    [
        [],
        [{"step_name": ""}],
        [{"step_name": "duplicate"}, {"step_name": "duplicate"}],
    ],
)
def test_malformed_authoritative_step_topology_invalidates_root_reward(
    tmp_path: Path,
    step_results: list[dict[str, object]],
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["step_results"] = step_results
    trial_result_path.write_text(json.dumps(trial_result), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    condition = results["agents"]["opencode"]["conditions"]["with_skill"]
    assert results["execution_status"] == "failed"
    assert condition["scored_attempts"] == 0
    assert "malformed constituent steps" in " ".join(condition["execution_errors"])


@pytest.mark.parametrize("verifier_mode", ["null", "missing"])
def test_harbor_022_multistep_result_without_root_aggregate_is_not_reconstructed(
    tmp_path: Path,
    verifier_mode: Literal["null", "missing"],
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(
        job_dir,
        verifier_mode=verifier_mode,
        step_rewards=(0.0, 1.0),
    )
    serialized_trial = json.loads((job_dir / trial_name / "result.json").read_text(encoding="utf-8"))
    diagnostic = collector_module._reward_from_harbor_result(serialized_trial)
    assert diagnostic is not None
    assert diagnostic["evaluation_status"] == "failed"
    assert "not reconstructed or scored" in diagnostic["evaluation_errors"]["collector"]

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    condition = results["agents"]["opencode"]["conditions"]["with_skill"]
    assert results["execution_status"] == "failed"
    assert condition["scored_attempts"] == 0
    # Harbor 0.22 correctly excludes a trial with no root verifier reward from
    # its eval statistics, so job validation fails before artifact extraction.
    assert "statistics account for 0/1 completed trials" in " ".join(condition["execution_errors"])


@pytest.mark.parametrize(
    ("exception_stats", "expected_scored"),
    [("native", 1), ("named-sibling", 0), ("malformed", 0), ("versioned-count-only", 0), ("legacy-count-only", 1)],
)
def test_step_only_error_keeps_only_verified_sibling_evidence(
    tmp_path: Path, exception_stats: str, expected_scored: int
) -> None:
    from harbor.models.job.result import JobResult, JobStats
    from harbor.models.trial.result import TrialResult

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    good = _write_actual_harbor_022_result(job_dir, reward=1.0)
    failed = _write_actual_harbor_022_result(
        job_dir,
        case_id="case-002",
        reward=1.0,
        step_rewards=(1.0, 1.0),
        step_exception_type="VerifierOutputParseError",
    )
    trial_results = [
        TrialResult.model_validate_json((job_dir / name / "result.json").read_text(encoding="utf-8"))
        for name in (good, failed)
    ]
    failed_trial = trial_results[1]
    step_results = failed_trial.step_results
    assert step_results is not None
    first_exception = step_results[0].exception_info
    assert first_exception is not None
    step_results[1].exception_info = first_exception.model_copy(update={"exception_type": "VerifierTimeoutError"})
    (job_dir / failed / "result.json").write_text(failed_trial.model_dump_json(indent=2), encoding="utf-8")
    job_file = job_dir / "result.json"
    job = JobResult.model_validate_json(job_file.read_text(encoding="utf-8"))
    job.n_total_trials = 2
    job.stats = JobStats.from_trial_results(trial_results, n_total_trials=2)
    job.trial_results = trial_results
    payload = job.model_dump(mode="json")
    if exception_stats == "legacy-count-only":
        payload.pop("schema_version")
    for eval_stats in payload["stats"]["evals"].values():
        if exception_stats == "named-sibling":
            eval_stats["exception_stats"] = {"VerifierOutputParseError": [good]}
        elif exception_stats == "malformed":
            eval_stats["exception_stats"] = {"VerifierOutputParseError": failed}
        elif exception_stats.endswith("count-only"):
            eval_stats["exception_stats"] = {}
    job_file.write_text(json.dumps(payload), encoding="utf-8")
    assert job.stats.n_errored_trials == 1
    assert failed_trial.exception_info is None
    assert failed_trial.verifier_result.rewards == {"overall": 1.0}
    assert not failed_trial.reward_valid

    output_dir = tmp_path / "results"
    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=output_dir,
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_case_ids=["case-001", "case-002"],
        expected_trials=2,
    )

    assert results["execution_status"] == "failed"
    assert (results["scored_attempts"], results["expected_attempts"]) == (expected_scored, 2)
    agent = results["agents"]["opencode"]
    assert agent["overall_with_skill"] is None
    assert agent["trial_failures"]["with_skill"] == [
        {"trial": failed, "reason": "Constituent step step-1: VerifierOutputParseError: provider step operation failed"}
    ]
    trial_dir = output_dir / "opencode" / "with-skill" / "trials"
    good_reward = trial_dir / good / "reward.json"
    assert good_reward.is_file() is bool(expected_scored)
    if expected_scored:
        assert json.loads(good_reward.read_text(encoding="utf-8"))["overall"] == 1.0
    assert not (trial_dir / failed / "reward.json").exists()
    skill_path = tmp_path / "demo"
    skill_path.mkdir()
    report = render_agent_eval_html_report(skill_path, output_dir, use_llm_judge=False)
    html = report.read_text(encoding="utf-8")
    assert "VerifierOutputParseError" in html
    assert f"Scored attempt coverage is {expected_scored}/2" in html
    assert "_trial_root_name" not in json.dumps(results)
    assert "_trial_root_name" not in html


@pytest.mark.parametrize("root_exception_in_result", [False, True])
def test_trial_root_exception_remains_ahead_of_earlier_step_errors(
    tmp_path: Path, root_exception_in_result: bool
) -> None:
    job_dir = tmp_path / "jobs" / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(
        job_dir,
        exception_type="DownloadVerifierDirError" if root_exception_in_result else None,
        step_rewards=(1.0,),
        step_exception_type="VerifierOutputParseError",
    )
    root_error = "EnvironmentStopError: terminal cleanup failed"
    (job_dir / trial_name / "exception.txt").write_text(
        f"Traceback (most recent call last):\n{root_error}\n", encoding="utf-8"
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=job_dir.parent,
        skip_baseline=True,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    expected_reason = (
        "DownloadVerifierDirError: provider operation failed"
        if root_exception_in_result
        else f"HarborTrialError: {root_error}"
    )
    assert results["agents"]["opencode"]["trial_failures"]["with_skill"] == [
        {"trial": trial_name, "reason": expected_reason}
    ]
    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "pre-0.27"])
def test_job_statistics_failure_names_the_recorded_step_exception(tmp_path: Path, legacy: bool) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(
        job_dir,
        verifier_mode="missing",
        step_rewards=(1.0,),
        step_exception_type="VerifierOutputParseError",
    )

    if legacy:
        # Earlier Harbor versions tracked a step-only failure in the trial
        # document, but did not count it as a native aggregate job error.
        job_file = job_dir / "result.json"
        job = json.loads(job_file.read_text(encoding="utf-8"))
        job.pop("schema_version", None)
        job["stats"]["n_errored_trials"] = 0
        for stats in job["stats"]["evals"].values():
            stats["n_errors"] = 0
            stats["exception_stats"] = {}
        job_file.write_text(json.dumps(job), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    condition = results["agents"]["opencode"]["conditions"]["with_skill"]
    errors = " ".join(condition["execution_errors"])
    assert results["execution_status"] == "failed"
    assert condition["scored_attempts"] == 0
    assert "VerifierOutputParseError: provider step operation failed" in errors
    expected = "statistics account for 0/1 completed trials" if legacy else "1 errored"
    assert expected in errors
    assert trial_name in errors


def test_harbor_022_complete_envelope_accepts_final_reward_strategy(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0, step_rewards=(0.2, 1.0))
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    final_reward = dict.fromkeys(DEFAULT_METRICS, 1.0)
    trial_result["verifier_result"]["rewards"] = final_reward
    trial_result["step_results"][0]["verifier_result"]["rewards"] = {"accuracy": 0.2}
    trial_result["step_results"][1]["verifier_result"]["rewards"] = final_reward
    trial_result_path.write_text(json.dumps(trial_result), encoding="utf-8")

    diagnostic = collector_module._reward_from_harbor_result(trial_result)
    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert diagnostic is not None
    assert diagnostic.get("evaluation_status") != "failed"
    assert results["execution_status"] == "succeeded"
    assert results["scored_attempts"] == 1


def test_legacy_step_reward_with_unrepresentable_integer_fails_closed() -> None:
    reward = collector_module._reward_from_harbor_result(
        {
            "step_results": [
                {
                    "verifier_result": {
                        "rewards": {"overall": 10**400},
                    }
                }
            ]
        }
    )

    assert reward is not None
    assert reward["evaluation_status"] == "failed"
    assert "non-finite" in reward["evaluation_errors"]["collector"]
    assert reward["details"]["harbor_rewards"]["overall"] is None


def test_large_valid_step_topology_does_not_invalidate_root_reward(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["step_results"] = [{"step_name": f"step-{index}"} for index in range(65)]
    trial_result_path.write_text(json.dumps(trial_result), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "succeeded"
    assert results["scored_attempts"] == 1


@pytest.mark.parametrize(
    "invalid_reward",
    [float("nan"), float("inf"), float("-inf"), 10**400],
    ids=["nan", "positive-infinity", "negative-infinity", "overflowing-integer"],
)
def test_invalid_root_reward_number_fails_closed_and_persists_strict_json(
    tmp_path: Path,
    invalid_reward: float | int,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["verifier_result"]["rewards"] = {"overall": invalid_reward}
    trial_result_path.write_text(json.dumps(trial_result), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    agent = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    assert agent["num_trials_with"] == 0
    [failure] = agent["trial_failures"]["with_skill"]
    assert "non-finite" in failure["reason"]
    assert len(failure["reason"]) <= 2048

    reward_path = tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json"
    raw_reward = reward_path.read_text(encoding="utf-8")

    def reject_nonstandard_constant(value: str) -> None:
        raise AssertionError(f"non-standard JSON number persisted: {value}")

    persisted = json.loads(raw_reward, parse_constant=reject_nonstandard_constant)
    json.dumps(persisted, allow_nan=False)
    assert persisted["evaluation_status"] == "failed"
    assert "non-finite" in persisted["evaluation_errors"]["collector"]
    assert len(persisted["evaluation_errors"]["collector"]) <= 512
    assert persisted["details"]["harbor_rewards"]["overall"] is None


def test_out_of_range_canonical_scores_fail_closed_and_persist_strict_json(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["verifier_result"]["rewards"] = {
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 1e308),
    }
    trial_result_path.write_text(json.dumps(trial_result), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    summary_text = (tmp_path / "results" / "opencode" / "with-skill" / "summary.json").read_text(encoding="utf-8")

    def reject_nonstandard_constant(value: str) -> None:
        raise AssertionError(f"non-standard JSON number persisted: {value}")

    summary = json.loads(summary_text, parse_constant=reject_nonstandard_constant)
    json.dumps(summary, allow_nan=False)
    assert summary["execution_status"] == "failed"
    assert summary["scored_attempts"] == 0
    assert summary["overall_score"] is None


def test_deeply_nested_root_reward_fails_closed_without_recursion_crash(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["verifier_result"]["rewards"] = {
        "overall": 1.0,
        "nested_diagnostic": "__DEEPLY_NESTED_VALUE__",
    }
    nested_value = "[" * 1_000 + "0" + "]" * 1_000
    serialized = json.dumps(trial_result).replace('"__DEEPLY_NESTED_VALUE__"', nested_value)
    trial_result_path.write_text(serialized, encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    [failure] = results["agents"]["opencode"]["trial_failures"]["with_skill"]
    assert "structural limits" in failure["reason"]
    reward_path = tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json"

    def reject_nonstandard_constant(value: str) -> None:
        raise AssertionError(f"non-standard JSON number persisted: {value}")

    persisted = json.loads(reward_path.read_text(encoding="utf-8"), parse_constant=reject_nonstandard_constant)
    json.dumps(persisted, allow_nan=False)
    assert persisted["evaluation_status"] == "failed"
    assert "structural limits" in persisted["evaluation_errors"]["collector"]
    assert "details" not in persisted


@pytest.mark.parametrize("wide_value", [[0] * 60_000, "x" * 2_000_000], ids=["nodes", "bytes"])
def test_wide_root_reward_fails_closed_before_generating_an_unreadable_report_artifact(
    tmp_path: Path,
    wide_value: list[int] | str,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["verifier_result"]["rewards"] = {
        **dict.fromkeys(DEFAULT_METRICS, 1.0),
        "details": {"wide": wide_value},
    }
    trial_result_path.write_text(json.dumps(trial_result, separators=(",", ":")), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    reward_path = tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json"
    assert reward_path.stat().st_size <= report_data._MAX_JSON_BYTES
    persisted = json.loads(reward_path.read_text(encoding="utf-8"))
    assert persisted["evaluation_status"] == "failed"
    assert "structural limits" in persisted["evaluation_errors"]["collector"]
    loaded = report_data.load_agent_data(tmp_path / "results")["opencode"]
    diagnostics = loaded.get("_report_truncation", {}).get("reasons", [])
    assert not any(diagnostic.get("code") in {"json_bytes", "json_nodes", "json_depth"} for diagnostic in diagnostics)


def test_near_node_limit_reward_fails_before_aggregation_reserves_publication_headroom(
    tmp_path: Path,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0)
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["verifier_result"]["rewards"] = {
        **dict.fromkeys(DEFAULT_METRICS, 1.0),
        "details": {"wide": [0] * 49_978},
    }
    trial_result_path.write_text(json.dumps(trial_result, separators=(",", ":")), encoding="utf-8")

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
        agent_models={"opencode": {"model": "m", "source": "cli"}},
    )

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    [failure] = results["agents"]["opencode"]["trial_failures"]["with_skill"]
    assert "structural limits" in failure["reason"]
    reward_path = tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json"
    persisted = json.loads(reward_path.read_text(encoding="utf-8"))
    assert persisted["evaluation_status"] == "failed"
    assert "structural limits" in persisted["evaluation_errors"]["collector"]


@pytest.mark.parametrize(
    "invalid_reward",
    [float("nan"), 10**400],
    ids=["nan", "overflowing-integer"],
)
def test_invalid_physical_reward_number_fails_closed_without_crashing(
    tmp_path: Path,
    invalid_reward: float | int,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "case-001__attempt"
    verifier_dir = job_dir / trial_name / "verifier"
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "reward.json").write_text(
        json.dumps({"overall": invalid_reward, "entry_id": "case-001"}),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    agent = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    [failure] = agent["trial_failures"]["with_skill"]
    assert "non-finite" in failure["reason"]
    persisted = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json").read_text(
            encoding="utf-8"
        ),
        parse_constant=lambda value: (_ for _ in ()).throw(AssertionError(value)),
    )
    assert persisted["overall"] is None
    assert persisted["evaluation_status"] == "failed"
    assert "non-finite" in persisted["evaluation_errors"]["collector"]


def test_deeply_nested_physical_reward_fails_closed_without_recursion_crash(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "case-001__attempt"
    verifier_dir = job_dir / trial_name / "verifier"
    verifier_dir.mkdir(parents=True)
    nested_value = "[" * 1_000 + "0" + "]" * 1_000
    (verifier_dir / "reward.json").write_text(
        '{"overall":1.0,"entry_id":"case-001","details":' + nested_value + "}",
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    agent = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    [failure] = agent["trial_failures"]["with_skill"]
    assert "structural limits" in failure["reason"]
    persisted = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json").read_text(
            encoding="utf-8"
        )
    )
    assert persisted["evaluation_status"] == "failed"
    assert "structural limits" in persisted["evaluation_errors"]["collector"]
    assert "details" not in persisted


@pytest.mark.parametrize(
    "invalid_reward",
    [float("nan"), 10**400],
    ids=["nan", "overflowing-integer"],
)
def test_invalid_step_reward_number_cannot_bypass_missing_root_fail_closed(
    tmp_path: Path,
    invalid_reward: float | int,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = _write_actual_harbor_022_result(job_dir, reward=1.0, step_rewards=(1.0,))
    trial_result_path = job_dir / trial_name / "result.json"
    trial_result = json.loads(trial_result_path.read_text(encoding="utf-8"))
    trial_result["verifier_result"] = None
    trial_result["step_results"][0]["verifier_result"]["rewards"] = {"overall": invalid_reward}
    trial_result_path.write_text(json.dumps(trial_result), encoding="utf-8")
    step_reward_path = job_dir / trial_name / "steps" / "step-1" / "verifier" / "reward.json"
    step_reward_path.unlink()

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    agent = results["agents"]["opencode"]
    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    [failure] = agent["trial_failures"]["with_skill"]
    assert "missing" in failure["reason"]
    persisted = json.loads(
        (tmp_path / "results" / "opencode" / "with-skill" / "trials" / trial_name / "reward.json").read_text(
            encoding="utf-8"
        ),
        parse_constant=lambda value: (_ for _ in ()).throw(AssertionError(value)),
    )
    assert persisted["evaluation_status"] == "failed"
    assert "missing" in persisted["evaluation_errors"]["collector"]


def test_unexpected_case_fails_execution_coverage(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "case-evil__attempt"
    verifier = job_dir / trial_name / "verifier"
    verifier.mkdir(parents=True)
    (verifier / "reward.json").write_text(
        json.dumps({"overall": 1.0, "entry_id": "case-evil"}),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "failed"
    assert any("Unexpected scored cases: case-evil" in error for error in results["execution_errors"])


CASES = ("case-a", "case-b")


def _write_reward(
    jobs_dir: Path,
    *,
    variant: str,
    case_id: str,
    attempt: int,
    score: float = 0.25,
    steps: tuple[str, ...] = (),
    trial_name: str | None = None,
    include_entry_id: bool = True,
    result_task_name: str | None = None,
    result_task_path: str | None = None,
) -> None:
    trial = jobs_dir / f"demo-opencode-{variant}" / (trial_name or f"{case_id}_attempt{attempt:03d}")
    verifier_dirs = [trial / "steps" / step / "verifier" for step in steps] or [trial / "verifier"]
    reward = {
        "overall": score,
        "security": score,
        "skill_execution": score,
        "skill_efficiency": score,
        "accuracy": score,
        "goal_accuracy": score,
        "behavior_check": score,
    }
    if include_entry_id:
        reward["entry_id"] = case_id
    for verifier_dir in verifier_dirs:
        verifier_dir.mkdir(parents=True, exist_ok=True)
        (verifier_dir / "reward.json").write_text(json.dumps(reward), encoding="utf-8")
    if result_task_name is not None or result_task_path is not None:
        result: dict[str, object] = {"trial_name": trial.name}
        if result_task_name is not None:
            result["task_name"] = result_task_name
        if result_task_path is not None:
            result["task_id"] = {"path": result_task_path}
            result["config"] = {"task": {"path": result_task_path}}
        (trial / "result.json").write_text(
            json.dumps(result),
            encoding="utf-8",
        )


def _write_variant_job_results(jobs_dir: Path, variants: tuple[str, ...] = ("with", "without")) -> None:
    """Persist a complete Harbor job result covering every staged trial directory."""
    for variant in variants:
        job_dir = jobs_dir / f"demo-opencode-{variant}"
        if not job_dir.is_dir():
            continue
        trial_names = sorted(path.name for path in job_dir.iterdir() if path.is_dir())
        _write_complete_job_result(job_dir, trial_names)


def _collect(tmp_path: Path, **kwargs: object) -> dict[str, object]:
    options: dict[str, object] = {
        "n_attempts": 2,
        "expected_cases": 2,
        "expected_case_ids": list(CASES),
    }
    options.update(kwargs)
    return collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=tmp_path / "jobs",
        **options,
    )


def test_stop_on_pass_does_not_report_intentionally_skipped_attempts(tmp_path: Path) -> None:
    for variant in ("with", "without"):
        for case_id in CASES:
            _write_reward(tmp_path / "jobs", variant=variant, case_id=case_id, attempt=1, score=1.0)
    _write_variant_job_results(tmp_path / "jobs")

    result = _collect(tmp_path, n_attempts=3, stop_on_pass=True)

    assert result["execution_status"] == "succeeded"
    assert result["expected_attempts"] == 4
    assert result["scored_attempts"] == 4


def test_complete_ab_run_records_paired_pass_evidence(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=1, score=1.0)
    _write_reward(jobs_dir, variant="with", case_id="case-b", attempt=1, score=1.0)
    _write_reward(jobs_dir, variant="without", case_id="case-a", attempt=1, score=0.0)
    _write_reward(jobs_dir, variant="without", case_id="case-b", attempt=1, score=1.0)
    _write_variant_job_results(jobs_dir)

    result = _collect(tmp_path, n_attempts=1)

    assert result["execution_status"] == "succeeded"
    pass_at_k = result["agents"]["opencode"]["pass_at_k"]
    assert pass_at_k["with_skill"]["rate_interval"]["confidence_level"] == 0.95
    paired = pass_at_k["lift"]["paired_comparison"]
    assert paired["pairing_status"] == "complete"
    assert paired["paired_cases"] == 2
    assert paired["with_skill_only_pass"] == 1
    assert paired["without_skill_only_pass"] == 0
    assert paired["paired_rate_delta"] == 0.5
    assert paired["mcnemar_exact"]["p_value"] == 1.0

    persisted = json.loads((tmp_path / "results/opencode/pass_at_k_lift.json").read_text(encoding="utf-8"))
    assert persisted["delta"] == 0.5
    assert persisted["count_derived_delta"] == 0.5
    assert persisted["paired_comparison"] == paired


def test_per_step_judge_failures_deduplicate_with_an_errored_attempt(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    step_names = ("first", "second", "third")
    _write_reward(
        jobs_dir,
        variant="with",
        case_id="case-a",
        attempt=1,
        steps=step_names,
    )
    for step_name in step_names:
        reward_path = (
            jobs_dir / "demo-opencode-with" / "case-a_attempt001" / "steps" / step_name / "verifier" / "reward.json"
        )
        reward = json.loads(reward_path.read_text(encoding="utf-8"))
        reward["evaluation_status"] = "failed"
        reward["evaluation_errors"] = {"accuracy": "judge response failed"}
        reward_path.write_text(json.dumps(reward), encoding="utf-8")

    errored_attempt = jobs_dir / "demo-opencode-with" / "case-a_attempt002"
    errored_attempt.mkdir(parents=True)
    (errored_attempt / "exception.txt").write_text("attempt errored", encoding="utf-8")
    for attempt in (1, 2):
        _write_reward(jobs_dir, variant="with", case_id="case-b", attempt=attempt)
    for case_id in CASES:
        for attempt in (1, 2):
            _write_reward(jobs_dir, variant="without", case_id=case_id, attempt=attempt)
    _write_variant_job_results(jobs_dir)

    result = _collect(tmp_path)
    condition = result["agents"]["opencode"]["conditions"]["with_skill"]

    assert condition["expected_attempts"] == 4
    assert condition["scored_attempts"] == 2
    assert condition["judge_failures"] == 1
    assert all(
        set(failure) == {"trial", "reason"} for failure in result["agents"]["opencode"]["trial_failures"]["with_skill"]
    )
    assert "1 judge failure" in render_result(result)


def test_result_derived_case_ids_exercise_partial_pairing_through_collector(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(
        jobs_dir,
        variant="with",
        case_id="unused",
        attempt=1,
        score=1.0,
        trial_name="opaque-with-shared",
        include_entry_id=False,
        result_task_name="suite/shared",
    )
    _write_reward(
        jobs_dir,
        variant="with",
        case_id="unused",
        attempt=1,
        score=1.0,
        trial_name="opaque-with-only",
        include_entry_id=False,
        result_task_name="suite/with-only",
    )
    _write_reward(
        jobs_dir,
        variant="without",
        case_id="unused",
        attempt=1,
        score=0.0,
        trial_name="opaque-without-shared",
        include_entry_id=False,
        result_task_name="suite/shared",
    )
    _write_reward(
        jobs_dir,
        variant="without",
        case_id="unused",
        attempt=1,
        score=0.0,
        trial_name="opaque-without-only",
        include_entry_id=False,
        result_task_name="suite/without-only",
    )
    _write_variant_job_results(jobs_dir)

    result = _collect(tmp_path, n_attempts=1, expected_cases=2, expected_case_ids=None)

    assert result["execution_status"] == "succeeded"
    paired = result["agents"]["opencode"]["pass_at_k"]["lift"]["paired_comparison"]
    assert paired["pairing_status"] == "partial"
    assert paired["paired_cases"] == 1
    assert paired["with_skill_unpaired_case_ids"] == ["with-only"]
    assert paired["without_skill_unpaired_case_ids"] == ["without-only"]
    assert "mcnemar_exact" not in paired


def test_legacy_result_identity_prefers_task_path_without_trusted_selector_mapping() -> None:
    result = {
        "task_name": "publisher/logical-native-id",
        "task_id": {"path": "/trusted/staging/native-selector"},
        "config": {"task": {"path": "/trusted/staging/native-selector"}},
    }

    # Without a runner-owned selector map, Harbor's persisted task directory is the
    # canonical identity; repository-prefixed task names are only a fallback.
    assert collector_module._entry_id_from_harbor_result(result) == "native-selector"


def test_legacy_result_identity_falls_back_to_task_name_without_task_path() -> None:
    result = {"task_name": "publisher/logical-native-id"}

    assert collector_module._entry_id_from_harbor_result(result) == "logical-native-id"


def test_trusted_selector_mapping_ignores_task_name_and_unmapped_paths() -> None:
    result = {
        "task_name": "publisher/victim-case",
        "task_id": {"path": "/trusted/staging/native-selector"},
        "config": {"task": {"path": "/trusted/staging/native-selector"}},
    }

    assert collector_module._entry_id_from_harbor_result(result, {"native-selector": "logical-id"}) == "logical-id"
    assert collector_module._entry_id_from_harbor_result(result, {"other-selector": "other-id"}) == ""


@pytest.mark.parametrize("separator", ["-", "_"])
def test_attempt_like_legacy_identities_are_not_generated_attempt_suffixes(separator: str) -> None:
    reward = {
        "entry_id": f"logical{separator}attempt7",
        "_trial_root_name": f"selector{separator}attempt2",
        "_trial_name": f"display{separator}attempt9",
    }

    assert collector_module._attempt_ordinal(reward) is None


def test_legacy_truncated_name_with_unbound_attempt_text_is_not_trusted() -> None:
    trial_name = f"truncated-selector__attempt9__{'a' * 16}"

    assert collector_module._structural_attempt_ordinal(trial_name, "selector-attempt9") is None


def test_trusted_task_selector_mapping_does_not_parse_attempt_like_identities_as_ordinals(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    for variant, score in (("with", 1.0), ("without", 0.0)):
        _write_reward(
            jobs_dir,
            variant=variant,
            case_id="reward-attempt4",
            attempt=1,
            score=score,
            # Harbor 0.22 trial names contain the task selector plus a random
            # suffix, not a semantic attempt ordinal.
            trial_name="selector-attempt2__AbCd123",
            result_task_name="publisher/display-attempt9",
            result_task_path=f"/trusted/staging/{variant}/selector-attempt2",
        )
    _write_variant_job_results(jobs_dir)

    result = _collect(
        tmp_path,
        n_attempts=1,
        expected_cases=1,
        expected_case_ids=["logical-attempt7"],
        case_id_by_task_selector={"selector-attempt2": "logical-attempt7"},
    )

    assert result["execution_status"] == "succeeded"
    pass_at_k = result["agents"]["opencode"]["pass_at_k"]
    assert list(pass_at_k["with_skill"]["cases"]) == ["logical-attempt7"]
    assert list(pass_at_k["without_skill"]["cases"]) == ["logical-attempt7"]
    assert pass_at_k["lift"]["paired_comparison"]["pairing_status"] == "complete"
    for variant in ("with-skill", "without-skill"):
        [trial] = (tmp_path / "results" / "opencode" / variant / "trials").iterdir()
        persisted = json.loads((trial / "reward.json").read_text(encoding="utf-8"))
        assert persisted["entry_id"] == "logical-attempt7"
        assert not any(key.startswith("_") for key in persisted)


def test_trusted_task_selector_mapping_uses_structural_attempt_for_custom_only_stop_on_pass(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_names: list[str] = []
    for attempt, score, suffix in ((1, 0.0, "AbCd123"), (2, 1.0, "EfGh456")):
        trial_name = f"demo-opencode-with-selector-attempt2-attempt{attempt:03d}__selector-attempt2__{suffix}"
        trial_names.append(trial_name)
        verifier_dir = job_dir / trial_name / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.json").write_text(
            json.dumps(
                {
                    "overall": score,
                    "metric_set": "custom_only",
                    "custom_metrics": {"native_quality": {"score": score}},
                }
            ),
            encoding="utf-8",
        )
        (job_dir / trial_name / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": trial_name,
                    "task_name": "publisher/display-attempt9",
                    "task_id": {"path": "/trusted/staging/selector-attempt2"},
                    "config": {"task": {"path": "/trusted/staging/selector-attempt2"}},
                }
            ),
            encoding="utf-8",
        )
    _write_complete_job_result(job_dir, trial_names)

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=3,
        stop_on_pass=True,
        expected_cases=1,
        expected_case_ids=["logical-attempt7"],
        case_id_by_task_selector={"selector-attempt2": "logical-attempt7"},
    )

    assert result["execution_status"] == "succeeded"
    assert result["expected_attempts"] == 2
    assert result["scored_attempts"] == 2
    with_skill = result["agents"]["opencode"]["pass_at_k"]["with_skill"]
    assert list(with_skill["cases"]) == ["logical-attempt7"]
    case = with_skill["cases"]["logical-attempt7"]
    assert case["first_pass_attempt"] == 2
    assert case["attempts_used"] == 2
    assert case["attempts_skipped"] == 1


def test_unknown_trusted_selector_cannot_score_as_grader_authored_logical_case(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(
        jobs_dir,
        variant="with",
        case_id="logical-id",
        attempt=1,
        score=1.0,
        result_task_name="publisher/logical-id",
        result_task_path="/trusted/staging/unexpected-selector",
    )
    _write_variant_job_results(jobs_dir, variants=("with",))

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=1,
        expected_cases=1,
        expected_case_ids=["logical-id"],
        case_id_by_task_selector={"expected-selector": "logical-id"},
    )

    assert result["execution_status"] == "failed"
    assert result["scored_attempts"] == 0
    assert result["agents"]["opencode"]["pass_at_k"]["with_skill"] == {}
    [persisted_reward_path] = (tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json")
    persisted_reward = json.loads(persisted_reward_path.read_text(encoding="utf-8"))
    assert persisted_reward["entry_id"] == "unknown"
    assert persisted_reward["evaluation_status"] == "failed"


@pytest.mark.parametrize("trial_result_state", ["missing", "malformed", "oversized"])
def test_trusted_selector_mapping_rejects_sidecar_reward_without_readable_trial_result(
    tmp_path: Path,
    trial_result_state: str,
) -> None:
    jobs_dir = tmp_path / "jobs"
    trial_name = "expected-selector_attempt001"
    _write_reward(
        jobs_dir,
        variant="with",
        case_id="logical-id",
        attempt=1,
        score=1.0,
        trial_name=trial_name,
    )
    trial_result = jobs_dir / "demo-opencode-with" / trial_name / "result.json"
    if trial_result_state == "malformed":
        trial_result.write_text("{not-json", encoding="utf-8")
    elif trial_result_state == "oversized":
        trial_result.write_text(
            "x" * (collector_module.DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES + 1),
            encoding="utf-8",
        )
    _write_variant_job_results(jobs_dir, variants=("with",))

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=1,
        expected_cases=1,
        expected_case_ids=["logical-id"],
        case_id_by_task_selector={"expected-selector": "logical-id"},
    )

    assert result["execution_status"] == "failed"
    assert result["scored_attempts"] == 0
    assert result["agents"]["opencode"]["pass_at_k"]["with_skill"] == {}
    [persisted_reward_path] = (tmp_path / "results" / "opencode" / "with-skill" / "trials").glob("*/reward.json")
    persisted_reward = json.loads(persisted_reward_path.read_text(encoding="utf-8"))
    assert persisted_reward["entry_id"] == "unknown"
    assert persisted_reward["evaluation_status"] == "failed"


def test_task_selector_mapping_rejects_duplicate_logical_case_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unique logical case identities"):
        _collect(
            tmp_path,
            expected_case_ids=["logical-id"],
            case_id_by_task_selector={"selector-a": "logical-id", "selector-b": "logical-id"},
        )


@pytest.mark.parametrize(
    ("expected_case_ids", "mapping"),
    [
        (["logical-a", "logical-b"], {"Selector": "logical-a", "selector": "logical-b"}),
        (["Logical", "logical"], {"selector-a": "Logical", "selector-b": "logical"}),
        (["logical-id", "logical-id"], {"selector": "logical-id"}),
    ],
    ids=["selector-collision", "logical-id-collision", "duplicate-expected-id"],
)
def test_task_selector_mapping_rejects_cross_platform_identity_ambiguity(
    tmp_path: Path,
    expected_case_ids: list[str],
    mapping: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match=r"duplicate|collid|unique"):
        _collect(
            tmp_path,
            expected_case_ids=expected_case_ids,
            case_id_by_task_selector=mapping,
        )


@pytest.mark.parametrize(
    "result",
    [
        {"task_id": {"path": "/trusted/staging/unexpected-selector"}},
        {},
        {
            "task_id": {"path": "/trusted/staging/expected-selector"},
            "config": {"task": {"path": "/trusted/staging/conflicting-selector"}},
        },
        {
            "task_id": {"path": "/trusted/first/expected-selector"},
            "config": {"task": {"path": "/trusted/second/expected-selector"}},
        },
    ],
    ids=[
        "unknown-selector",
        "missing-selector",
        "conflicting-selector-sources",
        "same-basename-conflicting-paths",
    ],
)
def test_trusted_task_selector_mapping_invalidates_unresolved_authored_identity(
    result: dict[str, object],
) -> None:
    reward: dict[str, object] = {
        "entry_id": "logical-id",
        "overall": 1.0,
    }

    collector_module._apply_harbor_result_case_identity(
        reward,
        result,
        {"expected-selector": "logical-id"},
    )

    assert reward.get("entry_id") != "logical-id"
    assert collector_module._reward_identity_is_publishable(reward) is False


def test_stop_on_pass_records_skipped_attempts_in_pass_summary(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=1, score=0.2)
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=2, score=1.0)
    _write_variant_job_results(jobs_dir, variants=("with",))

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=3,
        stop_on_pass=True,
        expected_cases=1,
        expected_case_ids=["case-a"],
    )

    pass_at_k = result["agents"]["opencode"]["pass_at_k"]["with_skill"]
    assert pass_at_k["stop_on_pass"] is True
    case = pass_at_k["cases"]["case-a"]
    assert case["passed"] is True
    assert case["first_pass_attempt"] == 2
    assert case["attempts_used"] == 2
    assert case["attempts_skipped"] == 1
    assert case["attempts_missing"] == 0
    assert result["attempt_policy"]["stop_on_pass"] is True
    assert result["execution_status"] == "succeeded"


def test_stop_on_pass_rejects_a_lone_late_attempt(tmp_path: Path) -> None:
    _write_reward(tmp_path / "jobs", variant="with", case_id="case-a", attempt=3, score=1.0)
    _write_variant_job_results(tmp_path / "jobs", variants=("with",))

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=3,
        stop_on_pass=True,
        expected_cases=1,
        expected_case_ids=["case-a"],
    )

    assert result["execution_status"] == "failed"
    assert result["expected_attempts"] == 3
    assert result["scored_attempts"] == 1


def test_stop_on_pass_rejects_failed_attempt_before_pass(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=1, score=1.0)
    failed_trial = jobs_dir / "demo-opencode-with/case-a_attempt001"
    (failed_trial / "result.json").write_text(
        json.dumps(
            {
                "exception_info": {
                    "exception_type": "TaskFailure",
                    "exception_message": "attempt one crashed",
                }
            }
        ),
        encoding="utf-8",
    )
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=2, score=1.0)
    _write_variant_job_results(jobs_dir, variants=("with",))

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=3,
        stop_on_pass=True,
        expected_cases=1,
        expected_case_ids=["case-a"],
    )

    assert result["execution_status"] == "failed"
    assert result["agents"]["opencode"]["trial_failures"]["with_skill"]


def _crash_attempt(jobs_dir: Path, *, variant: str, case_id: str, attempt: int) -> None:
    """Leave one attempt as an unrecovered agent crash instead of a scored trial."""
    _write_reward(jobs_dir, variant=variant, case_id=case_id, attempt=attempt, score=1.0)
    failure = {"exception_info": {"exception_type": "TaskFailure", "exception_message": "attempt crashed"}}
    (jobs_dir / f"demo-opencode-{variant}" / f"{case_id}_attempt{attempt:03d}" / "result.json").write_text(
        json.dumps(failure), encoding="utf-8"
    )


@pytest.mark.parametrize("crashed_variant", ["with", "without"])
def test_stop_on_pass_crash_before_pass_is_missing_not_skipped(tmp_path: Path, crashed_variant: str) -> None:
    jobs_dir = tmp_path / "jobs"
    for variant in ("with", "without"):
        if variant == crashed_variant:
            _crash_attempt(jobs_dir, variant=variant, case_id="case-a", attempt=1)
            _write_reward(jobs_dir, variant=variant, case_id="case-a", attempt=2, score=1.0)
        else:
            _write_reward(jobs_dir, variant=variant, case_id="case-a", attempt=1, score=1.0)
    _write_variant_job_results(jobs_dir)

    result = _collect(tmp_path, n_attempts=3, stop_on_pass=True, expected_cases=1, expected_case_ids=["case-a"])

    agent = result["agents"]["opencode"]
    arm = f"{crashed_variant}_skill"
    other_arm = "without_skill" if crashed_variant == "with" else "with_skill"
    assert agent["conditions"][arm]["execution_status"] == "failed"
    assert (agent["conditions"][arm]["scored_attempts"], agent["conditions"][arm]["expected_attempts"]) == (1, 2)
    partial = agent["pass_at_k"][arm]
    assert partial["rate"] is None
    case = partial["cases"]["case-a"]
    assert case["passed"] is True and case["first_pass_attempt"] == 2
    assert case["attempts_used"] == 1
    # Attempt 1 crashed (a failed attempt, not a skipped one); only attempt 3 was never needed.
    assert case["attempts_missing"] == 1
    assert case["attempts_skipped"] == 1
    # A pass that needed no earlier retry still skips the unused attempts on the healthy arm.
    healthy = agent["pass_at_k"][other_arm]["cases"]["case-a"]
    assert (healthy["attempts_missing"], healthy["attempts_skipped"]) == (0, 2)


@pytest.mark.parametrize(
    ("outcomes", "denied", "missing", "skipped"),
    [
        pytest.param({1: "crash", 3: "pass"}, [2], 1, 0, id="crash-then-denied-slot-then-pass"),
        pytest.param({2: "crash", 3: "pass"}, [1], 1, 0, id="denied-first-slot-then-crash-then-pass"),
        pytest.param({1: "fail", 3: "pass"}, [2], 0, 0, id="scored-fail-then-denied-slot-then-pass"),
        pytest.param({2: "pass"}, [1], 0, 1, id="denied-first-slot-then-pass"),
        pytest.param({1: "pass"}, [2], 0, 1, id="pass-then-denied-slot"),
    ],
)
def test_stop_on_pass_budget_denied_slots_are_neither_missing_nor_skipped(
    tmp_path: Path, outcomes: dict[int, str], denied: list[int], missing: int, skipped: int
) -> None:
    jobs_dir = tmp_path / "jobs"
    for attempt, outcome in outcomes.items():
        if outcome == "crash":
            _crash_attempt(jobs_dir, variant="with", case_id="case-a", attempt=attempt)
        else:
            _write_reward(
                jobs_dir, variant="with", case_id="case-a", attempt=attempt, score=1.0 if outcome == "pass" else 0.2
            )
    _write_variant_job_results(jobs_dir, variants=("with",))
    not_run = [
        {"agent": "opencode", "arm": "with", "case_id": "case-a", "attempt": attempt, "reason": "budget_exhausted"}
        for attempt in denied
    ]

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=3,
        stop_on_pass=True,
        expected_cases=1,
        expected_case_ids=["case-a"],
        budget_not_run=not_run,
    )

    case = result["agents"]["opencode"]["pass_at_k"]["with_skill"]["cases"]["case-a"]
    assert case["passed"] is True
    assert (case["attempts_missing"], case["attempts_skipped"]) == (missing, skipped)


def test_multistep_stop_on_pass_uses_authoritative_root_reward(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=1, score=1.0, steps=("prepare",))
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=1, score=0.0, steps=("finish",))
    trial = jobs_dir / "demo-opencode-with/case-a_attempt001"
    (trial / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "case-a_attempt001",
                "task_name": "case-a",
                "verifier_result": {"rewards": {"overall": 0.5}},
                "step_results": [
                    {"step_name": "prepare", "verifier_result": {"rewards": {"overall": 1.0}}},
                    {"step_name": "finish", "verifier_result": {"rewards": {"overall": 0.0}}},
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_variant_job_results(jobs_dir, variants=("with",))

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=2,
        pass_threshold=0.75,
        stop_on_pass=True,
        expected_cases=1,
        expected_case_ids=["case-a"],
    )

    agent = result["agents"]["opencode"]
    assert result["execution_status"] == "failed"
    assert result["expected_attempts"] == 2
    assert result["scored_attempts"] == 1
    partial = agent["pass_at_k"]["with_skill"]
    assert partial["rate"] is None
    assert partial["attempts_used"] == 1
    assert partial["cases"]["case-a"]["attempts_missing"] == 1


def test_duplicate_logical_attempt_ordinals_fail(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(jobs_dir, variant="with", case_id="case-a", attempt=1)
    _write_reward(
        jobs_dir,
        variant="with",
        case_id="case-a",
        attempt=1,
        trial_name="copy-case-a_attempt001",
    )
    _write_variant_job_results(jobs_dir, variants=("with",))

    result = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=2,
        expected_cases=1,
        expected_case_ids=["case-a"],
    )

    assert result["execution_status"] == "failed"
    assert any("duplicate attempt ordinals" in str(error) for error in result["execution_errors"])


def test_structured_opencode_resource_exhaustion_invalidates_no_trajectory_reward(tmp_path: Path) -> None:
    """A provider error event is an agent failure even when Harbor exits cleanly."""
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "managing-teams-001__attempt"
    trial_dir = job_dir / trial_name
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "verifier").mkdir()
    (trial_dir / "agent" / "opencode.txt").write_text(
        json.dumps(
            {
                "type": "error",
                "error": {
                    "name": "UnknownError",
                    "data": {"message": '"ResourceExhausted: Worker local total request limit reached (32/32)"'},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (trial_dir / "verifier" / "reward.json").write_text(
        json.dumps(
            {
                "overall": 0.0,
                "entry_id": "skillevaluator-managing-teams-001",
                "error": "No trajectory or reconstructible agent log",
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "task_name": "nvidia/skillevaluator-managing-teams-001",
                "trial_name": trial_name,
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["managing-teams-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert opencode["num_trials_with"] == 0
    assert opencode["agent_runtime_failures"]["with_skill"] == [
        {
            "trial": trial_name,
            "reason": "ResourceExhausted: Worker local total request limit reached (32/32)",
        }
    ]
    errors = opencode["conditions"]["with_skill"]["execution_errors"]
    assert any("ResourceExhausted: Worker local total request limit reached (32/32)" in error for error in errors)
    assert not any("Unexpected scored cases" in error for error in errors)


def test_expected_case_normalizes_generated_skillevaluator_task_prefix(tmp_path: Path) -> None:
    """Fallback task metadata must not replace the original staged case id."""
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_name = "managing-teams-001__attempt"
    verifier_dir = job_dir / trial_name / "verifier"
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "reward.json").write_text(
        json.dumps({"overall": 0.5, "entry_id": "skillevaluator-managing-teams-001"}),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["managing-teams-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "succeeded"
    assert results["agents"]["opencode"]["pass_at_k"]["with_skill"]["extra_cases"] == []


def test_oversized_reward_identities_fail_without_partial_or_oversized_outputs(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    huge_ids = ["a" * 1_100_000, "b" * 1_100_000]
    trial_names: list[str] = []
    for index, huge_id in enumerate(huge_ids, start=1):
        trial_name = f"case-{index:03d}_attempt001"
        _write_reward(
            jobs_dir,
            variant="with",
            case_id=huge_id,
            attempt=1,
            score=1.0,
            trial_name=trial_name,
        )
        trial_names.append(trial_name)
    _write_complete_job_result(jobs_dir / "demo-opencode-with", trial_names)

    results = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=1,
        expected_cases=2,
        expected_case_ids=["case-001", "case-002"],
        expected_trials=2,
    )
    summary_path = tmp_path / "results/opencode/with-skill/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    assert summary["execution_status"] == "failed"
    assert summary["scored_attempts"] == 0
    assert summary_path.stat().st_size < collector_module.GENERATED_JSON_MAX_BYTES
    encoded_results = json.dumps(results, separators=(",", ":"))
    encoded_summary = json.dumps(summary, separators=(",", ":"))
    assert huge_ids[0][:1024] not in encoded_results + encoded_summary
    assert huge_ids[1][:1024] not in encoded_results + encoded_summary


@pytest.mark.parametrize(
    "credential_id",
    [
        "sk-abcdefghijk",
        "case-sk-abcdefghijk",
        "case_nvapi-abcdefghijk",
        "case-ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    ],
)
def test_credential_shaped_reward_identity_is_never_an_aggregate_key(
    tmp_path: Path,
    credential_id: str,
) -> None:
    jobs_dir = tmp_path / "jobs"
    _write_reward(
        jobs_dir,
        variant="with",
        case_id=credential_id,
        attempt=1,
        score=1.0,
        trial_name="case-001_attempt001",
    )
    _write_complete_job_result(jobs_dir / "demo-opencode-with", ["case-001_attempt001"])

    results = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=1,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )
    generated_json = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "results").rglob("*.json"))

    assert results["execution_status"] == "failed"
    assert results["scored_attempts"] == 0
    assert credential_id not in json.dumps(results, separators=(",", ":"))
    assert credential_id not in generated_json


def test_credential_shaped_trial_name_uses_collision_safe_output_alias(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    credential_trial = "case-sk-abcdefghijk"
    _write_reward(
        jobs_dir,
        variant="with",
        case_id="case-a",
        attempt=1,
        score=1.0,
        trial_name=credential_trial,
    )
    _write_complete_job_result(jobs_dir / "demo-opencode-with", [credential_trial])

    results = _collect(
        tmp_path,
        skip_baseline=True,
        n_attempts=1,
        expected_cases=1,
        expected_case_ids=["case-a"],
        expected_trials=1,
    )
    results_root = tmp_path / "results"
    generated_json = "".join(path.read_text(encoding="utf-8") for path in results_root.rglob("*.json"))
    trial_dirs = [path.name for path in (results_root / "opencode/with-skill/trials").iterdir()]

    assert results["execution_status"] == "succeeded"
    assert credential_trial not in json.dumps(results, separators=(",", ":"))
    assert credential_trial not in generated_json
    assert credential_trial not in trial_dirs
    assert trial_dirs == ["skillevaluator-trial-collision-000001"]


@pytest.mark.parametrize("trusted_map", [None, {"native-selector": "logical-case"}])
def test_grader_authored_reward_cannot_set_collector_identity_controls(
    tmp_path: Path,
    trusted_map: dict[str, str] | None,
) -> None:
    trial = tmp_path / "job" / "native-selector__abc1234"
    verifier_dir = trial / "verifier"
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "reward.json").write_text(
        json.dumps(
            {
                "overall": 1.0,
                "entry_id": "victim-case-attempt3",
                "_authoritative_entry_id": True,
                "_result_entry_id": "victim-case",
                "_arm_suffix": "-attempt3",
                "_trusted_case_identity_unresolved": False,
            }
        ),
        encoding="utf-8",
    )
    (trial / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial.name,
                "task_id": {"path": "/trusted/staging/native-selector"},
                "config": {"task": {"path": "/trusted/staging/native-selector"}},
            }
        ),
        encoding="utf-8",
    )

    [reward] = collector_module._extract_rewards(tmp_path / "job", trusted_map)

    assert "_result_entry_id" not in reward
    assert "_arm_suffix" not in reward
    if trusted_map is None:
        # Legacy callers keep a grader-authored entry_id, but only as a
        # non-authoritative value that is canonicalized like any other.
        assert "_authoritative_entry_id" not in reward
        assert collector_module._entry_id(reward) == "victim-case"
    else:
        assert reward["entry_id"] == "logical-case"
        assert reward["_authoritative_entry_id"] is True
        assert collector_module._entry_id(reward) == "logical-case"


@pytest.mark.parametrize(
    "exception_type",
    ["VerifierTimeoutError", "EnvironmentStartTimeoutError", "VerifierOutputParseError", "RewardFileNotFoundError"],
)
@pytest.mark.parametrize("multistep", [False, True])
def test_harbor_verifier_and_environment_failures_are_unscored_not_agent_failures(
    tmp_path: Path,
    exception_type: str,
    multistep: bool,
) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    _write_actual_harbor_022_result(
        job_dir,
        reward=1.0,
        exception_type=None if multistep else exception_type,
        step_rewards=(1.0, 1.0) if multistep else None,
        step_exception_type=exception_type if multistep else None,
    )

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    opencode = results["agents"]["opencode"]
    assert opencode["num_trials_with"] == 0
    assert opencode["agent_runtime_failures"]["with_skill"] == []
    assert results["execution_status"] == "failed"


_ADDRESS_POOL_NOTE_START = "Docker has no free network address pools."


def _compose_network_failure(docker_error: str) -> str:
    """Shape a secure Compose failure: the long command line comes before Docker's own error."""
    command = " ".join(["docker compose --project-name case-001__attempt__env -f /tmp/task/compose.yaml up"] * 12)
    return (
        "Docker compose command failed for environment case-001. "
        f"Command: {command}. Return code: 1. Stdout: . "
        f"Stderr: failed to create network case-001__attempt__env_default: Error response from daemon: {docker_error}."
    )


@pytest.mark.parametrize(
    "docker_error",
    (
        "all predefined address pools have been fully subnetted",
        "could not find an available, non-overlapping IPv4 address pool among the defaults to assign to the network",
        "ALL PREDEFINED ADDRESS POOLS HAVE BEEN FULLY SUBNETTED",
    ),
)
def test_docker_address_pool_exhaustion_is_named_before_the_reason_cut(docker_error: str) -> None:
    message = _compose_network_failure(docker_error)
    assert message.casefold().index("address pool") > 600

    exception_type, reason = collector_module._exception_details(
        {"exception_type": "RuntimeError", "exception_message": message}
    )

    assert exception_type == "RuntimeError"
    assert reason.startswith(f"RuntimeError: {_ADDRESS_POOL_NOTE_START} ")
    assert "`docker network ls --filter label=com.docker.compose.project`" in reason
    assert "prune" not in reason
    assert len(reason) == 600


def test_docker_address_pool_note_removes_trial_containers_before_networks() -> None:
    # A leftover container still attached to its network makes `docker network rm` fail.
    _, reason = collector_module._exception_details(
        {
            "exception_type": "RuntimeError",
            "exception_message": _compose_network_failure("all predefined address pools have been fully subnetted"),
        }
    )
    note = reason.split("RuntimeError: ", 1)[1].split(" Docker compose command failed", 1)[0]

    assert "`docker ps -a --filter label=com.docker.compose.project`" in note
    assert "`docker network ls --filter label=com.docker.compose.project`" in note
    assert "check their names" in note
    assert note.index("`docker rm -f`") < note.index("`docker network rm`")
    assert note.endswith("; or lower --n-concurrent or --max-agents.")
    assert "prune" not in note


def test_docker_address_pool_note_without_exception_type() -> None:
    message = (
        "failed to create network case-001__attempt__env_default: "
        "Error response from daemon: all predefined address pools have been fully subnetted"
    )

    _, reason = collector_module._exception_details({"exception_message": message})

    assert reason.startswith(f"{_ADDRESS_POOL_NOTE_START} ")
    assert reason.endswith(message)


@pytest.mark.parametrize(
    "message",
    (
        "Verifier log: Error response from daemon: all predefined address pools have been fully subnetted",
        "all predefined address pools have been fully subnetted; failed to create network demo_default: denied",
    ),
)
def test_docker_address_pool_error_outside_compose_network_creation_gets_no_note(message: str) -> None:
    assert collector_module._exception_details({"exception_type": "RuntimeError", "exception_message": message}) == (
        "RuntimeError",
        f"RuntimeError: {message}",
    )


@pytest.mark.parametrize(
    "exception_type",
    sorted(
        collector_module._AGENT_RUNTIME_EXCEPTION_TYPES | collector_module._UNCONDITIONAL_AGENT_RUNTIME_EXCEPTION_TYPES
    ),
)
def test_agent_runtime_failures_get_no_address_pool_note(exception_type: str) -> None:
    message = _compose_network_failure("all predefined address pools have been fully subnetted")

    assert collector_module._exception_details({"exception_type": exception_type, "exception_message": message}) == (
        exception_type,
        f"{exception_type}: {message}"[:600],
    )


def test_agent_failure_quoting_docker_address_pool_error_keeps_its_reason(tmp_path: Path) -> None:
    # The agent read a log that quotes Docker's error, then failed on its own credential.
    stdout = "\n".join(
        (
            *(f"read fixtures/compose-{index}.log" for index in range(8)),
            "API Error: 401 Unauthorized",
            "fixtures/compose-8.log: failed to create network demo_default: Error response from daemon: "
            "all predefined address pools have been fully subnetted",
        )
    )
    message = f"Command failed (exit 1): opencode run --format json\nstdout: {stdout}\nstderr: exit status 1"
    trial_dir = tmp_path / "case-001__attempt"
    trial_dir.mkdir()
    (trial_dir / "result.json").write_text(
        json.dumps({"exception_info": {"exception_type": "NonZeroAgentExitCodeError", "exception_message": message}}),
        encoding="utf-8",
    )

    reason = _agent_runtime_failure_reason(trial_dir)

    assert reason == f"NonZeroAgentExitCodeError: {message}"
    assert "API Error: 401 Unauthorized" in reason
    assert _ADDRESS_POOL_NOTE_START not in reason


def test_other_docker_network_failures_get_no_address_pool_note() -> None:
    message = "failed to create network case-001__attempt__env_default: permission denied"

    assert collector_module._exception_details({"exception_type": "RuntimeError", "exception_message": message}) == (
        "RuntimeError",
        f"RuntimeError: {message}",
    )


def test_trial_failure_names_docker_address_pool_exhaustion(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "demo-opencode-with"
    trial_dir = job_dir / "case-001__attempt"
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_dir.name,
                "exception_info": {
                    "exception_type": "RuntimeError",
                    "exception_message": _compose_network_failure(
                        "all predefined address pools have been fully subnetted"
                    ),
                },
            }
        ),
        encoding="utf-8",
    )
    _write_complete_job_result(job_dir, [trial_dir.name])

    results = collect_harbor_results(
        skill_name="demo",
        agents=["opencode"],
        output_dir=tmp_path / "results",
        jobs_dir=jobs_dir,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-001"],
        expected_trials=1,
    )

    assert results["execution_status"] == "failed"
    [failure] = results["agents"]["opencode"]["trial_failures"]["with_skill"]
    assert failure["trial"] == "case-001__attempt"
    assert failure["reason"].startswith(f"RuntimeError: {_ADDRESS_POOL_NOTE_START} ")


@pytest.mark.parametrize("variant", ["with", "without"])
@pytest.mark.parametrize(
    "corruption", ["duplicate-ordinal", "excess-ordinal", "unexpected-case", "nonfinite", "unsafe-identity"]
)
def test_partial_integrity_failure_clears_scores(tmp_path: Path, variant: str, corruption: str) -> None:
    jobs = tmp_path / "jobs"
    _write_reward(jobs, variant=variant, case_id="case-a", attempt=1, score=1.0)
    if corruption == "duplicate-ordinal":
        _write_reward(
            jobs, variant=variant, case_id="case-a", attempt=1, score=0.0, trial_name="duplicate-case-a_attempt001"
        )
    elif corruption == "excess-ordinal":
        _write_reward(jobs, variant=variant, case_id="case-a", attempt=3, score=0.0)
    elif corruption == "unexpected-case":
        _write_reward(jobs, variant=variant, case_id="case-extra", attempt=1, score=0.0)
    else:
        _write_reward(jobs, variant=variant, case_id="case-b", attempt=1, score=0.0)
        path = jobs / f"demo-opencode-{variant}/case-b_attempt001/verifier/reward.json"
        reward = json.loads(path.read_text())
        if corruption == "nonfinite":
            reward["accuracy"] = float("nan")
            reward["overall"] = float("nan")
        else:
            reward["entry_id"] = "bad\nidentity"
        path.write_text(json.dumps(reward))
    _write_variant_job_results(jobs, variants=(variant,))
    result = _collect(tmp_path, skip_baseline=variant == "with", skip_with_skill=variant == "without")
    agent = result["agents"]["opencode"]
    arm = f"{variant}_skill"
    assert agent["conditions"][arm]["execution_status"] == "failed"
    assert agent[arm] == {}
    assert agent["pass_at_k"][arm] == {}
    saved = json.loads((tmp_path / "results/opencode" / f"{variant}-skill/summary.json").read_text())
    assert saved["scores"] == {} and saved["pass_at_k"] == {}


@pytest.mark.parametrize("variant", ["with", "without"])
@pytest.mark.parametrize("case_detail_cap", [1, 400])
def test_partial_failed_case_requires_all_attempts(
    tmp_path: Path, variant: str, case_detail_cap: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(collector_module, "PUBLISHED_CASE_DETAILS_MAX", case_detail_cap)
    jobs = tmp_path / "jobs"
    for case_id, scores in {"case-a": [0.0], "case-b": [0.0, 0.0], "case-c": [1.0]}.items():
        for attempt, score in enumerate(scores, start=1):
            _write_reward(jobs, variant=variant, case_id=case_id, attempt=attempt, score=score)
    _write_variant_job_results(jobs, variants=(variant,))
    result = _collect(
        tmp_path,
        skip_baseline=variant == "with",
        skip_with_skill=variant == "without",
        expected_cases=4,
        expected_case_ids=["case-a", "case-b", "case-c", "case-d"],
    )
    partial = result["agents"]["opencode"]["pass_at_k"][f"{variant}_skill"]
    assert partial["passed_cases"] == 1
    assert partial["failed_cases"] == 1
    assert partial["unresolved_cases"] == 2
    assert sum(partial[key] for key in ("passed_cases", "failed_cases", "unresolved_cases")) == partial["total_cases"]
    saved = json.loads((tmp_path / "results/opencode" / f"{variant}-skill/summary.json").read_text())
    assert saved["pass_at_k"] == partial


@pytest.mark.parametrize("variant", ["with", "without"])
def test_partial_extra_case_count_without_expected_ids_clears_scores(tmp_path: Path, variant: str) -> None:
    for case_id in ["case-a", "case-b", "case-extra"]:
        _write_reward(tmp_path / "jobs", variant=variant, case_id=case_id, attempt=1, score=1.0)
    _write_variant_job_results(tmp_path / "jobs", variants=(variant,))
    result = _collect(
        tmp_path,
        skip_baseline=variant == "with",
        skip_with_skill=variant == "without",
        expected_cases=2,
        expected_case_ids=None,
    )
    agent = result["agents"]["opencode"]
    assert agent[f"{variant}_skill"] == {}
    assert agent["pass_at_k"][f"{variant}_skill"] == {}
