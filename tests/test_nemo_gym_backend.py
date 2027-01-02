# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the selectable Tier 3 execution backend and the NeMo Gym adapter."""

from __future__ import annotations

import importlib
import io
import json
import os
import re
import sys
import tomllib
from pathlib import Path

import click
import pytest

from skillevaluator.evaluation.options import EvaluationOptions
from skillevaluator.tier3.case_summary import ERROR, PASS, live_case_marks
from skillevaluator.tier3.harbor.collector import collect_harbor_results
from skillevaluator.tier3.harbor.progress import PlainProgressReporter
from skillevaluator.tier3.nemo_gym.backend import (
    DEFAULT_EXECUTION_BACKEND,
    nemo_gym_bin,
    nemo_gym_capability_errors,
    normalize_backend,
)
from skillevaluator.tier3.nemo_gym.results import rollout_task_name, write_job_from_rollouts
from skillevaluator.tier3.nemo_gym.runner import MODEL_API_KEY_ENV, gym_eval_command, stage_for_gym


@pytest.fixture
def keep_staged_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the staged task folders, which a Gym run removes at the end, for inspection."""
    from skillevaluator.tier3.harbor import artifact_retention

    class _Keep(artifact_retention.HarborArtifactLifecycle):
        def __init__(self, paths: list[Path], *, keep_requested: bool) -> None:
            del keep_requested
            super().__init__(paths, keep_requested=True)

    monkeypatch.setattr(artifact_retention, "HarborArtifactLifecycle", _Keep)


def test_backend_defaults_to_harbor_and_is_forwarded() -> None:
    assert DEFAULT_EXECUTION_BACKEND == "harbor"
    assert normalize_backend(None) == "harbor"
    assert normalize_backend("NeMo-Gym") == "nemo-gym"
    assert EvaluationOptions(skill_path=Path("s")).engine_kwargs()["backend"] == "harbor"


def test_unknown_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown Tier 3 execution backend"):
        normalize_backend("modal")


def test_capability_errors_reject_unsupported_combinations() -> None:
    assert nemo_gym_capability_errors(agents=["codex"], env_mode="docker", grading_mode=None) == []
    errors = nemo_gym_capability_errors(
        agents=["codex", "gemini-cli"],
        env_mode="modal",
        grading_mode=None,
        harbor_keep_jobs=True,
        stop_on_pass=True,
    )
    joined = " | ".join(errors)
    for fragment in ("gemini-cli", "--env-mode docker", "--harbor-keep-jobs", "--stop-on-pass"):
        assert fragment in joined


def test_gym_bin_uses_configured_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gym = tmp_path / "gym"
    gym.write_text("#!/bin/sh\n")
    gym.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(gym))
    assert nemo_gym_bin() == str(gym)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(tmp_path / "missing"))
    assert nemo_gym_bin() is None


def test_gym_command_keeps_api_key_out_of_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_HOST", "172.17.0.1")
    command = gym_eval_command(
        "gym",
        tmp_path / "tasks",
        agent="codex",
        model="m",
        model_url="http://127.0.0.1:9/v1",
        rollouts_path=tmp_path / "r.jsonl",
        n_attempts=2,
        n_concurrent=3,
        sandbox="docker",
    )
    assert command[:4] == ["gym", "eval", "run", str(tmp_path / "tasks")]
    assert command[command.index("--agent") + 1] == "codex_agent"
    assert f"+policy_api_key=${{oc.env:{MODEL_API_KEY_ENV}}}" in command
    assert "+num_repeats=2" in command
    assert command[command.index("--concurrency") + 1] == "3"
    assert "+default_host=172.17.0.1" in command


@pytest.mark.parametrize("agent", ["claude-code", "codex", "opencode", "hermes", "pi"])
def test_gym_claude_command_configures_model_server_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    from skillevaluator.tier3.harbor.local_runtime import PINNED_RUNTIME_VERSIONS

    monkeypatch.setenv(MODEL_API_KEY_ENV, "policy-secret-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")
    command = gym_eval_command(
        "gym",
        tmp_path,
        agent=agent,
        model="policy-model",
        model_url="https://example.com/v1",
        rollouts_path=tmp_path / "rollouts.jsonl",
        n_attempts=1,
        n_concurrent=None,
        sandbox="docker",
    )
    assert "policy-secret-value" not in " ".join(command)
    assert "unrelated-anthropic-secret" not in " ".join(command)
    assert f"+policy_api_key=${{oc.env:{MODEL_API_KEY_ENV}}}" in command
    overrides = [
        "++anthropic_api_key=EMPTY",
        "++claude_code_agent.responses_api_agents.claude_code_agent.model_server="
        "{type:responses_api_models,name:policy_model}",
        "++claude_code_agent.responses_api_agents.claude_code_agent.model=${policy_model_name}",
        "++claude_code_agent.responses_api_agents.claude_code_agent.bare=false",
        "++claude_code_agent.responses_api_agents.claude_code_agent.claude_code_version="
        + PINNED_RUNTIME_VERSIONS["claude-code"],
    ]
    for override in overrides:
        assert (override in command) == (agent == "claude-code")


def _rollout(tmp_path: Path, task: str, attempt: int, overall: float | None) -> dict:
    logs = tmp_path / "gym-logs" / f"{task}-{attempt}"
    logs.mkdir(parents=True)
    if overall is not None:
        (logs / "reward.json").write_text(json.dumps({"overall": overall, "correctness": overall}))
        (logs / "skill_evaluator_reward.json").write_text(json.dumps({"overall": overall}))
    (logs / "trajectory.json").write_text(json.dumps({"schema_version": "ATIF-v1.7", "steps": []}))
    return {
        "_ng_task_id": {"taskset": "t", "task_id": task},
        "episode_id": {"rollout_id": f"r{attempt}", "attempt": 0},
        "reward": 99.0,
        "verifier_return_code": 0 if overall is not None else None,
        "verifier_logs_dir": str(logs),
    }


def test_rollouts_normalize_into_collector_trials(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "calc-codex-with"
    rows = [_rollout(tmp_path, "calc-001", 1, 0.8), _rollout(tmp_path, "calc-002", 1, None)]
    assert rollout_task_name(rows[0]) == "calc-001"
    errors = write_job_from_rollouts(
        rows,
        job_dir,
        eval_name="codex__m",
        task_case_ids={"calc-001": "calc-001", "calc-002": "calc-002"},
        n_attempts=1,
    )
    assert len(errors) == 1 and "calc-002" in errors[0]
    trial = job_dir / "calc-001__gym001"
    reward = json.loads((trial / "verifier" / "reward.json").read_text())
    assert reward["entry_id"] == "calc-001" and reward["overall"] == 0.8
    assert (trial / "agent" / "trajectory.json").is_file()
    assert (trial / "verifier" / "skill_evaluator_reward.json").is_file()
    job = json.loads((job_dir / "result.json").read_text())
    assert job["n_total_trials"] == 2
    assert job["stats"]["n_errors"] == 1
    assert job["stats"]["evals"]["codex__m"]["reward_stats"]["reward"] == {"0.8": ["calc-001__gym001"]}


def test_normalized_gym_jobs_are_read_by_shared_collector(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    for arm, value in (("with", 0.9), ("without", 0.4)):
        write_job_from_rollouts(
            [_rollout(tmp_path / arm, "calc-001", 1, value)],
            jobs / f"calc-codex-{arm}",
            eval_name="codex__m",
            task_case_ids={"calc-001": "calc-001"},
            n_attempts=1,
        )
    results = collect_harbor_results(
        "calc",
        ["codex"],
        tmp_path / "out",
        jobs,
        expected_cases=1,
        expected_case_ids=["calc-001"],
        expected_trials=1,
    )
    agent = results["agents"]["codex"]
    assert agent["overall_with_skill"] == pytest.approx(0.9)
    assert agent["overall_without_skill"] == pytest.approx(0.4)
    assert agent["scored_attempts"]


def test_verifier_case_id_mismatches_are_unscored_by_shared_collector(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    job_dir = jobs / "calc-codex-with"
    task_case_ids = {"case-1": "case-1", "case-2": "case-2"}
    rows = []
    for task, reported_id, score in (("case-1", "case-2", 1.0), ("case-2", "case-1", 0.0)):
        row = _rollout(tmp_path, task, 1, score)
        Path(row["verifier_logs_dir"], "reward.json").write_text(
            json.dumps({"entry_id": reported_id, "overall": score}),
            encoding="utf-8",
        )
        rows.append(row)

    errors = write_job_from_rollouts(
        rows,
        job_dir,
        eval_name="codex__m",
        task_case_ids=task_case_ids,
        n_attempts=1,
    )

    assert errors == [
        "case case-1 attempt 1: the task verifier reported case 'case-2' for staged case 'case-1'",
        "case case-2 attempt 1: the task verifier reported case 'case-1' for staged case 'case-2'",
    ]
    job_result = json.loads((job_dir / "result.json").read_text(encoding="utf-8"))
    assert job_result["stats"]["n_errors"] == 2
    assert job_result["stats"]["evals"]["codex__m"]["n_trials"] == 0
    assert job_result["stats"]["evals"]["codex__m"]["reward_stats"]["reward"] == {}
    for task in task_case_ids:
        trial_result = json.loads((job_dir / f"{task}__gym001" / "result.json").read_text(encoding="utf-8"))
        assert trial_result["verifier_result"] is None
        assert trial_result["exception_info"]["exception_type"] == "NeMoGymEpisodeFailure"

    output_dir = tmp_path / "out"
    results = collect_harbor_results(
        "calc",
        ["codex"],
        output_dir,
        jobs,
        skip_baseline=True,
        expected_cases=2,
        expected_case_ids=list(task_case_ids.values()),
        expected_trials=2,
    )
    agent = results["agents"]["codex"]
    assert results["execution_status"] == "failed"
    assert agent["num_trials_with"] == 0
    assert agent["scored_attempts"] == 0
    assert agent["overall_with_skill"] is None
    assert not list((output_dir / "codex" / "with-skill" / "trials").glob("*/reward.json"))


def test_matching_verifier_case_id_still_scores_through_shared_collector(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    job_dir = jobs / "calc-codex-with"
    row = _rollout(tmp_path, "case-1", 1, 0.75)
    Path(row["verifier_logs_dir"], "reward.json").write_text(
        json.dumps({"entry_id": "case-1", "overall": 0.75}),
        encoding="utf-8",
    )

    errors = write_job_from_rollouts(
        [row],
        job_dir,
        eval_name="codex__m",
        task_case_ids={"case-1": "case-1"},
        n_attempts=1,
    )
    assert errors == []
    normalized_reward = json.loads(
        (job_dir / "case-1__gym001" / "verifier" / "reward.json").read_text(encoding="utf-8")
    )
    assert normalized_reward == {"entry_id": "case-1", "overall": 0.75}

    results = collect_harbor_results(
        "calc",
        ["codex"],
        tmp_path / "out",
        jobs,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-1"],
        expected_trials=1,
    )
    agent = results["agents"]["codex"]
    assert agent["overall_with_skill"] == pytest.approx(0.75)
    assert agent["scored_attempts"] == 1


def test_custom_reward_sidecar_survives_normalization_and_collection(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    job_dir = jobs / "calc-codex-with"
    row = _rollout(tmp_path, "case-1", 1, 0.75)
    logs_dir = Path(row["verifier_logs_dir"])
    (logs_dir / "reward.json").write_text(json.dumps({"overall": 0.75}), encoding="utf-8")
    custom_reward = {
        "overall": 0.75,
        "custom_metrics": {"quality": 0.8},
        "details": {"quality": {"reason": "The answer follows the requested format."}},
    }
    (logs_dir / "custom_reward.json").write_text(json.dumps(custom_reward), encoding="utf-8")

    errors = write_job_from_rollouts(
        [row],
        job_dir,
        eval_name="codex__m",
        task_case_ids={"case-1": "case-1"},
        n_attempts=1,
    )
    assert errors == []
    normalized_sidecar = job_dir / "case-1__gym001" / "verifier" / "custom_reward.json"
    assert json.loads(normalized_sidecar.read_text(encoding="utf-8")) == custom_reward

    output_dir = tmp_path / "out"
    results = collect_harbor_results(
        "calc",
        ["codex"],
        output_dir,
        jobs,
        skip_baseline=True,
        expected_cases=1,
        expected_case_ids=["case-1"],
        expected_trials=1,
        grading_mode="custom_only",
    )
    agent = results["agents"]["codex"]
    assert agent["scored_attempts"] == 1
    collected_reward = json.loads(
        (output_dir / "codex" / "with-skill" / "trials" / "case-1__gym001" / "reward.json").read_text(encoding="utf-8")
    )
    detail = {"reason": "The answer follows the requested format."}
    assert collected_reward["custom_metrics"]["quality"] == pytest.approx(0.8)
    assert collected_reward["details"]["quality"] == detail
    assert collected_reward["custom_details"]["quality"] == detail


def test_an_unscored_gym_attempt_of_a_native_task_counts_its_tokens_in_its_case(tmp_path: Path) -> None:
    from skillevaluator.evaluation.tier3_report import build_agent_eval_payload
    from skillevaluator.tier3.harbor.report_data import load_agent_data

    # The native task ``login-task`` sets its own ``[metadata] entry_id``.
    out, jobs = tmp_path / "out", tmp_path / "jobs"
    for arm in ("with", "without"):
        task = out / "_harbor-tasks" / "codex" / arm / "login-task"
        task.mkdir(parents=True)
        (task / "task.toml").write_text(
            f'[task]\nname = "nvidia/login-task-{arm}-skill"\n\n[metadata]\nentry_id = "auth-login"\n',
            encoding="utf-8",
        )
        rows = [_rollout(tmp_path / arm, "login-task", 1, 0.8), _rollout(tmp_path / arm, "login-task", 2, None)]
        for row, (prompt, completion) in zip(rows, ((1000, 100), (14000, 100)), strict=True):
            trajectory = {
                "schema_version": "ATIF-v1.4",
                "session_id": "session-1",
                "agent": {"name": "codex", "version": "1"},
                "steps": [{"step_id": 1, "source": "user", "message": "Fix the login."}],
                "final_metrics": {"total_prompt_tokens": prompt, "total_completion_tokens": completion},
            }
            (Path(row["verifier_logs_dir"]) / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
        write_job_from_rollouts(
            rows,
            jobs / f"demo-codex-{arm}",
            eval_name="codex__m",
            task_case_ids={"login-task": "auth-login"},
            n_attempts=2,
        )

    collect_harbor_results(
        "demo",
        ["codex"],
        out,
        jobs,
        n_attempts=2,
        expected_cases=1,
        expected_case_ids=["auth-login"],
        expected_trials=2,
    )

    for variant in ("with-skill", "without-skill"):
        failure_file = out / "codex" / variant / "trials" / "login-task__gym002" / "failure.json"
        assert json.loads(failure_file.read_text(encoding="utf-8"))["entry_id"] == "auth-login"
    usage = build_agent_eval_payload("demo", load_agent_data(out), use_llm_judge=False)["token_usage"]
    [case] = usage["agents"]["codex"]["cases"]
    assert case["entry_id"] == "auth-login"
    for arm in ("with_skill", "baseline"):
        assert (case[arm]["totals"]["total_tokens"], case[arm]["coverage"]["unscored_attempts"]) == (15200, 1)


def _evaluate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **overrides):
    from skillevaluator.provider_config import ProviderConfig
    from skillevaluator.tier3 import commands as tier3_commands
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    skill = tmp_path / "skill"
    skill.mkdir(exist_ok=True)
    provider = ProviderConfig(
        provider="openai",
        model="gpt-4.1-mini",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        litellm_model="openai/gpt-4.1-mini",
    )
    calls: dict[str, dict] = {}
    monkeypatch.setattr(tier3_commands, "resolve_llm_provider", lambda: provider)
    monkeypatch.setattr(tier3_commands, "resolve_results_root", lambda *_args: tmp_path / "results")
    monkeypatch.setattr(tier3_commands, "run_harbor_eval", lambda **kw: calls.setdefault("harbor", kw) and {})
    monkeypatch.setattr(gym_runner, "run_nemo_gym_eval", lambda **kw: calls.setdefault("nemo-gym", kw) and {})
    kwargs = {
        "agents": "codex",
        "env_mode": "docker",
        "skip_baseline": False,
        "n_attempts": None,
        "pass_threshold": None,
        "n_concurrent": None,
        "max_agents": None,
        "model": None,
        "agent_model": (),
        "custom_dockerfile_mode": None,
        "skill_workspace_mode": None,
        "include_skills": (),
        "copy_repo": False,
        "grading_mode": None,
        "results_dir": None,
        "harbor_keep_jobs": False,
        "timeout_multiplier": None,
        "override_cpus": None,
        "override_memory_mb": None,
        "override_storage_mb": None,
    }
    kwargs.update(overrides)
    tier3_commands.evaluate(skill, **kwargs)
    return calls


def test_default_backend_dispatches_to_harbor_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _evaluate(monkeypatch, tmp_path)
    assert set(calls) == {"harbor"}


def test_nemo_gym_backend_dispatches_to_gym_runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _evaluate(monkeypatch, tmp_path, backend="nemo-gym", n_attempts=2)
    assert set(calls) == {"nemo-gym"}
    assert calls["nemo-gym"]["agents"] == ["codex"] and calls["nemo-gym"]["n_attempts"] == 2


def test_nemo_gym_backend_forwards_copy_repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _evaluate(monkeypatch, tmp_path, backend="nemo-gym", copy_repo=True)
    assert calls["nemo-gym"]["copy_repo"] is True


def test_nemo_gym_rejects_unsupported_env_before_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="docker"):
        _evaluate(monkeypatch, tmp_path, backend="nemo-gym", env_mode="e2b")


def test_stage_for_gym_drops_only_the_skills_dir_hook(tmp_path: Path) -> None:
    task = tmp_path / "calc-001"
    task.mkdir()
    (task / "task.toml").write_text(
        '[environment]\ncpus = 2\nskills_dir = "/workspace/skills"\n\n[environment.env]\nA = "1"\n'
    )
    stage_for_gym(tmp_path)
    text = (task / "task.toml").read_text()
    assert "skills_dir" not in text
    assert "cpus = 2" in text and 'A = "1"' in text


@pytest.mark.parametrize("workdir", [None, "/work/custom/", "/work with spaces"])
@pytest.mark.parametrize("with_skill", [True, False])
def test_opencode_project_skills_are_staged_in_both_arms(tmp_path: Path, workdir, with_skill: bool) -> None:
    task = tmp_path / "case"
    environment = task / "environment"
    skills = environment / "skills"
    skills.mkdir(parents=True)
    if with_skill:
        (skills / "calculator").mkdir()
        (skills / "calculator" / "SKILL.md").write_text("---\nname: calculator\n---\n")
    (task / "task.toml").write_text("[environment]\n" + (f"workdir = {json.dumps(workdir)}\n" if workdir else ""))
    dockerfile = environment / "Dockerfile"
    dockerfile.write_text("FROM python:3.13-slim\n")
    stage_for_gym(tmp_path, agent="opencode")
    staged = dockerfile.read_text()
    target = (workdir or "/workspace").rstrip("/") + "/.agents/skills/"
    assert "COPY " + json.dumps(["skills/", target]) in staged.splitlines()
    stage_for_gym(tmp_path, agent="opencode")
    assert dockerfile.read_text() == staged
    assert (skills / "calculator" / "SKILL.md").is_file() is with_skill


@pytest.mark.parametrize("agent", [None, "codex", "claude-code", "opencode"])
def test_project_skill_projection_leaves_tasks_without_skills_unchanged(tmp_path: Path, agent) -> None:
    task = tmp_path / "case"
    environment = task / "environment"
    environment.mkdir(parents=True)
    (task / "task.toml").write_text("[environment]\n")
    dockerfile = environment / "Dockerfile"
    dockerfile.write_text("FROM python:3.13-slim\n")
    stage_for_gym(tmp_path, agent=agent)
    assert dockerfile.read_text() == "FROM python:3.13-slim\n"


@pytest.mark.parametrize("agent, directory", [("opencode", ".agents"), ("claude-code", ".claude")])
def test_project_skill_projection_follows_final_authored_reset(tmp_path: Path, agent, directory) -> None:
    from skillevaluator.tier3.harbor.adapter import _append_task_input_projection

    task = tmp_path / "case"
    environment = task / "environment"
    (environment / "skills").mkdir(parents=True)
    (task / "task.toml").write_text("[environment]\n")
    projection = "COPY " + json.dumps(["skills/", f"/workspace/{directory}/skills/"])
    authored = f"FROM python:3.13-slim\n{projection}\nRUN rm -rf /workspace/{directory}\n"
    dockerfile = environment / "Dockerfile"
    dockerfile.write_text(_append_task_input_projection(authored, include_input=False, agent_config_lines=[]))
    stage_for_gym(tmp_path, agent=agent)
    assert dockerfile.read_text().splitlines()[-1] == projection
    staged = dockerfile.read_text()
    stage_for_gym(tmp_path, agent=agent)
    assert dockerfile.read_text() == staged


@pytest.mark.parametrize("workdir", [None, "/work", "/"])
@pytest.mark.parametrize("with_skill", [True, False])
def test_stage_for_gym_projects_claude_skills_into_task_workdir(
    tmp_path: Path, workdir: str | None, with_skill: bool
) -> None:
    task = tmp_path / "case"
    environment = task / "environment"
    skills = environment / "skills"
    skills.mkdir(parents=True)
    if with_skill:
        (skills / "calculator").mkdir()
        (skills / "calculator" / "SKILL.md").write_text("Use the calculator.\n")
    (task / "task.toml").write_text(
        '[environment]\nskills_dir = "/workspace/skills"\n' + (f"workdir = {json.dumps(workdir)}\n" if workdir else "")
    )
    dockerfile = environment / "Dockerfile"
    dockerfile.write_text("FROM python:3.12-slim\n")
    stage_for_gym(tmp_path, agent="claude-code")
    stage_for_gym(tmp_path, agent="claude-code")
    destination = (workdir or "/workspace").rstrip("/") + "/.claude/skills/"
    assert dockerfile.read_text().splitlines().count("COPY " + json.dumps(["skills/", destination])) == 1
    assert "skills_dir" not in (task / "task.toml").read_text()
    assert bool(list(skills.rglob("SKILL.md"))) == with_skill


@pytest.mark.parametrize("agent", [None, "codex", "opencode"])
def test_stage_for_gym_projects_only_supported_agent_images(tmp_path: Path, agent: str | None) -> None:
    task = tmp_path / "case"
    (task / "environment" / "skills").mkdir(parents=True)
    (task / "task.toml").write_text("[environment]\n")
    dockerfile = task / "environment" / "Dockerfile"
    dockerfile.write_text("FROM python:3.12-slim\n")
    stage_for_gym(tmp_path, agent=agent)
    if agent == "opencode":
        projection = "COPY " + json.dumps(["skills/", "/workspace/.agents/skills/"])
        assert dockerfile.read_text().splitlines()[-1] == projection
    else:
        assert dockerfile.read_text() == "FROM python:3.12-slim\n"


def test_stage_for_gym_claude_without_docker_skills(tmp_path: Path) -> None:
    task = tmp_path / "case"
    task.mkdir()
    (task / "task.toml").write_text("[environment]\n")
    stage_for_gym(tmp_path, agent="claude-code")
    assert not (task / "environment").exists()


def test_verifier_judge_env_stages_templates_not_values(tmp_path: Path, monkeypatch) -> None:
    from skillevaluator.tier3.nemo_gym.runner import verifier_judge_env

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    (tmp_path / "SKILL.md").write_text("---\nname: s\ndescription: d\n---\n")
    templates, process_env = verifier_judge_env(tmp_path, "default", "docker")
    assert templates["OPENAI_API_KEY"] == "${OPENAI_API_KEY}"
    assert "sk-test-secret" not in templates.values()
    assert process_env["OPENAI_API_KEY"] == "sk-test-secret"


def test_nemo_gym_forwards_arm_case_and_model_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _evaluate(
        monkeypatch,
        tmp_path,
        backend="nemo-gym",
        skip_baseline=False,
        skip_with_skill=True,
        max_cases=1,
        agent_model=("codex=gpt-custom",),
    )
    gym_call = calls["nemo-gym"]
    assert gym_call["skip_with_skill"] is True and gym_call["max_cases"] == 1
    assert gym_call["agent_models"] == {"codex": "gpt-custom"}


def test_nemo_gym_rejects_agent_runtime_preflight(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="agent-runtime-preflight"):
        _evaluate(monkeypatch, tmp_path, backend="nemo-gym", agent_runtime_preflight=True)


_FAKE_GYM = """#!{python}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
if args == ["eval", "run", "--help"]:
    print("usage: gym eval run tasks --sandbox docker --agent AGENT --model-type TYPE --model MODEL --model-url URL --output OUTPUT --concurrency N\\n\\npositional arguments:\\n  tasks  Harbor task directory")
    sys.exit(0)
tasks = Path(args[2])
output = Path(args[args.index("--output") + 1])
repeats = int(next(a for a in args if a.startswith("+num_repeats=")).split("=", 1)[1])
Path(os.environ["FAKE_GYM_ENV_LOG"]).open("a").write(json.dumps({{"arm": tasks.name, "repeats": repeats, "env": sorted(os.environ), "argv": args}}) + "\\n")
with output.open("w") as rows:
    for task in sorted(p for p in tasks.iterdir() if (p / "task.toml").is_file()):
        for attempt in range(repeats + int(bool(os.environ.get("FAKE_GYM_EXTRA_ROLLOUT")))):
            logs = output.parent / "logs" / f"{{task.name}}-{{attempt}}"
            logs.mkdir(parents=True)
            if os.environ.get("FAKE_GYM_REWARD_TXT"):
                (logs / "reward.txt").write_text("1\\n")
            else:
                rewards = {{"overall": 0.75}}
                if os.environ.get("FAKE_GYM_ENTRY_ID"):
                    rewards["entry_id"] = os.environ["FAKE_GYM_ENTRY_ID"]
                (logs / "reward.json").write_text(json.dumps(rewards))
                (logs / "skill_evaluator_reward.json").write_text(json.dumps(rewards))
            row = {{"_ng_task_id": {{"taskset": tasks.name, "task_id": task.name}}, "verifier_return_code": 0,
                    "verifier_logs_dir": str(logs), "episode_id": {{"rollout_id": f"r{{attempt}}", "attempt": 0}}}}
            if os.environ.get("FAKE_GYM_FAILURE"):
                row["failure"] = os.environ["FAKE_GYM_FAILURE"]
            rows.write(json.dumps(row) + "\\n")
"""


def _fake_gym_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str = "") -> tuple[Path, Path]:
    import sys

    from skillevaluator import provider_config
    from skillevaluator.evaluation.insights_judge import InsightsJudge
    from skillevaluator.provider_config import ProviderConfig
    from skillevaluator.tier3.eval_core import llm_judge

    # These modules bind the provider resolver by name. Import them before it is patched below,
    # or a first import during the test keeps the fake provider for every later test.
    for module in ("skillevaluator.tier3.commands", "skillevaluator.tier3.harbor.runner"):
        importlib.import_module(module)
    monkeypatch.delenv("SKILL_EVAL_NEMO_GYM_TASK_MCP", raising=False)
    # Keep report parsing/rendering real while replacing unrelated remote advice requests.
    monkeypatch.setattr(llm_judge, "call_public_llm", lambda *_args, **_kwargs: ("[]", None))
    monkeypatch.setattr(
        InsightsJudge, "completions", lambda *_args, **_kwargs: '{"conclusions": [], "recommendations": []}'
    )

    skill = tmp_path / "calc"
    (skill / "evals").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: calc\ndescription: Adds numbers.\n---\n# Calc\n")
    cases = [
        {"id": f"calc-00{i}", "prompt": f"Add {i}+{i}", "expected_output": str(2 * i), "assertions": ["adds"]}
        for i in (1, 2)
    ]
    (skill / "evals" / "evals.json").write_text(json.dumps({"skill_name": "calc", "evals": cases}))
    if config:
        (skill / "evals" / "config.yml").write_text(config)
    gym = tmp_path / "gym-venv" / "gym"
    gym.parent.mkdir()
    gym.write_text(_FAKE_GYM.format(python=sys.executable))
    gym.chmod(0o755)
    env_log = tmp_path / "gym-env.jsonl"
    provider = ProviderConfig(
        provider="openai",
        model="gpt-4.1-mini",
        api_key="judge-key",
        base_url="https://api.openai.com/v1",
        litellm_model="openai/gpt-4.1-mini",
    )
    monkeypatch.setattr(provider_config, "resolve_llm_provider", lambda: provider)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(gym))
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_MODEL_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv(MODEL_API_KEY_ENV, "policy-key")
    monkeypatch.setenv("FAKE_GYM_ENV_LOG", str(env_log))
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    monkeypatch.setattr(
        gym_runner,
        "_GYM_HOST_ENV_VARS",
        gym_runner._GYM_HOST_ENV_VARS
        | {
            "FAKE_GYM_ENV_LOG",
            "FAKE_GYM_REWARD_TXT",
            "FAKE_GYM_FAILURE",
            "FAKE_GYM_EXTRA_ROLLOUT",
            "FAKE_GYM_ENTRY_ID",
        },
    )
    monkeypatch.setenv("GITHUB_TOKEN", "host-only-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "host-only-key")
    return skill, env_log


def _run_fake_gym(skill: Path, tmp_path: Path, **overrides) -> dict:
    from skillevaluator.tier3.nemo_gym.runner import run_nemo_gym_eval

    kwargs = {
        "skill_path": skill,
        "agents": ["codex"],
        "skip_baseline": False,
        "n_attempts": None,
        "pass_threshold": None,
        "n_concurrent": 1,
        "model": "policy-model",
        "agent_models": None,
        "skill_workspace_mode": None,
        "include_skills": None,
        "grading_mode": None,
        "output_dir": tmp_path / "results",
        "env_mode": "docker",
        "timeout_multiplier": None,
        "evaluated_source": None,
        "override_cpus": None,
        "override_memory_mb": None,
    }
    kwargs.update(overrides)
    return run_nemo_gym_eval(**kwargs)


def test_fake_gym_claude_stages_project_skills_in_both_arms(tmp_path: Path, monkeypatch) -> None:
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    original_stage = gym_runner.stage_for_gym
    staged = {}

    def recording_stage(arm_dir: Path, *args, **kwargs) -> None:
        original_stage(arm_dir, *args, **kwargs)
        staged[arm_dir.name] = [
            (
                path.read_text(),
                bool(list((path.parent / "skills").rglob("SKILL.md"))),
            )
            for path in arm_dir.glob("*/environment/Dockerfile")
        ]

    monkeypatch.setattr(gym_runner, "stage_for_gym", recording_stage)
    _run_fake_gym(skill, tmp_path, agents=["claude-code"])
    assert set(staged) == {"with", "without"}
    for arm, tasks in staged.items():
        assert tasks
        for dockerfile, has_skill in tasks:
            assert 'COPY ["skills/", "/workspace/.claude/skills/"]' in dockerfile
            assert has_skill == (arm == "with")


@pytest.fixture
def incompatible_gym(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    gym = tmp_path / "released-gym"
    gym.write_text("#!/bin/sh\necho 'usage: gym eval run [--input INPUT] [--agent AGENT] [--output OUTPUT]'\n")
    gym.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(gym))
    return gym


def test_incompatible_gym_is_rejected_before_dataset_generation(incompatible_gym: Path, tmp_path: Path) -> None:
    from skillevaluator.tier3.workflow import nemo_gym_preflight_errors

    errors = nemo_gym_preflight_errors(tmp_path, {"agents": "codex", "env_mode": "docker"})
    assert any("incompatible" in error and "--sandbox" in error for error in errors)
    assert not (tmp_path / "evals").exists()


@pytest.mark.parametrize("command", [["evaluate", "--autopilot"], ["tier3"]])
def test_cli_rejects_incompatible_gym_before_generating_a_dataset(
    incompatible_gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    from click.testing import CliRunner

    from skillevaluator.cli import cli
    from skillevaluator.evaluation import EvaluationService
    from skillevaluator.tier3 import workflow

    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: calc\ndescription: Adds numbers.\n---\n# Calc\n")
    monkeypatch.setattr(
        EvaluationService, "create_autopilot_dataset", lambda *_args, **_kwargs: pytest.fail("must not generate")
    )
    monkeypatch.setattr(workflow, "_prepare_dataset", lambda *_args, **_kwargs: pytest.fail("must not generate"))
    result = CliRunner().invoke(cli, [*command, str(skill), "--backend", "nemo-gym", "--agents", "codex"])
    assert result.exit_code == 2, result.output
    assert "incompatible" in result.output
    assert not (skill / "evals").exists()


def test_direct_run_rejects_incompatible_gym_before_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    gym = Path(os.environ["SKILL_EVAL_NEMO_GYM_BIN"])
    gym.write_text("#!/bin/sh\necho 'usage: gym eval run [--input INPUT]'\n")
    result = _run_fake_gym(skill, tmp_path)
    assert any("incompatible" in error for error in result.get("error", []))
    assert not (tmp_path / "results").exists()


def test_doctor_rejects_incompatible_gym_despite_readable_version(
    incompatible_gym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3 import commands
    from skillevaluator.tier3.nemo_gym import backend

    monkeypatch.setattr(backend, "nemo_gym_version", lambda _gym: "0.7.0")
    monkeypatch.setattr(commands, "_docker_daemon_error", lambda _env: None)
    rows = commands._nemo_gym_doctor_rows(["codex"], "docker", {})
    assert rows[0][0:2] == ("NeMo Gym CLI", "fail")
    assert "incompatible" in rows[0][2]
    assert not any(status == "pass" for _name, status, _detail in rows)


@pytest.mark.parametrize(
    ("positional", "omitted_flag", "missing"),
    [
        ("TARGET", None, None),
        ("tasks", None, None),
        ("task_dir", None, None),
        ("tasks_dir", None, None),
        ("task_folder", None, None),
        ("TARGETED", None, "positional tasks directory"),
        ("TARGET", "--sandbox", "--sandbox"),
        ("TARGET", "--agent", "--agent"),
        ("TARGET", "--model-type", "--model-type"),
        ("TARGET", "--model", "--model"),
        ("TARGET", "--model-url", "--model-url"),
        ("TARGET", "--output", "--output"),
        ("TARGET", "--concurrency", "--concurrency"),
    ],
)
def test_gym_cli_probe_accepts_source_shaped_argparse_help_and_requires_all_flags(
    tmp_path: Path, positional: str, omitted_flag: str | None, missing: str | None
) -> None:
    import sys

    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_cli_error

    # NVIDIA-NeMo/Gym@792fa142f58277aecff05d402061d647e9a92acf,
    # nemo_gym/cli/main.py:846-857 declares target with nargs="?", metavar="TARGET".
    # Exercise argparse's actual help layout through the executable boundary.
    gym = tmp_path / "gym"
    gym.write_text(
        f"#!{sys.executable}\n"
        "import argparse, sys\n"
        "assert sys.argv[1:] == ['eval', 'run', '--help']\n"
        "parser = argparse.ArgumentParser(prog='gym eval run')\n"
        f"parser.add_argument('target', nargs='?', metavar={positional!r}, "
        "help='Harbor task folder, folder of task folders')\n"
        "for flag in ['--sandbox', '--agent', '--model-type', '--model', '--model-url', '--output', '--concurrency']:\n"
        f"    if flag != {omitted_flag!r}: parser.add_argument(flag)\n"
        "parser.print_help()\n"
    )
    gym.chmod(0o755)
    error = nemo_gym_cli_error(str(gym))
    if missing is None:
        assert error is None
    else:
        assert error is not None
        assert f"missing: {missing}." in error


def test_gym_cli_probe_handles_unreadable_help(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_cli_error

    gym = tmp_path / "gym"
    gym.write_bytes(b"#!/bin/sh\nprintf '\\377'\n")
    gym.chmod(0o755)
    assert "incompatible" in (nemo_gym_cli_error(str(gym)) or "")


@pytest.mark.parametrize("descriptor", [1, 2])
def test_gym_cli_probe_bounds_stdout_and_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, descriptor: int
) -> None:
    import sys

    from skillevaluator.tier3.nemo_gym import backend

    gym = tmp_path / "gym"
    gym.write_text(f"#!{sys.executable}\nimport os\nos.write({descriptor}, b'policy-secret' * 100000)\n")
    gym.chmod(0o755)
    monkeypatch.setattr(backend, "_GYM_HELP_MAX_OUTPUT_BYTES", 4096)
    error = backend.nemo_gym_cli_error(str(gym))
    assert error is not None and "output limit" in error
    assert "policy-secret" not in error


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
@pytest.mark.parametrize("failure_mode", ["timeout", "overflow", "interrupt"])
def test_gym_cli_probe_failure_contains_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    import contextlib
    import signal
    import sys
    import threading
    import time

    from skillevaluator.tier3.nemo_gym import backend

    child_ready = tmp_path / "child-ready"
    pid_file = tmp_path / "pids.json"
    child_code = (
        "import pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(child_ready)!r}).touch()\n"
        "time.sleep(30)\n"
    )
    gym = tmp_path / "gym"
    # The interrupter uses the PID file's existence as its readiness signal.
    gym.write_text(
        f"#!{sys.executable}\nimport json, os, pathlib, subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
        f"while not pathlib.Path({str(child_ready)!r}).exists(): time.sleep(0.005)\n"
        f"pid_file = pathlib.Path({str(pid_file)!r})\n"
        "pending = pid_file.with_suffix('.tmp')\n"
        "pending.write_text(json.dumps([os.getpid(), child.pid]), encoding='utf-8')\n"
        "pending.replace(pid_file)\n"
        "print('policy-secret', flush=True)\n"
        + ("os.write(1, b'a' * 3000); os.write(2, b'b' * 3000)\n" if failure_mode == "overflow" else "")
        + "time.sleep(30)\n",
        encoding="utf-8",
    )
    gym.chmod(0o755)
    monkeypatch.setattr(backend, "_GYM_HELP_TIMEOUT_S", 2.0)
    monkeypatch.setattr(backend, "_GYM_HELP_MAX_OUTPUT_BYTES", 4096)
    stop_interrupter = threading.Event()

    def interrupt_once_ready() -> None:
        deadline = time.monotonic() + 4
        while not pid_file.exists() and time.monotonic() < deadline:
            if stop_interrupter.wait(0.005):
                return
        if pid_file.exists() and not stop_interrupter.is_set():
            os.kill(os.getpid(), signal.SIGINT)

    interrupter = None
    if failure_mode == "interrupt":
        interrupter = threading.Thread(target=interrupt_once_ready, daemon=True)
        interrupter.start()
    started = time.monotonic()
    try:
        if failure_mode == "interrupt":
            with pytest.raises(KeyboardInterrupt):
                backend.nemo_gym_cli_error(str(gym))
        else:
            error = backend.nemo_gym_cli_error(str(gym))
            assert error is not None and ("timed out" if failure_mode == "timeout" else "output limit") in error
            assert "policy-secret" not in error
        assert time.monotonic() - started < 4
        pids = json.loads(pid_file.read_text(encoding="utf-8"))
        for pid in pids:
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.01)
            else:
                pytest.fail(f"Gym help {failure_mode} left process {pid} alive")
    finally:
        stop_interrupter.set()
        if interrupter is not None:
            interrupter.join(timeout=3)
        if pid_file.exists():
            for pid in json.loads(pid_file.read_text(encoding="utf-8")):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)


def test_gym_cli_probe_omits_policy_credentials_and_ignores_raw_error_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_cli_error

    gym = tmp_path / "gym"
    gym.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        "assert 'SKILL_EVAL_NEMO_GYM_MODEL_API_KEY' not in os.environ\n"
        "assert 'OPENAI_API_KEY' not in os.environ\n"
        "assert sys.argv[1:] == ['eval', 'run', '--help']\n"
        "print('policy-secret', file=sys.stderr)\nsys.exit(7)\n"
    )
    gym.chmod(0o755)
    monkeypatch.setenv(MODEL_API_KEY_ENV, "policy-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "judge-secret")
    error = nemo_gym_cli_error(str(gym))
    assert error is not None and "exited 7" in error
    assert "policy-secret" not in error


def test_fake_gym_run_honors_arm_case_limit_config_and_is_discoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_staged_tasks: None
) -> None:
    from skillevaluator.tier3.results_location import ordered_run_directories

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  n_attempts: 2\n")
    result = _run_fake_gym(skill, tmp_path, skip_with_skill=True, max_cases=1)

    run_dir = Path(result["run_dir"])
    assert sorted(p.name for p in (run_dir / "_harbor-tasks" / "codex").iterdir()) == ["without"]
    assert len(list((run_dir / "_harbor-tasks" / "codex" / "without").glob("*/task.toml"))) == 1
    launches = [json.loads(line) for line in env_log.read_text().splitlines()]
    assert [(launch["arm"], launch["repeats"]) for launch in launches] == [("without", 2)]
    assert MODEL_API_KEY_ENV in launches[0]["env"]
    assert "GITHUB_TOKEN" not in launches[0]["env"] and "ANTHROPIC_API_KEY" not in launches[0]["env"]
    assert result["run_config"]["case_selection"]["selected_ids"] == ["calc-001"]
    assert result["attempt_policy"]["max_attempts"] == 2
    assert result["agents"]["codex"]["num_trials_with"] == 0
    assert ordered_run_directories(tmp_path / "results", completed_only=True) == [run_dir]
    assert json.loads((run_dir / "run_config.json").read_text()) == result["run_config"]


def test_excess_rollouts_fail_the_run_and_rerendered_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.evaluation.tier3_report import agent_eval_result_from_directory

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_GYM_EXTRA_ROLLOUT", "1")
    result = _run_fake_gym(skill, tmp_path, n_attempts=1, max_cases=1)
    assert result["execution_status"] == "failed"
    assert result["agents"]["codex"]["num_trials_with"] == 1
    assert result["agents"]["codex"]["num_trials_without"] == 1
    assert any("2/1 rollouts" in error for error in result["execution_errors"])
    validation = agent_eval_result_from_directory(skill, Path(result["run_dir"]))
    assert validation is not None and not validation.passed
    assert validation.metadata["agent_eval"]["summary"]["execution_status"] == "failed"


def test_fake_gym_run_rejects_config_options_gym_cannot_honor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill, env_log = _fake_gym_skill(
        tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  n_attempts: 2\n  stop_on_pass: true\n"
    )
    result = _run_fake_gym(skill, tmp_path)
    assert "stop-on-pass" in result["error"][0]
    assert not env_log.exists()


def test_cli_rejects_unsupported_gym_flags_before_autopilot_writes_a_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from click.testing import CliRunner

    from skillevaluator.cli import cli
    from skillevaluator.evaluation import EvaluationService

    skill = tmp_path / "calc"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: calc\ndescription: Adds numbers.\n---\n# Calc\n")
    monkeypatch.setattr(
        EvaluationService, "create_autopilot_dataset", lambda *_args, **_kwargs: pytest.fail("must not generate")
    )
    result = CliRunner().invoke(
        cli,
        ["evaluate", str(skill), "--backend", "nemo-gym", "--autopilot", "--harbor-keep-jobs", "--progress", "off"],
    )
    assert result.exit_code == 2, result.output
    assert "--harbor-keep-jobs" in result.output
    assert not (skill / "evals" / "evals.json").exists()


def test_fake_gym_run_uses_config_agent_model_and_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_staged_tasks: None
) -> None:
    config = "schema_version: 1\nharbor:\n  agents:\n    codex:\n      model: cfg-model\n  resources:\n    cpus: 3\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    result = _run_fake_gym(skill, tmp_path, model=None, skip_baseline=True)

    assert result["run_config"]["agents"]["codex"] == {
        "agent": "codex",
        "model": "cfg-model",
        "source": "evals/config.yml",
    }
    task_tomls = list((Path(result["run_dir"]) / "_harbor-tasks" / "codex" / "with").glob("*/task.toml"))
    assert task_tomls and all("cpus = 3" in path.read_text() for path in task_tomls)


@pytest.mark.parametrize(
    "harbor_config",
    ["  resources:\n    storage_mb: 4096\n", "  cases:\n    - case-001\n"],
)
def test_fake_gym_run_rejects_harbor_only_config_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harbor_config: str
) -> None:
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config=f"schema_version: 1\nharbor:\n{harbor_config}")
    result = _run_fake_gym(skill, tmp_path)
    assert "not supported with --backend nemo-gym" in result["error"][0]
    assert not env_log.exists()


def test_fake_gym_run_rejects_pre_agent_setup_with_a_baseline_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill, env_log = _fake_gym_skill(
        tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  pre_agent_setup:\n    - echo hi\n"
    )
    result = _run_fake_gym(skill, tmp_path)
    assert "cannot run in a paired evaluation" in result["error"][0]
    assert not env_log.exists()


def test_fake_gym_run_stages_agent_workdir_and_pre_agent_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = "schema_version: 1\nharbor:\n  agent_workdir: /work\n  setup_commands:\n    - touch /tmp/ready\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    staged: list[str] = []
    original_stage = gym_runner.stage_for_gym

    def recording_stage(arm_dir: Path, *args, **kwargs) -> None:
        original_stage(arm_dir, *args, **kwargs)
        staged.extend(path.read_text() for path in sorted(arm_dir.glob("*/task.toml")))

    monkeypatch.setattr(gym_runner, "stage_for_gym", recording_stage)
    result = _run_fake_gym(skill, tmp_path, skip_baseline=True, timeout_multiplier=2)
    assert result.get("execution_status") == "succeeded", result
    assert staged
    for text in staged:
        assert 'workdir = "/work"' in text
        assert tomllib.loads(text)["environment"]["healthcheck"]["timeout_sec"] == 240
        assert "touch /tmp/ready" in text


def test_fake_gym_run_rejects_an_invalid_agent_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill, env_log = _fake_gym_skill(
        tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  agent_workdir: relative/dir\n"
    )
    result = _run_fake_gym(skill, tmp_path)
    assert any("agent_workdir" in error for error in result["error"])
    assert not env_log.exists()


def test_truncated_rollout_line_is_skipped_and_reported(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.results import read_rollouts

    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_bytes(b'{"task_id": "a"}\n{"task_id": "b", "reward\xff')
    errors: list[str] = []
    assert read_rollouts(rollouts, errors) == [{"task_id": "a"}]
    assert "1 unreadable line" in errors[0]


def test_custom_model_url_requires_its_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym.runner import _model_endpoint

    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_MODEL_URL", "http://policy.example/v1")
    monkeypatch.delenv(MODEL_API_KEY_ENV, raising=False)
    with pytest.raises(ValueError, match=MODEL_API_KEY_ENV):
        _model_endpoint("policy-model")
    monkeypatch.setenv(MODEL_API_KEY_ENV, "EMPTY")
    assert _model_endpoint("policy-model") == ("policy-model", "http://policy.example/v1", "EMPTY")


def test_custom_model_url_requires_a_model_it_serves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym.runner import _model_endpoint

    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_MODEL_URL", "http://policy.example/v1")
    monkeypatch.setenv(MODEL_API_KEY_ENV, "EMPTY")
    with pytest.raises(ValueError, match="--model"):
        _model_endpoint(None)
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    result = _run_fake_gym(skill, tmp_path, model=None, skip_baseline=True)
    assert any("--model" in error for error in result["error"])
    assert not list((tmp_path / "results").rglob("result.json"))


@pytest.mark.parametrize("value", ["abc", "0", "-5", "nan", "inf"])
def test_invalid_gym_timeout_is_rejected_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TIMEOUT_S", value)
    result = _run_fake_gym(skill, tmp_path)
    assert "SKILL_EVAL_NEMO_GYM_TIMEOUT_S" in result["error"][0]
    assert not env_log.exists()


def test_gym_bin_is_absolute_and_version_follows_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from skillevaluator.tier3.nemo_gym.backend import _gym_interpreters, nemo_gym_bin

    real = tmp_path / "tools" / "gym"
    real.parent.mkdir()
    real.write_text(f"#!{sys.executable}\nprint('gym')\n")
    real.chmod(0o755)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "gym").symlink_to(real)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", "bin/gym")
    found = nemo_gym_bin()
    assert found is not None and Path(found).is_absolute()
    assert _gym_interpreters(found)[0] == Path(sys.executable)


def test_failed_gym_launch_is_reported_not_succeeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    gym = Path(os.environ["SKILL_EVAL_NEMO_GYM_BIN"])
    failing = tmp_path / "failing-gym"
    failing.write_text(f'#!/bin/sh\ncase "$*" in *--help*) exec "{gym}" "$@";; esac\nexit 3\n')
    failing.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(failing))
    result = _run_fake_gym(skill, tmp_path)
    assert result["execution_status"] == "failed"
    assert Path(result["run_dir"]).is_dir()
    assert "exited 3" in json.dumps(result)


def test_rerendered_report_keeps_a_failed_gym_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.evaluation.tier3_report import agent_eval_result_from_directory, render_agent_eval_html_report

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    gym = Path(os.environ["SKILL_EVAL_NEMO_GYM_BIN"])
    wrapper = tmp_path / "gym-then-exit-3"
    wrapper.write_text(f'#!/bin/sh\n"{gym}" "$@"\ncase "$*" in *--help*) exit 0;; esac\nexit 3\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(wrapper))
    result = _run_fake_gym(skill, tmp_path)
    run_dir = Path(result["run_dir"])
    assert result["execution_status"] == "failed"
    (run_dir / "report.html").unlink(missing_ok=True)

    report = render_agent_eval_html_report(skill, run_dir)
    assert "exited 3" in report.read_text(encoding="utf-8")
    validation = agent_eval_result_from_directory(skill, run_dir)
    assert validation is not None and not validation.passed
    payload = validation.metadata["agent_eval"]
    assert payload["summary"]["execution_status"] == "failed"
    assert any("exited 3" in error for error in payload["summary"]["execution_errors"])
    assert payload["agents"]["codex"]["execution_status"] == "failed"


def test_gym_run_publishes_latest_stages_runtime_env_and_records_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_staged_tasks: None
) -> None:
    from skillevaluator.tier3.results_location import publish_latest_results

    skill, _env_log = _fake_gym_skill(
        tmp_path, monkeypatch, config='schema_version: 1\nharbor:\n  runtime_env:\n    GYM_TEST_FLAG: "on"\n'
    )
    earlier = tmp_path / "results" / "20200101_000000_1_harbor"
    earlier.mkdir(parents=True)
    publish_latest_results(tmp_path / "results", earlier.name)
    result = _run_fake_gym(skill, tmp_path, skip_with_skill=True, max_cases=1)
    run_dir = Path(result["run_dir"])
    assert (tmp_path / "results" / "latest").resolve() == run_dir.resolve()
    task_toml = next((run_dir / "_harbor-tasks" / "codex" / "without").glob("*/task.toml")).read_text()
    assert '"GYM_TEST_FLAG" = "${GYM_TEST_FLAG}"' in task_toml
    assert "on" not in task_toml.split("GYM_TEST_FLAG", 1)[1].splitlines()[0]
    assert result["dataset_digest"] and (run_dir / "dataset_snapshot.json").is_file()
    assert "publication_target" in result


def test_config_errors_accept_decoys_and_timeout_multiplier(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "config.yml").write_text(
        "schema_version: 1\nharbor:\n  timeout_multiplier: 2\n"
        "skill_workspace:\n  mode: group\n  decoy_manifest: decoys.json\n"
    )
    assert nemo_gym_config_errors(tmp_path) == []


def test_fake_gym_run_stages_frozen_decoys_in_every_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3 import decoys
    from skillevaluator.tier3.decoy_identity import decoy_source_digest
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    config = "schema_version: 1\nskill_workspace:\n  mode: group\n  decoy_manifest: frozen.json\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    decoy = tmp_path / "catalog" / "decoy"
    decoy.mkdir(parents=True)
    (decoy / "SKILL.md").write_text("---\nname: decoy\ndescription: Use this decoy workflow.\n---\n# decoy\n")
    manifest = {"selected": [{"path": "decoy", "skill_name": "decoy", "source_digest": decoy_source_digest(decoy)}]}
    monkeypatch.setattr(decoys, "load_decoy_manifest", lambda *_: ([decoy], manifest))
    staged_arms: list[str] = []
    original_stage = gym_runner.stage_for_gym

    def recording_stage(arm_dir: Path, *args, **kwargs) -> None:
        original_stage(arm_dir, *args, **kwargs)
        if any(path.parent.name == "decoy" for path in arm_dir.rglob("SKILL.md")):
            staged_arms.append(arm_dir.name)

    monkeypatch.setattr(gym_runner, "stage_for_gym", recording_stage)
    result = _run_fake_gym(skill, tmp_path)
    assert result.get("execution_status") == "succeeded", result
    assert "with" in staged_arms
    run_config = json.loads((Path(result["run_dir"]) / "run_config.json").read_text())
    assert run_config["skill_workspace"] == {"mode": "group", "decoy_manifest": manifest}


def test_timeout_multiplier_scales_staged_task_timeouts(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.runner import stage_for_gym

    task = tmp_path / "case-1"
    task.mkdir()
    (task / "task.toml").write_text(
        'instruction = """\n[agent]\ntimeout_sec = 1\n"""\n\n[agent]\ntimeout_sec = 300.0\n\n'
        '[verifier]\ntimeout_sec = 600  # judges\n\n[verifier.env]\nA = "1"\n\n[environment]\ncpus = 1\n'
    )
    stage_for_gym(tmp_path, timeout_multiplier=2.5)
    data = tomllib.loads((task / "task.toml").read_text())
    assert data["agent"]["timeout_sec"] == 750.0
    assert data["verifier"]["timeout_sec"] == 1500.0
    assert data["environment"]["build_timeout_sec"] == 1500.0
    assert data["environment"]["cpus"] == 1
    assert "timeout_sec = 1\n" in data["instruction"]


@pytest.mark.parametrize(
    "header",
    ["[verifier.env] # judge\n", "  [verifier.env]\n", "[ verifier . env ]\n", "[verifier.env]"],
)
def test_staging_adds_judge_env_to_an_existing_verifier_env_table(tmp_path: Path, header: str) -> None:
    import tomllib

    from skillevaluator.tier3.nemo_gym.runner import stage_for_gym

    task = tmp_path / "case-1"
    task.mkdir()
    body = 'FOO = "1"\n' if header.endswith("\n") else ""
    (task / "task.toml").write_text(f"[environment]\n\n{header}{body}")
    stage_for_gym(tmp_path, {"SKILL_EVAL_LLM_MODEL": "${SKILL_EVAL_LLM_MODEL}"}, agent="codex")
    env = tomllib.loads((task / "task.toml").read_text())["verifier"]["env"]
    assert env["SKILL_EVAL_LLM_MODEL"] == "${SKILL_EVAL_LLM_MODEL}"
    assert env.get("FOO", "1") == "1"


@pytest.mark.parametrize("real_table", [True, False])
def test_staging_skips_a_verifier_env_header_inside_a_multiline_string(tmp_path: Path, real_table: bool) -> None:
    import tomllib

    from skillevaluator.tier3.nemo_gym.runner import stage_for_gym

    task = tmp_path / "case-1"
    task.mkdir()
    instruction = 'instruction = """\nExample:\n[verifier.env] # example\n"""\n'
    table = '\n[verifier.env]\nFOO = "1"\n' if real_table else ""
    (task / "task.toml").write_text(f"{instruction}\n[environment]\n{table}")
    stage_for_gym(tmp_path, {"SKILL_EVAL_LLM_MODEL": "${SKILL_EVAL_LLM_MODEL}"}, agent="codex")
    data = tomllib.loads((task / "task.toml").read_text())
    assert data["instruction"] == "Example:\n[verifier.env] # example\n"
    assert data["verifier"]["env"]["SKILL_EVAL_LLM_MODEL"] == "${SKILL_EVAL_LLM_MODEL}"
    assert data["verifier"]["env"].get("FOO") == ("1" if real_table else None)


def test_timeout_multiplier_is_validated_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_staged_tasks: None
) -> None:
    import tomllib

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    bad = _run_fake_gym(skill, tmp_path, timeout_multiplier=0.0)
    assert any("timeout_multiplier" in error for error in bad["error"])

    result = _run_fake_gym(skill, tmp_path, timeout_multiplier=2.0, skip_baseline=True, max_cases=1)
    run_dir = Path(result["run_dir"])
    task_toml = next((run_dir / "_harbor-tasks" / "codex" / "with").glob("*/task.toml")).read_text()
    assert tomllib.loads(task_toml)["agent"]["timeout_sec"] == 1800.0
    run_config = json.loads((run_dir / "run_config.json").read_text())
    assert run_config["harbor"]["timeout_multiplier"] == 2.0


def test_passthrough_env_alias_reaches_the_gym_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_staged_tasks: None
) -> None:
    skill, _env_log = _fake_gym_skill(
        tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  passthrough_env:\n    - GYM_ALIAS_FLAG\n"
    )
    monkeypatch.setenv("GYM_ALIAS_FLAG", "on")
    result = _run_fake_gym(skill, tmp_path, skip_with_skill=True, max_cases=1)
    task_toml = next((Path(result["run_dir"]) / "_harbor-tasks" / "codex" / "without").glob("*/task.toml")).read_text()
    assert '"GYM_ALIAS_FLAG" = "${GYM_ALIAS_FLAG}"' in task_toml


def test_config_errors_let_cli_overrides_win(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "config.yml").write_text(
        "schema_version: 1\nharbor:\n  stop_on_pass: true\n  timeout_multiplier: 2\n"
        "  agent_runtime_preflight: true\n  custom_dockerfile_mode: preserve\n"
    )
    assert len(nemo_gym_config_errors(tmp_path)) == 2
    assert (
        nemo_gym_config_errors(
            tmp_path,
            stop_on_pass=False,
            timeout_multiplier=1.0,
            agent_runtime_preflight=False,
            custom_dockerfile_mode="rebase",
        )
        == []
    )


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        pytest.param(
            "harbor:\n  trial_retries: 2\n",
            "harbor.trial_retries is not supported with --backend nemo-gym yet",
            id="trial-retries",
        ),
        pytest.param(
            "harbor:\n  cases: [case-001]\n",
            "harbor.cases is not supported with --backend nemo-gym yet",
            id="cases",
        ),
        pytest.param("plugin:\n  load: wrapper\n", "plugin.load is not supported with --backend nemo-gym", id="load"),
        pytest.param(
            "plugin:\n  lift_mode: effectiveness\n",
            "plugin.lift_mode is not supported with --backend nemo-gym",
            id="lift-mode",
        ),
    ],
)
def test_config_errors_reject_settings_gym_does_not_read(tmp_path: Path, setting: str, error: str) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "config.yml").write_text(f"schema_version: 1\n{setting}", encoding="utf-8")
    assert nemo_gym_config_errors(tmp_path) == [error]


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        pytest.param({}, ["harbor.cases is not supported with --backend nemo-gym yet"], id="config-only"),
        pytest.param(
            {"case_ids": ("case-002",)}, ["--case is not supported with --backend nemo-gym yet"], id="case-flag-wins"
        ),
        pytest.param(
            {"rerun_failed": "latest"},
            ["--rerun-failed is not supported with --backend nemo-gym yet"],
            id="rerun-flag-wins",
        ),
        pytest.param({"max_cases": 1}, [], id="max-cases-flag-overrides"),
    ],
)
def test_gym_preflight_reports_one_case_selection_error(tmp_path: Path, params: dict, expected: list[str]) -> None:
    from skillevaluator.tier3.workflow import nemo_gym_preflight_errors

    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "config.yml").write_text(
        "schema_version: 1\nharbor:\n  cases: [case-001]\n", encoding="utf-8"
    )
    errors = nemo_gym_preflight_errors(tmp_path, {"agents": "codex", "env_mode": "docker", **params})
    assert [error for error in errors if "case" in error or "rerun" in error] == expected


def test_config_errors_accept_zero_trial_retries_and_an_empty_block(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "config.yml").write_text(
        "schema_version: 1\nplugin: {}\nharbor:\n  trial_retries: 0\n", encoding="utf-8"
    )
    assert nemo_gym_config_errors(tmp_path) == []


def test_workflow_preflight_rejects_environment_kwarg(tmp_path: Path) -> None:
    import click

    from skillevaluator.tier3.workflow import _preflight_nemo_gym

    with pytest.raises(click.UsageError, match="--environment-kwarg"):
        _preflight_nemo_gym(tmp_path, {"agents": "codex", "env_mode": "docker", "environment_kwarg": ("cpus=2",)})


def test_version_probe_ignores_the_callers_directory_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from skillevaluator.tier3.nemo_gym import backend

    python = tmp_path / "venv" / "python"
    python.parent.mkdir()
    python.write_text("")
    calls: list[dict] = []

    def _run(args, **kwargs):
        calls.append({"args": args, **kwargs})
        return subprocess.CompletedProcess(args, 0, stdout="0.7.0\n", stderr="")

    monkeypatch.setattr(backend, "_gym_interpreters", lambda _gym: [python])
    monkeypatch.setattr(backend.subprocess, "run", _run)
    monkeypatch.setenv("GITHUB_TOKEN", "host-only-token")
    assert backend.nemo_gym_version("gym") == "0.7.0"
    assert calls[0]["args"][1] == "-P"
    assert calls[0]["cwd"] == python.parent
    assert "GITHUB_TOKEN" not in calls[0]["env"]


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX worker shebang and home directory")
def test_native_skill_probe_can_import_gym_from_the_workers_user_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from skillevaluator.tier3.nemo_gym.backend import _native_skill_error
    from skillevaluator.tier3.nemo_gym.runner import gym_launch_environment

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    worker_dir = tmp_path / "bin"
    worker_dir.mkdir()
    python = worker_dir / "python"
    python.symlink_to(sys._base_executable)
    worker = worker_dir / "gym"
    worker.write_text(f"#!{python}\n", encoding="utf-8")
    (worker_dir / "nemo_gym.py").write_text("PARENT_DIR = None\n", encoding="utf-8")

    user_site = Path(
        subprocess.check_output(
            [str(python), "-E", "-P", "-m", "site", "--user-site"],
            env=gym_launch_environment({}),
            text=True,
        ).strip()
    )
    assert user_site.is_relative_to(home)
    package = user_site / "nemo_gym"
    helper = package / "agents" / "utils" / "task_skills.py"
    helper.parent.mkdir(parents=True)
    helper.touch()
    (package / "__init__.py").write_text(
        "from pathlib import Path\nPARENT_DIR = Path(__file__).parent.parent\n", encoding="utf-8"
    )
    for agent in ("hermes", "pi"):
        app = user_site / "responses_api_agents" / f"{agent}_agent" / "app.py"
        app.parent.mkdir(parents=True)
        app.write_text(
            f"class {agent.title()}Agent:\n    def supports_task_skills(self):\n        return True\n",
            encoding="utf-8",
        )

    assert _native_skill_error(str(worker), ["hermes", "pi"]) is None


def test_stage_for_gym_adds_job_level_judge_env(tmp_path: Path) -> None:
    import tomllib

    task = tmp_path / "arm" / "calc-001"
    task.mkdir(parents=True)
    (task / "task.toml").write_text(
        'skills_dir = "/skills"\n[verifier]\ntimeout_sec = 1.0\n\n[verifier.env]\nOPENAI_API_KEY = "${OPENAI_API_KEY}"\n'
    )
    stage_for_gym(
        tmp_path / "arm",
        {"LLM_JUDGE_MODEL": "${LLM_JUDGE_MODEL}", "OPENAI_API_KEY": "${OTHER}"},
    )
    staged = tomllib.loads((task / "task.toml").read_text())
    assert "skills_dir" not in staged
    assert staged["verifier"]["env"] == {"OPENAI_API_KEY": "${OPENAI_API_KEY}", "LLM_JUDGE_MODEL": "${LLM_JUDGE_MODEL}"}


def test_missing_attempts_become_failed_trials_and_keep_scored_ones(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    errors = write_job_from_rollouts(
        [_rollout(tmp_path / "with", "calc-001", 1, 0.9)],
        job_dir,
        eval_name="codex__m",
        task_case_ids={"calc-001": "calc-001"},
        n_attempts=2,
    )
    assert len(errors) == 1 and "1/2" in errors[0]
    assert len([path for path in job_dir.iterdir() if path.is_dir()]) == 2
    stats = json.loads((job_dir / "result.json").read_text())["stats"]
    assert stats["n_trials"] == 2 and stats["n_errors"] == 1
    assert stats["evals"]["codex__m"]["n_trials"] == 1


def test_rollout_reader_splits_only_on_newlines(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.results import read_rollouts

    path = tmp_path / "rollouts.jsonl"
    path.write_text(json.dumps({"text": "a\u2028b\u0085c"}, ensure_ascii=False) + "\n", encoding="utf-8")
    errors: list[str] = []
    assert read_rollouts(path, errors) == [{"text": "a\u2028b\u0085c"}] and errors == []


def test_codex_inherits_the_sandbox_environment_when_runtime_env_is_set(tmp_path: Path) -> None:
    kwargs = {
        "agent": "codex",
        "model": "m",
        "model_url": "http://127.0.0.1:9/v1",
        "rollouts_path": tmp_path / "r.jsonl",
        "n_attempts": 1,
        "n_concurrent": 1,
        "sandbox": "docker",
    }
    override = "++codex_agent.responses_api_agents.codex_agent.inherit_sandbox_environment=true"
    assert override in gym_eval_command("gym", tmp_path, inherit_sandbox_environment=True, **kwargs)
    assert override not in gym_eval_command("gym", tmp_path, **kwargs)


def test_model_url_with_userinfo_is_rejected() -> None:
    from skillevaluator.tier3.nemo_gym.backend import model_url_credential_error

    assert model_url_credential_error("https://user:pass@models.example/v1")
    assert model_url_credential_error("https://models.example/v1") is None


def test_gym_environment_keeps_uv_credentials_and_anchors_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3.nemo_gym.runner import gym_launch_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UV_INDEX_INTERNAL_PASSWORD", "index-secret")
    monkeypatch.setenv("NETRC", "netrc")
    monkeypatch.setenv("SSL_CERT_FILE", "certs/ca.pem")
    env = gym_launch_environment({})
    assert env["UV_INDEX_INTERNAL_PASSWORD"] == "index-secret"
    assert env["NETRC"] == "netrc" or env["NETRC"] == str(tmp_path / "netrc")
    assert env["SSL_CERT_FILE"] == str(tmp_path / "certs" / "ca.pem")


def test_native_harbor_task_source_resolves_like_harbor(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.backend import uses_native_harbor_tasks

    skill = tmp_path / "skill"
    (skill / "evals" / "harbor" / "task-1").mkdir(parents=True)
    assert uses_native_harbor_tasks(skill, "auto")
    (skill / "evals" / "evals.json").write_text("{}")
    assert not uses_native_harbor_tasks(skill, "auto")
    assert uses_native_harbor_tasks(skill, "native_harbor")


def test_gym_log_is_redacted(tmp_path: Path) -> None:
    import sys

    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    log_path = tmp_path / "gym.log"
    with log_path.open("w", encoding="utf-8") as log:
        code = _run_gym(
            [sys.executable, "-c", "print('key=super-secret-value done')"],
            cwd=tmp_path,
            env={"PATH": "/usr/bin:/bin"},
            log=log,
            timeout_s=30,
            secret_values={"super-secret-value"},
        )
    assert code == 0
    text = log_path.read_text()
    assert "super-secret-value" not in text and "done" in text


def test_gym_timeout_kills_the_whole_process_group(tmp_path: Path) -> None:
    import os
    import sys

    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    pid_file = tmp_path / "child.pid"
    script = (
        "import os, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    with (tmp_path / "gym.log").open("w") as log:
        code = gym_runner._run_gym(
            [sys.executable, "-c", script], cwd=tmp_path, env=dict(os.environ), log=log, timeout_s=2
        )
    assert code is None
    child = int(pid_file.read_text())
    import time

    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("child of the Gym leader survived")


@pytest.mark.parametrize("interrupt", [False, True])
def test_successful_gym_teardown_completes_cleanup_progress(
    tmp_path: Path, interrupt: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal
    import subprocess
    import sys

    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    if interrupt:
        real_wait = subprocess.Popen.wait
        sent = False

        def interrupt_first_wait(process, timeout=None):
            nonlocal sent
            if not sent and process.args == command:
                sent = True
                # Send SIGINT only once the group exists and the runner is waiting.
                signal.raise_signal(signal.SIGINT)
            return real_wait(process, timeout=timeout)

        monkeypatch.setattr(subprocess.Popen, "wait", interrupt_first_wait)

    reporter = _RecordingReporter()
    with (tmp_path / "gym.log").open("w") as log:

        def run():
            return _run_gym(
                command,
                cwd=tmp_path,
                env=dict(os.environ),
                log=log,
                timeout_s=1,
                reporter=reporter,
            )

        if interrupt:
            with pytest.raises(KeyboardInterrupt):
                run()
        else:
            assert run() is None
    cleanup = [event for event in reporter.events if event.stage == "cleanup"]
    assert [event.state for event in cleanup] == ["running", "complete"]
    assert cleanup[-1].detail == "NeMo Gym stopped"


@pytest.mark.parametrize("exit_early", [False, True])
def test_gym_cleanup_stops_detached_servers_but_not_other_runs(tmp_path: Path, exit_early: bool) -> None:
    import socket
    import subprocess
    import sys

    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    ready = tmp_path / "server.json"
    child = (
        "import json, os, signal, socket, time\n"
        "signal.signal(signal.SIGTERM, lambda *_: exit(0))\n"
        "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen()\n"
        f"open({str(ready)!r}, 'w').write(json.dumps([os.getpid(), s.getsockname()[1]]))\n"
        "time.sleep(60)\n"
    )
    leader = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}], start_new_session=True)\n"
        "time.sleep(0.5)\n" + ("sys.exit(1)\n" if exit_early else "time.sleep(60)\n")
    )
    try:
        with (tmp_path / "gym.log").open("w") as log:
            result = _run_gym([sys.executable, "-c", leader], cwd=tmp_path, env=dict(os.environ), log=log, timeout_s=2)
        assert result == (1 if exit_early else None)
        _pid, port = json.loads(ready.read_text())
        with socket.socket() as connection:
            assert connection.connect_ex(("127.0.0.1", port)) != 0
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_detached_process_discovery_requires_this_runs_exact_marker(monkeypatch) -> None:
    from types import SimpleNamespace

    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    monkeypatch.setattr(
        gym_runner.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            stdout="11 11 S python SKILL_EVAL_NEMO_GYM_RUN_TOKEN=this-run\n"
            "12 12 S python SKILL_EVAL_NEMO_GYM_RUN_TOKEN=this-run-other\n"
            "13 13 S python SKILL_EVAL_NEMO_GYM_RUN_TOKEN=another-run\n"
            "14 10 S python SKILL_EVAL_NEMO_GYM_RUN_TOKEN=this-run\n"
            "15 15 Z python SKILL_EVAL_NEMO_GYM_RUN_TOKEN=this-run\n"
        ),
    )
    assert gym_runner._gym_run_processes("this-run", 10) == [11]


def test_detached_process_discovery_error_is_actionable_and_does_not_echo_environment(monkeypatch) -> None:
    import subprocess

    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    def unavailable(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["ps"], output="credential-value")

    monkeypatch.setattr(gym_runner.subprocess, "run", unavailable)
    with pytest.raises(gym_runner.GymCleanupError, match="check host process access") as error:
        gym_runner._gym_run_processes("this-run", 10)
    assert "credential-value" not in str(error.value)


def test_gym_judge_override_reaches_the_staged_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_staged_tasks: None
) -> None:
    import tomllib

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv("LLM_JUDGE_MODEL", "judge-override-model")
    result = _run_fake_gym(skill, tmp_path)
    task_toml = next((Path(result["run_dir"]) / "_harbor-tasks" / "codex" / "with").glob("*/task.toml"))
    verifier_env = tomllib.loads(task_toml.read_text())["verifier"]["env"]
    assert verifier_env["LLM_JUDGE_MODEL"] == "${LLM_JUDGE_MODEL}"
    assert result["run_config"]["judge"]["model"] == "judge-override-model"


def test_gym_run_removes_staged_tasks_and_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    result = _run_fake_gym(skill, tmp_path)
    run_dir = Path(result["run_dir"])
    assert not (run_dir / "_harbor-tasks").exists() and not (run_dir / "_harbor-jobs").exists()
    assert (run_dir / "_nemo-gym").is_dir()
    assert result["run_config"]["harbor"]["jobs_retained"] is False
    assert json.loads((run_dir / "run_config.json").read_text())["harbor"]["jobs_retained"] is False


@pytest.mark.parametrize("reachable", [True, False])
def test_doctor_reports_nemo_gym_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reachable: bool) -> None:
    from skillevaluator.tier3 import commands
    from skillevaluator.tier3.nemo_gym import backend
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    gym = tmp_path / "gym"
    import sys

    gym.write_text(_FAKE_GYM.format(python=sys.executable))
    gym.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(gym))
    monkeypatch.setattr(backend, "nemo_gym_version", lambda _bin: "0.7.0")
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(commands, "_docker_daemon_error", lambda _env: None)
    monkeypatch.setattr(
        gym_runner, "_model_endpoint", lambda model, **_kwargs: (model or "m", "http://127.0.0.1:9/v1", "k")
    )
    probes = []

    def endpoint_probe(url):
        probes.append(url)
        return None if reachable else "check SKILL_EVAL_NEMO_GYM_MODEL_URL"

    monkeypatch.setattr(commands, "_nemo_gym_policy_endpoint_error", endpoint_probe)
    rows = commands._nemo_gym_doctor_rows(["codex", "opencode"], "docker", {})
    assert rows == [
        ("NeMo Gym CLI", "pass", f"{gym} (nemo-gym 0.7.0)"),
        ("NeMo Gym backend", "pass", "docker sandbox ready")
        if reachable
        else ("NeMo Gym backend", "fail", "codex: check SKILL_EVAL_NEMO_GYM_MODEL_URL"),
    ]
    assert probes == ["http://127.0.0.1:9/v1"]

    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(tmp_path / "missing"))
    rows = commands._nemo_gym_doctor_rows(["codex", "goose"], "local", {})
    assert rows[0][:2] == ("NeMo Gym CLI", "fail")
    details = " ".join(detail for _name, status, detail in rows[1:] if status == "fail")
    assert "goose" in details and "docker only" in details


@pytest.mark.parametrize("status", [200, 307, 401, 403, 404, 405])
def test_policy_endpoint_probe_accepts_any_http_response_without_credentials(status: int) -> None:
    import http.server
    import threading

    from skillevaluator.tier3.commands import _nemo_gym_policy_endpoint_error

    headers = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            headers.append(dict(self.headers))
            self.send_response(status)
            self.send_header("Location", "http://127.0.0.1:9/unreachable")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        assert _nemo_gym_policy_endpoint_error(f"http://127.0.0.1:{server.server_port}/v1") is None
        assert len(headers) == 1
        assert not any(name.lower() in {"authorization", "x-api-key"} for name in headers[0])
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("url", ["", "not-a-url", "http://127.0.0.1:9/v1", "http://user:credential@127.0.0.1:9/v1"])
def test_policy_endpoint_probe_failure_is_actionable_and_redacted(url: str) -> None:
    from skillevaluator.tier3.commands import _nemo_gym_policy_endpoint_error

    error = _nemo_gym_policy_endpoint_error(url)
    assert error and "SKILL_EVAL_NEMO_GYM_MODEL_URL" in error and "network access" in error
    assert "credential@" not in error


def test_policy_endpoint_probe_has_a_hard_deadline_even_for_stalled_dns(monkeypatch) -> None:
    import subprocess

    from skillevaluator.tier3 import commands

    def stalled_probe(args, **kwargs):
        assert kwargs["timeout"] == 3
        assert kwargs["input"] == "https://example.invalid/v1"
        assert "https://example.invalid/v1" not in args
        assert kwargs["stderr"] == subprocess.DEVNULL
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(commands.subprocess, "run", stalled_probe)
    error = commands._nemo_gym_policy_endpoint_error("https://example.invalid/v1")
    assert "timed out after 3s" in error and "SKILL_EVAL_NEMO_GYM_MODEL_URL" in error


def test_policy_endpoint_probe_does_not_import_from_checkout(tmp_path: Path, monkeypatch) -> None:
    from skillevaluator.tier3.commands import _nemo_gym_policy_endpoint_error

    marker = tmp_path / "imported"
    (tmp_path / "http.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    monkeypatch.chdir(tmp_path)
    _nemo_gym_policy_endpoint_error("http://127.0.0.1:9/v1")
    assert not marker.exists()


def test_policy_endpoint_probe_environment_excludes_credentials(monkeypatch) -> None:
    import subprocess

    from skillevaluator.tier3 import commands

    monkeypatch.setenv("OPENAI_API_KEY", "test-probe-credential")

    def probe(_args, **kwargs):
        assert "OPENAI_API_KEY" not in tuple(kwargs.get("env", os.environ))
        return subprocess.CompletedProcess(_args, 0)

    monkeypatch.setattr(commands.subprocess, "run", probe)
    assert commands._nemo_gym_policy_endpoint_error("http://127.0.0.1:9/v1") is None


@pytest.mark.parametrize("proxy_name", ["http_proxy", "HTTP_PROXY"])
@pytest.mark.parametrize("scheme", ["http://", ""])
@pytest.mark.parametrize(
    "endpoint_scheme, status",
    [("http", 405), ("http", 407), ("http", 502), ("http", 504), ("https", 407), ("https", 502), ("https", 504)],
)
def test_policy_endpoint_probe_honors_anonymous_http_proxy(
    monkeypatch, proxy_name, scheme, endpoint_scheme, status
) -> None:
    import http.server
    import threading

    from skillevaluator.tier3.commands import _nemo_gym_policy_endpoint_error

    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            requests.append((self.path, tuple(self.headers)))
            self.send_response(status)
            self.end_headers()

        def log_message(self, *_args):
            pass

        def do_CONNECT(self):
            self.do_HEAD()

    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    proxy_name = proxy_name.replace("http", endpoint_scheme).replace("HTTP", endpoint_scheme.upper())
    monkeypatch.setenv(proxy_name, f"{scheme}user:password@127.0.0.1:{server.server_port}")
    try:
        error = _nemo_gym_policy_endpoint_error(f"{endpoint_scheme}://policy.invalid/v1")
        expected_path = "http://policy.invalid/v1" if endpoint_scheme == "http" else "policy.invalid:443"
        assert len(requests) == 1 and requests[0][0] == expected_path
        assert not {name.lower() for name in requests[0][1]} & {"authorization", "proxy-authorization", "x-api-key"}
        if status != 405:
            assert error and "proxy" in error
            if status == 407:
                assert "authentication" in error
            return
        assert error is None
        monkeypatch.setenv(proxy_name, "http://127.0.0.1:9")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        assert _nemo_gym_policy_endpoint_error(f"http://127.0.0.1:{server.server_port}/v1") is None
        assert len(requests) == 2 and requests[1][0] == "/v1"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("status", [502, 504])
def test_https_policy_endpoint_origin_error_after_proxy_tunnel_is_reachable(monkeypatch, status) -> None:
    import io
    import urllib.error
    import urllib.request
    from types import SimpleNamespace

    from skillevaluator.tier3 import commands

    def origin_response(request, **_kwargs):
        raise urllib.error.HTTPError(request.full_url, status, "origin gateway error", {}, None)

    monkeypatch.setattr(sys, "stdin", io.StringIO("https://policy.invalid/v1"))
    monkeypatch.setattr(urllib.request, "getproxies_environment", lambda: {"https": "http://proxy.invalid"})
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_handlers: SimpleNamespace(open=origin_response))
    exec(commands._POLICY_ENDPOINT_PROBE, {})


def test_tier3_doctor_accepts_backend_option() -> None:
    from click.testing import CliRunner

    from skillevaluator.cli import cli

    result = CliRunner().invoke(cli, ["tier3", "doctor", "--help"])
    assert result.exit_code == 0 and "--backend" in result.output


def test_tier3_doctor_aimlapi_requires_an_explicit_nemo_gym_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3 import commands

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("AIMLAPI_API_KEY", "aimlapi-test-key")
    monkeypatch.setattr(commands, "_nemo_gym_doctor_rows", lambda *_args, **_kwargs: [])

    rows = commands.readiness_rows(agents=None, env_mode="docker", backend="nemo-gym")

    assert (
        "Harbor agents",
        "fail",
        "No automatic NeMo Gym agent is configured for provider 'aimlapi'. Select one with --agents.",
    ) in rows


def test_tier3_doctor_cometapi_requires_an_explicit_nemo_gym_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3 import commands

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "cometapi")
    monkeypatch.setenv("COMETAPI_API_KEY", "cometapi-test-key")
    monkeypatch.setattr(commands, "_nemo_gym_doctor_rows", lambda *_args, **_kwargs: [])

    rows = commands.readiness_rows(agents=None, env_mode="docker", backend="nemo-gym")

    assert (
        "Harbor agents",
        "fail",
        "No automatic NeMo Gym agent is configured for provider 'cometapi'. Select one with --agents.",
    ) in rows


def test_fake_gym_run_stages_native_harbor_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    task = skill / "evals" / "harbor" / "case-001"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "nvidia/case-001"\n\n[metadata]\nentry_id = "case-001"\n\n'
        "[agent]\ntimeout_sec = 300.0\n\n[verifier]\ntimeout_sec = 600.0\n\n[environment]\n"
        'skills_dir = "/workspace/skills"\n'
    )
    (task / "instruction.md").write_text("Native instruction NATIVE-7341.\n")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\nWORKDIR /workspace\n")
    (task / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    staged: dict[str, str] = {}
    original_stage = gym_runner.stage_for_gym

    def recording_stage(arm_dir: Path, *args, **kwargs) -> None:
        original_stage(arm_dir, *args, **kwargs)
        for instruction in arm_dir.glob("*/instruction.md"):
            staged[arm_dir.name] = instruction.read_text()
            assert "skills_dir" not in (instruction.parent / "task.toml").read_text()

    monkeypatch.setattr(gym_runner, "stage_for_gym", recording_stage)
    # The fake Gym writes what the native test.sh writes: only reward.txt.
    monkeypatch.setenv("FAKE_GYM_REWARD_TXT", "1")
    result = _run_fake_gym(skill, tmp_path)
    assert set(staged) == {"with", "without"}
    assert all("NATIVE-7341" in text for text in staged.values())
    run_config = json.loads((Path(result["run_dir"]) / "run_config.json").read_text())
    assert run_config["task_source"] == "native_harbor"
    assert result.get("execution_status") != "failed", result.get("execution_errors")
    assert result["agents"]["codex"]["num_trials_with"] == 1
    assert result["agents"]["codex"]["num_trials_without"] == 1


def test_fake_gym_run_reuses_the_shared_base_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.harbor import adapter
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    skill, _env_log = _fake_gym_skill(
        tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  base_image_mode: rebuild\n"
    )
    builds: list[bool] = []

    def fake_build(*_args, force_rebuild: bool = False, **_kwargs) -> str:
        builds.append(force_rebuild)
        return "skillevaluator-base:test"

    monkeypatch.setattr(adapter, "build_eval_base_image", fake_build)
    dockerfiles: list[str] = []
    original_stage = gym_runner.stage_for_gym

    def recording_stage(arm_dir: Path, *args, **kwargs) -> None:
        original_stage(arm_dir, *args, **kwargs)
        dockerfiles.extend(path.read_text() for path in arm_dir.glob("*/environment/Dockerfile"))

    monkeypatch.setattr(gym_runner, "stage_for_gym", recording_stage)
    result = _run_fake_gym(skill, tmp_path)
    assert builds == [True]
    assert dockerfiles and all("FROM skillevaluator-base:test" in text for text in dockerfiles)
    run_config = json.loads((Path(result["run_dir"]) / "run_config.json").read_text())
    assert run_config["harbor"]["base_image_mode"] == "rebuild"


class _RecordingReporter:
    def __init__(self) -> None:
        self.plans: list = []
        self.events: list = []

    def start(self, plan) -> None:
        self.plans.append(plan)

    def set_secret_values(self, values) -> None:
        del values

    def emit(self, event) -> None:
        self.events.append(event)

    def heartbeat(self) -> None:
        pass

    def close(self) -> None:
        pass


def _native_task(skill: Path, extra: str = "") -> Path:
    task = skill / "evals" / "harbor" / "case-001"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n\n[task]\nname = "nvidia/case-001"\n\n[metadata]\nentry_id = "case-001"\n\n'
        '[agent]\ntimeout_sec = 300.0\n\n[environment]\nskills_dir = "/workspace/skills"\n' + extra
    )
    (task / "instruction.md").write_text("Native instruction.\n")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    return task


def test_codex_inherits_the_task_environment_without_runtime_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n"
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    _native_task(skill, '\n[environment.env]\nSERVICE_URL = "http://svc:8080"\n')
    _run_fake_gym(skill, tmp_path, skip_baseline=True)
    override = "++codex_agent.responses_api_agents.codex_agent.inherit_sandbox_environment=true"
    launches = [json.loads(line) for line in env_log.read_text().splitlines()]
    assert launches and all(override in launch["argv"] for launch in launches)


def test_reward_txt_is_scored_like_harbor(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.results import read_verifier_rewards

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "reward.txt").write_text("0.5\n")
    assert read_verifier_rewards(logs) == {"reward": 0.5}
    (logs / "reward.txt").write_text("nan\n")
    assert read_verifier_rewards(logs) is None
    (logs / "reward.json").write_text(json.dumps({"overall": 0.9}))
    assert read_verifier_rewards(logs) == {"overall": 0.9}
    row = {
        "_ng_task_id": {"taskset": "arm", "task_id": "t1"},
        "verifier_return_code": 0,
        "verifier_logs_dir": str(tmp_path / "txt"),
    }
    (tmp_path / "txt").mkdir()
    (tmp_path / "txt" / "reward.txt").write_text("1\n")
    job = tmp_path / "job"
    errors = write_job_from_rollouts([row], job, eval_name="codex__m", task_case_ids={"t1": "case-1"}, n_attempts=1)
    assert errors == []
    trial = json.loads((job / "t1__gym001" / "result.json").read_text())
    assert trial["verifier_result"]["rewards"] == {"entry_id": "case-1", "reward": 1.0}


_SYNTHETIC_POLICY_KEY = "gw-policy-0a1b2c3d4e5f6789"


def test_rollout_row_failures_are_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    secret = _SYNTHETIC_POLICY_KEY
    monkeypatch.setenv(MODEL_API_KEY_ENV, secret)
    monkeypatch.setenv("FAKE_GYM_FAILURE", f"AuthenticationError: 401 invalid key {secret}")
    result = _run_fake_gym(skill, tmp_path, skip_baseline=True, max_cases=1)
    run_dir = Path(result["run_dir"])
    assert "AuthenticationError" in json.dumps(result)
    assert secret not in json.dumps(result)
    assert all(secret not in path.read_text() for path in run_dir.rglob("*.json"))


def test_gym_run_masks_the_harbor_value_set_in_the_judge_text_of_every_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3.nemo_gym import runner

    config = (
        "schema_version: 1\nharbor:\n  runtime_env:\n"
        '    SERVICE_API_TOKEN: ${SERVICE_API_TOKEN}\n    SERVICE_KEY: "Bearer ${SERVICE_KEY}"\n'
        "    PLAIN_SETTING: ${PLAIN_SETTING}\n    TARGET_CASE: ${TARGET_CASE}\n    ALIAS_SETTING: ${CORP_VALUE}\n"
    )
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    # No value has a known key shape, so only its exact text identifies it. The shell also holds a credential
    # (GITHUB_TOKEN="host-only-token", set by the fixture) that nothing passes to Gym or to the agent.
    masked = {
        "token": "svc-live-aaaabbbbcccc-1111",  # approved by name, passed as a runtime_env entry
        "bare key": "svc-key-aaaabbbb-7777",  # approved by name; the entry wraps it as "Bearer <value>"
        "shell key": "shell-key-aaaabbbb-6666",  # approved by name, exported, and in no runtime_env entry
        "policy": "gw-policy-aaaabbbb-5555",
        "judge": "judge-key",  # the judge's key, which the fixture sets
        "uv index": "uv-pass-aaaabbbb-1212",  # a credential-named host variable that Gym receives
        "proxy password": "proxy-pass-1111",  # the userinfo of a URL with credentials that Gym receives
        "first launch": "tok-arm1-aaaabbbbcccc",  # the provider token of the first launch only
        "second launch": "tok-arm2-aaaabbbbcccc",  # and of the second launch only
        "alias": "corp-alias-aaaabbbb-4242",  # approved by name, and the value of another variable
    }
    plain, shell_only = "plain-setting-aaaa", "host-only-token"
    approved = "SERVICE_API_TOKEN,SERVICE_KEY,SHELL_APPROVED_KEY,ALIAS_SETTING"  # names, which the verifier may print
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", approved)
    monkeypatch.setenv("SERVICE_API_TOKEN", masked["token"])
    monkeypatch.setenv("SERVICE_KEY", masked["bare key"])
    monkeypatch.setenv("SHELL_APPROVED_KEY", masked["shell key"])
    monkeypatch.setenv("CORP_VALUE", masked["alias"])  # the entry ALIAS_SETTING takes it; the shell has no such name
    monkeypatch.setenv(MODEL_API_KEY_ENV, masked["policy"])
    monkeypatch.setenv("UV_INDEX_PRIVATE_PASSWORD", masked["uv index"])
    monkeypatch.setenv("HTTPS_PROXY", f"http://proxyproxy:{masked['proxy password']}@pp.test:80")
    monkeypatch.setenv("PLAIN_SETTING", plain)
    monkeypatch.setenv("TARGET_CASE", "calc-001")  # an ordinary setting that equals the id of the case
    launches = iter([masked["first launch"], masked["second launch"]])

    def refresh(credentials, *, policy_uses_provider_key, timeout_s):
        return {**credentials, "OPENAI_API_KEY": next(launches)}, timeout_s  # a token minted for each launch

    monkeypatch.setattr(runner, "_refresh_adc_credentials", refresh)
    quoted = ", ".join([*masked.values(), plain, shell_only])
    debug_line = f"{approved} approved; debug: SERVICE_API_TOKEN=svc-live-aaabbbcccdddeee"
    reason_text = f"{debug_line}; printed {quoted}"
    real_run_gym = runner._run_gym
    kept: dict[Path, str] = {}  # what Gym writes in its own folder, which the run leaves as it was written

    def replay(command, *, cwd, **kwargs):
        # Gym prints the debug line, which the runner writes to gym.log through its own redactor.
        real_run_gym([sys.executable, "-c", f"print({debug_line!r})"], cwd=cwd, **kwargs)
        # A verifier that quotes every value in its judge text, as the fake Gym in this file writes rollouts.
        output = Path(command[command.index("--output") + 1])
        trajectory = {
            "schema_version": "ATIF-v1.7",
            "session_id": "s",
            "agent": {"name": "a", "version": "1"},
            "steps": [{"step_id": 1, "source": "agent", "message": debug_line}],
        }
        rows = []
        for task in sorted(path for path in Path(command[3]).iterdir() if (path / "task.toml").is_file()):
            logs = cwd / "verifier" / task.name
            logs.mkdir(parents=True)
            reward = {"overall": 0.5, "details": {"goal_accuracy": {"score": 0.5, "reason": reason_text}}}
            for name, content in (
                ("reward.json", reward),
                ("skill_evaluator_reward.json", reward),
                ("trajectory.json", trajectory),
            ):
                kept[logs / name] = json.dumps(content)
                (logs / name).write_text(kept[logs / name], encoding="utf-8")
            rows.append(
                {
                    "_ng_task_id": {"taskset": Path(command[3]).name, "task_id": task.name},
                    "verifier_return_code": 0,
                    "verifier_logs_dir": str(logs),
                    "episode_id": {"rollout_id": "r0", "attempt": 0},
                }
            )
        kept[output] = "".join(json.dumps(row) + "\n" for row in rows)
        output.write_text(kept[output], encoding="utf-8")
        return 0

    monkeypatch.setattr(runner, "_run_gym", replay)
    result = _run_fake_gym(skill, tmp_path, max_cases=1, n_attempts=1)
    assert "error" not in result, result
    run_dir = Path(result["run_dir"])

    shown = f"{approved} approved; debug: SERVICE_API_TOKEN=<redacted>"
    for arm in ("with-skill", "without-skill"):
        (trial,) = (run_dir / "codex" / arm / "trials").iterdir()
        reward = json.loads((trial / "reward.json").read_text(encoding="utf-8"))
        reason = reward["details"]["goal_accuracy"]["reason"]
        # The approved names stay readable, in the judge text and where the runner masks the text it writes
        # (gym.log and the trajectory), and the trajectory keeps the key-shape mask of NAME=value.
        gym_log = (run_dir / "_nemo-gym" / f"codex-{arm.partition('-')[0]}" / "gym.log").read_text(encoding="utf-8")
        trajectory = json.loads((trial / "trajectory.json").read_text(encoding="utf-8"))
        assert gym_log.startswith(f"{approved} approved; debug: SERVICE_API_TOKEN="), (arm, gym_log)
        assert trajectory["steps"][0]["message"] == shown, (arm, trajectory)
        # Every passed value is masked, whichever launch held it (a last-arm-only or first-arm-only set
        # leaves the other launch's token).
        assert reason.startswith(f"{shown}; printed ") and reason.count("<redact") == len(masked) + 1, (arm, reason)
        # An ordinary setting and the credential that nothing passed stay as written, and so do the identifiers.
        assert reason.endswith(f", {plain}, {shell_only}"), (arm, reason)
        assert (reward["entry_id"], reward["trial_id"]) == ("calc-001", "calc-001__gym001")
    # Every file the run publishes outside Gym's own folder, and the returned result, hold none of the values.
    suffixes = {".json", ".txt", ".log", ".html", ".md"}
    published = [
        path
        for path in run_dir.rglob("*")
        if path.is_file() and path.suffix in suffixes and "_nemo-gym" not in path.relative_to(run_dir).parts
    ]
    published_texts = {str(path.relative_to(run_dir)): path.read_text(encoding="utf-8") for path in published}
    published_texts["returned result"] = json.dumps(result, default=str)
    assert any(name.endswith("report.html") for name in published_texts)
    leaked = [name for name, text in published_texts.items() if any(value in text for value in masked.values())]
    assert leaked == []
    # Gym's own folder keeps the rollouts and the verifier files as Gym wrote them, in both arms.
    assert len(kept) == 8
    assert all(path.read_text(encoding="utf-8") == text for path, text in kept.items())


def _replay_gym_failures(monkeypatch: pytest.MonkeyPatch, text_of) -> dict[Path, str]:
    """Run Gym as a process that prints a failure text and returns no rollout; return the files Gym wrote.

    ``text_of`` gets the environment of each launch. The text is what Gym prints, which the runner writes to
    gym.log through its own redactor, and the failure that Gym records for each staged task beside the rollouts.
    """
    from skillevaluator.tier3.nemo_gym import runner

    real_run_gym = runner._run_gym
    kept: dict[Path, str] = {}  # what Gym writes in its own folder, which the run leaves as it was written

    def replay(command, *, cwd, **kwargs):
        text = text_of(kwargs["env"])
        real_run_gym([sys.executable, "-c", f"print({text!r})"], cwd=cwd, **kwargs)
        output = Path(command[command.index("--output") + 1])
        tasks = sorted(path.name for path in Path(command[3]).iterdir() if (path / "task.toml").is_file())
        kept[output] = ""
        kept[output.with_name("rollouts_failures.jsonl")] = "".join(
            json.dumps({"_ng_task_id": {"taskset": Path(command[3]).name, "task_id": task}, "error": text}) + "\n"
            for task in tasks
        )
        for path in (output, output.with_name("rollouts_failures.jsonl")):
            path.write_text(kept[path], encoding="utf-8")
        return 0

    monkeypatch.setattr(runner, "_run_gym", replay)
    return kept


def _published_gym_texts(run_dir: Path, result: dict) -> dict[str, str]:
    """Every text a Gym run publishes, gym.log included but not Gym's other files, and the returned result.

    A JSON file also gives its decoded strings and a report gives its unescaped text, so a value is found
    whatever escapes the file puts around it.
    """
    import html

    def strings(node) -> list[str]:
        if isinstance(node, str):
            return [node]
        items = [*node, *node.values()] if isinstance(node, dict) else node if isinstance(node, list) else []
        return [text for item in items for text in strings(item)]

    texts: dict[str, str] = {}
    for path in run_dir.rglob("*"):
        parts = path.relative_to(run_dir).parts
        if not path.is_file() or path.suffix not in {".json", ".txt", ".log", ".html", ".md"}:
            continue
        if "_nemo-gym" in parts and path.name != "gym.log":
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            text += "\n" + "\n".join(strings(json.loads(text)))
        texts["/".join(parts)] = html.unescape(text) if path.suffix == ".html" else text
    texts["returned result"] = json.dumps(result, default=str) + "\n" + "\n".join(strings(result))
    return texts


def test_gym_run_masks_approved_values_in_the_failure_text_of_a_failed_rollout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3.nemo_gym import runner

    config = 'schema_version: 1\nharbor:\n  runtime_env:\n    SERVICE_KEY: "Bearer ${SERVICE_KEY}"\n'
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    wrapped, shell_only = "svc-key-aaaabbbb-7777", "shell-key-aaaabbbb-6666"
    launch_tokens = ["tok-arm1-aaaabbbbcccc", "tok-arm2-aaaabbbbcccc"]  # the provider token of each launch
    values = [wrapped, shell_only, *launch_tokens]
    tokens = iter(launch_tokens)
    approved = "SERVICE_KEY,SHELL_APPROVED_KEY,SERVICE_MODE"  # names, which stay readable
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", approved)
    # The entry wraps SERVICE_KEY as "Bearer <value>", so its bare value is no entry; SHELL_APPROVED_KEY is in none.
    monkeypatch.setenv("SERVICE_KEY", wrapped)
    monkeypatch.setenv("SHELL_APPROVED_KEY", shell_only)
    monkeypatch.setenv("SERVICE_MODE", "on")  # approved too, but a flag: too short to mask in text

    def refresh(credentials, *, policy_uses_provider_key, timeout_s):
        return {**credentials, "OPENAI_API_KEY": next(tokens)}, timeout_s  # a token minted for each launch

    monkeypatch.setattr(runner, "_refresh_adc_credentials", refresh)
    failure = f"{approved} approved; request failed with {wrapped} and {shell_only}; mode on"
    launched: list[str] = []  # the token of each launch, in order

    def failure_text(env) -> str:
        # The failure quotes the token of this launch and of each earlier one.
        launched.append(env["OPENAI_API_KEY"])
        return failure + "".join(f"; launch token {token}" for token in launched)

    kept = _replay_gym_failures(monkeypatch, failure_text)
    result = _run_fake_gym(skill, tmp_path, max_cases=1, n_attempts=1)
    run_dir = Path(result["run_dir"])

    # Every file the run publishes, gym.log included, and the returned result hold none of the values.
    published_texts = _published_gym_texts(run_dir, result)
    names = {Path(name).name for name in published_texts}
    assert {"result.json", "report.html", "failure.json", "summary.json", "gym.log"} <= names
    leaked = [name for name, text in published_texts.items() if any(value in text for value in values)]
    assert leaked == []
    # The approved names stay readable where the failure is shown: in gym.log and in the result's execution errors.
    shown = f"{approved} approved; request failed with "
    gym_logs = sorted(run_dir.glob("_nemo-gym/*/gym.log"))
    assert len(gym_logs) == 2
    for log, markers in zip(gym_logs, (3, 4), strict=True):  # the values, and one token per launch so far
        first_line = log.read_text(encoding="utf-8").splitlines()[0]
        assert first_line.startswith(shown) and first_line.count("<redact") == markers, first_line
        assert "; mode on; launch token " in first_line, first_line
    assert result["execution_status"] == "failed"
    launch_errors = [error for error in result["execution_errors"] if error.startswith("codex ")]
    assert launch_errors == [
        f"codex {arm}-skill: NeMo Gym returned 0/1 rollouts for case calc-001: {shown}<redacted> and <redacted>; mode on"
        + "; launch token <redacted>" * count
        for arm, count in (("with", 1), ("without", 2))
    ]
    # Gym's own folder keeps the failures as Gym wrote them.
    assert len(kept) == 4 and all(path.read_text(encoding="utf-8") == text for path, text in kept.items())


def _json_forms(value: str) -> list[str]:
    """Return ``value`` and the two forms JSON writes it in, with and without ``\\u`` escapes."""
    return [value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1]]


@pytest.mark.parametrize(
    "approved_value",
    ['q"uo\\te-ü-aaaabbbb-1111', "-----BEGIN KEY-----\naaaabbbb11112222\n-----END KEY-----"],
    ids=["quote, backslash and non-ASCII", "multi-line key"],
)
def test_gym_run_masks_json_forms_and_short_values_in_the_failure_text_of_a_failed_rollout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approved_value: str
) -> None:
    config = "schema_version: 1\nharbor:\n  runtime_env:\n    ORDINARY_NOTE: ${ORDINARY_NOTE}\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    short_approved, short_ordinary = "pq-r5", "note5"  # five characters: below the eight that the collector needs
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "SHELL_APPROVED_KEY,SHORT_APPROVED_KEY")
    monkeypatch.setenv("SHELL_APPROVED_KEY", approved_value)
    monkeypatch.setenv("SHORT_APPROVED_KEY", short_approved)
    monkeypatch.setenv("ORDINARY_NOTE", short_ordinary)
    # The text quotes the value as it is, and in the two forms JSON writes it in (with and without \u escapes).
    forms = _json_forms(approved_value)
    failure = f"raw={forms[0]} ascii={forms[1]} utf8={forms[2]}; approved {short_approved}; note {short_ordinary}; on"
    _replay_gym_failures(monkeypatch, lambda _env: failure)
    result = _run_fake_gym(skill, tmp_path, max_cases=1, n_attempts=1)
    run_dir = Path(result["run_dir"])

    published_texts = _published_gym_texts(run_dir, result)
    assert {"result.json", "report.html", "failure.json", "summary.json", "gym.log"} <= {
        Path(name).name for name in published_texts
    }
    leaked = [
        name
        for name, text in published_texts.items()
        if any(value in text for value in (*forms, short_approved, short_ordinary))
    ]
    assert leaked == []
    # What the failure says besides the values stays readable, in the execution errors and in gym.log.
    assert [error for error in result["execution_errors"] if error.startswith("codex ")] == [
        f"codex {arm}-skill: NeMo Gym returned 0/1 rollouts for case calc-001: "
        "raw=<redacted> ascii=<redacted> utf8=<redacted>; approved <redacted>; note <redacted>; on"
        for arm in ("with", "without")
    ]
    for log in run_dir.glob("_nemo-gym/*/gym.log"):
        assert log.read_text(encoding="utf-8").rstrip().endswith("; on"), log


@pytest.mark.parametrize("stage", ["credential refresh", "launch", "cleanup"])
def test_gym_run_masks_launch_credentials_and_their_json_forms_in_the_text_of_a_failed_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from skillevaluator.tier3.nemo_gym import runner

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    # What a launch holds beside the judge's key: the policy key, host variables that Gym takes in Docker mode and
    # the provider token minted for the launch. The values hold a quote, a backslash and a non-ASCII character,
    # or JSON text, so that the forms JSON writes them in differ from the values.
    policy, token = 'q"uo\\te-ü-aaaabbbb-1111', 'tok"en\\ü-aaaabbbbcccc'
    docker_auth = '{"a":{"b":{"auth":"aaaabbbb"}}}'
    proxy_user, proxy_password = "proxyuser", "proxy-pass-1111"
    short_user, short_password = "zqj", "kx7"  # under four characters: masked as whole words, as a URL's userinfo is
    monkeypatch.setenv(MODEL_API_KEY_ENV, policy)
    monkeypatch.setenv("DOCKER_AUTH_CONFIG", docker_auth)
    monkeypatch.setenv("HTTPS_PROXY", f"http://{proxy_user}:{proxy_password}@pp.test:80")
    monkeypatch.setenv("HTTP_PROXY", f"http://{short_user}:{short_password}@pp.test:80")
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "SERVICE_KEY")  # a name, which stays readable
    values = [policy, docker_auth, proxy_user, proxy_password, f"{proxy_user}:{proxy_password}"]
    if stage != "credential refresh":
        values.append(token)  # the token exists only once the refresh has succeeded
    forms = list(dict.fromkeys(form for value in values for form in _json_forms(value)))
    quoted = [*forms, short_user, short_password, f"{short_user}:{short_password}"]
    failure = f"SERVICE_KEY approved; failed with {', '.join(quoted)}; mode on; {short_user}x"
    masked = f"SERVICE_KEY approved; failed with {', '.join(['<redacted>'] * len(quoted))}; mode on; {short_user}x"

    def refresh(credentials, *, policy_uses_provider_key, timeout_s):
        if stage == "credential refresh":
            raise RuntimeError(failure)
        return {**credentials, "OPENAI_API_KEY": token}, timeout_s

    def launch(command, **_kwargs):
        raise (runner.GymLaunchError if stage == "launch" else runner.GymCleanupError)(failure)

    monkeypatch.setattr(runner, "_refresh_adc_credentials", refresh)
    monkeypatch.setattr(runner, "_run_gym", launch)
    console = io.StringIO()
    reporter = PlainProgressReporter(stream=console, refresh_interval=3600)
    result = _run_fake_gym(skill, tmp_path, max_cases=1, n_attempts=1, progress_reporter=reporter)
    reporter.close()

    published_texts = {**_published_gym_texts(Path(result["run_dir"]), result), "console": console.getvalue()}
    assert {"result.json", "report.html", "summary.json"} <= {Path(name).name for name in published_texts}
    leaked = [name for name, text in published_texts.items() if any(form in text for form in forms)]
    assert leaked == []
    # The text keeps its words, and so do the names. The warning of a run that could not be stopped holds it too.
    errors = [error.partition(": ")[2] for error in result["execution_errors"] if error.startswith("codex ")]
    prefix = {
        "credential refresh": "Vertex AI ADC credentials could not be refreshed: ",
        "launch": "gym eval run could not start: ",
        "cleanup": "",
    }[stage]
    assert [error for error in errors if masked in error] == [prefix + masked] * (1 if stage == "cleanup" else 2)
    assert (masked in result.get("warnings", [])) == (stage == "cleanup")


@pytest.mark.parametrize("multiline", [False, True])
def test_published_turn_diagnostics_mask_configured_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multiline: bool
) -> None:
    import subprocess

    from skillevaluator.tier3.nemo_gym import runner

    config = (
        "schema_version: 1\nharbor:\n  task_source: native_harbor\n"
        "  runtime_env:\n    SERVICE_SETTING: ${SERVICE_SETTING}\ngrading:\n  mode: custom_only\n"
    )
    skill, _ = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    _native_task(skill)
    subprocess.run(["git", "init", "--quiet", str(skill)], check=True)
    secret = "opaque first\nsecond line" if multiline else _SYNTHETIC_POLICY_KEY
    monkeypatch.setenv("SERVICE_SETTING", secret if multiline else "on")
    if not multiline:
        monkeypatch.setenv(MODEL_API_KEY_ENV, secret)

    def replay(command, *, cwd, **kwargs):
        task = next(path for path in Path(command[3]).iterdir() if (path / "task.toml").is_file())
        logs = cwd / "verifier"
        logs.mkdir()
        diagnostic = f"missing verifier reward: {secret}"
        (logs / "test-stdout.txt").write_text(f"start\n{diagnostic}\nend\n", encoding="utf-8")
        row = {
            "task_id": task.name,
            "turn_reward_strategy": "final",
            "failure_reason": diagnostic,
            "turns": [{"name": "verify", "verifier_logs_dir": str(logs), "failure": {"message": diagnostic}}],
        }
        Path(command[command.index("--output") + 1]).write_text(json.dumps(row) + "\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(runner, "_run_gym", replay)
    result = _run_fake_gym(skill, tmp_path, skip_baseline=True, max_cases=1, n_attempts=1)
    arm = Path(result["run_dir"]) / "codex" / "with-skill"
    (trial,) = (arm / "trials").iterdir()
    stdout = (trial / "steps" / "verify" / "test-stdout.txt").read_text(encoding="utf-8")
    diagnostics = {
        "returned result": json.dumps(result),
        "arm summary": (arm / "summary.json").read_text(encoding="utf-8"),
        "trial result": (trial / "result.json").read_text(encoding="utf-8"),
        "trial failure": (trial / "failure.json").read_text(encoding="utf-8"),
        "verifier stdout": stdout,
    }
    forms = (secret, json.dumps(secret)[1:-1], " ".join(secret.split()))
    assert not [name for name, text in diagnostics.items() if any(form in text for form in forms)]
    assert all("missing verifier reward" in text for text in diagnostics.values())
    assert stdout.splitlines()[::2] == ["start", "end"]


def test_malformed_mcp_servers_toml_is_handled_as_on_harbor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from skillevaluator.tier3.nemo_gym.backend import MCP_SERVERS_ERROR, TASK_MCP_ENV, nemo_gym_config_errors

    monkeypatch.delenv(TASK_MCP_ENV, raising=False)
    skill = tmp_path / "calc"
    (skill / "evals" / "environment").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: calc\ndescription: Adds numbers.\n---\n# Calc\n")
    mcp = skill / "evals" / "environment" / "mcp_servers.toml"
    mcp.write_text('[[mcp_servers]\nname = "x"\n')
    # Harbor logs the parse error and runs without MCP servers; Gym does the same.
    assert MCP_SERVERS_ERROR not in nemo_gym_config_errors(skill)
    assert "Failed to parse" in caplog.text
    mcp.write_text('[[mcp_servers]]\nname = "x"\nurl = "http://127.0.0.1:9/mcp"\n')
    assert MCP_SERVERS_ERROR in nemo_gym_config_errors(skill)
    mcp.write_text(
        '[[mcp_servers]]\nname = "x"\nurl = "http://127.0.0.1:9/mcp"\nheaders = "Bearer sk-not-a-table-1234"\n'
    )
    invalid = [error for error in nemo_gym_config_errors(skill) if "mcp_servers.toml is invalid" in error]
    assert invalid and "sk-not-a-table-1234" not in invalid[0]


def test_gym_redacts_only_credentials_not_provider_or_model_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3.harbor.progress import NullProgressReporter

    class _Recorder(NullProgressReporter):
        def __init__(self) -> None:
            super().__init__()
            self.secrets: set[str] = set()

        def set_secret_values(self, values) -> None:
            self.secrets |= set(values)

    config = (
        "schema_version: 1\nharbor:\n  runtime_env:\n"
        "    SERVICE_SETTING: ${SERVICE_SETTING}\n    SERVICE_FLAG: ${SERVICE_FLAG}\n"
    )
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    monkeypatch.setenv("SERVICE_SETTING", "runtime-value-123")
    monkeypatch.setenv("SERVICE_FLAG", "on")
    reporter = _Recorder()
    _run_fake_gym(skill, tmp_path, skip_baseline=True, max_cases=1, progress_reporter=reporter)
    assert {"judge-key", "policy-key", "runtime-value-123"} <= reporter.secrets
    assert not {"openai", "gpt-4.1-mini", "policy-model", "on"} & reporter.secrets


def test_cli_checks_gym_settings_before_autopilot_writes_a_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from click.testing import CliRunner

    from skillevaluator.cli import cli
    from skillevaluator.evaluation import EvaluationService

    skill = tmp_path / "calc"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: calc\ndescription: Adds numbers.\n---\n# Calc\n")
    gym = tmp_path / "gym"
    gym.write_text("#!/bin/sh\n")
    gym.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(gym))
    monkeypatch.setattr(
        EvaluationService, "create_autopilot_dataset", lambda *_args, **_kwargs: pytest.fail("must not generate")
    )
    base = ["evaluate", str(skill), "--backend", "nemo-gym", "--autopilot", "--progress", "off"]
    cases = [
        ({"SKILL_EVAL_NEMO_GYM_TIMEOUT_S": "abc"}, [], "SKILL_EVAL_NEMO_GYM_TIMEOUT_S"),
        ({"SKILL_EVAL_NEMO_GYM_MODEL_URL": "http://127.0.0.1:9/v1"}, [], "SKILL_EVAL_NEMO_GYM_MODEL_API_KEY"),
        (
            {"SKILL_EVAL_NEMO_GYM_MODEL_URL": "http://u:p@127.0.0.1:9/v1", MODEL_API_KEY_ENV: "k"},
            [],
            "username or password",
        ),
        (
            {"SKILL_EVAL_NEMO_GYM_MODEL_URL": "http://127.0.0.1:9/v1", MODEL_API_KEY_ENV: "EMPTY"},
            ["--agents", "codex"],
            "choose a model it serves",
        ),
        ({}, ["--override-cpus", "0"], "--override-cpus"),
        ({}, ["--override-memory-mb", "0"], "--override-memory-mb"),
    ]
    for env, flags, expected in cases:
        with monkeypatch.context() as patched:
            for name, value in env.items():
                patched.setenv(name, value)
            result = CliRunner().invoke(cli, [*base, *flags])
        assert result.exit_code == 2, (env, flags, result.output)
        assert expected in result.output, (expected, result.output)
        assert not (skill / "evals").exists()


def test_missing_dataset_is_rejected_before_a_run_dir_is_reserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3.harbor.runner import _MISSING_EVALS_DATASET_ERROR

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    (skill / "evals" / "evals.json").unlink()
    result = _run_fake_gym(skill, tmp_path)
    # The same advice as Harbor: create-eval-dataset needs EVAL.md, --prompt or --grounding skill.
    assert result == {"error": [_MISSING_EVALS_DATASET_ERROR]}
    results_root = tmp_path / "results"
    assert not results_root.exists() or not any(results_root.iterdir())


def test_native_task_mcp_servers_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym.backend import NATIVE_MCP_SERVERS_ERROR, nemo_gym_config_errors

    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n"
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    _native_task(skill, '\n[[environment.mcp_servers]]\nname = "files"\ntransport = "stdio"\ncommand = "srv"\n')
    assert NATIVE_MCP_SERVERS_ERROR in nemo_gym_config_errors(skill)
    result = _run_fake_gym(skill, tmp_path)
    assert NATIVE_MCP_SERVERS_ERROR in json.dumps(result)
    assert not env_log.exists()
    staged = tmp_path / "staged" / "case-001"
    staged.mkdir(parents=True)
    (staged / "task.toml").write_text((skill / "evals" / "harbor" / "case-001" / "task.toml").read_text())
    with pytest.raises(ValueError, match="mcp_servers"):
        stage_for_gym(staged.parent)


def test_stage_for_gym_applies_resource_overrides_and_scales_the_default_verifier_timeout(tmp_path: Path) -> None:
    import tomllib

    with_env = tmp_path / "a" / "t1"
    with_env.mkdir(parents=True)
    (with_env / "task.toml").write_text(
        '[agent]\ntimeout_sec = 300.0\n\n[verifier.env]\nX = "1"\n\n[environment]\ncpus = 2\nmemory_mb = 4096\n'
    )
    stage_for_gym(with_env.parent, timeout_multiplier=2.0, resource_overrides={"cpus": 4, "memory_mb": 8192})
    data = tomllib.loads((with_env / "task.toml").read_text())
    assert data["environment"]["cpus"] == 4 and data["environment"]["memory_mb"] == 8192
    assert data["verifier"]["timeout_sec"] == 1200.0 and data["verifier"]["env"] == {"X": "1"}
    assert data["agent"]["timeout_sec"] == 600.0

    no_env = tmp_path / "b" / "t1"
    no_env.mkdir(parents=True)
    (no_env / "task.toml").write_text("[verifier]\ntimeout_sec = 100.0\n")
    stage_for_gym(no_env.parent, timeout_multiplier=2.0, resource_overrides={"cpus": 4})
    data = tomllib.loads((no_env / "task.toml").read_text())
    assert data["environment"]["cpus"] == 4 and data["verifier"]["timeout_sec"] == 200.0


def test_native_tasks_get_cpu_and_memory_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_staged_tasks: None
) -> None:
    import tomllib

    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    _native_task(skill)
    result = _run_fake_gym(skill, tmp_path, skip_baseline=True, override_cpus=4, override_memory_mb=8192)
    staged = next((Path(result["run_dir"]) / "_harbor-tasks" / "codex" / "with").glob("*/task.toml"))
    environment = tomllib.loads(staged.read_text())["environment"]
    assert environment["cpus"] == 4 and environment["memory_mb"] == 8192


def test_results_root_is_excluded_from_the_repo_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    seen: list[tuple[Path, ...]] = []
    from skillevaluator.tier3.harbor import adapter

    original = adapter.generate_harbor_tasks

    def recording(*args, repo_context_exclude_paths=(), **kwargs):
        seen.append(tuple(repo_context_exclude_paths))
        return original(*args, repo_context_exclude_paths=repo_context_exclude_paths, **kwargs)

    monkeypatch.setattr(adapter, "generate_harbor_tasks", recording)
    del gym_runner
    _run_fake_gym(skill, tmp_path, skip_baseline=True, max_cases=1)
    assert seen and all(tmp_path / "results" in paths for paths in seen)


def test_failed_base_image_build_is_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.harbor import adapter

    skill, _env_log = _fake_gym_skill(
        tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  base_image_mode: rebuild\n"
    )
    monkeypatch.setattr(adapter, "build_eval_base_image", lambda *_args, **_kwargs: "")
    reporter = _RecordingReporter()
    _run_fake_gym(skill, tmp_path, skip_baseline=True, max_cases=1, progress_reporter=reporter)
    images = [event for event in reporter.events if event.stage == "docker-images" and event.state != "running"]
    assert [(event.state, event.detail) for event in images] == [
        ("degraded", "base image build failed; falling back to per-task Dockerfiles")
    ]


def test_gym_run_starts_the_reporter_with_its_run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    reporter = _RecordingReporter()
    result = _run_fake_gym(skill, tmp_path, progress_reporter=reporter)
    assert len(reporter.plans) == 1
    plan = reporter.plans[0]
    assert plan.output_dir == result["run_dir"] and plan.case_count == 2 and plan.matrix_trials == 4


@pytest.mark.parametrize(("verified_case", "expected", "scored"), [("auth-login", PASS, 1), ("other-case", ERROR, 0)])
def test_live_marks_keep_the_runners_case_map_after_it_removes_the_staged_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verified_case: str, expected: str, scored: int
) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    task_toml = _native_task(skill) / "task.toml"
    task_toml.write_text(task_toml.read_text().replace('entry_id = "case-001"', 'entry_id = "auth-login"'))
    monkeypatch.setenv("FAKE_GYM_ENTRY_ID", verified_case)

    result = _run_fake_gym(skill, tmp_path, skip_baseline=True)

    run_dir = Path(result["run_dir"])
    assert not (run_dir / "_harbor-tasks").exists()
    arm = run_dir / "_nemo-gym" / "codex-with"
    assert json.loads((arm / "task_case_ids.json").read_text()) == {"case-001": "auth-login"}
    marks, _running = live_case_marks(run_dir, ["codex"], pass_threshold=0.5)
    assert marks == {"codex": {"with_skill": {"case-001": [expected]}}}
    assert result["agents"]["codex"]["num_trials_with"] == scored


def test_live_marks_score_reward_logs_and_skip_normalized_gym_jobs(tmp_path: Path) -> None:
    from skillevaluator.tier3.case_summary import live_case_marks

    run_dir = tmp_path / "run"
    arm = run_dir / "_nemo-gym" / "codex-with"
    arm.mkdir(parents=True)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "reward.json").write_text(json.dumps({"overall": 0.9}))
    txt_logs = tmp_path / "txt"
    txt_logs.mkdir()
    (txt_logs / "reward.txt").write_text("0\n")
    rows = [
        {"_ng_task_id": {"task_id": "calc-001"}, "verifier_return_code": 0, "verifier_logs_dir": str(logs)},
        {"_ng_task_id": {"task_id": "calc-002"}, "verifier_return_code": 0, "verifier_logs_dir": str(txt_logs)},
    ]
    (arm / "rollouts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_job_from_rollouts(
        rows,
        run_dir / "_harbor-jobs" / "calc-codex-with",
        eval_name="codex__m",
        task_case_ids={"calc-001": "calc-001", "calc-002": "calc-002"},
        n_attempts=1,
    )
    marks, running = live_case_marks(run_dir, ["codex"])
    with_skill = marks["codex"]["with_skill"]
    assert len(with_skill["calc-001"]) == 1 and len(with_skill["calc-002"]) == 1
    from skillevaluator.tier3.case_summary import ERROR

    assert ERROR not in with_skill["calc-001"] + with_skill["calc-002"]
    assert with_skill["calc-001"] != with_skill["calc-002"]
    assert running == set()


def test_adc_refresh_follows_the_policy_key_source(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator import provider_config
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    monkeypatch.setattr(provider_config, "refresh_host_vertex_adc_environment", lambda *_args, **_kwargs: "token-c")
    base = {"OPENAI_API_KEY": "token-b", MODEL_API_KEY_ENV: "token-a"}
    refreshed, _timeout = gym_runner._refresh_adc_credentials(base, policy_uses_provider_key=True, timeout_s=60)
    assert refreshed[MODEL_API_KEY_ENV] == "token-c" and refreshed["OPENAI_API_KEY"] == "token-c"
    refreshed, _timeout = gym_runner._refresh_adc_credentials(base, policy_uses_provider_key=False, timeout_s=60)
    assert refreshed[MODEL_API_KEY_ENV] == "token-a"


def test_adc_refresh_renews_an_explicit_policy_key_that_is_the_provider_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from skillevaluator import provider_config
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    monkeypatch.setattr(provider_config, "refresh_host_vertex_adc_environment", lambda *_args, **_kwargs: "token-new")
    shared = {"OPENAI_API_KEY": "token-old", MODEL_API_KEY_ENV: "token-old"}
    refreshed, _timeout = gym_runner._refresh_adc_credentials(shared, policy_uses_provider_key=False, timeout_s=60)
    assert refreshed[MODEL_API_KEY_ENV] == "token-new" and refreshed["OPENAI_API_KEY"] == "token-new"
    assert shared[MODEL_API_KEY_ENV] == "token-old"

    monkeypatch.setenv("OPENAI_API_KEY", "token-old")
    refreshed, _timeout = gym_runner._refresh_adc_credentials(
        {MODEL_API_KEY_ENV: "token-old"}, policy_uses_provider_key=False, timeout_s=60
    )
    assert refreshed[MODEL_API_KEY_ENV] == "token-new"

    refreshed, _timeout = gym_runner._refresh_adc_credentials(
        {MODEL_API_KEY_ENV: "policy-own-key"}, policy_uses_provider_key=False, timeout_s=60
    )
    assert refreshed[MODEL_API_KEY_ENV] == "policy-own-key"


def test_second_interrupt_during_stop_still_kills_the_gym_group(tmp_path: Path) -> None:
    import sys
    import time

    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    class _InterruptingReporter(_RecordingReporter):
        def emit(self, event) -> None:
            del event
            raise KeyboardInterrupt

    pid_file = tmp_path / "leader.pid"
    script = (
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    with (tmp_path / "gym.log").open("w") as log, pytest.raises(KeyboardInterrupt):
        _run_gym(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            env=dict(os.environ),
            log=log,
            timeout_s=1,
            reporter=_InterruptingReporter(),
        )
    leader = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(leader, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("Gym leader survived a second interrupt")


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGINT handling")
def test_two_real_sigints_still_kill_the_gym_group_without_waiting(tmp_path: Path) -> None:
    """Two real Ctrl-C (SIGINT) signals skip the Gym shutdown grace and force-kill the group."""
    import signal
    import subprocess
    import sys
    import time
    from contextlib import suppress

    pid_file = tmp_path / "leader.pid"
    child_script = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"tmp = pathlib.Path({str(pid_file) + '.tmp'!r})\n"
        "tmp.write_text(str(os.getpid()), encoding='utf-8')\n"
        f"tmp.replace({str(pid_file)!r})\n"
        "time.sleep(60)\n"
    )
    parent_script = (
        "import os, pathlib, sys\n"
        "from skillevaluator.tier3.nemo_gym import runner as gym_runner\n"
        "gym_runner._GYM_SHUTDOWN_GRACE_SECONDS = 15.0\n"
        f"log_path = pathlib.Path({str(tmp_path / 'gym.log')!r})\n"
        "try:\n"
        "    with log_path.open('w') as log:\n"
        f"        gym_runner._run_gym([sys.executable, '-c', {child_script!r}], cwd=pathlib.Path({str(tmp_path)!r}), env=dict(os.environ), log=log, timeout_s=60)\n"
        "except KeyboardInterrupt:\n"
        "    sys.exit(42)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    parent = subprocess.Popen([sys.executable, "-c", parent_script], env=env)
    try:
        deadline = time.monotonic() + 10.0
        while not pid_file.exists() and time.monotonic() < deadline:
            assert parent.poll() is None, f"parent exited early with {parent.returncode}"
            time.sleep(0.02)
        assert pid_file.exists(), "Gym leader did not start"
        leader = int(pid_file.read_text(encoding="utf-8").strip())

        started = time.monotonic()
        os.kill(parent.pid, signal.SIGINT)
        time.sleep(0.5)
        os.kill(parent.pid, signal.SIGINT)
        parent.wait(timeout=8)
        elapsed = time.monotonic() - started
        assert parent.returncode == 42
        assert elapsed < 10.0, f"Second SIGINT waited through grace period ({elapsed:.2f}s)"

        for _ in range(50):
            try:
                os.kill(leader, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            pytest.fail("Gym leader survived two real SIGINTs")
    finally:
        if parent.poll() is None:
            parent.kill()
            with suppress(subprocess.TimeoutExpired):
                parent.wait(timeout=2)
        if pid_file.exists():
            with suppress(ValueError, ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)


def test_eperm_race_while_stopping_is_treated_as_exited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from skillevaluator.tier3.harbor import runner as harbor_runner
    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    def racing_terminate(process, **_kwargs) -> None:
        process.kill()
        process.wait()
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(harbor_runner, "_terminate_harbor_process_tree", racing_terminate)
    with (tmp_path / "gym.log").open("w") as log:
        code = _run_gym(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            cwd=tmp_path,
            env=dict(os.environ),
            log=log,
            timeout_s=0.5,
        )
    assert code is None


def test_doctor_fails_without_a_policy_endpoint_or_docker_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3 import commands
    from skillevaluator.tier3.nemo_gym import backend
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    gym = tmp_path / "gym"
    import sys

    gym.write_text(_FAKE_GYM.format(python=sys.executable))
    gym.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(gym))
    monkeypatch.setattr(backend, "nemo_gym_version", lambda _bin: "0.7.0")

    def no_endpoint(_model, **_kwargs):
        raise ValueError("--backend nemo-gym needs a model, an OpenAI-compatible base URL and an API key")

    monkeypatch.setattr(gym_runner, "_model_endpoint", no_endpoint)
    docker_daemon_error = commands._docker_daemon_error
    monkeypatch.setattr(commands, "_docker_daemon_error", lambda _env: None)
    rows = commands._nemo_gym_doctor_rows(["codex"], "docker", {})
    assert (
        "NeMo Gym backend",
        "fail",
        "codex: --backend nemo-gym needs a model, an OpenAI-compatible base URL and an API key",
    ) in rows

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/bin/sh\necho 'Cannot connect to the Docker daemon at unix:///var/run/docker.sock' >&2\nexit 1\n"
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin")
    error = docker_daemon_error({"PATH": os.environ["PATH"]})
    assert error is not None and "Cannot connect to the Docker daemon" in error


def test_unsupported_gym_sandbox_is_rejected_before_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_settings_errors

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_SANDBOX", "local")
    assert any("SKILL_EVAL_NEMO_GYM_SANDBOX=local" in error for error in nemo_gym_settings_errors())
    result = _run_fake_gym(skill, tmp_path)
    assert "SKILL_EVAL_NEMO_GYM_SANDBOX=local" in json.dumps(result)
    assert not env_log.exists()


def test_excess_rollouts_are_reported_and_not_collected(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "reward.json").write_text(json.dumps({"overall": 1.0}))
    row = {"_ng_task_id": {"task_id": "t1"}, "verifier_return_code": 0, "verifier_logs_dir": str(logs)}
    job = tmp_path / "job"
    errors = write_job_from_rollouts(
        [row, dict(row)], job, eval_name="codex__m", task_case_ids={"t1": "case-1"}, n_attempts=1
    )
    assert errors == ["NeMo Gym returned 2/1 rollouts for case case-1; the 1 extra rollout(s) were not collected"]
    assert sorted(path.name for path in job.iterdir() if path.is_dir()) == ["t1__gym001"]


@pytest.mark.parametrize(
    ("toml_text", "expected_metadata", "expected_env", "expected_agent"),
    [
        pytest.param(
            '[environment]\ncpus = 2\nmemory = "4G"\n',
            None,
            {"cpus": 2, "memory_mb": 8192},
            None,
            id="legacy-memory-key",
        ),
        pytest.param(
            '[metadata]\nnotes = """\n[environment]\nmemory = "4G"\n"""\n\n[environment]\ncpus = 2\nmemory = "4G"\n',
            {"notes": '[environment]\nmemory = "4G"\n'},
            {"cpus": 2, "memory_mb": 8192},
            None,
            id="earlier-table-header-triple-double",
        ),
        pytest.param(
            "[metadata]\nnotes = '''\n[environment]\nmemory = \"4G\"\n'''\n\n[environment]\ncpus = 2\nmemory = \"4G\"\n",
            {"notes": '[environment]\nmemory = "4G"\n'},
            {"cpus": 2, "memory_mb": 8192},
            None,
            id="earlier-table-header-triple-single",
        ),
        pytest.param(
            '[environment]\nnotes = """\nmemory = "4G"\n"""\ncpus = 2\nmemory = "4G"\n',
            None,
            {"notes": 'memory = "4G"\n', "cpus": 2, "memory_mb": 8192},
            None,
            id="same-table-key-triple-double",
        ),
        pytest.param(
            "[environment]\nnotes = '''\nmemory = \"4G\"\n'''\ncpus = 2\nmemory = \"4G\"\n",
            None,
            {"notes": 'memory = "4G"\n', "cpus": 2, "memory_mb": 8192},
            None,
            id="same-table-key-triple-single",
        ),
        pytest.param(
            '[metadata]\nnotes = \'\'\'hello """\n[environment]\nmemory = "4G"\n\'\'\'\n[environment]\ncpus = 2\nmemory = "4G"\n',
            {"notes": 'hello """\n[environment]\nmemory = "4G"\n'},
            {"cpus": 2, "memory_mb": 8192},
            None,
            id="mixed-triple-quotes-on-opening-line",
        ),
        pytest.param(
            '[metadata]\nnotes = """\nescaped \\""" still open\n[agent]\ntimeout_sec = 10\n"""\n'
            '[environment]\ncpus = 2\nmemory = "4G"\n'
            "[agent]\ntimeout_sec = 10\n",
            {"notes": 'escaped """ still open\n[agent]\ntimeout_sec = 10\n'},
            {"cpus": 2, "memory_mb": 8192},
            {"timeout_sec": 20.0},
            id="multiline-string-before-agent-timeout",
        ),
        pytest.param(
            '[environment]\n# """ comment with triple quotes\n'
            'escaped = """a\\"""b"""\n'
            'literal = \'use """ here\'\n'
            "basic = \"use ''' here\" # '''\n"
            'cpus = 2\nmemory = "4G"\n',
            None,
            {
                "escaped": 'a"""b',
                "literal": 'use """ here',
                "basic": "use ''' here",
                "cpus": 2,
                "memory_mb": 8192,
            },
            None,
            id="comments-escaped-and-single-line-quotes",
        ),
    ],
)
def test_memory_override_replaces_a_legacy_memory_key(
    tmp_path: Path,
    toml_text: str,
    expected_metadata: dict[str, str] | None,
    expected_env: dict[str, object],
    expected_agent: dict[str, object] | None,
) -> None:
    task = tmp_path / "arm" / "t1"
    task.mkdir(parents=True)
    (task / "task.toml").write_text(toml_text, encoding="utf-8")
    stage_for_gym(task.parent, timeout_multiplier=2.0, resource_overrides={"memory_mb": 8192})
    data = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    if expected_metadata is not None:
        assert data["metadata"] == expected_metadata
    assert data["environment"] == {**expected_env, "build_timeout_sec": 1200.0}
    if expected_agent is not None:
        assert data["agent"] == expected_agent


def _make_gym_stop_fail(monkeypatch: pytest.MonkeyPatch, *, deny_final_kill: bool) -> list[int]:
    """Make stopping a Gym run fail the way a PermissionError from killpg does; return the leaders left alive.

    With ``deny_final_kill`` the last SIGKILL is refused too, so the group stays alive and unconfirmed.
    """
    from skillevaluator.tier3.harbor import runner as harbor_runner

    stuck: list[int] = []
    real_terminate = harbor_runner._terminate_harbor_process_tree
    real_killpg = os.killpg

    def failing_terminate(process, **kwargs) -> None:
        if "--help" in process.args:
            return real_terminate(process, **kwargs)
        stuck.append(process.pid)
        raise PermissionError(1, "Operation not permitted")

    def denied_killpg(pgid: int, sig: int) -> None:
        if deny_final_kill and pgid in stuck:
            raise PermissionError(1, "Operation not permitted")
        real_killpg(pgid, sig)

    monkeypatch.setattr(harbor_runner, "_terminate_harbor_process_tree", failing_terminate)
    monkeypatch.setattr(os, "killpg", denied_killpg)
    monkeypatch.setattr(harbor_runner, "_HARBOR_RUN_REAP_SECONDS", 0.3)
    return stuck


def _kill_leaders(pids: list[int]) -> None:
    import contextlib
    import signal

    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
def test_stop_failure_during_an_interrupt_keeps_the_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import signal
    import sys
    import threading

    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    class _InterruptOnce(_RecordingReporter):
        pass

    reporter = _InterruptOnce()
    stuck = _make_gym_stop_fail(monkeypatch, deny_final_kill=True)
    threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    try:
        with (tmp_path / "gym.log").open("w") as log, pytest.raises(KeyboardInterrupt) as raised:
            _run_gym(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=tmp_path,
                env=dict(os.environ),
                log=log,
                timeout_s=30,
                reporter=reporter,
            )
    finally:
        _kill_leaders(stuck)
    assert isinstance(raised.value.__cause__, RuntimeError)
    # The interrupt still ends the run, and the progress output says Gym may still be running.
    assert any(
        event.stage == "cleanup" and event.state == "failed" and "could not be confirmed stopped" in event.detail
        for event in reporter.events
    )


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
def test_failed_stop_gets_a_final_kill_and_the_timeout_is_still_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    stuck = _make_gym_stop_fail(monkeypatch, deny_final_kill=False)
    try:
        with (tmp_path / "gym.log").open("w") as log:
            code = _run_gym(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=tmp_path,
                env=dict(os.environ),
                log=log,
                timeout_s=0.5,
            )
        assert code is None
        assert len(stuck) == 1
        with pytest.raises(ProcessLookupError):
            os.kill(stuck[0], 0)
    finally:
        _kill_leaders(stuck)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
def test_gym_group_that_cannot_be_confirmed_stopped_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from skillevaluator.tier3.nemo_gym.runner import GymCleanupError, _run_gym

    stuck = _make_gym_stop_fail(monkeypatch, deny_final_kill=True)
    try:
        with (tmp_path / "gym.log").open("w") as log, pytest.raises(GymCleanupError) as raised:
            _run_gym(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=tmp_path,
                env=dict(os.environ),
                log=log,
                timeout_s=0.5,
            )
    finally:
        _kill_leaders(stuck)
    assert isinstance(raised.value.__cause__, PermissionError)
    assert f"process group {stuck[0]}" in str(raised.value)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
@pytest.mark.parametrize("hanging_launch", [1, 2])
def test_unconfirmed_gym_stop_launches_nothing_more_and_keeps_finished_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hanging_launch: int
) -> None:
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    probe_gym = os.environ["SKILL_EVAL_NEMO_GYM_BIN"]
    launches = tmp_path / "launches"
    hanging_gym = tmp_path / "hanging-gym"
    # Launches before ``hanging_launch`` run the fake Gym to completion; that launch hangs.
    hanging_gym.write_text(
        f"#!{sys.executable}\nimport os, sys, time\nfrom pathlib import Path\n"
        "if sys.argv[1:] == ['eval', 'run', '--help']:\n"
        f"    os.execv({probe_gym!r}, [{probe_gym!r}, *sys.argv[1:]])\n"
        f"launches = Path({str(launches)!r})\n"
        "earlier = launches.read_text().split() if launches.exists() else []\n"
        "with launches.open('a') as launched: launched.write(f'{os.getpid()}\\n')\n"
        f"if len(earlier) + 1 < {hanging_launch}:\n"
        f"    os.execv({probe_gym!r}, [{probe_gym!r}, *sys.argv[1:]])\n"
        "time.sleep(60)\n"
    )
    hanging_gym.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(hanging_gym))
    # A finishing launch needs time to complete; a lone hanging launch only needs to time out.
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TIMEOUT_S", "1" if hanging_launch == 1 else "15")
    stuck = _make_gym_stop_fail(monkeypatch, deny_final_kill=True)
    reporter = _RecordingReporter()
    try:
        result = _run_fake_gym(skill, tmp_path, n_attempts=1, max_cases=1, progress_reporter=reporter)
    finally:
        _kill_leaders(stuck)
    launched = [int(pid) for pid in launches.read_text().split()]
    # Nothing launched after the group that would not stop.
    assert len(launched) == hanging_launch and launched[-1:] == stuck
    assert result["execution_status"] == "failed"
    assert Path(result["result_path"]).is_file()
    errors = result["execution_errors"]
    assert any(error.startswith("codex ") and "could not be confirmed stopped" in error for error in errors)
    agent = result["agents"]["codex"]
    if hanging_launch == 1:
        assert any("without-skill: gym eval run was not started" in error for error in errors)
        assert agent["num_trials_with"] == 0
    else:
        # The with-skill arm finished before the baseline hung: its trial is still scored.
        assert agent["num_trials_with"] == 1
    assert agent["num_trials_without"] == 0
    assert any(error.startswith("codex ") and "gym eval run timed out after" in error for error in errors)
    assert any(
        event.stage == "agent:codex" and event.state == "failed" and "could not be confirmed stopped" in event.detail
        for event in reporter.events
    )
    # The summary without --verbose still says Gym may be running, also when an arm finished.
    from rich.console import Console

    from skillevaluator.tier3.result_display import render_evaluation_result

    assert any("may still be running" in warning for warning in result["warnings"])
    console = Console(record=True, width=1000)
    render_evaluation_result(result, console=console, verbose=False, skill_path=skill)
    assert "may still be running" in console.export_text()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
def test_gym_group_member_that_outlives_the_leader_is_not_confirmed_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import signal
    import time

    from skillevaluator.tier3.harbor import runner as harbor_runner
    from skillevaluator.tier3.nemo_gym.runner import GymCleanupError, _run_gym

    ready = tmp_path / "member.pid"
    leader = (
        "import pathlib, subprocess, sys, time\n"
        "member = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(ready)!r}).write_text(str(member.pid))\n"
        "time.sleep(60)\n"
    )
    groups: list[int] = []
    real_killpg = os.killpg

    def failing_terminate(process, **_kwargs) -> None:
        # Fail the stop, as a refused killpg does, once the member has joined the group.
        deadline = time.monotonic() + 60
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        groups.append(process.pid)
        raise PermissionError(1, "Operation not permitted")

    def leader_only_kill(pgid: int, sig: int) -> None:
        # The final SIGKILL reaches only the leader, so it is reaped while the member stays in its group.
        if pgid in groups and sig == signal.SIGKILL:
            os.kill(pgid, sig)
        else:
            real_killpg(pgid, sig)

    monkeypatch.setattr(harbor_runner, "_terminate_harbor_process_tree", failing_terminate)
    monkeypatch.setattr(os, "killpg", leader_only_kill)
    monkeypatch.setattr(harbor_runner, "_HARBOR_RUN_REAP_SECONDS", 2.0)
    try:
        with (tmp_path / "gym.log").open("w") as log, pytest.raises(GymCleanupError):
            _run_gym([sys.executable, "-c", leader], cwd=tmp_path, env=dict(os.environ), log=log, timeout_s=0.5)
    finally:
        for pgid in groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                real_killpg(pgid, signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
def test_permission_error_from_the_group_probe_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.harbor import runner as harbor_runner
    from skillevaluator.tier3.nemo_gym.runner import _run_gym

    stuck = _make_gym_stop_fail(monkeypatch, deny_final_kill=False)
    # Room for the denied probes and the one after them, even on a loaded machine.
    monkeypatch.setattr(harbor_runner, "_HARBOR_RUN_REAP_SECONDS", 3.0)
    stopping_killpg = os.killpg
    denials = [0]

    def probe_denied_twice(pgid: int, sig: int) -> None:
        # macOS answers EPERM for a group of zombies until they are reaped: keep probing.
        if sig == 0 and pgid in stuck and denials[0] < 2:
            denials[0] += 1
            raise PermissionError(1, "Operation not permitted")
        stopping_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", probe_denied_twice)
    try:
        with (tmp_path / "gym.log").open("w") as log:
            code = _run_gym(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                cwd=tmp_path,
                env=dict(os.environ),
                log=log,
                timeout_s=0.5,
            )
    finally:
        _kill_leaders(stuck)
    assert code is None
    assert denials == [2]


@pytest.mark.skipif(sys.platform != "linux", reason="needs Linux PR_SET_CHILD_SUBREAPER")
def test_dead_gym_members_left_as_our_zombies_are_not_reported_running(tmp_path: Path) -> None:
    import subprocess

    import skillevaluator

    # Like SkillEvaluator as a container's PID 1 without an init, a subreaper adopts Gym's orphans,
    # and on Linux signal 0 still finds them as zombies until they are reaped.
    script = tmp_path / "subreaper.py"
    script.write_text(
        "import ctypes, os, sys, time\n"
        "from pathlib import Path\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER\n"
        "    raise OSError(ctypes.get_errno(), 'prctl(PR_SET_CHILD_SUBREAPER) failed')\n"
        "from skillevaluator.tier3.harbor import runner as harbor_runner\n"
        "from skillevaluator.tier3.nemo_gym.runner import _run_gym\n"
        "ready = Path(sys.argv[1])\n"
        "def failing_terminate(process, **_kwargs):\n"
        "    deadline = time.monotonic() + 60\n"
        "    while not ready.exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.05)\n"
        "    raise PermissionError(1, 'Operation not permitted')\n"
        "harbor_runner._terminate_harbor_process_tree = failing_terminate\n"
        "leader = (\n"
        "    'import pathlib, subprocess, sys, time\\n'\n"
        "    \"member = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\\n\"\n"
        "    'pathlib.Path(sys.argv[1]).write_text(str(member.pid))\\n'\n"
        "    'time.sleep(60)\\n'\n"
        ")\n"
        "with open(os.devnull, 'w') as log:\n"
        "    code = _run_gym([sys.executable, '-c', leader, str(ready)], cwd=ready.parent,\n"
        "                    env=dict(os.environ), log=log, timeout_s=0.5)\n"
        "print(code)\n"
    )
    source_root = str(Path(skillevaluator.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [source_root, os.environ.get("PYTHONPATH")]))}
    completed = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "member.pid")],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "None"


def test_incompatible_gym_cli_is_rejected_before_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_cli_error

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    old_gym = tmp_path / "old-gym"
    old_gym.write_text("#!/bin/sh\necho 'usage: gym eval run [--input INPUT]'\nexit 2\n")
    old_gym.chmod(0o755)
    assert "exited 2" in (nemo_gym_cli_error(str(old_gym)) or "")
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(old_gym))
    result = _run_fake_gym(skill, tmp_path)
    assert "exited 2" in json.dumps(result)
    assert not env_log.exists()
    results_root = tmp_path / "results"
    assert not results_root.exists() or not any(results_root.iterdir())


def test_direct_run_probes_once_before_provider_resolution_and_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from skillevaluator import provider_config
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    events = tmp_path / "preflight-events"
    gym = os.environ["SKILL_EVAL_NEMO_GYM_BIN"]
    wrapper = tmp_path / "gym-wrapper"
    wrapper.write_text(
        f"#!{sys.executable}\nimport os, sys\nfrom pathlib import Path\n"
        "if sys.argv[1:] == ['eval', 'run', '--help']:\n"
        f"    with Path({str(events)!r}).open('a') as log: log.write('probe\\n')\n"
        f"os.execv({gym!r}, [{gym!r}, *sys.argv[1:]])\n"
    )
    wrapper.chmod(0o755)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_BIN", str(wrapper))
    resolve_provider = provider_config.resolve_llm_provider
    stage = gym_runner.stage_for_gym

    def recording_provider():
        with events.open("a") as log:
            log.write("provider\n")
        return resolve_provider()

    def recording_stage(*args, **kwargs):
        with events.open("a") as log:
            log.write("stage\n")
        return stage(*args, **kwargs)

    monkeypatch.setattr(provider_config, "resolve_llm_provider", recording_provider)
    monkeypatch.setattr(gym_runner, "stage_for_gym", recording_stage)
    result = _run_fake_gym(skill, tmp_path, n_attempts=1, max_cases=1)
    assert result["execution_status"] == "succeeded"
    observed = events.read_text().splitlines()
    assert observed.count("probe") == 1, observed
    assert observed.index("probe") < observed.index("provider") < observed.index("stage")


def test_gym_cli_probe_ignores_wrapped_option_prose_starting_with_tasks(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_cli_error

    # The 792fa142 help wraps --only-tasks at 80 columns onto a line that starts with "tasks".
    gym = tmp_path / "gym"
    gym.write_text(
        "#!/bin/sh\ncat <<'HELP'\n"
        "usage: gym eval run [-h] [--sandbox PROVIDER] [--agent AGENT] [--only-tasks PATTERNS]\n"
        "                    [--model-type NAME] [--model MODEL] [--model-url MODEL_URL]\n"
        "                    [--output OUTPUT] [--concurrency CONCURRENCY]\n\n"
        "options:\n"
        "  --sandbox PROVIDER    Sandbox provider.\n"
        "  --agent AGENT         Agent harness.\n"
        "  --only-tasks PATTERNS\n"
        "                        Comma-separated glob patterns that select the\n"
        "                        tasks of a task TARGET run.\n"
        "  --model-type NAME     Model server type.\n"
        "  --model MODEL         Policy model.\n"
        "  --model-url MODEL_URL Policy URL.\n"
        "  --output OUTPUT       Rollouts JSONL.\n"
        "  --concurrency CONCURRENCY\n"
        "                        Parallel rollouts.\n"
        "HELP\n"
    )
    gym.chmod(0o755)
    error = nemo_gym_cli_error(str(gym))
    assert error is not None and "missing: positional tasks directory." in error


@pytest.mark.parametrize(
    ("option", "value", "flag"),
    [
        ("reuse_baseline", "latest", "--reuse-baseline"),
        ("compare_to", "latest", "--compare-to"),
        ("max_agent_tokens", 1000, "--max-agent-tokens"),
        ("max_judge_calls", 5, "--max-judge-calls"),
        ("max_attempts_total", 1, "--max-attempts-total"),
        ("max_cost_usd", 1.0, "--max-cost-usd"),
        ("price_file", Path("prices.json"), "--price-file"),
        ("case_ids", ["case-001"], "--case"),
        ("rerun_failed", "latest", "--rerun-failed"),
    ],
)
def test_nemo_gym_rejects_unsupported_run_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, option: str, value: object, flag: str
) -> None:
    from skillevaluator.tier3.workflow import nemo_gym_preflight_errors

    with pytest.raises(ValueError, match=re.escape(f"{flag} is not supported with --backend nemo-gym")):
        _evaluate(monkeypatch, tmp_path, backend="nemo-gym", **{option: value})
    errors = nemo_gym_preflight_errors(tmp_path, {"agents": "codex", "env_mode": "docker", option: value})
    assert f"{flag} is not supported with --backend nemo-gym yet" in errors


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_detached_cleanup_defers_termination_until_finished(tmp_path: Path, signal_name) -> None:
    import subprocess

    from skillevaluator.tier3.nemo_gym import runner

    marker = tmp_path / "finished"
    script = (
        "import os, signal, sys\n"
        "from pathlib import Path\n"
        "from skillevaluator.tier3.nemo_gym import runner\n"
        "def cleanup(*args, **kwargs):\n"
        f"    os.kill(os.getpid(), signal.{signal_name})\n"
        f"    Path({str(marker)!r}).touch()\n"
        "runner._stop_detached_gym_processes = cleanup\n"
        f"with open({str(tmp_path / 'gym.log')!r}, 'w') as log:\n"
        f"    runner._run_gym([sys.executable, '-c', 'pass'], cwd=Path({str(tmp_path)!r}), "
        "env=dict(os.environ), log=log, timeout_s=5)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(Path(runner.__file__).parents[3])},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert marker.exists(), f"cleanup interrupted: returncode={result.returncode}"
    assert "KeyboardInterrupt" in result.stderr


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signals")
@pytest.mark.parametrize("interrupted", [True, False])
def test_detached_inspection_failure_preserves_cancellation(tmp_path: Path, monkeypatch, interrupted) -> None:
    import signal
    import threading

    from skillevaluator.tier3.nemo_gym import runner

    def fail_cleanup(*_args, **_kwargs):
        raise runner.GymCleanupError("Cannot inspect detached processes")

    monkeypatch.setattr(runner, "_stop_detached_gym_processes", fail_cleanup)
    reporter = _RecordingReporter()
    timer = threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)) if interrupted else None
    if timer:
        timer.start()
    try:
        with (
            (tmp_path / "gym.log").open("w") as log,
            pytest.raises(KeyboardInterrupt if interrupted else runner.GymCleanupError) as error,
        ):
            runner._run_gym(
                [sys.executable, "-c", "import time; time.sleep(60)" if interrupted else "pass"],
                cwd=tmp_path,
                env=dict(os.environ),
                log=log,
                timeout_s=5,
                reporter=reporter,
            )
    finally:
        if timer:
            timer.cancel()
            timer.join()
    if interrupted:
        assert isinstance(error.value.__cause__, runner.GymCleanupError)
        assert any(event.stage == "cleanup" and event.state == "failed" for event in reporter.events)


@pytest.mark.skipif(sys.platform != "linux", reason="needs Linux PR_SET_CHILD_SUBREAPER")
def test_detached_cleanup_reaps_adopted_servers(tmp_path: Path) -> None:
    import subprocess

    from skillevaluator.tier3.nemo_gym import runner

    child = "import time; time.sleep(60)"
    leader = (
        "import os, subprocess, sys\n"
        f"server = subprocess.Popen([sys.executable, '-c', {child!r}], start_new_session=True)\n"
        "print(server.pid, flush=True)\n"
    )
    script = (
        "import ctypes, os, subprocess, sys\n"
        "from skillevaluator.tier3.nemo_gym.runner import _stop_detached_gym_processes\n"
        "assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0\n"
        f"leader = subprocess.Popen([sys.executable, '-c', {leader!r}], stdout=subprocess.PIPE, text=True,\n"
        "    env={**os.environ, 'SKILL_EVAL_NEMO_GYM_RUN_TOKEN': 'reap-test-token'})\n"
        "pid = int(leader.stdout.readline())\n"
        "leader.wait(timeout=5)\n"
        "_stop_detached_gym_processes('reap-test-token', leader.pid, force=True)\n"
        "try:\n"
        "    reaped, _ = os.waitpid(pid, os.WNOHANG)\n"
        "except ChildProcessError:\n"
        "    pass\n"
        "else:\n"
        "    assert False, f'adopted server was not reaped: {reaped}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(Path(runner.__file__).parents[3])},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_nemo_gym_rejects_budget_config(tmp_path: Path) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "config.yml").write_text("schema_version: 1\nharbor:\n  max_attempts_total: 1\n")
    assert "harbor.max_attempts_total is not supported with --backend nemo-gym yet" in nemo_gym_config_errors(tmp_path)
    assert not any(
        "max_attempts_total" in error
        for error in nemo_gym_config_errors(tmp_path, run_options={"max_attempts_total": 2})
    )


def test_autopilot_skips_harbor_agent_preflight_for_nemo_gym(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from click.testing import CliRunner

    from skillevaluator import cli as cli_module
    from skillevaluator.evaluation import EvaluationService
    from skillevaluator.tier3 import workflow
    from skillevaluator.tier3.harbor import runner

    seen: list[dict[str, object]] = []
    prepare_dataset = cli_module._ensure_autopilot_dataset

    def _prepare(path, **kwargs):
        seen.append(kwargs["evaluation_params"])
        return prepare_dataset(path, **kwargs)

    def _generate(_self, path, *, use_llm):
        assert use_llm is True
        (path / "evals").mkdir(exist_ok=True)
        (path / "evals" / "evals.json").write_text(
            json.dumps({"skill_name": "s", "evals": [{"id": "sum", "prompt": "Add 2 and 3.", "expected_output": "5"}]})
        )

    def _stop_evaluation(*_args, **_kwargs):
        raise click.ClickException("stop after generation")

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-generation-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(workflow, "nemo_gym_preflight_errors", lambda *_args: [])
    monkeypatch.setattr(
        runner,
        "_resolve_agent_runtime_plan",
        lambda **_kwargs: pytest.fail("Gym must not use Harbor agent credentials"),
    )
    monkeypatch.setattr(
        runner, "_check_prerequisites", lambda **_kwargs: pytest.fail("Gym must not check Harbor prerequisites")
    )
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", _prepare)
    monkeypatch.setattr(EvaluationService, "create_autopilot_dataset", _generate)
    monkeypatch.setattr(EvaluationService, "evaluate", _stop_evaluation)
    (tmp_path / "SKILL.md").write_text("---\nname: s\ndescription: d\n---\n")
    result = CliRunner().invoke(
        cli_module.cli, ["evaluate", str(tmp_path), "--backend", "nemo-gym", "--autopilot", "--agents", "claude-code"]
    )
    assert "stop after generation" in result.output
    assert (tmp_path / "evals" / "evals.json").is_file()
    assert len(seen) == 1
    assert seen[0]["backend"] == "nemo-gym"
    assert seen[0]["agents"] == "claude-code"


@pytest.mark.parametrize(("max_cases", "rejected"), [(None, True), (1, False)])
def test_gym_run_lets_max_cases_override_harbor_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_cases: int | None, rejected: bool
) -> None:
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config="schema_version: 1\nharbor:\n  cases: [calc-001]\n")

    result = _run_fake_gym(skill, tmp_path, max_cases=max_cases)

    assert ("harbor.cases is not supported with --backend nemo-gym yet" in json.dumps(result)) is rejected
