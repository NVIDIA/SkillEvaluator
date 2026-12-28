# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in setup verification for one with-skill Harbor Docker task."""

from __future__ import annotations

import tempfile
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skillevaluator.tier3.case_ids import validate_case_ids
from skillevaluator.tier3.case_selection import match_case_ids
from skillevaluator.tier3.evals_config import load_evals_config
from skillevaluator.tier3.harbor import adapter, runner
from skillevaluator.tier3.harbor.progress import redact_progress_detail
from skillevaluator.tier3.harbor.runtime_preflight import (
    DEFAULT_PREFLIGHT_TIMEOUT_SECONDS,
    _redact_detail,
    validate_harbor_agent_only_job_result,
)

if TYPE_CHECKING:
    from skillevaluator.doctor import Row


def _uses_generated_tasks(snapshot: Path, harbor: dict[str, Any]) -> bool:
    source = harbor.get("task_source", "auto")
    return source == "evals_json" or (source == "auto" and adapter.find_evals_file(snapshot) is not None)


def _stage_setup_task(
    skill: Path, snapshot: Path, dataset: Path, config: dict[str, Any], runtime: dict[str, str]
) -> Path:
    harbor = config.get("harbor", {})
    emit = (
        adapter.generate_harbor_tasks if _uses_generated_tasks(snapshot, harbor) else adapter.stage_native_harbor_tasks
    )
    workspace = config.get("skill_workspace", {})
    mode = workspace.get("mode", "isolated")
    if workspace.get("include") and mode != "group":
        raise ValueError("Included skills require skill_workspace.mode=group.")
    if "decoy_manifest" in workspace:
        raise ValueError("Setup verification does not support decoy workspaces.")
    skill = skill.resolve()
    # A native task may read a declared runtime variable from [verifier.env], as it may in an evaluation.
    placeholders = {name: f"${{{name}}}" for name in runtime}
    tasks = emit(
        skill,
        dataset,
        with_skill=True,
        evaluator_skill_path=snapshot,
        workspace_mode=mode,
        workspace_skill_paths=runner._workspace_skills(skill, workspace.get("include", [])),
        grading_mode=config.get("grading", {}).get("mode", "default"),
        custom_dockerfile_mode=harbor.get("custom_dockerfile_mode", "rebase"),
        runtime_env=placeholders,
        verifier_env=placeholders,
        pre_agent_setup=harbor.get("pre_agent_setup", []),
        setup_timeout_multiplier=harbor.get("timeout_multiplier", 1.0),
        task_resources=harbor.get("resources", {}),
        agent_workdir=harbor.get("agent_workdir"),
    )
    if not tasks:
        raise ValueError("No evaluation task was staged for the skill.")
    validate_case_ids(task.name for task in tasks)
    ids = validate_case_ids(adapter._native_entry_id(task) for task in tasks)
    selected = match_case_ids(harbor["cases"], ids) if harbor.get("cases") else ids
    task = tasks[ids.index(selected[0])]
    with (task / "task.toml").open("rb") as stream:
        task_config = tomllib.load(stream)
    healthchecks = [
        task_config.get("environment", {}).get("healthcheck"),
        *(step.get("healthcheck") for step in task_config.get("steps", [])),
    ]
    if not any(check and check.get("command", "").strip() for check in healthchecks):
        raise ValueError(
            f"No setup to verify for {task.name}. Define harbor.pre_agent_setup or a native task health check."
        )
    return task


def _check_task(task: Path, jobs: Path, env: dict[str, str], *, extend_build: bool, timeout_multiplier: float) -> Row:
    # The nop agent lets Harbor own sandbox startup, health checks and cleanup.
    # Never expose it as a selectable agent for a scored evaluation.
    command = runner.build_harbor_run_command(
        dataset_path=task.parent,
        agent="nop",
        job_name="doctor-setup",
        env_mode="docker",
        n_attempts=1,
        n_concurrent=1,
        timeout_multiplier=timeout_multiplier,
        jobs_dir=jobs,
        disable_verification=True,
        include_task_names=[task.name],
    )
    # Harbor's default ten minutes can expire while downloading verifier
    # wheels. Extend only the build phase, leaving the health check unchanged.
    if extend_build:
        command.extend(["--environment-build-timeout-multiplier", "3"])
    timeout = 35 * 60 if extend_build or timeout_multiplier > 1 else DEFAULT_PREFLIGHT_TIMEOUT_SECONDS
    try:
        with runner._harbor_launch_cwd() as cwd:
            result = runner._run_bounded_harbor_process(
                command,
                env=env,
                cwd=cwd,
                stdin_text=None,
                timeout_seconds=timeout,
                max_output_bytes=runner._HARBOR_RUN_OUTPUT_MAX_BYTES,
                diagnostic_tail_chars=runner._HARBOR_RUN_DIAGNOSTIC_TAIL_CHARS,
                secret_values=runner._credential_values(env, every_value=True),
                # On a timeout or Ctrl+C, let Harbor remove the container, image and network it started.
                cleanup_grace_seconds=runner._HARBOR_RUN_CANCEL_GRACE_SECONDS,
            )
    except runner._HarborRunTimeoutError:
        return ("Skill setup", "fail", f"Harbor setup timed out after {timeout}s.")
    if result.output_exceeded:
        return ("Skill setup", "fail", "Harbor exceeded its output limit.")
    # A successful Harbor process can still contain a failed health check.
    # Check every trial counter and exception. No agent output is expected for nop.
    ok, detail = validate_harbor_agent_only_job_result(jobs / "doctor-setup" / "result.json", expected_trials=1)
    if not ok or result.returncode:
        # Harbor includes the entire shell command in a HealthcheckError.
        # It can contain literals that a credential-based redactor cannot identify.
        if "HealthcheckError" in detail:
            reason = "HealthcheckError. Check the setup commands and declared runtime variables."
        elif "Docker image build failed." in detail:
            reason = detail.rsplit(" | ", 1)[-1]
        elif result.returncode:
            reason = f"Harbor exited with code {result.returncode}. Check the Docker build and startup."
        else:
            reason = detail
        return ("Skill setup", "fail", _redact_detail(f"{task.name}: {reason}", env))
    return ("Skill setup", "pass", f"{task.name} passed its Docker health check. No model or grading ran.")


def setup_readiness_rows(skill: Path) -> list[Row]:
    """Check one staged skill without resolving a provider or starting an evaluation."""
    skill = skill.resolve()
    if not runner._is_skill_dir(skill):
        return [("Skill setup", "fail", "Expected a skill directory containing SKILL.md.")]
    errors = runner._check_prerequisites(env_mode="docker")
    if errors:
        return [("Docker prerequisite", "fail", error) for error in errors]
    rows: list[Row] = [("Docker prerequisite", "pass", "Harbor and Docker are ready.")]
    env = runner._harbor_host_environment("docker")
    private_copy: Path | None = None
    runtime: dict[str, str] = {}
    try:
        with (
            adapter.private_evaluator_skill_snapshot(skill) as snapshot,
            tempfile.TemporaryDirectory(prefix="skillevaluator-setup-") as directory,
        ):
            private_copy = snapshot
            config, _ = load_evals_config(snapshot)
            harbor = config.get("harbor", {})
            runtime, errors = runner._resolve_runtime_env(harbor.get("runtime_env"), env_mode="docker")
            if errors:
                raise ValueError(" ".join(errors))
            env.update(runtime)
            root = Path(directory)
            task = _stage_setup_task(skill, snapshot, root / "tasks", config, runtime)
            extend_build = (
                "timeout_multiplier" not in harbor
                and _uses_generated_tasks(snapshot, harbor)
                and not (snapshot / "evals" / "environment" / "Dockerfile").is_file()
            )
            rows.append(
                _check_task(
                    task,
                    root / "jobs",
                    env,
                    extend_build=extend_build,
                    timeout_multiplier=harbor.get("timeout_multiplier", 1.0),
                )
            )
    except (ValueError, OSError, RuntimeError) as exc:
        detail = str(exc)
        if private_copy is not None:
            # The error names a file in the private copy, which is gone by now. Name the skill's own file.
            # The longer spelling first: on macOS the resolved path only adds a /private prefix.
            for copy in sorted({str(private_copy), str(private_copy.resolve())}, key=len, reverse=True):
                detail = detail.replace(copy, str(skill))
        # These errors name the skill's files. Hide credentials and each declared runtime value, and leave
        # host settings such as HOME readable so the path is still a path.
        secrets = runner._credential_values(env) | runner._credential_values(runtime, every_value=True)
        rows.append(("Skill setup", "fail", redact_progress_detail(detail, secret_values=secrets)[-2000:]))
    return rows
