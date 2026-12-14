# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in setup verification for one with-skill Harbor Docker task."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from skillevaluator.tier3.case_ids import validate_case_ids
from skillevaluator.tier3.case_selection import match_case_ids
from skillevaluator.tier3.harbor import adapter, runner


def _stage_setup_task(
    skill: Path, snapshot: Path, dataset: Path, config: dict[str, Any], runtime: dict[str, str]
) -> Path:
    harbor = config.get("harbor", {})
    source = harbor.get("task_source", "auto")
    if source == "auto":
        source = "evals_json" if adapter.find_evals_file(snapshot) else "native_harbor"
    emit = adapter.generate_harbor_tasks if source == "evals_json" else adapter.stage_native_harbor_tasks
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
