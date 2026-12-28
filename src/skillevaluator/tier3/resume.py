# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rerun failed trials of a retained Tier 3 run and re-collect its result in place."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from skillevaluator.provider_config import resolve_llm_provider
from skillevaluator.tier3.harbor.adapter import _native_entry_id
from skillevaluator.tier3.harbor.collector import collect_harbor_results
from skillevaluator.tier3.harbor.runner import (
    _HARBOR_LAUNCH_ENV,
    _harbor_bin,
    _provider_environment,
    _write_final_result,
)

_COLLECTED_FIELDS_KEPT_FROM_RUN = (
    "skill_name",
    "run_id",
    "run_dir",
    "result_path",
    "harbor_jobs_dir",
    "harbor_jobs_retained",
    "evaluated_at",
    "evaluator_version",
    "dataset_snapshot",
    "dataset_snapshot_path",
    "dataset_summary",
    "dataset_digest",
    "dataset_digest_algorithm",
    "run_config",
    "publication_target",
    "report_path",
)


def _run_harbor(command: list[str], **kwargs: Any) -> int:
    return subprocess.run(command, check=False, **kwargs).returncode


def _task_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir() if (path / "task.toml").is_file()) if root.is_dir() else []


def resume_run(run_path: Path, *, retry_error_types: Sequence[str]) -> dict[str, Any]:
    """Rerun unfinished trials (and trials that failed with ``retry_error_types``), then re-collect."""
    run_dir = run_path.parent if run_path.name == "result.json" else run_path
    result_path = run_dir / "result.json"
    previous = json.loads(result_path.read_text(encoding="utf-8"))
    jobs_dir = run_dir / "_harbor-jobs"
    jobs = sorted(path for path in jobs_dir.iterdir() if (path / "config.json").is_file()) if jobs_dir.is_dir() else []
    tasks_root = run_dir / "_harbor-tasks"
    agents = sorted(previous.get("agents") or {})
    if not jobs or not agents or not all(_task_dirs(tasks_root / agent / "with") for agent in agents):
        raise ValueError(f"{run_dir} has no retained Harbor jobs and tasks; evaluate with --harbor-keep-jobs")

    filters = [arg for error_type in retry_error_types for arg in ("-f", error_type)]
    env = {**os.environ, **_provider_environment(resolve_llm_provider()), **_HARBOR_LAUNCH_ENV}
    for job in jobs:
        command = [_harbor_bin(), "jobs", "resume", "-p", str(job), *filters]
        if _run_harbor(command, env=env) != 0:
            raise ValueError(f"harbor jobs resume failed for {job}")

    with_tasks = _task_dirs(tasks_root / agents[0] / "with")
    selectors = {task.name: _native_entry_id(task) for task in with_tasks}
    skip_baseline = not all(_task_dirs(tasks_root / agent / "without") for agent in agents)
    policy = previous.get("attempt_policy") or {}
    n_attempts = int(policy["max_attempts"])
    stop_on_pass = bool(policy.get("stop_on_pass", False))
    harbor_config = (previous.get("run_config") or {}).get("harbor") or {}
    collected = collect_harbor_results(
        skill_name=previous.get("skill_name") or run_dir.parent.name,
        agents=agents,
        output_dir=run_dir,
        jobs_dir=jobs_dir,
        skip_baseline=skip_baseline,
        n_attempts=n_attempts,
        pass_threshold=float(policy.get("pass_threshold", 0.5)),
        stop_on_pass=stop_on_pass,
        expected_cases=len(selectors),
        expected_case_ids=list(selectors.values()),
        case_id_by_task_selector=selectors,
        expected_trials=None if stop_on_pass else len(selectors) * n_attempts,
        env_mode=(harbor_config.get("environment") or {}).get("value", "docker"),
        agent_models={
            agent: resolution
            for agent in agents
            if isinstance(resolution := previous["agents"][agent].get("model_resolution"), dict)
        },
        staged_task_roots={
            agent: (tasks_root / agent / "with", None if skip_baseline else tasks_root / agent / "without")
            for agent in agents
        },
    )
    merged = {
        **previous,
        **collected,
        **{key: previous[key] for key in _COLLECTED_FIELDS_KEPT_FROM_RUN if key in previous},
        "attempt_policy": {**(collected.get("attempt_policy") or {}), **policy},
    }
    shutil.copy2(result_path, run_dir / "result.before-resume.json")
    return _write_final_result(result_path, merged)
