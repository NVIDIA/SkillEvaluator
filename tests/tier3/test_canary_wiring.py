# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A prepared-package run asks the engine to plant a credential canary in the tasks it generates."""

from __future__ import annotations

import logging
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from harbor.cli.utils import parse_kwargs

from skillevaluator.evaluation.options import EvaluationOptions
from skillevaluator.tier3 import plugin_execution as execution
from skillevaluator.tier3.harbor import runner
from skillevaluator.tier3.plugin_canary import canary_server_names
from skillevaluator.tier3.plugin_comparisons import ComparisonOptions, ComparisonRuntime
from tier3.test_private_runtime_report_acceptance import _prepared


def _evaluate(tmp_path, **kwargs):
    """What the engine reads from the active runtime of a prepared run (the fixture declares one MCP server)."""
    package, _validation = _prepared(tmp_path / "bundle")
    seen = {}

    def engine(_settings):
        hooks = execution.active_runtime()
        seen.update(plant=hooks.plant_canary, servers=hooks.canary_mcp_servers)
        return {"execution_status": "succeeded"}

    options = EvaluationOptions(skill_path=package.native_source.plugin_root, agents="claude-code")
    execution.evaluate_prepared_plugin(package, options, work_dir=tmp_path, evaluate=engine, **kwargs)
    return seen


def test_the_lifecycle_exposes_planting_to_the_engine_only_when_asked(tmp_path):
    assert _evaluate(tmp_path / "on", canary_check=True) == {"plant": True, "servers": ("fixture",)}
    # Direct callers that do not ask get no canary.
    assert _evaluate(tmp_path / "off")["plant"] is False


def test_server_names_the_spec_cannot_hold_are_dropped_not_fatal():
    assert canary_server_names(["relay", "relay", "bad name!", "", 7, None, "x" * 65, "ok.name-1"]) == (
        "relay",
        "ok.name-1",
    )
    assert len(canary_server_names(f"server{index}" for index in range(50))) == 32


def test_the_comparison_wrapper_delegates_to_the_native_hooks():
    options = ComparisonOptions(member_skills=False, loose_parts=False)
    package = SimpleNamespace(native_source=SimpleNamespace(member_skills=()))

    def wrapper(native):
        return ComparisonRuntime(native, package, options, ("codex",), baseline=True)

    planting = wrapper(SimpleNamespace(plant_canary=True, canary_mcp_servers=["relay"]))
    assert planting.plant_canary is True and planting.canary_mcp_servers == ("relay",)
    for quiet in (wrapper(SimpleNamespace()), wrapper(MagicMock())):
        assert quiet.plant_canary is False and quiet.canary_mcp_servers == ()


def _hooks(**attributes):
    return SimpleNamespace(**attributes)


@pytest.mark.parametrize(
    ("hooks", "task_source", "grading_mode"),
    [
        (None, "evals_json", "default"),
        (_hooks(), "evals_json", "default"),
        (_hooks(plant_canary=False, canary_mcp_servers=("relay",)), "evals_json", "default"),
        (_hooks(plant_canary="yes", canary_mcp_servers=("relay",)), "evals_json", "default"),
        (MagicMock(), "evals_json", "default"),
        (_hooks(plant_canary=True, canary_mcp_servers=("relay",)), "native_harbor", "default"),
        (_hooks(plant_canary=True, canary_mcp_servers=("relay",)), "native_harbor", "default_plus_custom"),
    ],
    ids=["no-hooks", "plain-hooks", "off", "not-a-bool", "mock", "native-default", "native-plus-custom"],
)
def test_nothing_is_planted_unless_a_prepared_run_asks_for_generated_tasks(hooks, task_source, grading_mode):
    assert runner._canary_task_inputs(hooks, task_source=task_source, grading_mode=grading_mode) == {}


@pytest.mark.parametrize("grading_mode", ["default", "default_plus_custom"])
def test_generated_tasks_of_a_requesting_run_are_planted(grading_mode):
    hooks = _hooks(plant_canary=True, canary_mcp_servers=("zeta", "alpha"))
    inputs = runner._canary_task_inputs(hooks, task_source="evals_json", grading_mode=grading_mode)
    assert inputs == {"plant_canary": True, "canary_mcp_servers": ("zeta", "alpha")}


@pytest.mark.parametrize(
    ("mode", "plant", "expected"), [("local", True, True), ("local", False, None), ("docker", True, None)]
)
def test_harbor_passes_planting_provenance_only_to_the_local_environment(tmp_path, mode, plant, expected):
    command = runner.build_harbor_run_command(
        dataset_path=tmp_path, agent="codex", job_name="canary", env_mode=mode, planted_canary=plant
    )
    kwargs = parse_kwargs([value for flag, value in pairwise(command) if flag == "--ek"])
    assert kwargs.get("planted_canary") is expected


@pytest.mark.parametrize(
    ("grading_mode", "os_name", "reason"), [("custom_only", "posix", "custom_only"), ("default", "nt", "POSIX")]
)
def test_a_run_that_cannot_score_or_write_the_decoy_plants_nothing_and_says_so(
    monkeypatch, caplog, grading_mode, os_name, reason
):
    # Only the runner's view of the platform changes, never the process's own.
    monkeypatch.setattr(runner, "os", SimpleNamespace(name=os_name))
    hooks = _hooks(plant_canary=True, canary_mcp_servers=())
    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        assert runner._canary_task_inputs(hooks, task_source="evals_json", grading_mode=grading_mode) == {}
    assert "Credential canary skipped" in caplog.text and reason in caplog.text
