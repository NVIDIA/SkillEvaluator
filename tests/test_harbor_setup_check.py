# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor setup checks with real task staging."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from skillevaluator.tier3.evals_config import load_evals_config
from skillevaluator.tier3.harbor import runner, setup_check


@pytest.fixture
def skill(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "sample"
    data = root / "evals"
    data.mkdir(parents=True)
    (root / "SKILL.md").write_text("---\nname: sample\ndescription: Check arithmetic.\n---\n# Sample\n")
    cases = [
        {"id": name, "prompt": "Add two and three.", "expected_output": "Five", "assertions": ["Answers five"]}
        for name in ("first", "second")
    ]
    (data / "evals.json").write_text(json.dumps({"skill_name": "sample", "evals": cases}))
    (data / "config.yml").write_text(
        "schema_version: 1\nharbor:\n  cases: [second]\n  setup_commands: ['python --version']\n"
        "  runtime_env: {EXAMPLE_SETTING: sample-value}\n"
    )
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kwargs: [])
    monkeypatch.setattr(runner, "_run_bounded_harbor_process", lambda *_a, **_kw: pytest.fail("unexpected launch"))
    return root


def test_stage_selected_setup(skill, tmp_path):
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        task = setup_check._stage_setup_task(
            skill, snapshot, tmp_path / "staged", config, {"EXAMPLE_SETTING": "not-in-the-task"}
        )
    cfg = tomllib.loads((task / "task.toml").read_text())
    assert cfg["metadata"]["entry_id"] == "second"
    assert "python --version" in cfg["environment"]["healthcheck"]["command"]
    assert cfg["environment"]["env"]["EXAMPLE_SETTING"] == "${EXAMPLE_SETTING}"


def test_unknown_setup_case_is_rejected(skill, tmp_path):
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        config["harbor"]["cases"] = ["unmatched"]
        with pytest.raises(ValueError, match="Unknown case id"):
            setup_check._stage_setup_task(skill, snapshot, tmp_path / "staged", config, {})


@pytest.mark.parametrize(
    ("location", "command", "has_setup"),
    [
        ("environment", "true", True),
        ("steps", "true", True),
        ("environment", " ", False),
        ("steps", " ", False),
    ],
)
def test_stage_native_healthcheck(skill, tmp_path, location, command, has_setup):
    native = skill / "evals" / "harbor" / "native-case"
    (native / "environment").mkdir(parents=True)
    (native / "environment" / "Dockerfile").write_text("FROM python:3.13-slim\n")
    (native / "instruction.md").write_text("Read the fixture.\n")
    tests = native / "tests"
    tests.mkdir()
    (tests / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    toml = 'schema_version = "1.3"\n[task]\nname = "fixture/example"\n[environment]\n'
    if location == "steps":
        toml += '[[steps]]\nname = "first-step"\n'
        step = native / "steps" / "first-step"
        step.mkdir(parents=True)
        (step / "instruction.md").write_text("Read the fixture.\n")
    (native / "task.toml").write_text(toml + f"[{location}.healthcheck]\ncommand = {json.dumps(command)}\n")
    (skill / "evals" / "config.yml").write_text(
        "schema_version: 1\nharbor:\n  task_source: native_harbor\n"
        "  custom_dockerfile_mode: preserve\ngrading:\n  mode: custom_only\n"
    )
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        if has_setup:
            task = setup_check._stage_setup_task(skill, snapshot, tmp_path / "native-staged", config, {})
            assert task.name == native.name
        else:
            with pytest.raises(ValueError, match="No setup to verify"):
                setup_check._stage_setup_task(skill, snapshot, tmp_path / "native-staged", config, {})


def _native_task(skill: Path, body: str) -> Path:
    native = skill / "evals" / "harbor" / "native-case"
    (native / "environment").mkdir(parents=True)
    (native / "environment" / "Dockerfile").write_text("FROM python:3.13-slim\n")
    (native / "instruction.md").write_text("Read the fixture.\n")
    (native / "tests").mkdir()
    (native / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    (native / "task.toml").write_text('schema_version = "1.3"\n[task]\nname = "fixture/example"\n' + body)
    return native


def test_first_selected_case_is_staged(skill, tmp_path):
    (skill / "evals/config.yml").write_text("schema_version: 1\nharbor:\n  setup_commands: ['python --version']\n")
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        task = setup_check._stage_setup_task(skill, snapshot, tmp_path / "staged", config, {})
    assert tomllib.loads((task / "task.toml").read_text())["metadata"]["entry_id"] == "first"


def test_missing_setup_names_the_selected_case(skill, tmp_path):
    (skill / "evals/config.yml").write_text("schema_version: 1\nharbor:\n  cases: [second]\n")
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        with pytest.raises(ValueError, match=r"No setup to verify for .*second"):
            setup_check._stage_setup_task(skill, snapshot, tmp_path / "staged", config, {})


@pytest.mark.parametrize(
    ("workspace", "message"),
    [
        ({"mode": "isolated", "include": ["../other"]}, "require skill_workspace.mode=group"),
        ({"mode": "group", "decoy_manifest": {}}, "does not support decoy workspaces"),
    ],
)
def test_unsupported_workspaces_are_rejected_before_staging(skill, tmp_path, workspace, message):
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        config["skill_workspace"] = workspace
        with pytest.raises(ValueError, match=message):
            setup_check._stage_setup_task(skill, snapshot, tmp_path / "staged", config, {})
    assert not (tmp_path / "staged").exists()


def test_native_source_is_found_without_evals_json(skill, tmp_path):
    (skill / "evals/evals.json").unlink()
    native = _native_task(skill, '[environment]\n[environment.healthcheck]\ncommand = "true"\n')
    (skill / "evals/config.yml").write_text(
        "schema_version: 1\nharbor:\n  custom_dockerfile_mode: preserve\ngrading:\n  mode: custom_only\n"
    )
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        task = setup_check._stage_setup_task(skill, snapshot, tmp_path / "staged", config, {})
    assert task.name == native.name


def test_native_verifier_may_read_a_declared_runtime_variable(skill, tmp_path):
    _native_task(
        skill,
        '[environment]\n[environment.healthcheck]\ncommand = "true"\n'
        '[verifier.env]\nEXAMPLE_SETTING = "${EXAMPLE_SETTING}"\n',
    )
    (skill / "evals/config.yml").write_text(
        "schema_version: 1\nharbor:\n  task_source: native_harbor\n  custom_dockerfile_mode: preserve\n"
        "  runtime_env: {EXAMPLE_SETTING: sample-value}\ngrading:\n  mode: custom_only\n"
    )
    with setup_check.adapter.private_evaluator_skill_snapshot(skill) as snapshot:
        config, _ = load_evals_config(snapshot)
        runtime = {"EXAMPLE_SETTING": "sample-value"}
        task = setup_check._stage_setup_task(skill, snapshot, tmp_path / "staged", config, runtime)
    staged = tomllib.loads((task / "task.toml").read_text())
    assert staged["verifier"]["env"]["EXAMPLE_SETTING"] == "${EXAMPLE_SETTING}"
    assert "sample-value" not in (task / "task.toml").read_text()
