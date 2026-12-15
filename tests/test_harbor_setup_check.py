# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor setup checks with real task staging."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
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


def test_verifies_one_selected_setup_without_provider(skill, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-never-be-forwarded")
    monkeypatch.setattr(runner, "resolve_llm_provider", lambda: pytest.fail("unexpected provider"))
    launches = []

    def launch(command, *, env, **kwargs):
        assert "--disable-verification" in command and "--model" not in command
        assert command[command.index("--agent") + 1] == "nop"
        assert "OPENAI_API_KEY" not in env
        assert env["EXAMPLE_SETTING"] == "sample-value"
        name = command[command.index("--include-task-name") + 1]
        path = Path(command[command.index("-p") + 1]) / name
        launches.append(path)
        job = Path(command[command.index("--jobs-dir") + 1]) / command[command.index("--job-name") + 1]
        trial = job / "attempt"
        trial.mkdir(parents=True)
        stats = dict.fromkeys(
            ["n_running_trials", "n_cancelled_trials", "n_pending_trials", "n_retries", "n_errored_trials"], 0
        )
        stats.update(n_completed_trials=1, evals={"nop": {"n_trials": 0, "n_errors": 0, "reward_stats": {}}})
        (job / "result.json").write_text(json.dumps({"n_total_trials": 1, "stats": stats}))
        (trial / "result.json").write_text(json.dumps({"exception_info": None, "agent_result": {}}))
        return runner._BoundedHarborProcessResult(0, "", False)

    monkeypatch.setattr(runner, "_run_bounded_harbor_process", launch)
    rows = setup_check.setup_readiness_rows(skill)
    assert len(launches) == 1 and not launches[0].exists()
    assert rows[-1][1] == "pass"
    assert "second" in rows[-1][2]


def test_missing_setup_is_not_success(skill):
    (skill / "evals/config.yml").unlink()
    row = setup_check.setup_readiness_rows(skill)[-1]
    assert row[1] == "fail"
    assert "No setup to verify" in row[2]


def test_docker_unavailable_does_not_stage(skill, monkeypatch):
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kwargs: ["Docker unavailable"])
    assert setup_check.setup_readiness_rows(skill) == [("Docker prerequisite", "fail", "Docker unavailable")]


@pytest.mark.parametrize("failure", ["exception", "output_limit", "no_result", "timeout", "nonzero"])
def test_fails_closed_and_redacts_failed_setup(skill, failure, monkeypatch):
    def launch(*args, **kwargs):
        if failure == "timeout":
            raise runner._HarborRunTimeoutError("sample-value")
        return runner._BoundedHarborProcessResult(int(failure == "nonzero"), "sample-value", failure == "output_limit")

    monkeypatch.setattr(runner, "_run_bounded_harbor_process", launch)
    if failure in ("exception", "nonzero"):
        monkeypatch.setattr(
            setup_check,
            "validate_harbor_agent_only_job_result",
            lambda *_args, **_kwargs: (
                (True, "") if failure == "nonzero" else (False, "HealthcheckError private-shell-command")
            ),
        )
    row = setup_check.setup_readiness_rows(skill)[-1]
    assert row[1] == "fail"
    assert "sample-value" not in row[2]
    assert "private-shell-command" not in row[2]
    if failure == "exception":
        assert "HealthcheckError" in row[2]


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


def test_stopped_setup_run_gets_time_to_remove_its_container(skill, monkeypatch):
    seen = {}

    def launch(*_args, **kwargs):
        seen.update(kwargs)
        raise runner._HarborRunTimeoutError("stopped")

    monkeypatch.setattr(runner, "_run_bounded_harbor_process", launch)
    assert setup_check.setup_readiness_rows(skill)[-1][1] == "fail"
    assert seen["cleanup_grace_seconds"] == runner._HARBOR_RUN_CANCEL_GRACE_SECONDS >= 30


def test_staging_error_names_the_skill_and_hides_runtime_values(skill, monkeypatch):
    def stage(_skill, snapshot, *_args):
        raise ValueError(f"Broken file {snapshot / 'evals' / 'evals.json'} near sample-value and registry-secret")

    # A host setting that is part of the skill's path stays readable. A host credential does not.
    host = {"HOME": str(skill.parent), "PATH": os.environ["PATH"], "REGISTRY_TOKEN": "registry-secret"}
    monkeypatch.setattr(runner, "_harbor_host_environment", lambda _mode: dict(host))
    monkeypatch.setattr(setup_check, "_stage_setup_task", stage)
    _, status, detail = setup_check.setup_readiness_rows(skill)[-1]
    assert status == "fail"
    assert str(skill / "evals" / "evals.json") in detail
    assert "evals-snapshot" not in detail and "sample-value" not in detail and "registry-secret" not in detail


@pytest.mark.parametrize("resolved", [False, True])
def test_staging_error_maps_either_spelling_of_the_private_copy(skill, monkeypatch, resolved):
    def stage(_skill, snapshot, *_args):
        raise ValueError(f"Broken file {(snapshot.resolve() if resolved else snapshot) / 'evals' / 'evals.json'}")

    monkeypatch.setattr(setup_check, "_stage_setup_task", stage)
    assert setup_check.setup_readiness_rows(skill)[-1][2] == f"Broken file {skill / 'evals' / 'evals.json'}"


def test_relative_skill_path_is_checked(skill, monkeypatch):
    monkeypatch.chdir(skill)
    monkeypatch.setattr(runner, "_run_bounded_harbor_process", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("no")))
    _, status, detail = setup_check.setup_readiness_rows(Path())[-1]
    assert status == "fail" and detail == "no"


@pytest.mark.skipif(os.name != "posix", reason="Harbor handles SIGTERM only on POSIX")
@pytest.mark.parametrize("grace", [None, 30.0])
def test_cleanup_grace_lets_a_stopped_process_finish(tmp_path, grace):
    marker = tmp_path / "cleaned"
    # Stand in for Harbor removing its containers after SIGTERM. The output overrun stops the process
    # only once its handler is installed, so the outcome does not depend on how fast it starts.
    script = (
        "import pathlib, signal, sys, time\n"
        "def stop(*_):\n"
        "    time.sleep(1)\n"
        f"    pathlib.Path({str(marker)!r}).write_text('done')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('x' * 4096, flush=True)\n"
        "time.sleep(60)\n"
    )
    result = runner._run_bounded_harbor_process(
        [sys.executable, "-c", script],
        env={"PATH": os.environ["PATH"]},
        cwd=tmp_path,
        stdin_text=None,
        timeout_seconds=60,
        max_output_bytes=16,
        diagnostic_tail_chars=16,
        secret_values=set(),
        **({} if grace is None else {"cleanup_grace_seconds": grace}),
    )
    assert result.output_exceeded
    assert marker.exists() == (grace is not None)


@pytest.mark.skipif(os.name != "posix", reason="Harbor handles SIGTERM only on POSIX")
def test_interrupted_run_gets_the_cleanup_grace(tmp_path, monkeypatch):
    seen = []
    stop = runner._terminate_harbor_process_tree
    monkeypatch.setattr(
        runner, "_terminate_harbor_process_tree", lambda process, **kwargs: (seen.append(kwargs), stop(process))[1]
    )

    class Interrupted:
        """Stands in for Ctrl+C reaching the calling thread while Harbor runs."""

        def raise_if_requested(self) -> None:
            pass

        @property
        def requested(self):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner._run_bounded_harbor_process(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            env={"PATH": os.environ["PATH"]},
            cwd=tmp_path,
            stdin_text=None,
            timeout_seconds=60,
            max_output_bytes=16,
            diagnostic_tail_chars=16,
            secret_values=set(),
            cancellation=Interrupted(),
            cleanup_grace_seconds=30.0,
        )
    assert seen == [{"grace_seconds": 30.0}]


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX only")
def test_interrupted_cleanup_wait_still_kills_the_process_group(monkeypatch):
    # A second Ctrl+C lands in the wait for Harbor's own cleanup. Harbor must not outlive the caller.
    script = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
    )
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, start_new_session=True)
    try:
        assert child.stdout.readline() == b"ready\n"
        monkeypatch.setattr(
            runner, "_wait_for_harbor_leader", lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt)
        )
        with pytest.raises(KeyboardInterrupt):
            runner._terminate_harbor_process_tree(child, grace_seconds=30.0)
        assert child.wait(timeout=5) == -signal.SIGKILL
    finally:
        child.kill()
        child.stdout.close()


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX only")
def test_interrupt_is_not_replaced_by_a_failed_kill(monkeypatch):
    def refuse(_process, value):
        if value == signal.SIGKILL:
            raise PermissionError("not permitted")

    monkeypatch.setattr(runner, "_signal_harbor_process_group", refuse)
    monkeypatch.setattr(runner, "_wait_for_harbor_leader", lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        runner._terminate_harbor_process_tree(object(), grace_seconds=30.0)
