# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator opt-in and paired task-level MCP server grants on NeMo Gym."""

from pathlib import Path
from shutil import copytree

import pytest
from tests.test_nemo_gym_backend import (
    _fake_gym_skill,
    _native_task,
    _run_fake_gym,
    keep_staged_tasks,  # noqa: F401 - pytest fixture
)

from skillevaluator.tier3.nemo_gym.backend import TASK_MCP_ENV, task_mcp_error


@pytest.mark.usefixtures("keep_staged_tasks")
@pytest.mark.parametrize("native", [True, False])
def test_opted_in_gym_preserves_mcp_servers_in_both_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    import tomllib

    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    config = (
        "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n" if native else ""
    )
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    if native:
        _native_task(
            skill,
            '\n[[environment.mcp_servers]]\nname="orders"\ntransport="streamable-http"\nurl="http://orders:8000/mcp"\n',
        )
        expected = {"name": "orders", "transport": "streamable-http", "url": "http://orders:8000/mcp"}
    else:
        mcp = skill / "evals" / "environment" / "mcp_servers.toml"
        mcp.parent.mkdir()
        mcp.write_text('[[mcp_servers]]\nname="orders"\ncommand="python3"\nargs=["/opt/orders.py"]\n')
        expected = {"name": "orders", "transport": "stdio", "command": "python3", "args": ["/opt/orders.py"]}
    assert not nemo_gym_config_errors(skill, agents=["codex"])
    result = _run_fake_gym(skill, tmp_path, max_cases=1, n_attempts=1)
    for arm in ("with", "without"):
        staged = next((Path(result["run_dir"]) / "_harbor-tasks" / "codex" / arm).glob("*/task.toml"))
        assert tomllib.loads(staged.read_text())["environment"]["mcp_servers"] == [expected]
    assert len(env_log.read_text().splitlines()) == 2
    assert "task_mcp_grants" not in env_log.read_text()


@pytest.mark.parametrize("limit_source", ["cli", "config"])
def test_gym_mcp_checks_only_selected_native_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit_source: str
) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    configured_limit = 2 if limit_source == "cli" else 1
    config = (
        f"schema_version: 1\nharbor:\n  task_source: native_harbor\n  max_cases: {configured_limit}\n"
        "grading:\n  mode: custom_only\n"
    )
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    eligible = _native_task(skill)
    excluded = eligible.with_name("case-002")
    copytree(eligible, excluded)
    declaration = 'name="orders"\ntransport="sse"\nurl="http://orders:8000/sse"\n'
    excluded_config = eligible.joinpath("task.toml").read_text().replace("case-001", "case-002")
    (excluded / "task.toml").write_text(excluded_config + "\n[[environment.mcp_servers]]\n" + declaration)
    shared_config = skill / "evals" / "environment" / "mcp_servers.toml"
    shared_config.parent.mkdir()
    shared_config.write_text("[[mcp_servers]]\n" + declaration)

    options = {"max_cases": 1} if limit_source == "cli" else {}
    assert not nemo_gym_config_errors(skill, agents=["codex"], run_options=options)
    result = _run_fake_gym(skill, tmp_path, n_attempts=1, **options)
    assert "error" not in result
    assert len(env_log.read_text().splitlines()) == 2

    full_options = {"max_cases": 2}
    errors = nemo_gym_config_errors(skill, agents=["codex"], run_options=full_options)
    assert any("SSE MCP" in error for error in errors)
    assert "SSE MCP" in str(_run_fake_gym(skill, tmp_path, n_attempts=1, **full_options)["error"])
    assert len(env_log.read_text().splitlines()) == 2


@pytest.mark.parametrize("arg", [r"\x24{OPENAI_API_KEY}", r"\\x24{OPENAI_API_KEY}"])
def test_gym_preflight_checks_native_mcp_values_as_staging_renders_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arg: str
) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n"
    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    # Staging re-renders task.toml, which turns these literal strings into ${OPENAI_API_KEY}.
    server = f"name='orders'\ntransport='stdio'\ncommand='orders'\nargs=['--token','{arg}']\n"
    _native_task(skill, "\n[[environment.mcp_servers]]\n" + server)
    errors = nemo_gym_config_errors(skill, agents=["codex"])
    assert errors and "OPENAI_API_KEY" not in str(errors)
    assert _run_fake_gym(skill, tmp_path)["error"] == errors
    assert not (tmp_path / "results").exists()


@pytest.mark.usefixtures("keep_staged_tasks")
@pytest.mark.parametrize(
    ("mode", "override", "setup", "slashes", "accepted"),
    [
        ("custom_only", None, False, 4, True),
        ("default", "custom_only", False, 4, True),
        ("custom_only", "default", False, 4, False),
        ("custom_only", None, True, 4, False),
        ("custom_only", None, True, 8, True),
        ("default", None, False, 8, True),
        ("default_plus_custom", None, False, 4, False),
        ("default", None, True, 8, False),
    ],
)
def test_gym_native_mcp_preflight_matches_only_the_selected_staging_rewrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    override: str | None,
    setup: bool,
    slashes: int,
    accepted: bool,
) -> None:
    import tomllib

    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\n"
    if setup:
        config += "  pre_agent_setup: ['echo ready']\n"
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config + f"grading:\n  mode: {mode}\n")
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    # Each rewrite halves the backslashes. A valid regex becomes a forbidden placeholder one pass later.
    arg = "\\" * slashes + "x24{2}"
    server = f"name='orders'\ntransport='stdio'\ncommand='orders'\nargs=['{arg}']\n"
    task = _native_task(skill, "\n[[environment.mcp_servers]]\n" + server)
    metadata = skill / "evals" / "evals.json"
    metadata.write_text(metadata.read_text().replace("calc-001", task.name))
    options = {"grading_mode": override, "skip_baseline": setup}
    errors = nemo_gym_config_errors(skill, agents=["codex"], run_options=options)
    assert (not errors) == accepted
    result = _run_fake_gym(skill, tmp_path, **options)
    if not accepted:
        assert "Invalid NeMo Gym MCP" in str(errors)
        assert result["error"] == errors
        assert not env_log.exists() and not (tmp_path / "results").exists()
        return
    assert "error" not in result
    arms = ("with",) if setup else ("with", "without")
    for arm in arms:
        staged = Path(result["run_dir"]) / "_harbor-tasks" / "codex" / arm / task.name / "task.toml"
        assert tomllib.loads(staged.read_text())["environment"]["mcp_servers"][0]["args"] == [r"\x24{2}"]


@pytest.mark.parametrize("content", ["", "# No servers configured\n"])
def test_gym_accepts_empty_mcp_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_config_errors

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    shared_config = skill / "evals" / "environment" / "mcp_servers.toml"
    shared_config.parent.mkdir()
    shared_config.write_text(content)

    assert not nemo_gym_config_errors(skill, agents=["codex"])
    assert "error" not in _run_fake_gym(skill, tmp_path, max_cases=1, n_attempts=1)
    assert len(env_log.read_text().splitlines()) == 2


_ORDERS = '[[mcp_servers]]\nname="orders"\ncommand="orders"\n'


@pytest.mark.parametrize(
    "content",
    [
        _ORDERS + "[[mcp_servers]",
        _ORDERS + '[[mcp_servers]]\nname="unusable"',
        _ORDERS + '[[mcp_servers]]\ncommand="secret-value"',
        '[[mcp_server]]\nname="orders"\ncommand="secret-value"\n',
        '[mcp_servers]\nname="orders"\ncommand="secret-value"\n',
    ],
)
def test_opted_in_gym_never_drops_a_malformed_mcp_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, content: str
) -> None:
    from skillevaluator.tier3.nemo_gym.backend import mcp_servers_error

    monkeypatch.setenv(TASK_MCP_ENV, "1")
    mcp = tmp_path / "evals" / "environment" / "mcp_servers.toml"
    mcp.parent.mkdir(parents=True)
    mcp.write_text(content)
    error = mcp_servers_error(tmp_path, ["codex"])
    assert error and "secret-value" not in error and "secret-value" not in caplog.text


@pytest.mark.parametrize("setting", [None, "0", "true"])
def test_gym_mcp_requires_explicit_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str | None) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_settings_errors

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    if setting is not None:
        monkeypatch.setenv(TASK_MCP_ENV, setting)
    mcp = skill / "evals" / "environment" / "mcp_servers.toml"
    mcp.parent.mkdir()
    mcp.write_text('[[mcp_servers]]\nname="orders"\ncommand="orders"\n')
    result = _run_fake_gym(skill, tmp_path)
    assert f"{TASK_MCP_ENV}=1" in str(result["error"])
    assert not env_log.exists()
    assert (f"{TASK_MCP_ENV} must be 0 or 1" in str(result["error"])) == (setting == "true")
    assert bool(nemo_gym_settings_errors()) == (setting == "true")


@pytest.mark.parametrize(
    "server",
    [
        {"name": "orders", "transport": "stdio", "command": "server", "env": {"KEY": "secret-value"}},
        {"name": "orders", "transport": "stdio", "command": "server", "args": ["${OPENAI_API_KEY}"]},
        {"name": "orders", "transport": "stdio", "command": "server", "args": ["${ORDERS_REGION}"]},
        {"name": "orders", "transport": "stdio", "command": " "},
        {"name": "orders", "transport": "stdio", "command": "server", "url": "https://orders"},
        {"name": "orders", "transport": "streamable-http", "url": "http://orders", "headers": {"A": "secret-value"}},
        {"name": "orders", "transport": "streamable-http", "url": "https://operator:secret-value@orders"},
        {"name": "orders", "transport": "streamable-http", "url": "https://secret-value\\@orders.example/mcp"},
        {"name": "orders", "transport": "streamable-http", "url": "https:operator:secret-value@orders.example/mcp"},
        {"name": "orders", "transport": "streamable-http", "url": "file:///secret-value"},
        {"name": "orders", "transport": "streamable-http", "url": "https://orders?api_key=secret-value"},
        {"name": "orders", "transport": "streamable-http", "url": "https://orders", "command": "server"},
        {"name": "orders", "transport": "streamable-http", "url": "https://orders", "args": ["--verbose"]},
        {"name": "orders", "transport": "unknown", "url": "https://orders"},
        {"name": "orders.lookup", "transport": "stdio", "command": "server"},
        {"name": "orders lookup", "transport": "stdio", "command": "server"},
        {"name": "-orders", "transport": "stdio", "command": "server"},
    ],
)
def test_gym_task_mcp_rejects_unusable_grants_without_exposing_values(
    monkeypatch: pytest.MonkeyPatch, server: dict
) -> None:
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "ORDERS_REGION")
    error = task_mcp_error([server], ["codex"])
    assert error and not any(value in error for value in ("secret-value", "OPENAI_API_KEY", "ORDERS_REGION"))


@pytest.mark.parametrize("agent_args", [[], ["--agents", "codex"]])
def test_gym_mcp_rejects_an_unsupported_transport_before_dataset_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_args: list[str]
) -> None:
    from click.testing import CliRunner

    from skillevaluator.cli import cli
    from skillevaluator.tier3 import workflow

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    (skill / "evals" / "evals.json").unlink()
    mcp = skill / "evals" / "environment" / "mcp_servers.toml"
    mcp.parent.mkdir()
    mcp.write_text('[[mcp_servers]]\nname="orders"\ntransport="sse"\nurl="https://orders.example/sse"\n')
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    monkeypatch.setattr(
        workflow, "_prepare_dataset", lambda *_args, **_kwargs: pytest.fail("invalid task was prepared")
    )
    result = CliRunner().invoke(
        cli,
        ["tier3", str(skill), "--backend", "nemo-gym", "--model", "test-model", *agent_args],
    )
    assert result.exit_code == 2, (result.output, result.exception)
    assert "SSE MCP requires Claude Code or OpenCode 1" in result.output
    assert not env_log.exists()


def test_gym_task_mcp_checks_all_agents_and_server_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    sse = {"name": "orders", "url": "https://orders/sse", "transport": "sse"}
    assert task_mcp_error([sse], ["claude-code", "opencode"]) is None
    assert "SSE" in str(task_mcp_error([sse], ["claude-code", "codex"]))
    assert "unique" in str(task_mcp_error([sse, sse], ["claude-code"]))
    stdio = {"name": "orders", "transport": "stdio", "command": "orders"}
    assert task_mcp_error([stdio], ["codex", "opencode", "claude-code", "hermes", "pi"]) is None
    assert task_mcp_error([stdio], ["unknown"])
    assert task_mcp_error([sse], ["hermes"])
    assert task_mcp_error([sse], ["pi"])
    assert task_mcp_error([{**stdio, "name": "orders.lookup"}], ["pi"])
    assert task_mcp_error([{**stdio, "name": "o" * 62}], ["pi"]) is None
    assert "62" in str(task_mcp_error([{**stdio, "name": "o" * 63}], ["pi"]))
    assert task_mcp_error([{**stdio, "name": "o" * 63}], ["codex"]) is None


@pytest.mark.parametrize(
    ("agent", "first", "second", "usable"),
    [
        ("claude-code", "orders.history", "orders_history", False),
        ("claude-code", "orders-history", "orders_history", True),
        ("claude-code", "orders", "orders_history", True),
        ("hermes", "orders-history", "orders_history", False),
        ("hermes", "orders.history", "orders_history", False),
        ("hermes", "orders.history", "orders-history", False),
        ("hermes", "orders", "orders_history", True),
        ("opencode", "orders", "orders_history", False),
        ("opencode", "orders.history", "orders_history", False),
        ("opencode", "orders", "orders-history", True),
        ("opencode", "orders", "fulfillment", True),
        ("pi", "orders", "orders_history", False),
        ("pi", "orders", "orders-history", True),
    ],
)
def test_gym_task_mcp_checks_agent_tool_names(
    monkeypatch: pytest.MonkeyPatch, agent: str, first: str, second: str, usable: bool
) -> None:
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    server = {"name": first, "transport": "stdio", "command": "orders"}
    servers = [server, {**server, "name": second}]
    error = task_mcp_error(servers, ["claude-code", agent])
    if usable:
        assert error is None
    else:
        assert error and agent.replace("-", " ") in error.lower()
