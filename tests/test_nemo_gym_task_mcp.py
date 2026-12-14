# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator opt-in and paired task-level MCP server grants on NeMo Gym."""

from pathlib import Path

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


@pytest.mark.parametrize(
    "bad", ["[[mcp_servers]", '[[mcp_servers]]\nname="unusable"', '[[mcp_servers]]\ncommand="secret-value"']
)
def test_opted_in_gym_never_drops_a_malformed_mcp_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bad: str
) -> None:
    from skillevaluator.tier3.nemo_gym.backend import mcp_servers_error

    monkeypatch.setenv(TASK_MCP_ENV, "1")
    mcp = tmp_path / "evals" / "environment" / "mcp_servers.toml"
    mcp.parent.mkdir(parents=True)
    mcp.write_text('[[mcp_servers]]\nname="orders"\ncommand="orders"\n' + bad)
    error = mcp_servers_error(tmp_path, ["codex"])
    assert error and "secret-value" not in error and "secret-value" not in caplog.text


@pytest.mark.parametrize("setting", ["0", "true"])
def test_gym_mcp_requires_explicit_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_settings_errors

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv(TASK_MCP_ENV, setting)
    mcp = skill / "evals" / "environment" / "mcp_servers.toml"
    mcp.parent.mkdir()
    mcp.write_text('[[mcp_servers]]\nname="orders"\ncommand="orders"\n')
    result = _run_fake_gym(skill, tmp_path)
    assert TASK_MCP_ENV in str(result["error"])
    assert not env_log.exists()
    assert bool(nemo_gym_settings_errors()) == (setting != "0")


@pytest.mark.parametrize(
    "server",
    [
        {"name": "orders", "transport": "stdio", "command": "server", "env": {"KEY": "secret-value"}},
        {"name": "orders", "transport": "stdio", "command": "server", "args": ["${OPENAI_API_KEY}"]},
        {"name": "orders", "transport": "stdio", "command": "server", "url": "https://orders"},
        {"name": "orders", "transport": "streamable-http", "url": "http://orders", "headers": {"A": "secret-value"}},
        {"name": "orders", "transport": "streamable-http", "url": "https://operator:secret-value@orders"},
        {"name": "orders", "transport": "streamable-http", "url": "file:///secret-value"},
        {"name": "orders", "transport": "streamable-http", "url": "https://orders?api_key=secret-value"},
        {"name": "orders", "transport": "unknown", "url": "https://orders"},
        {"name": "orders.lookup", "transport": "stdio", "command": "server"},
        {"name": "orders lookup", "transport": "stdio", "command": "server"},
    ],
)
def test_gym_task_mcp_rejects_unusable_grants_without_exposing_values(
    monkeypatch: pytest.MonkeyPatch, server: dict
) -> None:
    monkeypatch.setenv(TASK_MCP_ENV, "1")
    error = task_mcp_error([server], ["codex"])
    assert error and "secret-value" not in error and "OPENAI_API_KEY" not in error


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


@pytest.mark.parametrize(
    ("agent", "first", "second", "usable"),
    [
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
    assert task_mcp_error(servers, ["claude-code"]) is None
    error = task_mcp_error(servers, ["claude-code", agent])
    if usable:
        assert error is None
    else:
        assert error and agent in error.lower()
