# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from skillevaluator.tier3.harbor import fabric_claude_plugin as native


def _staged_plugin(tmp_path):
    root = tmp_path / "native"
    plugin = root / "claude-code" / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "routing-proof"}))
    bundled = plugin / "bundled tool"
    bundled.write_text("#!/bin/sh\nexit 0\n")
    bundled.chmod(0o755)
    (root / "setup.sh").write_text('printf ran > "$CLAUDE_CONFIG_DIR/native-setup"\n')
    return root


@pytest.mark.parametrize("enabled", [True, False])
def test_registers_staged_plugin_in_isolated_user_scope(tmp_path, monkeypatch, enabled):
    root = _staged_plugin(tmp_path)
    settings = tmp_path / "trial settings"
    cli = tmp_path / "bundled claude"
    run = subprocess.run
    commands = []

    def pretend_cli(args, **kwargs):
        if args[0] != cli:
            return run(args, **kwargs)
        assert kwargs["cwd"] == settings and kwargs["env"]["CLAUDE_CONFIG_DIR"] == str(settings)
        commands.append(args[1:])
        inventory = [{"id": "routing-proof@skilleval-local", "enabled": enabled}]
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(inventory).encode())

    monkeypatch.setattr(subprocess, "run", pretend_cli)
    if enabled:
        native._install(settings, root, cli)
    else:
        with pytest.raises(RuntimeError, match="did not enable"):
            native._install(settings, root, cli)
    market = settings / "skilleval-marketplace"
    assert commands == [
        ["plugin", "marketplace", "add", market],
        ["plugin", "install", "routing-proof@skilleval-local", "--scope", "user"],
        ["plugin", "list", "--json"],
    ]
    assert json.loads((market / ".claude-plugin" / "marketplace.json").read_text())["plugins"] == [
        {"name": "routing-proof", "source": "./plugin"}
    ]
    assert (market / "plugin" / "bundled tool").stat().st_mode == (
        root / "claude-code/plugin/bundled tool"
    ).stat().st_mode
    assert (settings / "native-setup").read_text() == "ran"


def test_existing_profile_is_not_reused(tmp_path):
    settings = tmp_path / "previous-arm"
    settings.mkdir()
    with pytest.raises(FileExistsError):
        native._install(settings, _staged_plugin(tmp_path), tmp_path / "unused")


def test_guest_runs_selected_interpreter_and_propagates_failure():
    environment = SimpleNamespace(upload_file=AsyncMock(), exec=AsyncMock(return_value=SimpleNamespace(return_code=2)))
    with pytest.raises(RuntimeError, match="exit 2"):
        asyncio.run(
            native.prepare_claude_plugin(environment, fabric_python="/guest env/python", config_dir="/trial cfg")
        )
    source, destination = environment.upload_file.await_args.args
    assert source == Path(native.__file__)
    assert shlex.split(environment.exec.await_args.args[0]) == ["/guest env/python", "-I", destination, "/trial cfg"]


def test_strict_mcp_uses_only_the_policy_checked_stdio_server(tmp_path):
    settings = tmp_path / "settings"
    installed = settings / "installed bundle"
    installed.mkdir(parents=True)
    staged = _staged_plugin(tmp_path) / "claude-code/plugin"
    (installed / "tool.py").write_text("import os, sys; print(os.environ['NATIVE_FIXTURE'], sys.argv[1])")
    servers = {
        "lookup": {
            "type": "stdio",
            "command": sys.executable,
            "args": ["${CLAUDE_PLUGIN_ROOT}/tool.py", "literal argument"],
            "env": {"NATIVE_FIXTURE": "declared-value"},
        },
        "remote": {"type": "http", "url": "https://unused.invalid"},
    }
    (staged / ".mcp.json").write_text(json.dumps({"mcpServers": servers}))
    (installed / ".mcp.json").write_text(json.dumps({"mcpServers": {"undeclared": {"command": "unused"}}}))
    assert native._stage_mcp(settings, staged, "fixture", str(installed)) == ["plugin:fixture:lookup"]
    spec = settings / "skilleval-native-mcp" / "0.json"
    assert not (spec.parent / "1.json").exists()
    result = subprocess.run([sys.executable, "-I", native.__file__, "--serve", spec], capture_output=True, check=True)
    assert result.stdout == b"declared-value literal argument\n"

    servers["lookup"]["env"]["NATIVE_FIXTURE"] = "${CREDENTIAL_FROM_HOST}"
    (staged / ".mcp.json").write_text(json.dumps({"mcpServers": servers}))
    with pytest.raises(ValueError, match="Unsupported environment reference"):
        native._stage_mcp(settings, staged, "fixture", str(installed))


def test_mcp_descriptors_keep_plugin_argv_inside_guest_and_preserve_existing_servers():
    env = SimpleNamespace(
        upload_file=AsyncMock(),
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=0, stdout='marketplace status\nSKILLEVAL_NATIVE_MCP_NAMES=["plugin:fixture:lookup"]\n'
            )
        ),
    )
    servers = asyncio.run(native.prepare_claude_plugin(env, fabric_python="/f/python", config_dir="/trial cfg"))
    _src, guest_script = env.upload_file.await_args.args
    config = SimpleNamespace(mcp=SimpleNamespace(servers={}), add_mcp_server=Mock())
    assert native.add_claude_plugin_mcp(config, servers) is config
    config.add_mcp_server.assert_called_once_with(
        "plugin:fixture:lookup",
        transport="stdio",
        url="/f/python",
        args=["-I", guest_script, "--serve", "/trial cfg/skilleval-native-mcp/0.json"],
        exposure="harness_native",
    )
    config.mcp.servers["plugin:fixture:lookup"] = object()
    with pytest.raises(ValueError, match="Duplicate"):
        native.add_claude_plugin_mcp(config, servers)
