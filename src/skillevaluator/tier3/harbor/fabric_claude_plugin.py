# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install a native Claude bundle into one Fabric trial's isolated user settings."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from importlib.metadata import distribution
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment
    from nemo_fabric import FabricConfig

_MARKETPLACE = "skilleval-local"
_MCP_DIR = "skilleval-native-mcp"
_PLUGIN_ROOT = "${CLAUDE_PLUGIN_ROOT}"
_NAMES_MARKER = "SKILLEVAL_NATIVE_MCP_NAMES="


def _stage_mcp(config_dir: Path, plugin: Path, name: str, install_path: str) -> list[str]:
    # Only use the .mcp.json emitted by SkillEvaluator's policy-checked native
    # stager. The marketplace inventory can include additional plugin declarations.
    source = plugin / ".mcp.json"
    if not source.exists():
        return []
    servers = json.loads(source.read_text(encoding="utf-8"))["mcpServers"]
    names = []
    for server, entry in servers.items():
        if entry.get("type", "stdio") != "stdio":
            continue  # A remote server remains absent from this POC's strict config.
        if not isinstance(server, str) or not server or not isinstance(entry.get("command"), str):
            raise ValueError("Invalid staged Claude stdio MCP declaration")
        if not install_path or not Path(install_path).resolve(strict=True).is_relative_to(
            config_dir.resolve(strict=True)
        ):
            raise ValueError("Claude plugin installation is outside the trial settings directory")

        def expand(value: str) -> str:
            # Forward only the staged literal or Claude's bundle root. Other
            # environment references require an explicit credential contract.
            if not isinstance(value, str) or "${" in value.replace(_PLUGIN_ROOT, ""):
                raise ValueError("Unsupported environment reference in staged Claude stdio MCP server")
            return value.replace(_PLUGIN_ROOT, install_path)

        args = entry.get("args", [])
        env = entry.get("env", {})
        if not isinstance(args, list) or not isinstance(env, dict) or (set(entry) - {"type", "command", "args", "env"}):
            raise ValueError("Unsupported staged Claude stdio MCP declaration")
        declaration = {
            "argv": [expand(entry["command"]), *(expand(arg) for arg in args)],
            "env": {"CLAUDE_PLUGIN_ROOT": install_path, **{key: expand(value) for key, value in env.items()}},
        }
        directory = config_dir / _MCP_DIR
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / f"{len(names)}.json").open("x", encoding="utf-8") as handle:
            json.dump(declaration, handle)
        names.append(f"plugin:{name}:{server}")
    return names


def add_claude_plugin_mcp(config: FabricConfig, servers: Sequence[tuple[str, str, list[str]]]) -> FabricConfig:
    """Add strictly scoped native servers without overriding a Harbor-provided server."""
    for name, command, args in servers:
        if config.mcp is not None and name in config.mcp.servers:
            raise ValueError(f"Duplicate Claude plugin MCP server: {name}")
        config.add_mcp_server(name, transport="stdio", url=command, args=args, exposure="harness_native")
    return config


def _install(config_dir: Path, native_root: Path, cli: Path) -> list[str]:
    # This code executes in the task sandbox, before the harness starts. An existing
    # profile could silently enable plugins from a previous run.
    config_dir.mkdir(mode=0o700)
    env = {**os.environ, "CLAUDE_CONFIG_DIR": str(config_dir), "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    plugin = native_root / "claude-code" / "plugin"
    manifest = json.loads((plugin / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    name = manifest.get("name") if isinstance(manifest, dict) else None
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name):
        raise ValueError("Invalid staged Claude plugin name")
    subprocess.run(["/bin/sh", str(native_root / "setup.sh")], cwd=config_dir, env=env, check=True, stdout=sys.stderr)

    # The staged tree may be read-only. Keep the relative layout, executable bits,
    # and bundled assets. A marketplace entry has to point inside its marketplace.
    market = config_dir / "skilleval-marketplace"
    metadata = market / ".claude-plugin"
    metadata.mkdir(parents=True)
    shutil.copytree(plugin, market / "plugin", symlinks=True)
    registry = {
        "name": _MARKETPLACE,
        "owner": {"name": "SkillEvaluator"},
        "plugins": [{"name": name, "source": "./plugin"}],
    }
    (metadata / "marketplace.json").write_text(json.dumps(registry), encoding="utf-8")
    identifier = f"{name}@{_MARKETPLACE}"
    subprocess.run(
        [cli, "plugin", "marketplace", "add", market], cwd=config_dir, env=env, check=True, stdout=sys.stderr
    )
    subprocess.run(
        [cli, "plugin", "install", identifier, "--scope", "user"],
        cwd=config_dir,
        env=env,
        check=True,
        stdout=sys.stderr,
    )
    inventory = subprocess.run(
        [cli, "plugin", "list", "--json"], cwd=config_dir, env=env, check=True, stdout=subprocess.PIPE
    )
    installed = [
        row for row in json.loads(inventory.stdout) if row.get("id") == identifier and row.get("enabled") is True
    ]
    if len(installed) != 1:
        raise RuntimeError("Claude did not enable the requested native plugin")
    return _stage_mcp(config_dir, plugin, name, installed[0].get("installPath", ""))


async def prepare_claude_plugin(
    environment: BaseEnvironment, *, fabric_python: str, config_dir: str
) -> list[tuple[str, str, list[str]]]:
    """Prepare the treatment before Fabric launches Claude with the same config directory and user setting scope."""
    path = PurePosixPath(config_dir)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise ValueError("Fabric native Claude requires an absolute isolated config directory")
    guest_script = f"/tmp/skilleval-native-claude-{uuid4().hex}.py"
    await environment.upload_file(Path(__file__), guest_script)
    result = await environment.exec(shlex.join([fabric_python, "-I", guest_script, str(path)]), timeout_sec=120)
    if result.return_code != 0:
        raise RuntimeError(f"Fabric native Claude plugin setup failed (exit {result.return_code})")
    records = [
        line[len(_NAMES_MARKER) :] for line in (result.stdout or "").splitlines() if line.startswith(_NAMES_MARKER)
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous Claude plugin MCP startup metadata")
    names = json.loads(records[0])
    if not isinstance(names, list) or not all(isinstance(name, str) and name.startswith("plugin:") for name in names):
        raise ValueError("Invalid Claude plugin MCP startup metadata")
    return [
        (name, fabric_python, ["-I", guest_script, "--serve", str(path / _MCP_DIR / f"{i}.json")])
        for i, name in enumerate(names)
    ]


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        declaration = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        argv = declaration["argv"]
        os.execvpe(argv[0], argv, {**os.environ, **declaration["env"]})
    # Use the exact CLI the installed Fabric adapter's Claude SDK runs.
    bundled_cli = Path(distribution("claude-agent-sdk").locate_file("claude_agent_sdk/_bundled/claude"))
    names = _install(Path(sys.argv[1]), Path("/skilleval/native"), bundled_cli)
    sys.stdout.write(_NAMES_MARKER + json.dumps(names) + "\n")
