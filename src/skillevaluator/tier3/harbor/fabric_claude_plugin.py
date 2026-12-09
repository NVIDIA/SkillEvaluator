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
from typing import TYPE_CHECKING, Literal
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
    return _stage_servers(config_dir, plugin / ".mcp.json", plugin_name=name, root=install_path)


def _stage_servers(
    config_dir: Path, source: Path, *, plugin_name: str | None, root: str, plugin_data: str | None = None
) -> list[str]:
    if not source.exists():
        return []
    servers = json.loads(source.read_text(encoding="utf-8"))["mcpServers"]
    names = []
    for server, entry in servers.items():
        if entry.get("type", "stdio") != "stdio":
            continue  # A remote server remains absent from this POC's strict config.
        if not isinstance(server, str) or not server or not isinstance(entry.get("command"), str):
            raise ValueError("Invalid staged Claude stdio MCP declaration")
        if plugin_name is not None and (
            not root or not Path(root).resolve(strict=True).is_relative_to(config_dir.resolve(strict=True))
        ):
            raise ValueError("Claude plugin installation is outside the trial settings directory")

        def expand(value: str) -> str:
            # Forward only the staged literal or Claude's bundle root. Other
            # environment references require an explicit credential contract.
            if not isinstance(value, str) or "${" in value.replace(_PLUGIN_ROOT, ""):
                raise ValueError("Unsupported environment reference in staged Claude stdio MCP server")
            return value.replace(_PLUGIN_ROOT, root)

        args = entry.get("args", [])
        env = entry.get("env", {})
        if not isinstance(args, list) or not isinstance(env, dict) or (set(entry) - {"type", "command", "args", "env"}):
            raise ValueError("Unsupported staged Claude stdio MCP declaration")
        root_env = {"CLAUDE_PLUGIN_ROOT": root}
        if plugin_data is not None:
            root_env["CLAUDE_PLUGIN_DATA"] = plugin_data
        declaration = {
            "argv": [expand(entry["command"]), *(expand(arg) for arg in args)],
            "env": {**root_env, **{key: expand(value) for key, value in env.items()}},
        }
        directory = config_dir / _MCP_DIR
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / f"{len(names)}.json").open("x", encoding="utf-8") as handle:
            json.dump(declaration, handle)
        names.append(f"plugin:{plugin_name}:{server}" if plugin_name is not None else server)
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


def _prepare_control(
    config_dir: Path,
    member_skills: Path,
    loose: Path | None = None,
    *,
    plugin_data: str | None = None,
    census: Path = Path("/logs/agent/skilleval-load-census.json"),
) -> list[str]:
    # Member skills are the evaluator's emitted Docker COPY, shared by both
    # ablation arms. Never reuse the user's settings, marketplace, or hooks.
    config_dir.mkdir(mode=0o700)
    if member_skills.is_symlink() or not member_skills.is_dir():
        raise ValueError("The emitted Claude member-skills directory is missing or unsafe")
    # SkillEvaluator emits a link-free member tree. Keep links opaque while
    # copying, and reject unexpected ones before giving this profile to Claude.
    projected = config_dir / "skills"
    shutil.copytree(member_skills, projected, symlinks=True)
    if any(item.is_symlink() for item in projected.rglob("*")):
        raise ValueError("The emitted Claude member-skills tree contains a link")
    if loose is None:
        return []
    root = loose / "root"
    if census.is_symlink() or census.exists():
        raise ValueError("Refusing to reuse an existing Claude loose-parts census")
    if plugin_data is None:
        raise ValueError("Missing Claude loose-parts data directory")
    env = {
        **os.environ,
        "CLAUDE_CONFIG_DIR": str(config_dir),
        "CLAUDE_PLUGIN_ROOT": str(root),
        "CLAUDE_PLUGIN_DATA": plugin_data,
    }
    subprocess.run(
        ["/bin/sh", str(loose.parents[1] / "setup.sh")], cwd=config_dir, env=env, check=True, stdout=sys.stderr
    )
    # The evaluator's generated setup script exits zero and records staging
    # failures in this file. A missing or stale census cannot authorize a run.
    if census.is_symlink() or not census.is_file():
        raise ValueError("Missing Claude loose-parts setup census")
    with census.open("rb") as handle:
        raw = handle.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Claude loose-parts census exceeded its size limit")
    report = json.loads(raw)
    if not isinstance(report, dict) or (report.get("agent"), report.get("mode"), report.get("setup_errors")) != (
        "claude-code",
        "native",
        "",
    ):
        raise ValueError("Claude loose-parts census did not confirm successful staging")
    source = loose / "mcp.json"
    if source.is_symlink() or not source.is_file():
        raise ValueError("Missing staged Claude loose-parts MCP configuration")
    return _stage_servers(config_dir, source, plugin_name=None, root=str(root), plugin_data=plugin_data)


async def prepare_claude_plugin(
    environment: BaseEnvironment,
    *,
    fabric_python: str,
    config_dir: str,
    treatment: Literal["plugin", "loose", "members"] = "plugin",
) -> list[tuple[str, str, list[str]]]:
    """Prepare one treatment for Fabric's Claude SDK with an isolated user setting source."""
    path = PurePosixPath(config_dir)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise ValueError("Fabric native Claude requires an absolute isolated config directory")
    guest_script = f"/tmp/skilleval-native-claude-{uuid4().hex}.py"
    await environment.upload_file(Path(__file__), guest_script)
    args = [fabric_python, "-I", guest_script, str(path)]
    if treatment in {"loose", "members"}:
        args.append(treatment)
        if treatment == "loose":
            from skillevaluator.tier3.loose_parts import LOOSE_DATA

            args.append(LOOSE_DATA)
    elif treatment != "plugin":
        raise ValueError("Unrecognized Claude plugin treatment")
    result = await environment.exec(shlex.join(args), timeout_sec=120)
    if result.return_code != 0:
        raise RuntimeError(f"Fabric native Claude plugin setup failed (exit {result.return_code})")
    records = [
        line[len(_NAMES_MARKER) :] for line in (result.stdout or "").splitlines() if line.startswith(_NAMES_MARKER)
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous Claude plugin MCP startup metadata")
    names = json.loads(records[0])
    if (
        not isinstance(names, list)
        or not all(
            isinstance(name, str) and name and name.startswith("plugin:") == (treatment == "plugin") for name in names
        )
        or (treatment == "members" and names)
    ):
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
    config = Path(sys.argv[1])
    if sys.argv[2:] == ["members"]:
        names = _prepare_control(config, Path("/workspace/skills"))
    elif len(sys.argv) == 4 and sys.argv[2] == "loose":
        names = _prepare_control(
            config, Path("/workspace/skills"), Path("/skilleval/native/claude-code/loose"), plugin_data=sys.argv[3]
        )
    elif len(sys.argv) == 2:
        # Use the exact CLI the installed Fabric adapter's Claude SDK runs.
        bundled_cli = Path(distribution("claude-agent-sdk").locate_file("claude_agent_sdk/_bundled/claude"))
        names = _install(config, Path("/skilleval/native"), bundled_cli)
    else:
        raise SystemExit("Unrecognized Claude plugin treatment")
    sys.stdout.write(_NAMES_MARKER + json.dumps(names) + "\n")
