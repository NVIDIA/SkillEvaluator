# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container-only Fabric launchers for the native with-plugin arm."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from skillevaluator.tier3.harbor.fabric_agents import (
    SkillEvaluatorFabricClaudeCode,
    SkillEvaluatorFabricCodex,
    SkillEvaluatorLocalFabricClaudeCode,
    SkillEvaluatorLocalFabricCodex,
)
from skillevaluator.tier3.harbor.local_agents import SetupNetworkErrorAgent

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment
    from nemo_fabric import FabricConfig


class PrivateFabricClaudeCode(SetupNetworkErrorAgent, SkillEvaluatorFabricClaudeCode):
    """Retain plugin evaluation's setup-only retry classification on the baseline."""


class PrivateFabricCodex(SetupNetworkErrorAgent, SkillEvaluatorFabricCodex):
    """Container Codex baseline and wrapper-mode launcher."""


class PrivateLocalFabricClaudeCode(SetupNetworkErrorAgent, SkillEvaluatorLocalFabricClaudeCode):
    """Local Claude wrapper-mode launcher."""


class PrivateLocalFabricCodex(SetupNetworkErrorAgent, SkillEvaluatorLocalFabricCodex):
    """Local Codex wrapper-mode launcher."""


class NativeFabricClaudeCode(PrivateFabricClaudeCode):
    _treatment: Literal["plugin", "loose", "members"] = "plugin"

    async def _prepare_bridge_client(self, environment: BaseEnvironment) -> None:
        from skillevaluator.tier3.harbor.fabric_claude_plugin import prepare_claude_plugin

        await super()._prepare_bridge_client(environment)
        config_dir = f"/tmp/skilleval-claude-{uuid4().hex}"
        self._plugin_mcp = await prepare_claude_plugin(
            environment, fabric_python=self._runner_python, config_dir=config_dir, treatment=self._treatment
        )
        self.options.fabric_harness_settings = {
            **(self.options.fabric_harness_settings or {}),
            "setting_sources": ["user"],
        }
        env = {"CLAUDE_CONFIG_DIR": config_dir}
        if self._treatment == "loose":
            from skillevaluator.tier3.loose_parts import loose_parts_launch_env

            env.update(loose_parts_launch_env())
        self._fabric_env.update(env)
        self._extra_env.update(env)

    def _build_config(self) -> FabricConfig:
        from skillevaluator.tier3.harbor.fabric_claude_plugin import add_claude_plugin_mcp

        return add_claude_plugin_mcp(super()._build_config(), getattr(self, "_plugin_mcp", ()))


class LoosePartsFabricClaudeCode(NativeFabricClaudeCode):
    """Load bare user skills, hooks and MCP without registering the target plugin."""

    _treatment = "loose"


class MemberSkillsFabricClaudeCode(NativeFabricClaudeCode):
    """Expose only the emitted member skills in a new Claude user profile."""

    _treatment = "members"


class NativeFabricCodex(PrivateFabricCodex):
    async def _prepare_bridge_client(self, environment: BaseEnvironment) -> None:
        await super()._prepare_bridge_client(environment)
        # Fabric 0.5 creates CODEX_HOME immediately before starting the SDK's
        # app-server. Run native setup in that process environment, then exec
        # the SDK's own pinned binary with the original arguments and stdio.
        directory = f"/tmp/skilleval-codex-{uuid4().hex}"
        launcher = f"{directory}/codex"
        guest_script = f"{directory}/setup-and-exec.py"
        script = f'#!/bin/sh\nexec {shlex.quote(self._runner_python)} -I {guest_script} "$@"\n'
        command = (
            f"umask 077 && mkdir {directory} && printf '%s' {shlex.quote(script)} > {launcher} && chmod 700 {launcher}"
        )
        result = await environment.exec(command)
        self._ensure_success("Could not install the native Codex plugin launcher", result)
        await environment.upload_file(Path(__file__).with_name("fabric_codex_plugin.py"), guest_script)
        # This is the pinned adapter's binary-override option. It is local to
        # this Fabric runner; ordinary skill and baseline runs use the SDK default.
        self._extra_env["FABRIC_TEST_CODEX_BIN"] = launcher
