# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select and recognize opt-in Fabric trial routes without importing the optional adapter."""

import os

FABRIC_LAUNCHER_ENV = "SKILLEVALUATOR_FABRIC_LAUNCHER"
FABRIC_AGENT_IMPORT_PATHS = {
    "claude-code": "skillevaluator.tier3.harbor.fabric_agents:SkillEvaluatorFabricClaudeCode",
    "codex": "skillevaluator.tier3.harbor.fabric_agents:SkillEvaluatorFabricCodex",
}


def fabric_launcher_enabled() -> bool:
    return os.environ.get(FABRIC_LAUNCHER_ENV, "").strip().lower() in {"1", "true", "yes"}


def is_container_fabric_codex_trial(config: object) -> bool:
    """Identify POC container launchers that place a custom Codex home under Fabric artifacts."""
    from skillevaluator.tier3.plugin_native import NATIVE_FABRIC_AGENT_IMPORT_PATHS

    agent = config.get("agent") if isinstance(config, dict) else None
    if not isinstance(agent, dict):
        return False
    paths = (
        FABRIC_AGENT_IMPORT_PATHS["codex"],
        NATIVE_FABRIC_AGENT_IMPORT_PATHS["codex"],
        "skillevaluator.tier3.harbor.fabric_native_agents:PrivateFabricCodex",
    )
    return agent.get("name") in paths or agent.get("import_path") in paths
