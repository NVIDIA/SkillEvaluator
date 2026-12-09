# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from skillevaluator.tier3 import plugin_native
from skillevaluator.tier3.harbor import runner
from skillevaluator.tier3.plugin_execution import _claude_trial_init


@pytest.mark.parametrize("agent", ["claude-code", "codex"])
@pytest.mark.parametrize("fabric", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_native_treatment_and_baseline_use_the_requested_launcher(tmp_path, monkeypatch, agent, fabric, native):
    monkeypatch.setenv("SKILLEVALUATOR_FABRIC_LAUNCHER", str(int(fabric)))
    selected = (plugin_native.native_agent_import_path if native else plugin_native.private_agent_import_path)(
        agent, None
    )
    command = runner.build_harbor_run_command(
        agent=agent, job_name="case", dataset_path=tmp_path, env_mode="docker", agent_import_path=selected
    )
    fabric_baseline = {
        "claude-code": "skillevaluator.tier3.harbor.fabric_native_agents:PrivateFabricClaudeCode",
        "codex": "skillevaluator.tier3.harbor.fabric_native_agents:PrivateFabricCodex",
    }
    expected = selected
    if fabric:
        expected = (plugin_native.NATIVE_FABRIC_AGENT_IMPORT_PATHS if native else fabric_baseline)[agent]
    assert command[command.index("--agent") + 1] == expected
    assert (runner.encode_environment_kwarg("fabric_telemetry", "relay") in command) == fabric


def test_fabric_census_uses_the_actual_sdk_startup_and_rejects_ambiguous_results(tmp_path):
    logs = tmp_path / "agent"
    logs.mkdir()
    path = plugin_native.NATIVE_FABRIC_AGENT_IMPORT_PATHS["claude-code"]
    (tmp_path / "config.json").write_text(json.dumps({"agent": {"name": path}}))
    init = {"type": "system", "subtype": "init", "plugins": [{"name": "demo"}]}
    (logs / "claude-code.txt").write_text(json.dumps({**init, "plugins": [{"name": "unrelated"}]}))
    assert _claude_trial_init(plugin_native, logs) is None
    event = {"type": "SystemMessage", "message": {"subtype": "init", "data": init}}
    result = {"output": {"harness": "claude", "events": [event]}}
    token = "1" * 32
    (logs / f"fabric-result-{token}.json").write_text(json.dumps(result))
    assert _claude_trial_init(plugin_native, logs) is None
    (logs / f"fabric-run-{token}.json").write_text(
        json.dumps({"config": {"harness": {"adapter_id": "nvidia.fabric.claude"}}})
    )
    assert _claude_trial_init(plugin_native, logs) == init
    (logs / f"fabric-result-{'2' * 32}.json").write_text(json.dumps(result))
    assert _claude_trial_init(plugin_native, logs) is None


def test_reconnect_does_not_append_native_configuration_twice(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from skillevaluator.tier3.harbor.fabric_codex_plugin import prepare_home

    home = tmp_path / "private-home"
    home.mkdir()
    setup = tmp_path / "setup.sh"
    setup.write_text('echo run >> "$0.runs"\n')
    census = tmp_path / "census.json"
    census.write_text(json.dumps({"agent": "codex", "mode": "native", "setup_errors": ""}))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: prepare_home(home, setup, census), range(2)))
    assert (tmp_path / "setup.sh.runs").read_text() == "run\n"


def test_partial_native_setup_cannot_be_reused_as_success(tmp_path):
    from skillevaluator.tier3.harbor.fabric_codex_plugin import prepare_home

    script = tmp_path / "setup.sh"
    script.write_text("exit 0\n")
    census = tmp_path / "census.json"
    census.write_text(json.dumps({"agent": "codex", "mode": "native", "setup_errors": "failed"}))
    with pytest.raises(RuntimeError, match="successful staging"):
        prepare_home(tmp_path, script, census)
    with pytest.raises(RuntimeError, match="did not complete"):
        prepare_home(tmp_path, script, census)


@pytest.mark.parametrize(
    ("agent", "excluded"),
    [
        ("fabric_native_agents:PrivateFabricCodex", True),
        ("fabric_native_agents:NativeFabricCodex", True),
        ("fabric_agents:SkillEvaluatorFabricCodex", True),
        ("local_agents:SkillEvaluatorCodex", False),
        ("fabric_native_agents:PrivateFabricClaudeCode", False),
    ],
)
def test_fabric_codex_home_is_omitted_only_at_its_trial_path(tmp_path, agent, excluded):
    trial = tmp_path / "trial"
    trial.mkdir()
    path = f"skillevaluator.tier3.harbor.{agent}"
    (trial / "config.json").write_text(json.dumps({"agent": {"name": path}}))
    ignore = runner._trial_codex_private_dirs_ignore(tmp_path)
    suffix = "fabric-artifacts/harbor-codex/.fabric/codex"
    for agent_dir in (trial / "agent", trial / "steps" / "step1" / "agent"):
        assert ignore(str(agent_dir / suffix), ["custom-provider-home", "relay"]) == (
            {"custom-provider-home"} if excluded else set()
        )
    for unrelated in (trial / "agent" / "other" / suffix, trial / "verifier" / suffix):
        assert ignore(str(unrelated), ["custom-provider-home"]) == set()

    (trial / "config.json").write_text("[]")
    assert ignore(str(trial / "agent" / suffix), ["custom-provider-home"]) == set()
