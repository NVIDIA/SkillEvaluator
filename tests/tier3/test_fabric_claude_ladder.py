# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import builtins
import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from skillevaluator.tier3 import plugin_native
from skillevaluator.tier3.harbor import fabric_claude_plugin, runner
from skillevaluator.tier3.loose_parts import loose_parts_agent_import_path, loose_parts_load_evidence
from skillevaluator.tier3.plugin_comparisons import ComparisonRuntime


def test_guest_fabric_package_matches_the_host_schema(monkeypatch):
    from skillevaluator.tier3.harbor import fabric_agents

    monkeypatch.delenv("SKILLEVALUATOR_FABRIC_TELEMETRY", raising=False)
    monkeypatch.setattr(fabric_agents, "version", lambda package: {"nemo-fabric": "0.7.1"}[package])
    assert fabric_agents.fabric_agent_kwargs("claude-code")["fabric_package"] == "nemo-fabric[claude,relay]==0.7.1"

    def missing(package):
        raise fabric_agents.PackageNotFoundError(package)

    monkeypatch.setattr(fabric_agents, "version", missing)
    assert fabric_agents.fabric_agent_kwargs("claude-code")["fabric_package"] == "nemo-fabric[claude,relay]==0.5.0"


def test_guest_loose_and_member_controls_keep_their_separate_load_contracts(tmp_path):
    members = tmp_path / "skills"
    skill = members / "fixture" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("member skill")
    native = tmp_path / "native"
    loose = native / "claude-code" / "loose"
    root = loose / "root"
    root.mkdir(parents=True)
    (loose / "settings.json").write_text('{"hooks": {"SessionStart": []}}')
    census = tmp_path / "census.json"
    staged = json.dumps({"agent": "claude-code", "mode": "native", "setup_errors": ""})
    (native / "setup.sh").write_text(
        f'printf "%s" {shlex.quote(staged)} > {shlex.quote(str(census))}\n'
        'test -f "$CLAUDE_CONFIG_DIR/skills/fixture/SKILL.md" || exit 1\n'
        'cp "$CLAUDE_PLUGIN_ROOT/../settings.json" "$CLAUDE_CONFIG_DIR/settings.json"\n'
    )
    (loose / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "arithmetic": {
                        "command": sys.executable,
                        "args": ["-c", "import os; print(os.getenv('CLAUDE_PLUGIN_DATA'))"],
                    },
                    "remote": {"type": "http", "url": "https://unused.invalid"},
                }
            }
        )
    )
    # A target marketplace in the sandbox is outside both controls' inputs.
    (native / "claude-code" / "plugin").mkdir()
    for arm in ("members", "loose"):
        settings = tmp_path / arm
        names = fabric_claude_plugin._prepare_control(
            settings, members, loose if arm == "loose" else None, plugin_data=str(tmp_path / "data"), census=census
        )
        assert (settings / "skills" / "fixture" / "SKILL.md").read_text() == "member skill"
        assert not (settings / "skilleval-marketplace").exists()
        if arm == "members":
            assert names == []
            assert not (settings / "settings.json").exists()
            assert not (settings / "skilleval-native-mcp").exists()
        else:
            assert names == ["arithmetic"]
            assert (settings / "settings.json").read_text() == (loose / "settings.json").read_text()
            config = settings / "skilleval-native-mcp" / "0.json"
            result = subprocess.run(
                [sys.executable, "-I", fabric_claude_plugin.__file__, "--serve", config],
                capture_output=True,
                text=True,
                check=True,
            )
            assert result.stdout.strip() == str(tmp_path / "data")
        with pytest.raises(FileExistsError):
            fabric_claude_plugin._prepare_control(settings, members)
    with pytest.raises(ValueError, match="existing"):
        fabric_claude_plugin._prepare_control(tmp_path / "stale", members, loose, plugin_data="data", census=census)
    census.unlink()
    (native / "setup.sh").write_text("exit 0")
    with pytest.raises(ValueError, match=r"Missing.*census"):
        fabric_claude_plugin._prepare_control(tmp_path / "missing", members, loose, plugin_data="data", census=census)
    invalid = json.dumps({"agent": "claude-code", "mode": "native", "setup_errors": "failed"})
    (native / "setup.sh").write_text(f'printf "%s" {shlex.quote(invalid)} > {shlex.quote(str(census))}\n')
    with pytest.raises(ValueError, match="successful staging"):
        fabric_claude_plugin._prepare_control(tmp_path / "partial", members, loose, plugin_data="data", census=census)


def test_control_rejects_missing_or_linked_skills(tmp_path):
    members = tmp_path / "dangling"
    with pytest.raises(ValueError, match="member-skills"):
        fabric_claude_plugin._prepare_control(tmp_path / "one", members)
    members.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="member-skills"):
        fabric_claude_plugin._prepare_control(tmp_path / "two", members)
    emitted = tmp_path / "emitted"
    emitted.mkdir()
    (emitted / "nested").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="contains a link"):
        fabric_claude_plugin._prepare_control(tmp_path / "three", emitted)


@pytest.mark.parametrize("fabric", [False, True])
def test_harbor_routes_only_requested_claude_comparison_arms(tmp_path, monkeypatch, fabric):
    monkeypatch.setenv("SKILLEVALUATOR_FABRIC_LAUNCHER", str(int(fabric)))
    classic_loose = loose_parts_agent_import_path("claude-code", None)
    expected = plugin_native.FABRIC_CLAUDE_COMPARISON_PATHS["loose_parts"] if fabric else classic_loose
    build = lambda **kwargs: runner.build_harbor_run_command(  # noqa: E731
        agent="claude-code",
        job_name="fixture",
        dataset_path=tmp_path,
        **kwargs,
    )
    command = build(env_mode="docker", agent_import_path=classic_loose)
    assert command[command.index("--agent") + 1] == expected
    if fabric:
        with pytest.raises(plugin_native.PluginLoadError, match="task container"):
            build(env_mode="local", agent_import_path=classic_loose)
    ordinary = build(env_mode="docker")
    assert ordinary[ordinary.index("--agent") + 1] not in plugin_native.FABRIC_CLAUDE_COMPARISON_PATHS.values()


@pytest.mark.parametrize("arm", ["sum_of_parts", "loose_parts"])
def test_target_registration_invalidates_ablation_but_relay_is_allowed(arm):
    loose = SimpleNamespace(source=SimpleNamespace(plugin_name="release-kit"), _placements=lambda _arm: [])
    init = {"plugins": [{"name": "nemo-fabric-relay"}]}
    assert loose_parts_load_evidence([init], None, loose, arm=arm) == {}
    init["plugins"].append({"name": "release-kit"})
    failed = loose_parts_load_evidence([init], None, loose, arm=arm)["arm_isolation"]
    assert failed["loaded"] is False and "release-kit" in failed["evidence"]


def test_cache_reads_the_harness_owned_result_per_arm(tmp_path):
    agent = "claude-code"
    paths = {
        **plugin_native.FABRIC_CLAUDE_COMPARISON_PATHS,
        "without_skill": "skillevaluator.tier3.harbor.fabric_native_agents:PrivateFabricClaudeCode",
    }
    jobs = {}
    roots = {}
    for arm, adapter in paths.items():
        job = tmp_path / arm
        root = job / "trial"
        logs = root / "agent"
        logs.mkdir(parents=True)
        jobs[arm], roots[arm] = job, root
        init = {"type": "system", "subtype": "init", "plugins": [{"name": "nemo-fabric-relay"}], "skills": [arm]}
        (root / "config.json").write_text(json.dumps({"agent": {"import_path": adapter}}))
        (logs / "claude-code.txt").write_text(json.dumps({**init, "skills": ["stale"]}))
        event = {"type": "SystemMessage", "message": {"subtype": "init", "data": init}}
        token = "a" * 32
        (logs / f"fabric-run-{token}.json").write_text(
            json.dumps({"config": {"harness": {"adapter_id": "nvidia.fabric.claude"}}})
        )
        (logs / f"fabric-result-{token}.json").write_text(
            json.dumps({"output": {"harness": "claude", "events": [event]}})
        )
    cache = {}
    runtime = SimpleNamespace(
        agents=[agent],
        native=SimpleNamespace(trial_init_events=cache),
        jobs={agent: jobs},
        loose_plan=SimpleNamespace(arm_for=lambda _agent: True),
    )
    ComparisonRuntime._cache_init_events(runtime)
    assert {arm: cache[root]["skills"] for arm, root in roots.items()} == {arm: [arm] for arm in paths}
    unverified = roots["loose_parts"]
    (unverified / "config.json").unlink()
    cache.clear()
    ComparisonRuntime._cache_init_events(runtime)
    assert cache[unverified] is None
    (unverified / "config.json").write_text(
        json.dumps(
            {
                "agent": {
                    "name": "claude-code",
                    "import_path": paths["loose_parts"],
                }
            }
        )
    )
    cache.clear()
    ComparisonRuntime._cache_init_events(runtime)
    assert cache[unverified] is None
    for root in roots.values():
        (root / "config.json").write_text(json.dumps({"agent": {"name": loose_parts_agent_import_path(agent, None)}}))
    cache.clear()
    ComparisonRuntime._cache_init_events(runtime)
    assert all(init["skills"] == ["stale"] for init in cache.values())


def test_fabric_disabled_does_not_import_its_optional_harbor_adapter(tmp_path, monkeypatch):
    original_import = builtins.__import__

    def check_import(name, module_globals=None, module_locals=None, fromlist=(), level=0):
        if name in {"harbor.agents.installed.fabric", "skillevaluator.tier3.harbor.fabric_agents"} or (
            name == "skillevaluator.tier3.harbor" and "fabric_agents" in (fromlist or ())
        ):
            pytest.fail(f"Ordinary evaluation imported the Fabric adapter: {name}")
        return original_import(name, module_globals, module_locals, fromlist, level)

    monkeypatch.delenv("SKILLEVALUATOR_FABRIC_LAUNCHER", raising=False)
    monkeypatch.setattr(builtins, "__import__", check_import)
    for agent in ("claude-code", "codex"):
        command = runner.build_harbor_run_command(
            agent=agent, env_mode="docker", dataset_path=tmp_path, job_name="skill"
        )
        assert "fabric" not in command[command.index("--agent") + 1].lower()
