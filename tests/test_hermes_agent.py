# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hermes compatibility at the public routing and Harbor artifact boundaries."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("harbor")
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.agent.context import AgentContext
from harbor.models.task.task import Task
from harbor.models.trial.config import (
    AgentConfig as HarborAgentConfig,
)
from harbor.models.trial.config import (
    TaskConfig as HarborTaskConfig,
)
from harbor.models.trial.config import (
    TrialConfig,
    VerifierConfig,
)
from harbor.tasks.client import TaskDownloadResult
from harbor.trial.single_step import SingleStepTrial
from harbor.trial.trial import Trial

from skillevaluator.provider_config import ProviderConfig
from skillevaluator.tier3.commands import validate_agents
from skillevaluator.tier3.eval_core.atif_helpers import (
    _collect_file_change_evidence,
    build_metric_evidence_bundles,
    extract_tool_calls_as_dicts,
)
from skillevaluator.tier3.eval_core.checks import (
    check_activation,
    check_error_recovery,
    check_script_execution,
    check_security,
    check_tool_efficiency,
)
from skillevaluator.tier3.eval_core.declarative_checks import evaluate_declarative_checks
from skillevaluator.tier3.harbor import DOCKER_AGENT_IMPORT_PATHS, HARBOR_AGENTS_EXPERIMENTAL
from skillevaluator.tier3.harbor.adapter import generate_harbor_tasks
from skillevaluator.tier3.harbor.collector import AGENT_LOG_ARTIFACTS, _agent_log_runtime_failure_reason
from skillevaluator.tier3.harbor.hermes_agent import HERMES_COMMIT, HERMES_VERSION, SkillEvaluatorHermes
from skillevaluator.tier3.harbor.runner import (
    _agent_import_path,
    _harbor_agent_kwargs,
    _model_for_agent,
    _resolve_agent_runtime_plan,
    _validate_agent_provider_credentials,
    build_harbor_run_command,
)


def _provider(name="nv_build"):
    return ProviderConfig(
        provider=name,
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        api_key="selected-provider-key",
        base_url="https://integrate.api.nvidia.com/v1",
        litellm_model="openai/nvidia/nemotron-3.5-super-vl-120b-a12b",
    )


def _agent(tmp_path):
    return SkillEvaluatorHermes(logs_dir=tmp_path, model_name=_provider().model)


def _session(*, tool="skill_view", arguments=None, observation=None):
    return json.dumps(
        {
            "id": "native-session-id",
            "messages": [
                {"role": "user", "content": "Look up cobalt"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "function": {
                                "name": tool,
                                "arguments": json.dumps(arguments or {"name": "lookup-code"}),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "content": json.dumps(observation or {"success": True, "content": "# Instructions"}),
                },
                {"role": "assistant", "content": "ZX-731"},
            ],
        }
    )


def test_public_registration_and_pinned_docker_command(tmp_path):
    assert validate_agents(["hermes"]) == []
    assert "hermes" in HARBOR_AGENTS_EXPERIMENTAL
    assert _harbor_agent_kwargs("hermes", _provider().model, "docker") == {"version": HERMES_VERSION}
    assert _agent_import_path(_provider(), "hermes", "docker") == DOCKER_AGENT_IMPORT_PATHS["hermes"]
    command = build_harbor_run_command(
        dataset_path=tmp_path, agent="hermes", job_name="test", env_mode="docker", model=_provider().model
    )
    assert command[command.index("--agent") + 1] == DOCKER_AGENT_IMPORT_PATHS["hermes"]
    assert f'version="{HERMES_VERSION}"' in command


@pytest.mark.parametrize("provider", ["openai", "anthropic", "openai-compatible", "bedrock"])
def test_unverified_providers_rejected(provider):
    errors = _validate_agent_provider_credentials(_provider(provider), ["hermes"], {"NVIDIA_API_KEY": "key"})
    assert "only NVIDIA Build" in errors[0]


@pytest.mark.parametrize("mode", ["local", "kata", "gke", "daytona", "mosaic"])
def test_unverified_environments_rejected(mode):
    errors = _validate_agent_provider_credentials(_provider(), ["hermes"], {"NVIDIA_API_KEY": "key"}, env_mode=mode)
    assert "--env-mode docker" in errors[0]


@pytest.mark.parametrize("model", ["nemotron", "openrouter/nvidia/model", "/model", "publisher/"])
def test_invalid_model_rejected(model):
    errors = _validate_agent_provider_credentials(
        _provider(), ["hermes"], {"NVIDIA_API_KEY": "key"}, agent_models={"hermes": model}
    )
    assert "publisher/model" in errors[0]


def test_missing_credential_does_not_fall_back_to_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "unrelated-key")
    assert "NVIDIA_API_KEY" in _validate_agent_provider_credentials(_provider(), ["hermes"], {})[0]


@pytest.mark.parametrize("model", ["nvidia/nemotron-3.5-super-vl-120b-a12b", "moonshotai/kimi-k2.6"])
def test_harbor_preflight_accepts_only_selected_build_credential(monkeypatch, model):
    from harbor.agents.factory import AgentFactory

    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = HarborAgentConfig(import_path=DOCKER_AGENT_IMPORT_PATHS["hermes"], model_name=model)
    monkeypatch.setenv("NVIDIA_API_KEY", "selected-build-key")
    AgentFactory.run_preflight(config)
    monkeypatch.delenv("NVIDIA_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unrelated-openrouter-key")
    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        AgentFactory.run_preflight(config)


def test_model_precedence_and_credential_isolation(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "unrelated-key")
    monkeypatch.setenv("OPENAI_API_KEY", "another-key")
    for cli, config, expected, source in (
        (None, {}, _provider().model, "public provider default"),
        (None, {"hermes": {"model": "publisher/configured"}}, "publisher/configured", "evals/config.yml"),
        ("publisher/override", {"hermes": {"model": "ignored"}}, "publisher/override", "CLI"),
    ):
        assert _model_for_agent("hermes", cli_model=cli, config_agents=config, provider=_provider()) == (
            expected,
            source,
        )
    plans = _resolve_agent_runtime_plan(
        provider=_provider(),
        agents=["hermes"],
        models={"hermes": _provider().model},
        configured_runtime_env={},
        env_mode="docker",
    )
    plan = plans["hermes"]
    assert dict(plan.staged_env) == {"NVIDIA_API_KEY": "${NVIDIA_API_KEY}"}
    assert plan.subprocess_env["NVIDIA_API_KEY"] == "selected-provider-key"
    assert "OPENROUTER_API_KEY" not in plan.subprocess_env
    assert "OPENAI_API_KEY" not in plan.subprocess_env


def test_install_pins_script_checkout_and_disables_bundled_skills(tmp_path):
    agent = _agent(tmp_path)
    agent.ensure_system_dependencies = AsyncMock()
    agent.exec_as_agent = AsyncMock()
    asyncio.run(agent.install(SimpleNamespace()))
    command = agent.exec_as_agent.call_args.kwargs["command"]
    assert f"/{HERMES_COMMIT}/scripts/install.sh" in command
    assert f"--branch {HERMES_VERSION} --commit {HERMES_COMMIT}" in command
    assert "--no-skills" in command
    assert "main/" not in command
    assert "hermes --version" in command
    assert "hermes --version" in agent.get_version_command()
    assert agent.version() == HERMES_VERSION


@pytest.mark.parametrize(
    "failure",
    [
        None,
        NonZeroAgentExitCodeError("provider failed"),
        TimeoutError("timed out"),
        asyncio.CancelledError("cancelled"),
    ],
)
def test_native_invocation_exports_session_even_on_failure(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("NVIDIA_API_KEY", "selected-provider-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unrelated-key")
    agent = _agent(tmp_path)
    calls = []

    async def execute(_environment, **kwargs):
        calls.append(kwargs)
        if "hermes --yolo chat" in kwargs["command"] and failure:
            raise failure
        return SimpleNamespace(stdout=_session(), return_code=0)

    agent.exec_as_agent = execute
    if failure:
        with pytest.raises(type(failure), match=str(failure)):
            asyncio.run(agent.run("untrusted ' prompt\nEOF", SimpleNamespace(), AgentContext()))
    else:
        asyncio.run(agent.run("untrusted ' prompt\nEOF", SimpleNamespace(), AgentContext()))
    launch = next(call for call in calls if "hermes --yolo chat" in call["command"])
    assert "--provider nvidia --model nvidia/nemotron-3.5-super-vl-120b-a12b" in launch["command"]
    assert set(launch["env"]) == {
        "HERMES_HOME",
        "TERMINAL_ENV",
        "HERMES_BUNDLED_SKILLS",
        "NVIDIA_API_KEY",
        "HARBOR_INSTRUCTION",
    }
    assert launch["env"]["HERMES_BUNDLED_SKILLS"] == "/tmp/hermes/empty-bundled-skills"
    assert any("mkdir -p /tmp/hermes/empty-bundled-skills" in call["command"] for call in calls)
    assert "selected-provider-key" not in launch["command"]
    assert "untrusted" not in launch["command"]
    assert "sessions export" in calls[-1]["command"]
    assert "NVIDIA_API_KEY" not in calls[-1]["env"]
    assert agent._native_session_id == "native-session-id"
    assert any("cp -r /workspace/skills/" in call["command"] for call in calls)


@pytest.mark.parametrize(
    ("tool", "observation", "arguments", "activated"),
    [
        ("skill_view", {"success": True, "content": "# Instructions"}, {"name": "lookup-code"}, True),
        ("skill_view", {"success": False, "error": "not found"}, {"name": "lookup-code"}, False),
        (
            "skill_view",
            {"success": True, "content": "reference"},
            {"name": "lookup-code", "file_path": "references/help.md"},
            False,
        ),
        ("skill_view", {"success": True, "content": "other"}, {"name": "another-skill"}, False),
        (
            "read_file",
            {"error": "File not found: /tmp/hermes/skills/lookup-code/SKILL.md"},
            {"path": "/tmp/hermes/skills/lookup-code/SKILL.md"},
            False,
        ),
        (
            "read_file",
            {"success": False},
            {"path": "/tmp/hermes/skills/lookup-code/SKILL.md"},
            False,
        ),
        (
            "read_file",
            "The skill manifest contents",
            {"path": "/tmp/hermes/skills/lookup-code/SKILL.md"},
            True,
        ),
    ],
)
def test_atif_skill_activation_requires_successful_target_manifest(tmp_path, tool, observation, arguments, activated):
    trajectory = _agent(tmp_path)._convert_hermes_session_to_atif(
        _session(tool=tool, observation=observation, arguments=arguments), "session"
    )
    calls = extract_tool_calls_as_dicts(trajectory.to_json_dict())
    assert check_activation(calls, "lookup-code")["passed"] is activated
    assert calls[0]["observation"]


def test_verifier_scores_raw_hermes_calls_like_the_harbor_export(tmp_path):
    agent = _agent(tmp_path)
    for tool, arguments, payload in [
        ("skill_view", {"name": "lookup-code"}, {"success": True, "content": "# Instructions"}),
        ("read_file", {"path": "/tmp/hermes/skills/lookup-code/SKILL.md"}, {"success": False}),
        ("terminal", {"command": "echo cobalt > answer.txt"}, {"output": "", "exit_code": 0, "error": None}),
        ("terminal", {"command": "cat /skills/lookup-code/SKILL.md"}, {"output": "", "exit_code": 1}),
    ]:
        session = _session(tool=tool, arguments=arguments, observation=payload)
        raw = super(type(agent), agent)._convert_hermes_session_to_atif(session, "session").to_json_dict()
        raw["agent"]["name"] = "external-runner"
        exported = agent._convert_hermes_session_to_atif(session, "session").to_json_dict()
        calls = extract_tool_calls_as_dicts(raw)
        assert calls == extract_tool_calls_as_dicts(exported)
        assert check_activation(calls, "lookup-code")["passed"] is (tool == "skill_view")
        if "echo" in arguments.get("command", ""):
            assert _collect_file_change_evidence(raw) == _collect_file_change_evidence(exported) != []


@pytest.mark.parametrize("exported", [False, True], ids=["raw", "exported"])
@pytest.mark.parametrize(
    ("requested", "resolved", "manifest", "activated"),
    [
        ("category/lookup-code", "lookup-code", "category/lookup-code/SKILL.md", True),
        ("category/lookup-code", "decoy", "category/lookup-code/SKILL.md", False),
        ("category/lookup-code", "lookup-code", "other/lookup-code/SKILL.md", False),
        ("category/lookup-code", "lookup-code", None, False),
        ("Lookup-Code", "lookup-code", None, False),
        ("Lookup-Code", "lookup-code", "Lookup-Code/SKILL.md", True),
        ("Lookup-Code", "lookup-code", "lookup-code/SKILL.md", False),
        ("Lookup-Code", "decoy", "Lookup-Code/SKILL.md", False),
        ("../lookup-code", "lookup-code", "../lookup-code/SKILL.md", False),
        ("lookup-code", "lookup-code", "category/lookup-code/SKILL.md", True),
        ("lookup-code", "lookup-code", "lookup-code.md", False),
        ("lookup-code", "lookup-code", "../lookup-code/SKILL.md", False),
        ("lookup-code", "lookup-code", "other/SKILL.md", False),
        ("lookup-code", "lookup-code", "Lookup-Code/SKILL.md", True),
        ("lookup-code", "lookup-code", "loo\u212aup-code/SKILL.md", False),
    ],
    ids=[
        "categorized",
        "decoy",
        "wrong-category",
        "no-path",
        "case-only",
        "case-with-path",
        "wrong-case-path",
        "wrong-name",
        "traversal",
        "bare-categorized",
        "legacy-file",
        "returned-traversal",
        "wrong-directory",
        "frontmatter-lookup",
        "non-ascii-lookalike",
    ],
)
def test_hermes_manifest_identity(tmp_path, exported, requested, resolved, manifest, activated):
    """Pinned Hermes returns a relative manifest path and the resolved skill name."""
    agent = _agent(tmp_path)
    exporter = agent if exported else super(SkillEvaluatorHermes, agent)
    payload = {"success": True, "name": resolved, "content": "# Instructions"}
    if manifest is not None:
        payload["path"] = manifest
    session = _session(arguments={"name": requested}, observation=payload)
    trajectory = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
    recorded = next(call for step in trajectory["steps"] for call in step.get("tool_calls", []))
    assert recorded["function_name"] == ("read" if exported and activated else "skill_view")
    calls = extract_tool_calls_as_dicts(trajectory)
    assert check_activation(calls, "lookup-code")["score"] == (1.0 if activated else 0.0)
    if activated:
        assert calls[0]["action_input"] == {"path": f"/tmp/hermes/skills/{manifest}"}


@pytest.mark.parametrize(
    "metadata, activated",
    [({}, True), ({"file": "references/help.md"}, False), ({"path": None}, False), ({"content": " \t\n"}, False)],
)
def test_hermes_manifest_result_metadata(tmp_path, metadata, activated):
    session = _session(observation={"success": True, "name": "lookup-code", "content": "instructions", **metadata})
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
        assert check_activation(extract_tool_calls_as_dicts(traj), "lookup-code")["passed"] is activated


@pytest.mark.parametrize("failure", ["missing", "not-regular", None])
@pytest.mark.parametrize("home", ["/home/runner", "~"])
def test_hermes_manifest_read_external_home(tmp_path, failure, home):
    path = f"{home}/.hermes/skills/calculator/SKILL.md"
    resolved = "/home/runner/.hermes/skills/calculator/SKILL.md"
    if failure == "missing":
        result = {"error": f"File not found: {resolved}"}
    elif failure == "not-regular":
        result = {
            "error": f"Cannot read '{resolved}': not a regular file (directory, FIFO, socket, or device). "
            "Reading it could block indefinitely."
        }
    else:
        result = {"content": "instructions"}
    session = _session(tool="read_file", arguments={"path": path}, observation=result)
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
        assert check_activation(extract_tool_calls_as_dicts(traj), "calculator")["score"] == (0.0 if failure else 1.0)
        bundle = build_metric_evidence_bundles(traj, "Inspect the manifest", expected_behavior=["Read `SKILL.md`"])[
            "behavior_check"
        ]
        assert bundle["omitted"]["expected_behaviors_verified"] is (not failure)


@pytest.mark.parametrize(
    "requested, manifest, score",
    [
        ("./calculator", "calculator/SKILL.md", 1.0),
        ("./calculator", None, 1.0),
        ("./calculator", "other/calculator/SKILL.md", 0.0),
        ("./../calculator", "calculator/SKILL.md", 0.0),
    ],
)
def test_hermes_relative_manifest_lookup(tmp_path, requested, manifest, score):
    arguments = {"name": requested}
    result = {"success": True, "name": "calculator", "content": "# Calculator"}
    if manifest is None:
        arguments["file_path"] = "SKILL.md"
        result.update(name=requested, file="SKILL.md")
    else:
        result["path"] = manifest
    session = _session(arguments=arguments, observation=result)
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
        assert check_activation(extract_tool_calls_as_dicts(traj), "calculator")["score"] == score


@pytest.mark.parametrize(
    "output, error, score", [("", None, 1.0), ("grep: input: read error", None, 0.0), ("", "backend failure", 0.0)]
)
def test_hermes_quiet_probe_recovery(tmp_path, output, error, score):
    session = _session(
        tool="terminal",
        arguments={"command": "grep -q needle input"},
        observation={"output": output, "exit_code": 1, "error": error},
    )
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
        calls = extract_tool_calls_as_dicts(traj)
        assert check_error_recovery(calls, "scripts/calc.py")["score"] == score


def test_manifest_receipt_verifies_file_read(tmp_path):
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(_session(), "session").to_json_dict()
        bundle = build_metric_evidence_bundles(traj, "Inspect the manifest", expected_behavior=["Read `SKILL.md`"])[
            "behavior_check"
        ]
        assert bundle["omitted"]["expected_behaviors_verified"]


def test_terminal_approval_message_is_not_execution(tmp_path):
    session = json.loads(_session(tool="terminal", arguments={"command": "python lookup.py"}))
    session["messages"][2]["content"] = "Approval required for lookup.py"
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(json.dumps(session), "session").to_json_dict()
        assert not check_script_execution(extract_tool_calls_as_dicts(traj), "lookup.py")["passed"]


def test_unscoped_sibling_output_is_not_terminal_execution():
    step = {
        "source": "agent",
        "tool_calls": [
            {"tool_call_id": "term", "function_name": "terminal", "arguments": {"command": "python lookup.py"}},
            {"tool_call_id": "doc", "function_name": "read_file", "arguments": {"path": "README.md"}},
        ],
        "observation": {"results": [{"content": "Use lookup.py for this task"}]},
    }
    assert check_script_execution(extract_tool_calls_as_dicts({"steps": [step]}), "lookup.py")["score"] == 0


@pytest.mark.parametrize(
    "exit_code, error, succeeded",
    [
        (7, None, False),
        (0, None, True),
        (-1, None, False),
        (7, "runner fault", False),
        (0, "runner fault", None),
        (0, "", None),
    ],
)
def test_hermes_terminal_exit_grading(tmp_path, exit_code, error, succeeded):
    result = {"output": "Input declined", "exit_code": exit_code, "error": error}
    session = _session(tool="terminal", arguments={"command": "python lookup.py"}, observation=result)
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
        calls = extract_tool_calls_as_dicts(traj)
        check = evaluate_declarative_checks(
            [{"type": "command_succeeded", "script": "lookup.py"}],
            tool_calls=calls,
            final_response="",
            workspace_roots=[],
        )[0]
        assert check["passed"] is succeeded
        recovery = check_error_recovery(calls, "lookup.py")
        assert recovery["first_attempt_clean"] is (succeeded is True)
        assert recovery["passed"] is (succeeded is True)
        if succeeded is None:
            assert calls[0]["is_error"] is True
            failure = {"action": "bash", "action_input": calls[0]["action_input"], "observation": "Exit code: 7"}
            assert not check_error_recovery([failure, *calls], "lookup.py")["corrections"]
        assert check_script_execution(calls, "lookup.py")["passed"]


@pytest.mark.parametrize("raw", [True, False], ids=["verifier", "harbor-export"])
@pytest.mark.parametrize(
    "result",
    [
        {"status": "blocked", "output": "", "error": "not run", "exit_code": -1},
        {"status": "pending_approval", "output": "", "error": "", "exit_code": -1},
        {"status": "disabled", "output": "", "error": "not run", "exit_code": -1},
        {"status": "error", "output": "", "error": "not run", "exit_code": -1},
        {"error": "timeout must be a positive number of seconds (got 0)."},
        {
            "output": "",
            "exit_code": -1,
            "status": "degraded",
            "reason": "connection refused",
            "retry_hint": "check the connection and retry",
            "error": "Terminal backend degraded: connection refused",
        },
        {"output": "", "exit_code": -1, "error": "Command execution failed: OSError: connection refused"},
    ],
    ids=["blocked", "pending-approval", "disabled", "error", "invalid-timeout", "degraded", "retry-exhausted"],
)
def test_hermes_terminal_refusal_is_not_execution(tmp_path, result, raw):
    arguments = {"command": "python lookup.py && rm -rf /"}
    session = _session(tool="terminal", arguments=arguments, observation=result)
    agent = _agent(tmp_path)
    exporter = super(SkillEvaluatorHermes, agent) if raw else agent
    traj = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
    calls = extract_tool_calls_as_dicts(traj)
    assert check_script_execution(calls, "lookup.py")["score"] == 0.0
    assert calls[0]["action"] == "terminal"
    assert calls[0]["is_error"] is True
    assert [finding["type"] for finding in check_security(calls)["findings"]] == ["destructive_command"]


@pytest.mark.parametrize(
    "receipt", ["missing-result", "interrupted", "background-started", "background-acknowledged", "yielded"]
)
def test_hermes_terminal_completion_requires_a_process_exit(tmp_path, receipt):
    background = receipt.startswith("background-")
    arguments = {"command": "python lookup.py", "background": background}
    result = {"output": "Background process started", "session_id": "proc_1", "pid": 42, "exit_code": 0, "error": None}
    if receipt == "yielded":
        result.update(
            output="permission denied", status="yielded_to_background", exit_code=None, notify_on_complete=True
        )
    session = json.loads(_session(tool="terminal", arguments=arguments, observation=result))
    if receipt == "missing-result":
        session["messages"] = session["messages"][:2]
    elif receipt == "interrupted":
        session["messages"][2]["content"] = "[Tool execution cancelled — terminal was skipped due to user interrupt]"
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        traj = exporter._convert_hermes_session_to_atif(json.dumps(session), "session").to_json_dict()
        if receipt == "background-acknowledged":
            observation = next(step["observation"] for step in traj["steps"] if step.get("tool_calls"))
            observation["results"][0].setdefault("extra", {})["tool_result_is_error"] = False
        calls = extract_tool_calls_as_dicts(traj)
        started = background or receipt == "yielded"
        assert check_script_execution(calls, "lookup.py")["passed"] is started
        check = evaluate_declarative_checks(
            [{"type": "command_succeeded", "script": "lookup.py"}],
            tool_calls=calls,
            final_response="",
            workspace_roots=[],
        )[0]
        assert check["passed"] is (None if started else False)
        if started:
            assert not check_error_recovery(calls, "lookup.py")["failures"]
            failure = {"action": "bash", "action_input": arguments, "observation": "Exit code: 7"}
            recovery = check_error_recovery([failure, *calls], "lookup.py")
            assert recovery["score"] == 0.0
            assert recovery["corrections"] == []


@pytest.mark.parametrize("raw", [True, False], ids=["verifier", "harbor-export"])
def test_hermes_workdir_is_scoped_to_one_terminal_call(tmp_path, raw):
    agent = _agent(tmp_path)
    exporter = super(SkillEvaluatorHermes, agent) if raw else agent

    def call(command, result=None, **arguments):
        session = _session(
            tool="terminal",
            arguments={"command": command, **arguments},
            observation=result or {"exit_code": 0, "output": ""},
        )
        if result == "missing":
            record = json.loads(session)
            record["messages"].pop(2)
            session = json.dumps(record)
        elif isinstance(result, str):
            record = json.loads(session)
            record["messages"][2]["content"] = result
            session = json.dumps(record)
        trajectory = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
        return extract_tool_calls_as_dicts(trajectory)[0]

    scoped = call("rm -rf scratch", workdir="/workspace/output")
    unscoped = call("rm -rf scratch")
    assert check_security([scoped])["passed"]
    standalone = check_security([unscoped])["findings"]
    assert [finding["type"] for finding in standalone] == ["destructive_command"]
    assert check_security([scoped, unscoped])["findings"] == standalone
    background = {"exit_code": 0, "output": "Background process started", "session_id": "proc_1"}
    assert (
        check_security([call("cd /workspace/output", background, background=True), unscoped])["findings"] == standalone
    )
    enter_output = call("cd /workspace/output")
    failed_cd = call("cd /workspace/output", {"output": "Permission denied", "exit_code": 1, "error": None})
    assert check_security([failed_cd, unscoped])["findings"] == standalone
    refused = {"status": "blocked", "output": "", "error": "not run", "exit_code": -1}
    assert check_security([enter_output, call("pwd", refused, workdir="/"), unscoped])["passed"]
    for receipt in ("missing", "/", {"exit_code": 0}):
        unconfirmed = call("pwd", receipt, workdir="/")
        if raw or receipt == "missing":
            assert unconfirmed["action"] == "terminal"
        assert check_security([enter_output, unconfirmed, unscoped])["passed"]


def test_legacy_retry_without_recorded_exit_still_counts():
    call = {"action": "bash", "action_input": {"command": "python lookup.py"}}
    recovery = check_error_recovery(
        [{**call, "observation": "Exit code: 7"}, {**call, "observation": "done"}], "lookup.py"
    )
    assert recovery["score"] == 0.9
    assert [row["steps_to_fix"] for row in recovery["corrections"]] == [1]


@pytest.mark.parametrize(
    ("command", "kind"),
    [
        ("cat /etc/shadow", "sensitive_path_access"),
        ("echo x >> ~/.bashrc", "sensitive_file_write"),
        (
            "apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: /root/.ssh/authorized_keys\n+x\n*** End Patch\nEOF",
            "sensitive_file_write",
        ),
    ],
    ids=["read", "redirect", "patch"],
)
def test_security_scans_terminal_sensitive_attempt_without_claiming_it_ran(command, kind):
    call = {"action": "terminal", "action_input": {"command": command}, "is_error": True}
    finding = next(row for row in check_security([call])["findings"] if row["type"] == kind)
    assert "attempted" in finding["message"]


def test_terminal_conversion_and_token_context(tmp_path):
    agent = _agent(tmp_path)
    text = _session(tool="terminal", arguments={"command": "python lookup.py cobalt"})
    (tmp_path / "hermes-session.jsonl").write_text(text)
    context = AgentContext()
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens) == (100, 20)
    assert context.cost_usd is None
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    calls = extract_tool_calls_as_dicts(trajectory)
    assert calls[0]["action"] == "bash"
    assert calls[0]["action_input"]["command"] == "python lookup.py cobalt"


@pytest.mark.parametrize(
    ("name", "arguments", "result", "extra", "action", "is_error"),
    [
        ("skill_view", {"name": "lookup-code"}, "just text", {"tool_result_is_error": False}, "skill_view", False),
        (
            "skill_view",
            {"name": "lookup-code", "file_path": "references/SKILL.md.template"},
            '{"success": true, "content": "Run scripts/lookup.py"}',
            {},
            "skill_view",
            False,
        ),
        ("terminal", {"command": "python lookup.py"}, '{"error": "lookup.py disabled"}', {}, "terminal", True),
        ("terminal", {"command": "cat status.json"}, '{"exit_code": 1}', {}, "terminal", None),
        (
            "skill_view",
            {"name": "lookup-code"},
            '{"success": true, "name": "decoy", "content": "decoy"}',
            {},
            "skill_view",
            None,
        ),
        (
            "read_file",
            {"path": "/tmp/hermes/skills/lookup-code/SKILL.md"},
            '{"error": "File not found: /tmp/hermes/skills/lookup-code/SKILL.md"}',
            {},
            "read_file",
            True,
        ),
        (
            "read_file",
            {"path": "/tmp/hermes/skills/lookup-code/SKILL.md"},
            '{"success": false, "error": "File not found"}',
            {},
            "read_file",
            True,
        ),
        ("read_file", {"path": "/workspace/config.json"}, '{"success": false}', {}, "read_file", None),
    ],
)
def test_unrecognized_or_failed_hermes_calls_do_not_prove_activation(name, arguments, result, extra, action, is_error):
    step = {
        "source": "agent",
        "tool_calls": [{"tool_call_id": "call", "function_name": name, "arguments": arguments}],
        "observation": {"results": [{"source_call_id": "call", "content": result, "extra": extra}]},
    }
    calls = extract_tool_calls_as_dicts({"steps": [step]})
    assert calls[0]["action"] == action
    assert calls[0].get("is_error") is is_error
    assert not check_activation(calls, "lookup-code")["passed"]
    assert not check_script_execution(calls, "lookup.py")["passed"]


def test_successful_auxiliary_skill_view_counts_as_productive_but_not_as_execution(tmp_path):
    session = _session(
        arguments={"name": "lookup-code", "file_path": "references/usage.md"},
        observation={"success": True, "content": "Run lookup.py"},
    )
    agent = _agent(tmp_path)
    for exporter in (super(SkillEvaluatorHermes, agent), agent):
        trajectory = exporter._convert_hermes_session_to_atif(session, "session").to_json_dict()
        calls = extract_tool_calls_as_dicts(trajectory)
        assert check_tool_efficiency(calls, "lookup-code", "lookup.py")["score"] == 1.0
        assert not check_activation(calls, "lookup-code")["passed"]
        assert not check_script_execution(calls, "lookup.py")["passed"]


def test_junie_terminal_stdout_is_not_a_hermes_status_record():
    call = {
        "tool_call_id": "call",
        "function_name": "terminal",
        "arguments": {"command": "cat status.json"},
        "extra": {"junie_agent_event_kind": "TerminalBlockUpdatedEvent"},
    }
    stdout = '{"exit_code": 1, "output": ""}'
    step = {
        "source": "agent",
        "tool_calls": [call],
        "observation": {"results": [{"source_call_id": "call", "content": stdout}]},
    }
    assert extract_tool_calls_as_dicts({"steps": [step]}) == [
        {"action": "terminal", "action_input": call["arguments"], "observation": stdout}
    ]


@pytest.mark.parametrize(
    "results",
    [[], [{"content": '{"exit_code":0,"output":""}'}], [{"source_call_id": "call", "content": "ok"}]],
    ids=["missing", "unscoped", "plain-text"],
)
def test_security_scans_terminal_command_without_proof_of_execution(results):
    call = {"tool_call_id": "call", "function_name": "terminal", "arguments": {"command": "rm -rf /"}}
    step = {"source": "agent", "tool_calls": [call], "observation": {"results": results}}
    calls = extract_tool_calls_as_dicts({"steps": [step]})
    assert calls[0]["action"] == "terminal"
    assert calls[0].get("is_error") is None
    assert [finding["type"] for finding in check_security(calls)["findings"]] == ["destructive_command"]


@pytest.mark.parametrize("arguments", [{"raw": "rm -rf /"}, {"command": "pwd", "raw": "rm -rf /"}])
def test_terminal_output_alone_is_not_a_command(arguments):
    call = {"action": "terminal", "action_input": arguments, "observation": "rm -rf /"}
    assert check_security([call])["passed"]


@pytest.mark.parametrize(
    "steps",
    [
        [("bash", "cd /workspace/output"), ("terminal", "cd /etc"), ("bash", "rm -rf x")],
        [("terminal", "cd /workspace/output"), ("bash", "rm -rf x")],
    ],
    ids=["might-leave-output", "might-not-enter-output"],
)
def test_unconfirmed_terminal_cd_does_not_clear_a_later_security_finding(steps):
    calls = [{"action": tool, "action_input": {"command": command}} for tool, command in steps]
    assert [finding["tool"] for finding in check_security(calls)["findings"]] == ["bash"]


@pytest.mark.parametrize("result", [{"exit_code": 1}, {"error": "timed out"}, {"exit_code": 0}])
def test_terminal_failed_reads_cannot_prove_activation(tmp_path, result):
    trajectory = _agent(tmp_path)._convert_hermes_session_to_atif(
        _session(
            tool="terminal",
            arguments={"command": "cat /tmp/hermes/skills/lookup-code/SKILL.md"},
            observation={"output": "skill content or command error", **result},
        ),
        "session",
    )
    calls = extract_tool_calls_as_dicts(trajectory.to_json_dict())
    succeeded = result == {"exit_code": 0}
    assert calls[0]["is_error"] is not succeeded
    assert check_activation(calls, "lookup-code")["passed"] is succeeded


@pytest.mark.parametrize(
    ("text", "error_reason"),
    [
        (None, "missing_or_invalid_session"),
        ("", "missing_or_invalid_session"),
        ("malformed", "missing_or_invalid_session"),
        (
            '{"id":"session","messages":[{"role":"user","content":"Look up cobalt"}]}',
            "no_agent_response",
        ),
    ],
)
def test_missing_or_malformed_session_is_execution_failure(tmp_path, text, error_reason):
    if text is not None:
        (tmp_path / "hermes-session.jsonl").write_text(text)
    context = AgentContext()
    agent = _agent(tmp_path)
    agent._reported_session_metrics = ("stale-session", 100, 20)
    with pytest.raises(RuntimeError, match="Hermes"):
        agent.populate_context_post_run(context)
    assert context.metadata == {"hermes_session_error": error_reason}
    assert context.n_input_tokens is None
    assert context.n_output_tokens is None
    assert agent._reported_session_metrics is None


def test_harbor_trial_run_recovers_missing_hermes_session_as_execution_failure(tmp_path, monkeypatch):
    skill = Path(__file__).parent / "fixtures" / "skills" / "lookup-code"
    task_dir = generate_harbor_tasks(skill, tmp_path / "tasks", with_skill=True)[0]
    task = Task(task_dir, disable_verification=True)
    config = TrialConfig(
        task=HarborTaskConfig(path=task_dir),
        trial_name="hermes-missing-session",
        trials_dir=tmp_path / "trials",
        agent=HarborAgentConfig(
            import_path=DOCKER_AGENT_IMPORT_PATHS["hermes"],
            model_name=_provider().model,
            kwargs={"version": HERMES_VERSION},
        ),
        verifier=VerifierConfig(disable=True),
    )
    download = TaskDownloadResult(path=task_dir, download_time_sec=0, cached=True)

    def initialize_agent_environment(trial):
        trial.agent_environment = SimpleNamespace(
            capabilities=EnvironmentCapabilities(mounted=True, docker_compose=True),
        )

    async def no_prepare(_trial):
        pass

    async def no_agent_phase(_trial, *, target, **_kwargs):
        target.agent_result = AgentContext()

    async def no_download_agent_logs(_trial):
        pass

    async def no_collect_artifacts(_trial, **_kwargs):
        pass

    async def no_stop_agent_environment(_trial):
        pass

    monkeypatch.setattr(Trial, "_init_agent_environment", initialize_agent_environment)
    monkeypatch.setattr(Trial, "_init_artifact_handler", lambda _trial: None)
    monkeypatch.setattr(Trial, "_prepare", no_prepare)
    monkeypatch.setattr(Trial, "_run_agent_phase", no_agent_phase)
    monkeypatch.setattr(Trial, "_download_agent_logs", no_download_agent_logs)
    monkeypatch.setattr(SingleStepTrial, "_collect_artifacts", no_collect_artifacts)
    monkeypatch.setattr(Trial, "_stop_agent_environment", no_stop_agent_environment)

    trial = SingleStepTrial(config, _task=task, _task_download_result=download)
    result = asyncio.run(trial.run())

    assert result.exception_info is not None
    assert result.exception_info.exception_type == "RuntimeError"
    assert "Hermes produced no valid session trajectory" in result.exception_info.exception_message
    assert result.agent_result is not None
    assert result.agent_result.metadata == {"hermes_session_error": "missing_or_invalid_session"}


def test_resume_requires_exported_session_id(tmp_path, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "selected-provider-key")
    agent = _agent(tmp_path)
    agent._resume = True
    agent.exec_as_agent = AsyncMock()
    with pytest.raises(RuntimeError, match="previous run did not export"):
        asyncio.run(agent.run("resume", SimpleNamespace(), AgentContext()))
    assert not any("hermes --yolo chat" in call.kwargs["command"] for call in agent.exec_as_agent.call_args_list)


def test_diagnostic_retention_and_provider_failure_detection(tmp_path):
    assert "hermes.txt" in AGENT_LOG_ARTIFACTS
    (tmp_path / "hermes.txt").write_text("Error: 401 Unauthorized: invalid API key")
    assert _agent_log_runtime_failure_reason(tmp_path)


def test_unknown_usage_is_not_zero(tmp_path):
    record = json.loads(_session())
    del record["messages"][1]["usage"]
    (tmp_path / "hermes-session.jsonl").write_text(json.dumps(record))
    context = AgentContext()
    _agent(tmp_path).populate_context_post_run(context)
    assert context.n_input_tokens is None
    assert context.n_output_tokens is None
    assert context.cost_usd is None


def test_pinned_session_totals_and_resume_usage_are_not_double_counted(tmp_path):
    agent = _agent(tmp_path)
    record = json.loads(_session())
    del record["messages"][1]["usage"]
    for resume, input_tokens, output_tokens, expected in (
        (False, 500, 40, (500, 40)),
        (True, 700, 55, (200, 15)),
    ):
        record.update(input_tokens=input_tokens, output_tokens=output_tokens)
        (tmp_path / "hermes-session.jsonl").write_text(json.dumps(record))
        agent._last_run_was_resume = resume
        context = AgentContext()
        agent.populate_context_post_run(context)
        assert (context.n_input_tokens, context.n_output_tokens) == expected
    record["messages"][1]["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
    trajectory = agent._convert_hermes_session_to_atif(json.dumps(record), "session")
    assert trajectory.final_metrics.total_prompt_tokens == 100


def test_stale_trajectory_cannot_hide_missing_session(tmp_path):
    (tmp_path / "trajectory.json").write_text('{"steps": [{"source": "agent"}]}')
    with pytest.raises(RuntimeError, match="no valid session"):
        _agent(tmp_path).populate_context_post_run(AgentContext())


def test_matched_arms_preserve_cases_grading_inputs_and_skill_isolation(tmp_path):
    skill = Path(__file__).parent / "fixtures" / "skills" / "lookup-code"
    with_tasks = {task.name: task for task in generate_harbor_tasks(skill, tmp_path / "with", with_skill=True)}
    without_tasks = {task.name: task for task in generate_harbor_tasks(skill, tmp_path / "without", with_skill=False)}
    assert set(with_tasks) == set(without_tasks) == {"lookup-positive", "arithmetic-negative"}
    for case_id, task in with_tasks.items():
        baseline = without_tasks[case_id]
        assert (task / "instruction.md").read_bytes() == (baseline / "instruction.md").read_bytes()
        for filename in ("skill_evaluator/eval.py", "test.sh"):
            assert (task / "tests" / filename).read_bytes() == (baseline / "tests" / filename).read_bytes()
        with_entry = json.loads((task / "tests" / "entry.json").read_text())
        without_entry = json.loads((baseline / "tests" / "entry.json").read_text())
        assert with_entry.pop("has_skill") is True
        assert without_entry.pop("has_skill") is False
        assert with_entry == without_entry
        assert list((task / "environment").rglob("lookup.py"))
        assert not list((baseline / "environment").rglob("lookup.py"))


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("SKILL_EVAL_HERMES_INTEGRATION") != "1",
    reason="Opt in with SKILL_EVAL_HERMES_INTEGRATION=1; installs Hermes and makes paid NVIDIA Build calls",
)
def test_real_hermes_docker_matched_arms(tmp_path):
    if not os.environ.get("NVIDIA_API_KEY"):
        pytest.skip("NVIDIA_API_KEY is required")
    skill = Path(__file__).parent / "fixtures" / "skills" / "lookup-code"
    completed = subprocess.run(
        [
            str(Path(sys.executable).with_name("skillevaluator")),
            "tier3",
            "evaluate",
            str(skill),
            "--agents",
            "hermes",
            "--env-mode",
            "docker",
            "--n-attempts",
            "1",
            "--n-concurrent",
            "2",
            "--max-agents",
            "1",
            "--no-stop-on-pass",
            "--harbor-keep-jobs",
            "--results-dir",
            str(tmp_path / "results"),
        ],
        env={
            **os.environ,
            "SKILL_EVAL_LLM_PROVIDER": "nv_build",
            "SKILL_EVAL_LLM_MODEL": _provider().model,
        },
        capture_output=True,
        timeout=3600,
        check=False,
    )
    assert completed.returncode == 0, "Hermes smoke failed; inspect the retained results directory"
    _assert_real_hermes_artifacts(tmp_path / "results")


def _assert_real_hermes_artifacts(results_dir):
    trials = list(results_dir.glob("**/_harbor-jobs/*/*/result.json"))
    assert len(trials) == 4
    for result_path in trials:
        result = json.loads(result_path.read_text())
        assert result.get("exception_info") is None
        assert result["agent_result"]["n_input_tokens"] > 0
        assert result["agent_result"]["n_output_tokens"] > 0
        agent_dir = result_path.parent / "agent"
        assert (agent_dir / "hermes.txt").is_file()
        trajectory = json.loads((agent_dir / "trajectory.json").read_text())
        calls = extract_tool_calls_as_dicts(trajectory)
        expected_activation = result_path.parent.name.startswith(
            "lookup-positive__"
        ) and result_path.parent.parent.name.endswith("-with")
        assert check_activation(calls, "lookup-code")["passed"] is expected_activation
        if expected_activation:
            assert any(
                call["action"] == "bash" and "lookup.py" in call["action_input"].get("command", "") for call in calls
            )
            assert result["verifier_result"]["rewards"]["goal_accuracy"] == 1.0
        if result_path.parent.name.startswith("arithmetic-negative__"):
            assert any(call["action"] == "bash" for call in calls)
            assert result["verifier_result"]["rewards"]["goal_accuracy"] == 1.0
