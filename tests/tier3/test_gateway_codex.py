# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import shlex
from pathlib import Path

import pytest
import toml
from harbor.agents.factory import AgentFactory
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.config import AgentConfig
from harbor.models.trial.paths import TrialPaths

from skillevaluator.provider_config import ProviderConfig
from skillevaluator.tier3.harbor import collector, installed_agents, local_agents, runner
from skillevaluator.tier3.harbor.secure_docker_environment import SkillEvaluatorSecureDockerEnvironment


@pytest.mark.parametrize("provider", ["openai", "anthropic", "nv_build", "openai-compatible"])
@pytest.mark.parametrize("mode", sorted(runner.HARBOR_ENV_MODES))
@pytest.mark.parametrize("agent", ["codex", "claude-code", "opencode"])
def test_gateway_adapter_selection_preserves_other_routes(provider, mode, agent):
    config = ProviderConfig(
        provider=provider,
        model="vendor/model",
        api_key="test-key",
        base_url="https://example.com/v1",
        litellm_model="openai/vendor/model",
    )
    expected = runner._nvidia_build_agent_import_path(config, agent, mode)
    if provider == "openai-compatible" and mode != "local" and agent == "codex":
        expected = "skillevaluator.tier3.harbor.local_agents:SkillEvaluatorGatewayCodex"
    if provider == "openai-compatible" and agent == "claude-code":
        expected = (
            "skillevaluator.tier3.harbor.local_agents:SkillEvaluatorLocalGatewayClaudeCode"
            if mode == "local"
            else "skillevaluator.tier3.harbor.local_agents:SkillEvaluatorGatewayClaudeCode"
        )
    if provider == "openai-compatible" and mode in {"docker", "kata"} and agent == "opencode":
        expected = "skillevaluator.tier3.harbor.local_agents:SkillEvaluatorGatewayOpenCode"
    assert runner._agent_import_path(config, agent, mode) == expected


@pytest.mark.parametrize("mode", ["local", "docker", "e2b", "daytona"])
@pytest.mark.parametrize(
    ("provider", "configured_model", "cli_model", "expected_model", "expected_source"),
    [
        ("openai-compatible", None, None, "openai/openai/gpt-6.1-sol", "openai-compatible agent default"),
        ("openai-compatible", "openai/openai/gpt-5.6-sol", None, "openai/openai/gpt-5.6-sol", "evals/config.yml"),
        ("openai-compatible", "openai/openai/gpt-5.6-sol", "azure/custom/deployment", "azure/custom/deployment", "CLI"),
        ("openai-compatible", None, "custom-deployment", "custom-deployment", "CLI"),
        ("openai", None, "openai/gpt-5.6-sol", "gpt-5.6-sol", "CLI"),
    ],
)
def test_selected_codex_launcher_preserves_provider_model_contract(
    monkeypatch, tmp_path, mode, provider, configured_model, cli_model, expected_model, expected_source
):
    """Exercise the built command, Harbor factory, and real Codex launcher together."""
    base_url = "https://gateway.example/v1" if provider == "openai-compatible" else None
    config = ProviderConfig(
        provider=provider,
        model="judge-model",
        api_key="test-key",
        base_url=base_url,
        litellm_model="openai/judge-model",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("CODEX_AUTH_JSON_PATH", raising=False)
    monkeypatch.delenv("CODEX_FORCE_AUTH_JSON", raising=False)
    if base_url:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    else:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(runner, "_harbor_supports_yes", lambda: False)
    model, source = runner._model_for_agent(
        "codex",
        cli_model=cli_model,
        config_agents={"codex": {"model": configured_model}} if configured_model else {},
        provider=config,
    )
    assert source == expected_source
    command = runner.build_harbor_run_command(
        dataset_path=tmp_path / "tasks",
        agent="codex",
        job_name="gateway-launcher",
        env_mode=mode,
        model=model,
        agent_import_path=runner._agent_import_path(config, "codex", mode),
    )

    def option_value(flag):
        return command[command.index(flag) + 1] if flag in command else None

    if mode in {"e2b", "daytona"}:
        assert option_value("--env") == mode
        assert "--environment-import-path" not in command
    # Harbor's unified --agent selector carries either a built-in name or an import path.
    selected_agent = option_value("--agent")
    assert selected_agent is not None
    assert "-a" not in command
    assert "--agent-import-path" not in command
    agent = AgentFactory.create_agent_from_config(
        AgentConfig(
            name=None if ":" in selected_agent else selected_agent,
            import_path=selected_agent if ":" in selected_agent else None,
            model_name=option_value("--model"),
        ),
        logs_dir=tmp_path / "logs",
    )

    class RecordingEnvironment:
        default_user = None

        def __init__(self):
            self.commands = []
            self.uploads = {}

        async def exec(self, command, **kwargs):
            self.commands.append((command, kwargs.get("env") or {}, kwargs.get("user")))
            stdout = "CODEX_RUNTIME_ID 1000 1001\n" if "CODEX_RUNTIME_ID" in command else ""
            return ExecResult(return_code=0, stdout=stdout, stderr="")

        async def upload_file(self, source_path, target_path):
            self.uploads[str(target_path)] = Path(source_path).read_text(encoding="utf-8")

    environment = RecordingEnvironment()
    instruction = "quote --model gpt-5.6-sol and /tmp/codex-secrets literally"
    asyncio.run(agent.run(instruction, environment=environment, context=AgentContext()))

    # Harbor uploads the effective Codex config; gateway routing must survive it.
    configs = [toml.loads(text) for path, text in environment.uploads.items() if path.endswith("config.toml")]
    if base_url:
        assert len(configs) == 1
        assert configs[0]["model_provider"] == "openai_compatible"
        assert configs[0]["model_providers"]["openai_compatible"]["base_url"] == base_url

    identities = [(text, user) for text, _env, user in environment.commands if "CODEX_RUNTIME_ID" in text]
    assert len(identities) == 1
    assert "$(id -u)" in identities[0][0]
    assert "$(id -g)" in identities[0][0]
    assert identities[0][1] is None
    expected_home = "/logs/agent/codex-home" if mode == "local" else "/installed-agent/codex-home"
    private_dirs = [(text, user) for text, _env, user in environment.commands if "chown -R" in text]
    assert len(private_dirs) == 1
    private_dir_command, private_dir_user = private_dirs[0]
    assert private_dir_user == "root"
    assert private_dir_command.endswith(
        f"mkdir -p {expected_home} && chown -R 1000:1001 {expected_home} && chmod 700 {expected_home}"
    )
    launchers = [(text, env) for text, env, _user in environment.commands if "codex exec " in text]
    assert len(launchers) == 1
    launcher, launch_env = launchers[0]
    argv = shlex.split(launcher)
    assert argv[argv.index("--model") + 1] == expected_model
    assert argv[argv.index("--") + 1] == instruction
    assert launch_env.get("OPENAI_BASE_URL") == base_url


@pytest.mark.parametrize(
    ("effort", "model", "expected"),
    [
        ("", "gpt-5.4-mini", "high"),
        ("low", "gpt-6", "low"),
        (" MeDium ", "azure/openai/gpt-5.4-mini", "medium"),
        ("high", "gpt-5", "high"),
        ("medium", "gpt-4.1", None),
        ("medium", "eval-prod", "medium"),
    ],
)
def test_codex_effort_override(monkeypatch, tmp_path, effort, model, expected) -> None:
    from harbor.cli.utils import parse_kwargs

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "eval-prod")
    monkeypatch.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-5-mini")
    monkeypatch.setenv("SKILL_EVAL_CODEX_REASONING_EFFORT", effort)
    command = runner.build_harbor_run_command(
        dataset_path="/tmp/dataset", agent="codex", job_name="effort", model=model, env_mode="docker"
    )
    kwargs = parse_kwargs([command[i + 1] for i, arg in enumerate(command) if arg == "--ak"])
    assert kwargs.get("reasoning_effort") == expected
    if expected:
        agent = local_agents.SkillEvaluatorGatewayCodex(logs_dir=tmp_path, model_name=model, **kwargs)
        assert f"-c model_reasoning_effort={expected}" in agent.build_cli_flags()


@pytest.mark.parametrize("model", ["azure/openai/gpt-5.6-sol", "gpt-5.6-sol"])
def test_gateway_codex_preserves_model_and_prompt(monkeypatch, tmp_path, model):
    commands = []

    async def capture(self, environment, command, **kwargs):
        commands.append(command)

    monkeypatch.setattr("harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent", capture)
    agent = local_agents.SkillEvaluatorGatewayCodex(logs_dir=tmp_path, model_name=model)
    command = "codex exec --model gpt-5.6-sol --json -- 'quote --model gpt-5.6-sol literally'"
    asyncio.run(agent.exec_as_agent(object(), command, env={"OPENAI_BASE_URL": "https://example.com/v1"}))
    launcher, _, prompt = commands[0].partition(" -- ")
    assert f"--model {model} " in launcher
    assert prompt == "'quote --model gpt-5.6-sol literally'"


@pytest.mark.parametrize("failure", [asyncio.CancelledError, TimeoutError, None])
def test_codex_interrupt_keeps_only_progress_in_trial_and_step_logs(tmp_path, monkeypatch, failure):
    trial = tmp_path / "trial"
    logs = trial / "agent"
    logs.mkdir(parents=True)
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir()
    (environment_dir / "Dockerfile").write_text("FROM scratch\n")
    environment = SkillEvaluatorSecureDockerEnvironment(
        environment_dir=environment_dir,
        environment_name="codex-progress",
        session_id="codex-progress",
        trial_paths=TrialPaths(trial),
        task_env_config=EnvironmentConfig(),
    )
    agent = local_agents.SkillEvaluatorGatewayCodex(logs_dir=logs, model_name="openai/gpt-5")
    seen = []

    async def observer(text, stream):
        seen.append(stream)

    async def execute(command, **kwargs):
        callback = environment._output_callback()
        await callback('{"type":"thread.started","thread_id":"private"}\r\n{"type":"item.', "stdout")
        await callback(
            'completed","item":{"type":"command_execution","command":"private",'
            '"aggregated_output":"private","exit_code":7}}\n',
            "stdout",
        )
        await callback('{"type":"item.completed","item":{"type":"agent_message","text":"private"}}\n', "stdout")
        await callback('{"type":"turn.completed"}\n', "stderr")
        if failure:
            raise failure("original interruption")
        return ExecResult(return_code=0, stdout="", stderr="")

    monkeypatch.setattr(environment, "exec", execute)
    with environment.scoped_output_callback(observer):
        launch = agent.exec_as_agent(environment, "codex exec --json -- 'private'")
        if failure:
            with pytest.raises(failure, match="original interruption"):
                asyncio.run(launch)
        else:
            asyncio.run(launch)
        assert environment._output_callback() is not None
    assert environment._output_callback() is None
    assert seen == ["stdout", "stdout", "stdout", "stderr"]
    partial = logs / "codex.partial.jsonl"
    assert not (logs / "trajectory.json").exists()
    if not failure:
        assert not partial.exists()
        return

    assert "private" not in partial.read_text()
    events = [json.loads(line) for line in partial.read_text().splitlines()]
    assert all(event.pop("elapsed_sec") >= 0 for event in events)
    assert events == [
        {"type": "thread.started"},
        {"type": "item.completed", "item_type": "command_execution", "exit_code": 7},
        {"type": "item.completed", "item_type": "agent_message"},
    ]
    out = tmp_path / "published"
    assert collector._copy_trial_artifacts(trial, out) == [partial.name]
    assert (out / partial.name).read_bytes() == partial.read_bytes()
    (trial / "steps" / "one").mkdir(parents=True)
    logs.rename(trial / "steps" / "one" / "agent")
    (trial / "result.json").write_text(json.dumps({"step_results": [{"step_name": "one"}]}))
    assert collector._copy_step_artifacts(trial, out) == [f"steps/one/{partial.name}"]


@pytest.mark.parametrize("failure", [asyncio.CancelledError, KeyboardInterrupt])
def test_codex_export_timeout_keeps_progress(tmp_path, monkeypatch, failure):
    logs = tmp_path / "agent"
    logs.mkdir()
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir()
    (environment_dir / "Dockerfile").write_text("FROM scratch\n")
    environment = SkillEvaluatorSecureDockerEnvironment(
        environment_dir=environment_dir,
        environment_name="codex-export-timeout",
        session_id="codex-export-timeout",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=EnvironmentConfig(),
    )
    agent = installed_agents.SkillEvaluatorCodex(logs_dir=logs, model_name="openai/gpt-5")

    async def execute(command, **kwargs):
        callback = environment._output_callback()
        assert callback is not None
        await callback('{"type":"thread.started"}\n', "stdout")
        return ExecResult(return_code=0, stdout="", stderr="")

    async def upstream_run(self, *, instruction, environment, context):
        await self.exec_as_agent(environment, "codex exec --json -- sample")
        assert not (logs / "codex.partial.jsonl").exists()
        raise failure("export cancelled")

    monkeypatch.setattr(environment, "exec", execute)
    monkeypatch.setattr(installed_agents.Codex, "run", upstream_run)
    with pytest.raises(failure, match="export cancelled"):
        asyncio.run(agent.run(instruction="sample", environment=environment, context=AgentContext()))

    assert collector._copy_trial_artifacts(tmp_path, tmp_path / "published") == ["codex.partial.jsonl"]
    event = json.loads((tmp_path / "published/codex.partial.jsonl").read_text())
    assert event.pop("elapsed_sec") >= 0
    assert event == {"type": "thread.started"}


@pytest.mark.parametrize("elapsed, reason", [(-1, "invalid_progress_log"), (1, "unverified_progress_log")])
def test_collector_skips_invalid_codex_progress_metadata(tmp_path, elapsed, reason):
    logs = tmp_path / "agent"
    logs.mkdir()
    (logs / "codex.partial.jsonl").write_text(json.dumps({"type": "thread.started", "elapsed_sec": elapsed}) + "\n")

    published = tmp_path / "published"
    published.mkdir()
    assert collector._copy_trial_artifacts(tmp_path, published) == []
    assert not (published / "codex.partial.jsonl").exists()
    manifest = json.loads((published / "artifact_manifest.json").read_text())
    assert manifest["skipped"][0]["reason"] == reason


def test_codex_progress_bounds_untrusted_input_and_preserves_existing_files(tmp_path):
    progress = installed_agents._CodexProgress()

    async def feed():
        await progress.feed('{"type":"turn.started"}\n' * 300, "stdout")
        await progress.feed("[" * 4000 + ']\nnull\n{"type":[]}\n{"type":"private"}\n', "stdout")
        await progress.feed("x" * 65537, "stdout")
        await progress.feed('{"type":"error"}\n{"type":"item.started","item":{"type":[]}}\n{"type":', "stdout")

    asyncio.run(feed())
    assert len(progress.events) == 256
    assert [event["type"] for event in progress.events] == ["turn.started"] * 255 + ["item.started"]
    target = tmp_path / "existing"
    target.write_text("preserved")
    (tmp_path / "codex.partial.jsonl").symlink_to(target)
    progress.save(tmp_path)
    progress.save(tmp_path / "missing")
    assert target.read_text() == "preserved"


def test_codex_progress_replaces_a_file_the_agent_planted(tmp_path):
    planted = tmp_path / "codex.partial.jsonl"
    planted.write_text('{"type":"turn.completed","elapsed_sec":1}\n')
    progress = installed_agents._CodexProgress()
    asyncio.run(
        progress.feed('{"type":"item.completed","item":{"type":"command_execution","exit_code":137}}\n', "stdout")
    )
    progress.save(tmp_path)
    records = [json.loads(line) for line in planted.read_text().splitlines()]
    assert [(r["type"], r.get("exit_code")) for r in records] == [("item.completed", 137)]
    assert [p.name for p in tmp_path.iterdir()] == ["codex.partial.jsonl"]


def test_codex_progress_uses_a_fresh_temporary_file_for_each_save(tmp_path, monkeypatch):
    staged = []
    replace = Path.replace

    def observe_replace(source, destination):
        staged.append(source)
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", observe_replace)
    for kind in ("turn.started", "turn.completed"):
        progress = installed_agents._CodexProgress()
        asyncio.run(progress.feed(json.dumps({"type": kind}) + "\n", "stdout"))
        progress.save(tmp_path)

    assert len(set(staged)) == 2
    assert all(path.parent == tmp_path and not path.exists() for path in staged)
    assert json.loads((tmp_path / "codex.partial.jsonl").read_text())["type"] == "turn.completed"
