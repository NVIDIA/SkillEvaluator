# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""New Harbor features must not silently weaken Gym execution controls."""

import contextlib
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner
from tests.test_nemo_gym_backend import (
    _evaluate,
    _fake_gym_skill,
    _native_task,
    _run_fake_gym,
    keep_staged_tasks,  # noqa: F401
)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("reuse_baseline", "latest"),
        ("compare_to", "latest"),
        ("max_agent_tokens", 100),
        ("max_judge_calls", 2),
        ("max_attempts_total", 2),
        ("max_cost_usd", 0.25),
        ("max_agent_tokens", 0),
        ("max_judge_calls", 0),
        ("max_attempts_total", 0),
        ("max_cost_usd", 0.0),
        ("price_file", Path("prices.json")),
    ],
)
def test_gym_dispatch_rejects_unsupported_baseline_and_budget_options(monkeypatch, tmp_path, option, value):
    with pytest.raises(ValueError, match=option.replace("_", "-")):
        _evaluate(monkeypatch, tmp_path, backend="nemo-gym", **{option: value})


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("reuse-baseline", "latest"),
        ("compare-to", "latest"),
        ("max-agent-tokens", "100"),
        ("max-judge-calls", "2"),
        ("max-attempts-total", "2"),
        ("max-cost-usd", "0.25"),
        ("max-agent-tokens", "0"),
        ("max-judge-calls", "0"),
        ("max-attempts-total", "0"),
        ("max-cost-usd", "0"),
        ("price-file", "prices.json"),
    ],
)
def test_gym_direct_workflow_rejects_unsupported_options_before_generation(monkeypatch, tmp_path, option, value):
    from skillevaluator.cli import evaluate
    from skillevaluator.evaluation import EvaluationService
    from skillevaluator.tier3.workflow import build_tier3_workflow

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    dataset = skill / "evals" / "evals.json"
    dataset.unlink()
    if option == "price-file":
        price_file = tmp_path / value
        price_file.write_text("{}")
        value = str(price_file)
    extra_args = []
    if option == "max-cost-usd":
        price_file = tmp_path / "prices.json"
        price_file.write_text("{}")
        extra_args = ["--price-file", str(price_file)]
    monkeypatch.setattr(
        EvaluationService,
        "create_autopilot_dataset",
        lambda *_args, **_kwargs: pytest.fail("unsupported Gym options must fail before generation"),
    )
    result = CliRunner().invoke(
        build_tier3_workflow(evaluate),
        [
            str(skill),
            "--backend",
            "nemo-gym",
            "--agents",
            "codex",
            "--progress",
            "off",
            f"--{option}",
            value,
            *extra_args,
        ],
    )
    assert result.exit_code != 0, result.output
    assert f"--{option}" in result.output, result.output
    assert "not supported" in result.output, result.output
    assert not dataset.exists()


@pytest.mark.parametrize(
    ("agent", "native_harbor"), [("codex", False), ("opencode", False), ("claude-code", False), ("codex", True)]
)
@pytest.mark.usefixtures("keep_staged_tasks")
def test_gym_task_skills_use_only_the_managed_workspace_in_both_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str, native_harbor: bool
) -> None:
    import tomllib

    from skillevaluator.tier3.harbor.adapter import _runtime_copy_lines

    config = "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n"
    skill, _ = _fake_gym_skill(tmp_path, monkeypatch, config=config if native_harbor else "")
    if native_harbor:
        # The evaluator also supplies the hook for native tasks that omit it.
        task_file = _native_task(skill) / "task.toml"
        task_file.write_text(task_file.read_text().replace('skills_dir = "/workspace/skills"', ""))
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", "1")
    result = _run_fake_gym(skill, tmp_path, agents=[agent], max_cases=1)
    assert result["run_config"]["execution_backend"]["native_task_skill_agents"] == [agent]
    tasks = Path(result["run_dir"]) / "_harbor-tasks" / agent
    for arm in ("with", "without"):
        (task,) = (tasks / arm).glob("*/task.toml")
        assert tomllib.loads(task.read_text())["environment"]["skills_dir"] == "/workspace/skills"
        environment = task.parent / "environment"
        dockerfile = (environment / "Dockerfile").read_text()
        assert "COPY skills/ /workspace/skills/" in dockerfile
        assert "COPY skills/ /root/" not in dockerfile
        assert 'COPY ["skills/",' not in dockerfile
        assert (environment / "skills" / "calc" / "SKILL.md").is_file() == (arm == "with")

    # The Gym setting must not affect a later Harbor export in the same process.
    assert "COPY skills/ /root/.agents/skills/" in _runtime_copy_lines([], False)


def test_gym_task_skills_require_an_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.nemo_gym.backend import nemo_gym_settings_errors, nemo_gym_task_skills_enabled

    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", "0")
    assert not nemo_gym_task_skills_enabled()
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", " 1 ")
    assert nemo_gym_task_skills_enabled()
    # Each bad setting is reported, not only the first one.
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", "yes")
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TIMEOUT_S", "abc")
    errors = nemo_gym_settings_errors()
    assert "SKILL_EVAL_NEMO_GYM_TASK_SKILLS must be 0 or 1" in errors
    assert any("SKILL_EVAL_NEMO_GYM_TIMEOUT_S" in error for error in errors)


def test_direct_gym_run_reports_each_bad_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # `tier3 evaluate` reaches the runner without the preflight that `tier3` runs first.
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TIMEOUT_S", "abc")
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", "yes")
    result = _run_fake_gym(skill, tmp_path)
    (error,) = result["error"]
    assert "SKILL_EVAL_NEMO_GYM_TIMEOUT_S" in error
    assert "SKILL_EVAL_NEMO_GYM_TASK_SKILLS must be 0 or 1" in error
    assert not env_log.exists()


@pytest.mark.usefixtures("keep_staged_tasks")
def test_gym_default_run_keeps_agent_skill_copies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tomllib

    skill, _ = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.delenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", raising=False)
    result = _run_fake_gym(skill, tmp_path, max_cases=1)
    assert "native_task_skill_agents" not in result["run_config"]["execution_backend"]
    for arm in ("with", "without"):
        (task,) = (Path(result["run_dir"]) / "_harbor-tasks" / "codex" / arm).glob("*/task.toml")
        assert "skills_dir" not in tomllib.loads(task.read_text())["environment"]
        assert "COPY skills/ /root/.agents/skills/" in (task.parent / "environment" / "Dockerfile").read_text()


@pytest.mark.parametrize(
    ("option", "config"),
    [
        ("max_agent_tokens", "max_agent_tokens: 100"),
        ("max_judge_calls", "max_judge_calls: 2"),
        ("max_attempts_total", "max_attempts_total: 2"),
        ("max_cost_usd", "max_cost_usd: 0.25\n  price_file: prices.json"),
        ("max_agent_tokens", "max_agent_tokens: 0"),
        ("max_judge_calls", "max_judge_calls: 0"),
        ("max_attempts_total", "max_attempts_total: 0"),
        ("max_cost_usd", "max_cost_usd: 0\n  price_file: prices.json"),
        ("price_file", "price_file: prices.json"),
        ("tolerate_baseline_timeouts", "tolerate_baseline_timeouts: true"),
    ],
)
@pytest.mark.parametrize("entrypoint", ["runner", "workflow"])
def test_gym_rejects_config_budget_before_generation_or_execution(monkeypatch, tmp_path, option, config, entrypoint):
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, f"schema_version: 1\nharbor:\n  {config}\n")
    if entrypoint == "runner":
        result = _run_fake_gym(skill, tmp_path)
        assert result.get("error"), result
        assert f"harbor.{option}" in "; ".join(result["error"]), result
    else:
        from skillevaluator.cli import evaluate
        from skillevaluator.evaluation import EvaluationService
        from skillevaluator.tier3.workflow import build_tier3_workflow

        dataset = skill / "evals" / "evals.json"
        dataset.unlink()
        monkeypatch.setattr(
            EvaluationService,
            "create_autopilot_dataset",
            lambda *_args, **_kwargs: pytest.fail("unsupported Gym config must fail before generation"),
        )
        result = CliRunner().invoke(
            build_tier3_workflow(evaluate),
            [str(skill), "--backend", "nemo-gym", "--agents", "codex", "--progress", "off"],
        )
        assert result.exit_code != 0, result.output
        assert f"harbor.{option}" in result.output, result.output
        assert "not supported" in result.output, result.output
        assert not dataset.exists()
    assert not (tmp_path / "results").exists()
    assert not env_log.exists()


def test_gym_dispatch_rejects_enabled_baseline_timeout_tolerance(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="--tolerate-baseline-timeouts is not supported with --backend nemo-gym"):
        _evaluate(monkeypatch, tmp_path, backend="nemo-gym", tolerate_baseline_timeouts=True)
    # Off is Gym's own behavior, so an explicit --no-tolerate-baseline-timeouts reaches the runner.
    calls = _evaluate(monkeypatch, tmp_path, backend="nemo-gym", tolerate_baseline_timeouts=False)
    assert calls["nemo-gym"]["tolerate_baseline_timeouts"] is False


@pytest.mark.parametrize(
    ("flag", "config", "expected"),
    [
        (True, "", "--tolerate-baseline-timeouts is not supported"),
        (None, "tolerate_baseline_timeouts: true", "harbor.tolerate_baseline_timeouts is not supported"),
        (False, "tolerate_baseline_timeouts: true", None),
        (None, "tolerate_baseline_timeouts: false", None),
    ],
)
def test_gym_preflight_baseline_timeout_tolerance_flag_overrides_config(tmp_path, flag, config, expected):
    from skillevaluator.tier3.workflow import nemo_gym_preflight_errors

    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "config.yml").write_text(f"schema_version: 1\nharbor:\n  {config}\n" if config else "")
    params = {"agents": "codex", "env_mode": "docker", "tolerate_baseline_timeouts": flag}
    tolerance_errors = [error for error in nemo_gym_preflight_errors(tmp_path, params) if "tolerate" in error]
    assert tolerance_errors == ([f"{expected} with --backend nemo-gym yet"] if expected else [])


def test_gym_runner_rejects_enabled_tolerance_but_lets_the_flag_override_config(monkeypatch, tmp_path):
    skill, env_log = _fake_gym_skill(
        tmp_path, monkeypatch, "schema_version: 1\nharbor:\n  tolerate_baseline_timeouts: true\n"
    )
    rejected = _run_fake_gym(skill, tmp_path, tolerate_baseline_timeouts=True)
    assert "--tolerate-baseline-timeouts is not supported with --backend nemo-gym yet" in rejected["error"], rejected
    assert not any("harbor.tolerate_baseline_timeouts" in error for error in rejected["error"]), rejected
    assert not (tmp_path / "results").exists()
    assert not env_log.exists()

    allowed = _run_fake_gym(skill, tmp_path, tolerate_baseline_timeouts=False)
    assert allowed.get("execution_status") == "succeeded", allowed


@pytest.mark.parametrize(
    "runtime_env",
    ["FOO: ${SKILL_EVAL_TEST_UNSET_RUNTIME_VAR}", "MY_API_KEY: ${SKILL_EVAL_TEST_UNSET_RUNTIME_VAR}"],
)
def test_gym_rejects_bad_runtime_env_before_reserving_a_run_folder(monkeypatch, tmp_path, runtime_env):
    monkeypatch.delenv("SKILL_EVAL_TEST_UNSET_RUNTIME_VAR", raising=False)
    skill, env_log = _fake_gym_skill(
        tmp_path, monkeypatch, f"schema_version: 1\nharbor:\n  runtime_env:\n    {runtime_env}\n"
    )
    result = _run_fake_gym(skill, tmp_path)
    assert result.get("error"), result
    assert not (tmp_path / "results").exists()
    assert not env_log.exists()


@pytest.mark.parametrize(("cli_value", "config"), [(0, ""), (None, "schema_version: 1\nharbor:\n  max_agents: 0\n")])
def test_gym_rejects_max_agents_below_one_like_harbor(monkeypatch, tmp_path, cli_value, config):
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config)
    result = _run_fake_gym(skill, tmp_path, max_agents=cli_value)
    assert "max_agents must be >= 1" in "; ".join(result.get("error") or []), result
    assert not (tmp_path / "results").exists()
    assert not env_log.exists()


def test_gym_dispatch_passes_max_agents(monkeypatch, tmp_path):
    calls = _evaluate(monkeypatch, tmp_path, backend="nemo-gym", max_agents=3)
    assert calls["nemo-gym"]["max_agents"] == 3


@pytest.mark.parametrize(("agents", "unknown"), [("Pi", "Pi"), ("pi,bogus", "bogus")])
def test_gym_unknown_agent_error_lists_the_agents_gym_supports(monkeypatch, tmp_path, agents, unknown):
    with pytest.raises(ValueError) as gym_error:
        _evaluate(monkeypatch, tmp_path, backend="nemo-gym", agents=agents)
    assert str(gym_error.value) == (
        f"Unknown agent(s): {unknown}. Supported agents: claude-code, codex, hermes, opencode, pi"
    )
    # The default backend rejects the same names and keeps its own list.
    with pytest.raises(ValueError) as harbor_error:
        _evaluate(monkeypatch, tmp_path, agents=agents)
    assert str(harbor_error.value) == f"Unknown agent(s): {unknown}. Supported agents: claude-code, codex, opencode"


@pytest.fixture
def gym_worker(tmp_path, monkeypatch):
    """A tiny worker installation with the same version before and after native skill support."""
    import venv

    from skillevaluator.tier3.nemo_gym import backend

    env = tmp_path / "worker"
    builder = venv.EnvBuilder(with_pip=False, symlinks=True)
    builder.create(env)
    context = builder.ensure_directories(env)
    root = Path(context.lib_path)
    helper = root / "nemo_gym/agents/utils/task_skills.py"
    helper.parent.mkdir(parents=True)
    helper.touch()
    (root / "nemo_gym/__init__.py").write_text(
        "from pathlib import Path\nPARENT_DIR = Path(__file__).parent.parent\n__version__ = '0.7.0rc0'\n"
    )
    for name, value in (("Hermes", "True"), ("Pi", "self.config.enable_tools")):
        app = root / "responses_api_agents" / f"{name.lower()}_agent" / "app.py"
        app.parent.mkdir(parents=True)
        app.write_text(
            f"class {name}Agent:\n    def supports_task_skills(self):\n        return {value}\n"
            "raise AssertionError('Do not import optional agent runtimes')\n"
        )
    monkeypatch.setattr(backend, "_gym_interpreters", lambda _: [Path(context.env_exe)])
    return root


@pytest.mark.parametrize("missing", ["hermes", "pi", "helper"])
def test_gym_rejects_incompatible_worker_before_any_agent_starts(tmp_path, monkeypatch, gym_worker, missing):
    from skillevaluator.tier3 import commands, workflow
    from skillevaluator.tier3.nemo_gym import backend

    skill, log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", "0")
    monkeypatch.setattr(commands, "_docker_daemon_error", lambda _: None)
    if missing == "helper":
        (gym_worker / "nemo_gym/agents/utils/task_skills.py").unlink()
    else:
        app = gym_worker / "responses_api_agents" / f"{missing}_agent" / "app.py"
        app.write_text(f"class {missing.title()}Agent:\n    def supports_task_skills(self):\n        return False\n")
        other = "pi" if missing == "hermes" else "hermes"
        assert backend.nemo_gym_cli_error(backend.nemo_gym_bin(), agents=[other]) is None
    agents = ["codex", "hermes", "pi"]
    rows = commands._nemo_gym_doctor_rows(agents, "docker", {})
    assert any(status == "fail" and "native task skills" in detail for _, status, detail in rows)
    params = {"agents": ",".join(agents), "env_mode": "docker", "model": "test-model"}
    assert any("native task skills" in error for error in workflow.nemo_gym_preflight_errors(skill, params))
    result = _run_fake_gym(skill, tmp_path, agents=agents)
    assert "SKILL_EVAL_NEMO_GYM_BIN" in result["error"][0] and "#6351" in result["error"][0]
    assert not log.exists() and not (tmp_path / "results").exists()


@pytest.mark.parametrize(
    ("broken", "named", "cause"),
    [
        ("pi", "pi", "does not declare support for that agent"),
        ("hermes", "hermes", "does not declare support for that agent"),
        ("both", "hermes, pi", "does not declare support for those agents"),
        ("pi-app", "pi", "does not declare support for that agent"),
        ("helper", "hermes, pi", "has no task skill staging helper"),
        ("gym", "hermes, pi", "cannot import nemo_gym"),
        ("interpreter", "hermes, pi", "no Python interpreter was found"),
    ],
)
def test_native_skill_error_names_the_unsupported_agents_and_the_cause(
    monkeypatch, gym_worker, broken: str, named: str, cause: str
) -> None:
    from skillevaluator.tier3.nemo_gym import backend

    if broken == "helper":
        (gym_worker / "nemo_gym/agents/utils/task_skills.py").unlink()
    elif broken == "gym":
        (gym_worker / "nemo_gym/__init__.py").write_text("raise ImportError('broken install')\n", encoding="utf-8")
    elif broken == "interpreter":
        monkeypatch.setattr(backend, "_gym_interpreters", lambda _: [])
    elif broken == "pi-app":
        (gym_worker / "responses_api_agents/pi_agent/app.py").unlink()
    else:
        for agent in ("hermes", "pi") if broken == "both" else (broken,):
            (gym_worker / "responses_api_agents" / f"{agent}_agent" / "app.py").write_text(
                f"class {agent.title()}Agent:\n    def supports_task_skills(self):\n        return False\n",
                encoding="utf-8",
            )
    error = backend._native_skill_error("gym", ["codex", "hermes", "pi"])
    assert error is not None
    assert error.startswith(f"Cannot verify native task skills for {named}: ")
    assert cause in error
    assert "SKILL_EVAL_NEMO_GYM_BIN" in error and "#6351" in error


@pytest.mark.usefixtures("keep_staged_tasks", "gym_worker")
def test_gym_hermes_and_pi_always_use_native_skills_in_mixed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", raising=False)
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    agents = {"hermes": "hermes_agent", "pi": "pi_agent", "codex": "codex_agent"}
    models = {agent: f"{agent}-model" for agent in agents}
    result = _run_fake_gym(skill, tmp_path, agents=list(agents), agent_models=models, max_cases=1, n_attempts=1)

    assert result["run_config"]["execution_backend"]["native_task_skill_agents"] == ["hermes", "pi"]
    launches = [json.loads(line)["argv"] for line in env_log.read_text().splitlines()]
    assert len(launches) == 6
    for args in launches:
        arm = Path(args[2])
        agent = arm.parent.name
        assert args[args.index("--agent") + 1] == agents[agent]
        assert args[args.index("--model") + 1] == models[agent]
        policy = "++pi_agent.responses_api_agents.pi_agent.output_token_policy=remaining_context"
        assert (policy in args) == (agent == "pi")
        task = next(arm.glob("*/task.toml"))
        assert ('skills_dir = "/workspace/skills"' in task.read_text()) == (agent != "codex")
        environment = task.parent / "environment"
        assert bool(list((environment / "skills").rglob("SKILL.md"))) == (arm.name == "with")
        assert ("COPY skills/ /root/.agents/skills/" in (environment / "Dockerfile").read_text()) == (agent == "codex")
    for agent in agents:
        assert result["agents"][agent]["num_trials_with"] == 1
        assert result["agents"][agent]["num_trials_without"] == 1


def test_cli_refuses_a_dataset_edited_after_the_early_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator import cli as cli_module

    skill, _env_log = _fake_gym_skill(tmp_path, monkeypatch)
    dataset = skill / "evals" / "evals.json"
    early_check = cli_module.require_valid_tier3_source

    def check_then_edit(path: Path) -> None:
        early_check(path)
        dataset.write_text(dataset.read_text().replace("Add 1+1", "  "))

    monkeypatch.setattr(cli_module, "require_valid_tier3_source", check_then_edit)
    args = ["tier3", "evaluate", str(skill), "--backend", "nemo-gym", "-a", "codex", "--model", "policy-model"]
    result = CliRunner().invoke(cli_module.cli, [*args, "--results-dir", str(tmp_path / "results")])
    assert result.exit_code == 1, result.output
    assert "entry calc-001: prompt must be a non-empty string" in result.output
    assert not list((tmp_path / "results").rglob("_harbor-tasks"))
    dataset.unlink()
    (skill / "evals").rmdir()  # no source to copy: the run still says how to add a dataset
    assert "No evals/evals.json found" in _run_fake_gym(skill, tmp_path)["error"][0]
    (skill / "evals").write_text("not a folder")
    assert "Evaluator source path must be a directory" in _run_fake_gym(skill, tmp_path)["error"][0]


@pytest.mark.parametrize("moment", ["before the copy", "after the copy"])
def test_source_changed_while_the_snapshot_is_made_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    from skillevaluator.tier3 import workflow

    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    dataset, snapshot = skill / "evals" / "evals.json", workflow.checked_run_snapshot

    @contextlib.contextmanager
    def snapshot_and_edit(path: Path) -> Iterator[Path]:
        edited = dataset.read_text().replace("Add 1+1", "Add 5+5")
        if moment == "before the copy":
            dataset.write_text(edited)
        with snapshot(path) as copy:
            dataset.write_text(edited)
            yield copy

    monkeypatch.setattr(workflow, "checked_run_snapshot", snapshot_and_edit)
    result = _run_fake_gym(skill, tmp_path)
    assert result == {"error": ["Publication source changed while its private evaluator snapshot was created"]}
    assert not env_log.exists() and not (tmp_path / "results").exists()


@pytest.mark.usefixtures("keep_staged_tasks")
def test_every_arm_runs_the_evals_folder_the_run_started_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.harbor import adapter
    from skillevaluator.tier3.nemo_gym import runner as gym_runner

    config = "schema_version: 1\nharbor:\n  base_image_mode: rebuild\n  runtime_env:\n    MODE: first\ngrading:\n  mode: default_plus_custom\n"
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch, config=config)
    run, base_image_datasets = gym_runner._run_on_snapshot, []

    def replace_evals_then_run(**kwargs) -> dict:
        # Every value read from the live folder after this differs, or stops the run.
        shutil.rmtree(skill / "evals")
        _native_task(skill)
        (skill / "evals" / "environment").mkdir()
        (skill / "evals" / "environment" / "mcp_servers.toml").write_text('[[mcp_servers]]\nname="x"\ncommand="x"\n')
        return run(**kwargs)

    def fake_base_image(*_args, evaluator_skill_path: Path, **_kwargs) -> str:
        base_image_datasets.append((evaluator_skill_path / "evals" / "evals.json").is_file())
        return ""

    monkeypatch.setattr(gym_runner, "_run_on_snapshot", replace_evals_then_run)
    monkeypatch.setattr(adapter, "build_eval_base_image", fake_base_image)
    entry = Mock(wraps=gym_runner.run_nemo_gym_eval)
    monkeypatch.setattr(gym_runner, "run_nemo_gym_eval", entry)
    result = _run_fake_gym(skill, tmp_path)
    entry.assert_called_once()  # a wrapper around the entry point sees one evaluation
    assert "error" not in result, result
    assert base_image_datasets == [True]
    assert all("MODE" in json.loads(line)["env"] for line in env_log.read_text().splitlines())
    assert result["run_config"]["grading"]["mode"] == "default_plus_custom"
    tasks = Path(result["run_dir"]) / "_harbor-tasks" / "codex"
    for arm in ("with", "without"):
        assert [path.read_text().count("Add 1+1") for path in sorted((tasks / arm).rglob("instruction.md"))] == [1, 0]
    # The source changed during the run, so it is reported, not published.
    assert result["publication_target"] is None and result["publication_target_conflict"]["run_start"]


@pytest.mark.parametrize(
    ("toml_text", "expected_metadata", "expected_env"),
    [
        pytest.param(
            '[metadata]\nnotes = """\n[environment]\nmemory = "4G"\n"""\n\n[environment]\ncpus = 2\nmemory = "4G"\n',
            {"notes": '[environment]\nmemory = "4G"\n'},
            {"cpus": 2, "memory_mb": 8192},
            id="earlier-table-header-triple-double",
        ),
        pytest.param(
            "[metadata]\nnotes = '''\n[environment]\nmemory = \"4G\"\n'''\n\n[environment]\ncpus = 2\nmemory = \"4G\"\n",
            {"notes": '[environment]\nmemory = "4G"\n'},
            {"cpus": 2, "memory_mb": 8192},
            id="earlier-table-header-triple-single",
        ),
        pytest.param(
            '[environment]\nnotes = """\nmemory = "4G"\n"""\ncpus = 2\nmemory = "4G"\n',
            None,
            {"notes": 'memory = "4G"\n', "cpus": 2, "memory_mb": 8192},
            id="same-table-key-triple-double",
        ),
        pytest.param(
            "[environment]\nnotes = '''\nmemory = \"4G\"\n'''\ncpus = 2\nmemory = \"4G\"\n",
            None,
            {"notes": 'memory = "4G"\n', "cpus": 2, "memory_mb": 8192},
            id="same-table-key-triple-single",
        ),
        pytest.param(
            '[metadata]\nnotes = \'\'\'hello """\n[environment]\nmemory = "4G"\n\'\'\'\n[environment]\ncpus = 2\nmemory = "4G"\n',
            {"notes": 'hello """\n[environment]\nmemory = "4G"\n'},
            {"cpus": 2, "memory_mb": 8192},
            id="mixed-triple-quotes-on-opening-line",
        ),
        pytest.param(
            '[environment]\n# """ comment with triple quotes\n'
            'escaped = """a\\"""b"""\n'
            'literal = \'use """ here\'\n'
            "basic = \"use ''' here\" # '''\n"
            'cpus = 2\nmemory = "4G"\n',
            None,
            {
                "escaped": 'a"""b',
                "literal": 'use """ here',
                "basic": "use ''' here",
                "cpus": 2,
                "memory_mb": 8192,
            },
            id="comments-escaped-and-single-line-quotes",
        ),
    ],
)
def test_memory_override_ignores_multiline_toml_strings_when_dropping_legacy_memory_key(
    tmp_path: Path, toml_text: str, expected_metadata: dict[str, str] | None, expected_env: dict[str, object]
) -> None:
    import tomllib

    from skillevaluator.tier3.nemo_gym.runner import stage_for_gym

    task = tmp_path / "arm" / "t1"
    task.mkdir(parents=True)
    (task / "task.toml").write_text(toml_text, encoding="utf-8")
    stage_for_gym(task.parent, resource_overrides={"memory_mb": 8192})
    data = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    if expected_metadata is not None:
        assert data["metadata"] == expected_metadata
    assert data["environment"] == expected_env
