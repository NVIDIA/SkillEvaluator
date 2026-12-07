# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tier 3 config-key parity: stop_on_pass, base_image_mode, agent_runtime_preflight.

These keys are part of the supported ``evals/config.yml`` surface. Each test
drives the real engine entrypoint with a real config file and asserts that the
parsed values route into the corresponding engine behavior.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from skillevaluator.cli import GRADING_MODE_CHOICE
from skillevaluator.provider_config import ProviderConfig
from skillevaluator.tier3.harbor import runner, runtime_preflight

# The exact config reported by a Tier 3 user; it must parse and route end-to-end.
USER_CONFIG = """\
schema_version: 1
harbor:
  task_source: evals_json
  n_attempts: 1
  pass_threshold: 0.6
  stop_on_pass: false
grading:
  mode: aces_plus_custom
"""


def _provider() -> ProviderConfig:
    return ProviderConfig(
        provider="nv_build",
        model="test-model",
        api_key="provider-key",
        base_url="https://provider.example/v1",
        litellm_model="openai/test-model",
    )


def _run_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_yaml: str,
    **engine_kwargs: Any,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run ``run_harbor_eval`` against a real config file with the Harbor edges mocked."""
    skill = tmp_path / "demo"
    (skill / "evals").mkdir(parents=True)
    (skill / "evals" / "config.yml").write_text(config_yaml, encoding="utf-8")

    captured: dict[str, dict[str, Any]] = {"emit": {}, "pair": {}, "collect": {}, "base_image": {}}

    monkeypatch.setattr(runner, "resolve_llm_provider", _provider)
    monkeypatch.setattr(runner, "find_evals_file", lambda _path: skill / "evals" / "evals.json")
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kwargs: [])

    def emit(_skill: Path, target: Path, **kwargs: Any) -> list[Path]:
        task = target / "case-001"
        task.mkdir(parents=True)
        if kwargs.get("with_skill"):
            captured["emit"] = kwargs
        return [task]

    def pair(**kwargs: Any) -> list[str]:
        captured["pair"] = kwargs
        return []

    def collect(**kwargs: Any) -> dict[str, Any]:
        captured["collect"] = kwargs
        return {"execution_status": "succeeded", "execution_errors": [], "metrics": [], "agents": {}}

    monkeypatch.setattr(runner, "generate_harbor_tasks", emit)
    monkeypatch.setattr(runner, "_run_agent_pair", pair)
    monkeypatch.setattr(runner, "collect_harbor_results", collect)
    monkeypatch.setattr(runner, "render_agent_eval_html_report", lambda *_args, **_kwargs: tmp_path / "report.html")
    monkeypatch.setattr(
        runtime_preflight,
        "probe_model",
        lambda selected_provider: runtime_preflight.ModelProbeResult(
            True,
            selected_provider.provider,
            selected_provider.model,
            f"model {selected_provider.model} is available",
        ),
    )
    agents = engine_kwargs.pop("agents", ["opencode"])
    env_mode = engine_kwargs.pop("env_mode", "docker")
    result = runner.run_harbor_eval(
        skill,
        agents,
        output_dir=tmp_path / "results",
        env_mode=env_mode,
        agent_runtime_preflight=engine_kwargs.pop("agent_runtime_preflight", False),
        **engine_kwargs,
    )
    return result, captured


def test_user_config_parses_and_routes_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The reported user config must run: stop_on_pass key + legacy grading mode."""
    result, captured = _run_engine(monkeypatch, tmp_path, USER_CONFIG)

    assert "error" not in result
    policy = result["attempt_policy"]
    assert policy["max_attempts"] == 1
    assert policy["pass_threshold"] == 0.6
    assert policy["stop_on_pass"] is False
    assert result["run_config"]["grading"]["mode"] == "default_plus_custom"
    assert result["run_config"]["task_source"] == "evals_json"
    assert result["run_config"]["harbor"]["stop_on_pass"] is False
    assert result["run_config"]["harbor"]["resources"] == {"cpus": None, "memory_mb": None, "storage_mb": None}
    assert result["run_config"]["harbor"]["agent_workdir"] is None
    assert result["run_config"]["harbor"]["custom_dockerfile_mode"] == "rebase"
    assert result["run_config"]["harbor"]["runtime_env"]["keys"] == []
    assert len(result["run_config"]["harbor"]["runtime_env"]["values_sha256"]) == 64
    assert captured["emit"]["grading_mode"] == "default_plus_custom"
    assert captured["pair"]["stop_on_pass"] is False
    assert captured["pair"]["pass_threshold"] == 0.6
    assert captured["pair"]["n_attempts"] == 1
    assert captured["collect"]["stop_on_pass"] is False
    assert captured["collect"]["pass_threshold"] == 0.6
    assert captured["collect"]["expected_trials"] == 1
    # Collection labels unscored conditions with the normalized grading mode.
    assert captured["collect"]["grading_mode"] == "default_plus_custom"


def test_environment_kwargs_cli_routes_to_every_harbor_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
"""

    result, captured = _run_engine(
        monkeypatch,
        tmp_path,
        config,
        env_mode="ec2",
        environment_kwargs={"region": "us-west-2", "launch_mode": "attach", "instance_id": "i-123"},
    )

    expected = {
        "region": "us-west-2",
        "launch_mode": "attach",
        "instance_id": "i-123",
    }
    assert "error" not in result
    assert captured["pair"]["environment_kwargs"] == expected
    expected_hash = hashlib.sha256(
        json.dumps(expected, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert result["run_config"]["harbor"]["environment_kwargs"] == {
        "keys": ["instance_id", "launch_mode", "region"],
        "sources": {
            "instance_id": "CLI",
            "launch_mode": "CLI",
            "region": "CLI",
        },
        "values_sha256": expected_hash,
    }


def test_baseline_identity_records_runtime_environment_and_effective_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime_value = "private-runtime-value"
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  resources:
    cpus: 2
    memory_mb: 4096
    storage_mb: 8192
  agent_workdir: /workspace/project
  custom_dockerfile_mode: rebase
  runtime_env:
    SE_BASELINE_IDENTITY: private-runtime-value
"""
    result, _captured = _run_engine(monkeypatch, tmp_path, config, override_cpus=4)

    assert "error" not in result
    harbor = result["run_config"]["harbor"]
    runtime_hash = hashlib.sha256(
        json.dumps(
            {"SE_BASELINE_IDENTITY": runtime_value},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    assert harbor["resources"] == {"cpus": 4, "memory_mb": 4096, "storage_mb": 8192}
    assert harbor["agent_workdir"] == "/workspace/project"
    assert harbor["custom_dockerfile_mode"] == "rebase"
    assert harbor["runtime_env"] == {"keys": ["SE_BASELINE_IDENTITY"], "values_sha256": runtime_hash}
    assert runtime_value not in json.dumps(result["run_config"])


def test_stop_on_pass_config_key_routes_sequential_attempt_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  n_attempts: 3
  stop_on_pass: true
"""
    result, captured = _run_engine(monkeypatch, tmp_path, config)

    assert "error" not in result
    assert result["attempt_policy"]["stop_on_pass"] is True
    assert captured["pair"]["stop_on_pass"] is True
    assert captured["pair"]["task_names"] == ["case-001"]
    assert captured["collect"]["stop_on_pass"] is True
    # Early-stopped cases legitimately use fewer trials than the maximum, so
    # the exact-count trial validation is replaced by per-case coverage.
    assert captured["collect"]["expected_trials"] is None


def test_stop_on_pass_routes_nvidia_build_codex_through_bridge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  n_attempts: 2
  stop_on_pass: true
"""

    result, captured = _run_engine(monkeypatch, tmp_path, config, agents=["codex"])

    assert "error" not in result
    assert captured["pair"]["stop_on_pass"] is True
    assert captured["pair"]["agent_import_path"] == (
        "skillevaluator.tier3.harbor.local_agents:SkillEvaluatorNvidiaBuildCodex"
    )


def test_cli_stop_on_pass_overrides_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  n_attempts: 3
  stop_on_pass: true
"""
    result, captured = _run_engine(monkeypatch, tmp_path, config, stop_on_pass=False)

    assert "error" not in result
    assert result["attempt_policy"]["stop_on_pass"] is False
    assert captured["pair"]["stop_on_pass"] is False


def test_stop_on_pass_requires_multiple_attempts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  n_attempts: 1
  stop_on_pass: true
"""
    result, _captured = _run_engine(monkeypatch, tmp_path, config)

    assert result["error"] == ["stop_on_pass requires n_attempts > 1"]


def _observe_preflight(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def observed(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs["agent"])
        return SimpleNamespace(ok=True, detail="")

    monkeypatch.setattr(runtime_preflight, "run_agent_runtime_preflight", observed)
    return calls


def test_agent_runtime_preflight_config_key_disables_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  agent_runtime_preflight: false
"""
    calls = _observe_preflight(monkeypatch)

    result, _captured = _run_engine(monkeypatch, tmp_path, config, agent_runtime_preflight=None)

    assert "error" not in result
    assert calls == []


def test_agent_runtime_preflight_defaults_to_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _observe_preflight(monkeypatch)

    result, _captured = _run_engine(monkeypatch, tmp_path, USER_CONFIG, agent_runtime_preflight=None)

    assert "error" not in result
    assert calls == []


def test_agent_runtime_preflight_config_key_enables_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  agent_runtime_preflight: true
"""
    calls = _observe_preflight(monkeypatch)

    result, _captured = _run_engine(monkeypatch, tmp_path, config, agent_runtime_preflight=None)

    assert "error" not in result
    assert calls == ["opencode"]


def test_environment_kwargs_route_to_runtime_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observed: dict[str, Any] = {}

    def observe(**kwargs: Any) -> SimpleNamespace:
        observed.update(kwargs)
        return SimpleNamespace(ok=True, detail="")

    monkeypatch.setattr(runtime_preflight, "run_agent_runtime_preflight", observe)
    result, _captured = _run_engine(
        monkeypatch,
        tmp_path,
        USER_CONFIG,
        env_mode="e2b",
        agent_runtime_preflight=True,
        environment_kwargs={"region": "us-west-2", "labels": {"owner": "eval"}},
    )

    assert "error" not in result
    assert observed["environment_kwargs"] == {
        "region": "us-west-2",
        "labels": {"owner": "eval"},
    }


def test_agent_runtime_preflight_cli_value_overrides_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  agent_runtime_preflight: true
"""
    calls = _observe_preflight(monkeypatch)

    result, _captured = _run_engine(monkeypatch, tmp_path, config, agent_runtime_preflight=False)

    assert "error" not in result
    assert calls == []


@pytest.mark.parametrize(
    ("mode", "expected_force_rebuild"),
    [("reuse", False), ("rebuild", True)],
)
def test_base_image_mode_config_key_routes_to_base_image_build(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    expected_force_rebuild: bool,
) -> None:
    config = f"""\
schema_version: 1
harbor:
  task_source: evals_json
  base_image_mode: {mode}
"""
    builds: list[dict[str, Any]] = []

    def build(_skill: Path, _reference: Path | None, **kwargs: Any) -> str:
        builds.append(kwargs)
        return "skillevaluator-base:test"

    monkeypatch.setattr(runner, "build_eval_base_image", build)

    result, captured = _run_engine(monkeypatch, tmp_path, config)

    assert "error" not in result
    assert len(builds) == 1
    assert builds[0]["force_rebuild"] is expected_force_rebuild
    assert captured["emit"]["base_image"] == "skillevaluator-base:test"
    assert result["run_config"]["harbor"]["base_image_mode"] == mode


def test_kata_uses_the_shared_docker_base_image(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = """\
schema_version: 1
harbor:
  task_source: evals_json
  base_image_mode: reuse
"""
    builds: list[dict[str, Any]] = []
    monkeypatch.setattr(
        runner,
        "build_eval_base_image",
        lambda *_args, **kwargs: builds.append(kwargs) or "skillevaluator-base:test",
    )

    result, captured = _run_engine(monkeypatch, tmp_path, config, env_mode="kata")

    assert "error" not in result
    assert len(builds) == 1
    assert captured["emit"]["base_image"] == "skillevaluator-base:test"


def test_base_image_mode_defaults_to_self_contained_tasks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    builds: list[dict[str, Any]] = []
    monkeypatch.setattr(
        runner,
        "build_eval_base_image",
        lambda *_args, **kwargs: builds.append(kwargs) or "skillevaluator-base:test",
    )

    result, captured = _run_engine(monkeypatch, tmp_path, USER_CONFIG)

    assert "error" not in result
    assert builds == []
    assert captured["emit"]["base_image"] == ""


def test_cli_grading_mode_accepts_legacy_aliases() -> None:
    assert GRADING_MODE_CHOICE.convert("aces_plus_custom", None, None) == "default_plus_custom"
    assert GRADING_MODE_CHOICE.convert("aces_default", None, None) == "default"
    assert GRADING_MODE_CHOICE.convert("custom_only", None, None) == "custom_only"


def test_harbor_cases_is_accepted_and_exclusive_with_max_cases(tmp_path: Path) -> None:
    from skillevaluator.tier3.evals_config import EvalsConfigError, load_evals_config
    from skillevaluator.tier3.evals_spec import EVALS_SPEC

    skill = tmp_path / "skill"
    (skill / "evals").mkdir(parents=True)
    config_path = skill / "evals" / "config.yml"
    config_path.write_text(
        "schema_version: 1\nharbor:\n  cases:\n    - case-001\n    - api-*\n    - 42\n",
        encoding="utf-8",
    )
    config, _path = load_evals_config(skill)
    assert config["harbor"]["cases"] == ["case-001", "api-*", "42"]

    config_path.write_text("schema_version: 1\nharbor:\n  cases:\n    - true\n", encoding="utf-8")
    with pytest.raises(EvalsConfigError, match=r"harbor\.cases: case ids must be a list of patterns"):
        load_evals_config(skill)

    config_path.write_text(
        "schema_version: 1\nharbor:\n  max_cases: 1\n  cases:\n    - case-001\n",
        encoding="utf-8",
    )
    with pytest.raises(EvalsConfigError, match=r"harbor\.cases and harbor\.max_cases are mutually exclusive"):
        load_evals_config(skill)

    config_path.write_text("schema_version: 1\nharbor:\n  cases: case-001\n", encoding="utf-8")
    with pytest.raises(EvalsConfigError, match=r"harbor\.cases must be a list"):
        load_evals_config(skill)

    config_path.write_text("schema_version: 1\nharbor:\n  cases: []\n", encoding="utf-8")
    with pytest.raises(EvalsConfigError, match=r"harbor\.cases must list at least one"):
        load_evals_config(skill)

    config_path.write_text('schema_version: 1\nharbor:\n  cases:\n    - "case\\t1"\n', encoding="utf-8")
    with pytest.raises(EvalsConfigError, match=r"harbor\.cases: case id patterns must be non-empty"):
        load_evals_config(skill)

    notes = next(entry.validation_notes for entry in EVALS_SPEC if entry.rel_path == "evals/config.yml")
    assert any("max_cases, cases" in note for note in notes)


def test_harbor_cases_routes_the_single_staged_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  cases:\n    - case-001\n"
    result, captured = _run_engine(monkeypatch, tmp_path, config)

    assert "error" not in result
    assert result["run_config"]["case_selection"]["policy"] == "by_id"
    assert result["run_config"]["case_selection"]["selected_ids"] == ["case-001"]
    assert captured["collect"]["expected_case_ids"] == ["case-001"]


def test_harbor_cases_unknown_id_lists_the_staged_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  cases:\n    - missing\n"
    result, _captured = _run_engine(monkeypatch, tmp_path, config)

    assert result["error"]
    assert "missing" in result["error"][0]
    assert "case-001" in result["error"][0]
