# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in ``max_cases`` limit for Tier 3 runs.

Unset, every staged case runs. When set, only the first N staged cases run in
every agent's with-skill and baseline datasets, and the persisted dataset
snapshot, collector expectations and run config all describe that subset.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.evaluation.tier3_report import build_agent_eval_payload
from skillevaluator.provider_config import ProviderConfig
from skillevaluator.tier3.evals_config import EvalsConfigError, load_evals_config
from skillevaluator.tier3.harbor import runner, runtime_preflight

CASES = ("case-001", "case-002", "case-003", "case-004", "case-005")
FIXTURE = Path(__file__).parent / "fixtures" / "skills" / "simple"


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
    config_yaml: str = "schema_version: 1\nharbor:\n  task_source: evals_json\n",
    **engine_kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run ``run_harbor_eval`` over five staged cases with the Harbor edges mocked."""
    skill = tmp_path / "demo"
    (skill / "evals").mkdir(parents=True)
    (skill / "evals" / "config.yml").write_text(config_yaml, encoding="utf-8")

    captured: dict[str, Any] = {"pairs": [], "collect": {}, "progress": []}
    on_pair = engine_kwargs.pop("on_pair", None)

    monkeypatch.setattr(runner, "resolve_llm_provider", _provider)
    monkeypatch.setattr(runner, "find_evals_file", lambda _path: skill / "evals" / "evals.json")
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kwargs: [])

    def emit(_skill: Path, target: Path, **_kwargs: Any) -> list[Path]:
        tasks = []
        for case_id in CASES:
            task = target / case_id
            (task / "tests").mkdir(parents=True, exist_ok=True)
            (task / "tests" / "entry.json").write_text(json.dumps({"id": case_id}), encoding="utf-8")
            tasks.append(task)
        return tasks

    def pair(**kwargs: Any) -> list[str]:
        if on_pair is not None:
            on_pair(kwargs["budget_controller"])
        datasets = [kwargs["with_skill"], kwargs["baseline"]]
        captured["pairs"].append(
            {
                "task_names": kwargs["task_names"],
                "expected_trials": kwargs["expected_trials"],
                "staged": [sorted(path.name for path in dataset.iterdir() if path.is_dir()) for dataset in datasets],
            }
        )
        return []

    def collect(**kwargs: Any) -> dict[str, Any]:
        captured["collect"] = kwargs
        return {"execution_status": "succeeded", "execution_errors": [], "metrics": [], "agents": {}}

    class _Reporter:
        is_active = False

        def start(self, _plan: Any) -> None:
            pass

        def set_secret_values(self, _values: Any) -> None:
            pass

        def emit(self, event: Any) -> None:
            captured["progress"].append((event.stage, event.state, event.detail))

        def heartbeat(self) -> None:
            pass

        def close(self) -> None:
            pass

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
    result = runner.run_harbor_eval(
        skill,
        engine_kwargs.pop("agents", ["opencode", "codex"]),
        output_dir=tmp_path / "results",
        env_mode="docker",
        agent_runtime_preflight=False,
        keep_harbor_jobs=True,
        progress_reporter=_Reporter(),
        **engine_kwargs,
    )
    return result, captured


def _snapshot_ids(result: dict[str, Any]) -> list[str]:
    snapshot = json.loads(Path(result["dataset_snapshot_path"]).read_text(encoding="utf-8"))
    return [entry["id"] for entry in snapshot["dataset"]]


def test_final_budget_snapshot_is_shared_by_all_result_artifacts(monkeypatch, tmp_path):
    def use_budget(budget):
        budget.admit(agent="opencode", arm="with", case_id=CASES[0], attempt=1)
        budget.record_usage({"total_tokens": 100, "judge_calls": 1})
        budget.admit(agent="opencode", arm="with", case_id=CASES[1], attempt=1)

    result, _ = _run_engine(monkeypatch, tmp_path, agents=["opencode"], max_attempts_total=1, on_pair=use_budget)
    saved = json.loads(Path(result["result_path"]).read_text())
    config = json.loads((Path(result["run_dir"]) / "run_config.json").read_text())
    assert config["budget"] == saved["budget"] == saved["run_config"]["budget"] == result["budget"]
    assert config["budget"]["status"] == "exhausted"
    assert config["budget"]["started_attempts"] == 1
    assert saved["summary"]["verdict"] == "incomplete"
    assert saved["execution_status"] == "succeeded"


def test_parallel_agents_report_each_start_before_either_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    both_started = threading.Barrier(2)
    real_wait = runner.wait
    # Both agents start before either finishes, and the loop wakes only after both finished.
    monkeypatch.setattr(runner, "wait", lambda pending, **_kwargs: real_wait(pending, timeout=30))
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  max_agents: 2\n"
    _result, captured = _run_engine(monkeypatch, tmp_path, config, on_pair=lambda _budget: both_started.wait(10))

    steps = [(stage, state) for stage, state, _detail in captured["progress"] if stage.startswith("agent:")]
    assert sorted(steps[:2]) == [("agent:codex", "running"), ("agent:opencode", "running")]
    assert sorted(steps[2:]) == [("agent:codex", "complete"), ("agent:opencode", "complete")]


def test_repeated_agent_name_finishes_both_submissions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outcome: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # A regression keeps polling a finished submission forever; the daemon thread and bounded join keep it from hanging.
    run = threading.Thread(target=lambda: outcome.append(_run_engine(monkeypatch, tmp_path, agents=["codex", "codex"])))
    run.daemon = True
    run.start()
    run.join(30)

    assert outcome, "the runner did not return after both submissions finished"
    _result, captured = outcome[0]
    assert len(captured["pairs"]) == 2
    assert [(stage, state) for stage, state, _detail in captured["progress"]].count(("agent:codex", "complete")) == 2


def test_unset_max_cases_runs_every_staged_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path)

    assert "error" not in result
    assert "case_selection" not in result["run_config"]
    assert "max_cases" not in result["run_config"]["harbor"]
    assert captured["collect"]["expected_case_ids"] == list(CASES)
    assert all(pair["task_names"] == list(CASES) for pair in captured["pairs"])
    assert not any(stage == "case-selection" for stage, _state, _detail in captured["progress"])


def test_max_cases_runs_only_the_first_cases_in_every_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, max_cases=2)

    assert "error" not in result
    selected = ["case-001", "case-002"]
    assert len(captured["pairs"]) == 2
    for pair in captured["pairs"]:
        assert pair["task_names"] == selected
        assert pair["expected_trials"] == 2
        # Harbor discovers local tasks from the dataset directory, so the
        # unselected cases must be gone from both arms of every agent.
        assert pair["staged"] == [selected, selected]
    assert captured["collect"]["expected_cases"] == 2
    assert captured["collect"]["expected_case_ids"] == selected
    assert captured["collect"]["case_id_by_task_selector"] == {case: case for case in selected}
    assert _snapshot_ids(result) == selected
    assert result["dataset_summary"]["total_tasks"] == 2
    assert result["run_config"]["harbor"]["max_cases"] == 2
    assert result["run_config"]["case_selection"] == {
        "policy": "first_n",
        "limit": 2,
        "total": 5,
        "selected": 2,
        "skipped": 3,
        "selected_ids": selected,
    }
    persisted = json.loads((Path(result["run_dir"]) / "run_config.json").read_text(encoding="utf-8"))
    assert persisted["case_selection"] == result["run_config"]["case_selection"]
    assert ("case-selection", "complete", "running the first 2 of 5 cases (max_cases=2)") in captured["progress"]


@pytest.mark.parametrize("task_source", ["evals_json", "native_harbor"])
def test_max_cases_limits_task_preparation_before_the_first_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, task_source: str
) -> None:
    from skillevaluator.tier3.harbor import adapter
    from test_tier3_progress import _stub_runner

    _, skill = _stub_runner(monkeypatch, tmp_path, task_emitter=adapter.generate_harbor_tasks)
    (skill / "evals/config.yml").write_text(f"schema_version: 1\nharbor:\n  task_source: {task_source}\n")
    monkeypatch.setattr(runner, "load_evals_config", load_evals_config)
    (skill / "SKILL.md").write_text("---\nname: demo-skill\ndescription: Small test.\n---\nHello.\n")
    (skill / "evals/evals.json").write_text(json.dumps([{"id": case, "prompt": case} for case in CASES]))
    if task_source == "native_harbor":
        for case in CASES:
            task = skill / "evals/harbor" / f"native-{case}"
            task.mkdir(parents=True)
            (task / "instruction.md").write_text(case)
            (task / "task.toml").write_text(
                f'schema_version = "1.3"\n[task]\nname = "fixture/{case}"\n[metadata]\nentry_id = "{case}"\n[environment]\n'
            )
    prepared = []
    original = adapter._write_entry_json

    def record(task_dir, entry, with_skill, **kwargs):
        prepared.append((entry["id"], with_skill))
        return original(task_dir, entry, with_skill, **kwargs)

    monkeypatch.setattr(adapter, "_write_entry_json", record)
    result = runner.run_harbor_eval(
        skill, ["codex"], max_cases=2, output_dir=tmp_path / "results", agent_runtime_preflight=False
    )
    assert result.get("execution_status") == "succeeded", result
    assert prepared == [("case-001", True), ("case-002", True), ("case-001", False), ("case-002", False)]
    assert result["run_config"]["case_selection"]["total"] == 5
    assert _snapshot_ids(result) == ["case-001", "case-002"]


def test_max_cases_from_config_applies_and_cli_value_overrides_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  max_cases: 3\n"

    configured, configured_capture = _run_engine(monkeypatch, tmp_path / "config", config)
    overridden, overridden_capture = _run_engine(monkeypatch, tmp_path / "cli", config, max_cases=1)

    assert configured_capture["collect"]["expected_case_ids"] == ["case-001", "case-002", "case-003"]
    assert configured["run_config"]["case_selection"]["skipped"] == 2
    assert overridden_capture["collect"]["expected_case_ids"] == ["case-001"]
    assert overridden["run_config"]["case_selection"]["limit"] == 1


def test_max_cases_larger_than_the_suite_keeps_every_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, max_cases=10)

    assert captured["collect"]["expected_case_ids"] == list(CASES)
    assert _snapshot_ids(result) == list(CASES)
    assert result["run_config"]["case_selection"]["selected"] == 5
    assert result["run_config"]["case_selection"]["skipped"] == 0


@pytest.mark.parametrize("value", [0, -3, True])
def test_invalid_max_cases_is_rejected_before_staging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    value: object,
) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, max_cases=value)

    assert result["error"] == ["max_cases must be >= 1"]
    assert captured["pairs"] == []


def test_max_cases_is_configurable_per_skill(tmp_path: Path) -> None:
    skill = tmp_path / "skill"
    (skill / "evals").mkdir(parents=True)
    config_path = skill / "evals" / "config.yml"

    config_path.write_text("schema_version: 1\nharbor:\n  max_cases: 6\n", encoding="utf-8")
    config, _path = load_evals_config(skill)
    assert config["harbor"]["max_cases"] == 6

    for invalid in ("0", "true", "two"):
        config_path.write_text(f"schema_version: 1\nharbor:\n  max_cases: {invalid}\n", encoding="utf-8")
        with pytest.raises(EvalsConfigError, match=r"harbor\.max_cases"):
            load_evals_config(skill)


def test_payload_carries_the_recorded_case_selection() -> None:
    agents = {
        "codex": {
            "model": "test-model",
            "execution_status": "succeeded",
            "with_skill": {"overall": 0.8},
            "without_skill": {"overall": 0.4},
        }
    }
    selection = {"policy": "first_n", "limit": 2, "total": 5, "selected": 2, "skipped": 3, "selected_ids": ["a", "b"]}

    limited = build_agent_eval_payload("demo", agents, run_config={"case_selection": selection})
    unlimited = build_agent_eval_payload("demo", agents, run_config={})

    expected = {"policy": "first_n", "limit": 2, "total": 5, "selected": 2, "skipped": 3}
    assert limited is not None
    assert limited["case_selection"] == expected
    assert limited["summary"]["case_selection"] == expected
    assert unlimited is not None
    assert "case_selection" not in unlimited
    assert "case_selection" not in unlimited["summary"]


@pytest.mark.parametrize("command", [["evaluate"], ["tier3", "evaluate"]])
def test_evaluate_forwards_max_cases(monkeypatch: pytest.MonkeyPatch, command: list[str]) -> None:
    from skillevaluator.evaluation import EvaluationService

    captured: dict[str, Any] = {}

    def _fake_evaluate(self, options, *, progress_reporter=None):
        captured["options"] = options
        return {"execution_status": "succeeded", "execution_errors": []}

    monkeypatch.setattr(EvaluationService, "evaluate", _fake_evaluate, raising=True)
    result = CliRunner().invoke(cli, [*command, str(FIXTURE), "--progress", "off", "--max-cases", "3"])

    assert result.exit_code == 0, result.output
    assert captured["options"].engine_kwargs()["max_cases"] == 3


def test_evaluate_rejects_a_non_positive_max_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.evaluation import EvaluationService

    def _unreachable(self, options, *, progress_reporter=None):
        raise AssertionError("the engine must not run with an invalid case limit")

    monkeypatch.setattr(EvaluationService, "evaluate", _unreachable, raising=True)
    result = CliRunner().invoke(cli, ["tier3", "evaluate", str(FIXTURE), "--max-cases", "0"])

    assert result.exit_code == 2
    assert "Invalid value for '--max-cases'" in result.output


def test_validate_forwards_max_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from skillevaluator import cli as cli_module
    from skillevaluator.models.result import ValidationResult

    captured: dict[str, Any] = {}

    def _tier3(*_args: Any, **kwargs: Any) -> ValidationResult:
        captured.update(kwargs)
        result = ValidationResult(validator_name="AGENT_EVAL")
        result.add_success("agent_eval", "ok")
        return result

    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", _tier3)
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            "--no-autopilot",
            str(FIXTURE),
            "--no-llm",
            "--no-tier2",
            "--tier3",
            "--max-cases",
            "4",
            "--checks",
            "schema",
            "--output-dir",
            str(tmp_path / "reports"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["max_cases"] == 4


def _assert_selected(result: dict[str, Any], captured: dict[str, Any], selected: list[str]) -> None:
    assert "error" not in result
    assert len(captured["pairs"]) == 2
    for pair in captured["pairs"]:
        assert pair["task_names"] == selected
        assert pair["expected_trials"] == len(selected)
        assert pair["staged"] == [selected, selected]
    assert captured["collect"]["expected_case_ids"] == selected
    assert _snapshot_ids(result) == selected


def test_case_ids_run_matching_cases_in_both_arms(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, case_ids=["case-001", "case-00[24]"])

    selected = ["case-001", "case-002", "case-004"]
    _assert_selected(result, captured, selected)
    assert "max_cases" not in result["run_config"]["harbor"]
    assert result["run_config"]["case_selection"] == {
        "policy": "by_id",
        "total": 5,
        "selected": 3,
        "skipped": 2,
        "selected_ids": selected,
    }
    persisted = json.loads((Path(result["run_dir"]) / "run_config.json").read_text(encoding="utf-8"))
    assert persisted["case_selection"] == result["run_config"]["case_selection"]
    assert ("case-selection", "complete", "running 3 of 5 cases (by_id)") in captured["progress"]


def test_unknown_case_id_lists_known_ids_before_any_pair(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, case_ids=["case-001", "missing"])

    assert result["error"]
    message = result["error"][0]
    assert "missing" in message
    for case_id in CASES:
        assert case_id in message
    assert captured["pairs"] == []


def test_case_ids_conflict_with_max_cases_before_any_pair(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, case_ids=["case-001"], max_cases=1)

    assert result["error"] == ["--case and --max-cases are mutually exclusive"]
    assert captured["pairs"] == []


def test_cli_case_ids_override_configured_max_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  max_cases: 2\n"
    result, captured = _run_engine(monkeypatch, tmp_path, config, case_ids=["case-004"])

    _assert_selected(result, captured, ["case-004"])
    assert "max_cases" not in result["run_config"]["harbor"]
    assert result["run_config"]["case_selection"]["policy"] == "by_id"


def test_cli_max_cases_overrides_harbor_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  cases:\n    - case-005\n"
    result, captured = _run_engine(monkeypatch, tmp_path, config, max_cases=2)

    _assert_selected(result, captured, ["case-001", "case-002"])
    assert result["run_config"]["case_selection"]["policy"] == "first_n"


def test_rerun_failed_overrides_configured_selectors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _write_retained_run(
        tmp_path / "results", {"opencode": _prior_cases(failed=True), "codex": _prior_cases(failed=False)}
    )
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  max_cases: 1\n"
    result, captured = _run_engine(monkeypatch, tmp_path, config, rerun_failed="latest")

    _assert_selected(result, captured, ["case-001", "case-004"])
    assert result["run_config"]["case_selection"]["policy"] == "rerun_failed"


def test_cli_case_ids_override_harbor_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  cases:\n    - case-005\n"
    result, captured = _run_engine(monkeypatch, tmp_path, config, case_ids=["case-002"])

    _assert_selected(result, captured, ["case-002"])
    assert result["run_config"]["case_selection"]["policy"] == "by_id"


def test_harbor_cases_select_matching_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = "schema_version: 1\nharbor:\n  task_source: evals_json\n  cases:\n    - case-00[13]\n"
    result, captured = _run_engine(monkeypatch, tmp_path, config)

    _assert_selected(result, captured, ["case-001", "case-003"])
    assert result["run_config"]["case_selection"]["policy"] == "by_id"
    assert result["run_config"]["case_selection"]["selected_ids"] == ["case-001", "case-003"]


def _write_retained_run(
    root: Path,
    agent_cases: dict[str, dict[str, dict[str, Any]]],
    *,
    expected_case_ids: list[str] | None = None,
    skill_name: str | None = None,
    dataset_digest: str | None = None,
) -> Path:
    run = root / "20260101_120000"
    run.mkdir(parents=True)
    (run / "run_config.json").write_text(
        json.dumps({"agents": {agent: {"model": "test-model"} for agent in agent_cases}}),
        encoding="utf-8",
    )
    payload: dict[str, Any] = {
        "run_id": run.name,
        "expected_case_ids": list(CASES) if expected_case_ids is None else expected_case_ids,
        "agents": {
            agent: {
                "output_dir": str(run / agent),
                "conditions": {"with_skill": {"execution_status": "succeeded"}},
                "pass_at_k": {"with_skill": {"cases": cases}},
            }
            for agent, cases in agent_cases.items()
        },
    }
    if skill_name is not None:
        payload["skill_name"] = skill_name
    if dataset_digest is not None:
        payload["dataset_digest"] = dataset_digest
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    return run


def _prior_cases(*, failed: bool) -> dict[str, dict[str, Any]]:
    cases = {case_id: {"passed": True, "attempts": [{"passed": True}]} for case_id in CASES}
    if failed:
        cases["case-001"] = {"passed": False, "attempts": [{"passed": False}]}
        cases["case-004"] = {"passed": False, "attempts": [], "attempts_missing": 1}
    return cases


def _codex_failures() -> dict[str, dict[str, Any]]:
    cases = _prior_cases(failed=False)
    cases["case-003"] = {"passed": False, "attempts": [{"passed": False}]}
    return cases


def test_rerun_failed_latest_runs_only_the_failed_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = _write_retained_run(
        tmp_path / "results",
        {"opencode": _prior_cases(failed=True), "codex": _prior_cases(failed=False)},
        skill_name="demo",
        dataset_digest="sha256:source-digest",
    )

    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest")

    selected = ["case-001", "case-004"]
    _assert_selected(result, captured, selected)
    assert result["run_config"]["case_selection"] == {
        "policy": "rerun_failed",
        "total": 5,
        "selected": 2,
        "skipped": 3,
        "selected_ids": selected,
        "source_run": {
            "run_id": "20260101_120000",
            "run_dir": str(source.resolve()),
            "dataset_digest": "sha256:source-digest",
        },
    }
    assert any(
        stage == "case-selection"
        and state == "complete"
        and "running 2 of 5 cases (rerun_failed from 20260101_120000)" in detail
        and "dataset digest changed since source run" in detail
        for stage, state, detail in captured["progress"]
    )


def test_rerun_failed_refuses_source_run_for_different_skill(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _write_retained_run(
        tmp_path / "results",
        {"opencode": _prior_cases(failed=True), "codex": _prior_cases(failed=False)},
        skill_name="other-skill",
    )

    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest")

    assert result["error"]
    assert "other-skill" in result["error"][0]
    assert "demo" in result["error"][0]
    assert captured["pairs"] == []


@pytest.mark.parametrize(
    ("recorded_target", "recorded_name", "accepted"),
    [
        ("Demo", "demo", True),
        (None, "demo", True),
        ("demo", "demo", False),
        (None, "DEMO", False),
    ],
    ids=["canonical-match", "typed-alias", "canonical-mismatch", "different-case-alias"],
)
def test_rerun_failed_checks_canonical_and_typed_skill_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recorded_target: str | None,
    recorded_name: str,
    accepted: bool,
) -> None:
    # The test engine receives the typed path "demo"; the canonical directory
    # name is "Demo" on a case-insensitive filesystem.
    source = _write_retained_run(
        tmp_path / "results",
        {"opencode": _prior_cases(failed=True), "codex": _prior_cases(failed=False)},
        skill_name=recorded_name,
    )
    payload = json.loads((source / "result.json").read_text(encoding="utf-8"))
    payload["publication_target"] = {"skill_name": recorded_target} if recorded_target else None
    (source / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr("skillevaluator.publication_identity.publication_target_name", lambda _path: "Demo")

    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest")

    if accepted:
        assert not result.get("error")
        _assert_selected(result, captured, ["case-001", "case-004"])
    else:
        assert f"for skill {recorded_target or recorded_name!r}, not 'Demo'" in result["error"][0]
        assert captured["pairs"] == []


def test_rerun_failed_from_partial_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = _write_retained_run(tmp_path / "results", {"opencode": _prior_cases(failed=True)})
    partial, _ = _run_engine(monkeypatch, tmp_path, agents=["opencode"], rerun_failed="latest")
    selected = partial["run_config"]["case_selection"]["selected_ids"]
    assert selected == ["case-001", "case-004"]

    # Supply retained outcomes for the mocked Harbor execution.
    payload = json.loads(Path(partial["result_path"]).read_text())
    payload["agents"] = json.loads((source / "result.json").read_text())["agents"]
    arm = payload["agents"]["opencode"]["pass_at_k"]["with_skill"]
    arm["cases"] = {key: arm["cases"][key] for key in selected}
    Path(partial["result_path"]).write_text(json.dumps(payload))

    result, captured = _run_engine(
        monkeypatch, tmp_path / "second", agents=["opencode"], rerun_failed=str(partial["run_dir"])
    )
    assert result["run_config"]["case_selection"]["selected_ids"] == selected
    detail = next(d for stage, state, d in captured["progress"] if stage == "case-selection" and state == "complete")
    assert "source run covered 2 of 5 cases" in detail
    assert "added since source run" not in detail
    assert "dataset digest changed" not in detail


def test_partial_source_drift_reports_removed_cases() -> None:
    note = runner._rerun_dataset_drift_note(["old"], "before", ["new"], "after", (0, 1))
    assert note == "source run covered 0 of 1 case; 1 case removed since source run"


@pytest.mark.parametrize(
    ("additional_ids", "growth"),
    [
        (["case-006"], "1 more case"),
        (["case-006", "case-007"], "2 more cases"),
    ],
    ids=["one-addition", "two-additions"],
)
def test_partial_source_drift_reports_net_dataset_growth(additional_ids: list[str], growth: str) -> None:
    note = runner._rerun_dataset_drift_note(
        ["case-001", "case-002", "case-003"], "before", [*CASES, *additional_ids], "after", (3, 5)
    )
    assert note == f"source run covered 3 of 5 cases; dataset now has {growth} than at the source run"


def test_rerun_failed_reports_dataset_drift_and_removed_failed_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Added cases since source run are noted in case-selection progress detail.
    _write_retained_run(
        tmp_path / "results",
        {
            "opencode": {
                "case-001": {"passed": False, "attempts": [{"passed": False}]},
                "case-002": {"passed": True, "attempts": [{"passed": True}]},
            },
            "codex": {
                "case-001": {"passed": True, "attempts": [{"passed": True}]},
                "case-002": {"passed": True, "attempts": [{"passed": True}]},
            },
        },
        expected_case_ids=["case-001", "case-002"],
        skill_name="demo",
    )

    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest")
    _assert_selected(result, captured, ["case-001"])
    assert any(
        stage == "case-selection"
        and state == "complete"
        and "3 cases added since source run were not part of it" in detail
        for stage, state, detail in captured["progress"]
    )

    # A failed case removed from the dataset explains that the dataset changed since that run.
    drift_tmp = tmp_path / "removed"
    _write_retained_run(
        drift_tmp / "results",
        {
            "opencode": {"case-deleted": {"passed": False, "attempts": [{"passed": False}]}},
            "codex": {"case-deleted": {"passed": True, "attempts": [{"passed": True}]}},
        },
        expected_case_ids=["case-deleted"],
        skill_name="demo",
    )
    missing_result, missing_captured = _run_engine(monkeypatch, drift_tmp, rerun_failed="latest")
    assert missing_result["error"]
    assert "Unknown failed case id: case-deleted" in missing_result["error"][0]
    assert "the dataset changed since that run" in missing_result["error"][0]
    assert missing_captured["pairs"] == []


def test_full_dataset_case_selector_preserves_baseline_compatibility(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from skillevaluator.tier3.baseline_store import comparison_mismatches

    full_result, _ = _run_engine(monkeypatch, tmp_path / "full")
    wildcard_result, _ = _run_engine(monkeypatch, tmp_path / "wildcard", case_ids=["*"])
    partial_result, _ = _run_engine(monkeypatch, tmp_path / "partial", case_ids=["case-001"])

    assert "error" not in full_result
    assert "error" not in wildcard_result
    assert "error" not in partial_result
    # Provenance keeps the selector, while baseline comparison compares selected ids and staged digests.
    assert wildcard_result["run_config"]["case_selection"]["policy"] == "by_id"
    assert wildcard_result["run_config"]["case_selection"]["skipped"] == 0
    assert comparison_mismatches(wildcard_result["comparison_identity"], full_result["comparison_identity"]) == []
    # A partial subset must still fail baseline comparison against the full suite.
    partial_mismatches = comparison_mismatches(
        partial_result["comparison_identity"], full_result["comparison_identity"]
    )
    assert any("dataset changed" in reason for reason in partial_mismatches)


def test_rerun_failed_reads_only_the_failures_of_the_agents_being_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_retained_run(tmp_path / "results", {"opencode": _prior_cases(failed=True), "codex": _codex_failures()})

    result, captured = _run_engine(monkeypatch, tmp_path, agents=["codex"], rerun_failed="latest")

    assert "error" not in result
    assert [pair["task_names"] for pair in captured["pairs"]] == [["case-003"]]
    assert result["run_config"]["case_selection"]["selected_ids"] == ["case-003"]


def test_rerun_failed_rejects_an_agent_missing_from_the_source_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_retained_run(tmp_path / "results", {"opencode": _prior_cases(failed=True)})

    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest")

    assert result["error"]
    assert "Agent codex is not in run 20260101_120000" in result["error"][0]
    assert captured["pairs"] == []


def test_rerun_failed_matches_stored_ids_literally(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cases = _prior_cases(failed=False)
    cases["*"] = {"passed": False, "attempts": [{"passed": False}]}
    cases["case-00?"] = {"passed": False, "attempts": [{"passed": False}]}
    cases["case-002"] = {"passed": False, "attempts": [{"passed": False}]}
    _write_retained_run(tmp_path / "results", {"opencode": cases, "codex": _prior_cases(failed=False)})

    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest")

    _assert_selected(result, captured, ["case-002"])


def test_rerun_failed_with_nothing_failed_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _write_retained_run(
        tmp_path / "results", {"opencode": _prior_cases(failed=False), "codex": _prior_cases(failed=False)}
    )

    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest")

    assert result["error"]
    assert "No failed, errored, or unscored" in result["error"][0]
    assert captured["pairs"] == []


def test_rerun_failed_missing_run_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="does-not-exist")

    assert result["error"]
    assert "Retained run not found: does-not-exist" in result["error"][0]
    assert captured["pairs"] == []


def test_rerun_failed_conflicts_with_max_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result, captured = _run_engine(monkeypatch, tmp_path, rerun_failed="latest", max_cases=1)

    assert result["error"] == ["--rerun-failed and --max-cases are mutually exclusive"]
    assert captured["pairs"] == []


@pytest.mark.parametrize(
    ("selection", "expected_summary", "message"),
    [
        pytest.param(
            {"policy": "by_id", "selected_ids": ["case-001", "case-004"]},
            {"policy": "by_id", "limit": None},
            "Tier 3 ran only 2 of 5 cases selected by id (--case or harbor.cases); "
            "a partial suite is not publication evidence.",
            id="by-id",
        ),
        pytest.param(
            {"policy": "rerun_failed", "selected_ids": ["case-001", "case-004"], "source_run": "20260101_120000"},
            {"policy": "rerun_failed", "limit": None, "source_run": "20260101_120000"},
            "Tier 3 reran only 2 of 5 cases, those not passed in run 20260101_120000 (--rerun-failed); "
            "a partial suite is not publication evidence.",
            id="rerun-failed",
        ),
        pytest.param(
            {"policy": "skill_balanced", "limit": 2, "selected_ids": ["case-001", "case-005"]},
            {"policy": "skill_balanced", "limit": 2},
            "Tier 3 sampled 2 of 5 cases across skills and controls (max_cases); "
            "a partial suite is not publication evidence.",
            id="skill-balanced",
        ),
        pytest.param(
            {"policy": "first_n", "limit": 2, "selected_ids": ["case-001", "case-002"]},
            {"policy": "first_n", "limit": 2},
            "Tier 3 ran only the first 2 of 5 cases (max_cases); a partial suite is not publication evidence.",
            id="first-n",
        ),
    ],
)
def test_partial_selection_payload_names_its_policy(
    selection: dict[str, Any], expected_summary: dict[str, Any], message: str
) -> None:
    from skillevaluator.reporting.base import agent_eval_case_selection_issue

    agents = {
        "codex": {
            "model": "test-model",
            "execution_status": "succeeded",
            "with_skill": {"overall": 0.8},
            "without_skill": {"overall": 0.4},
        }
    }
    recorded = {**selection, "total": 5, "selected": 2, "skipped": 3}
    payload = build_agent_eval_payload("demo", agents, run_config={"case_selection": recorded})

    assert payload is not None
    assert payload["case_selection"] == {**expected_summary, "total": 5, "selected": 2, "skipped": 3}
    assert "selected_ids" not in payload["case_selection"]
    assert agent_eval_case_selection_issue(payload) == message


@pytest.mark.parametrize("command", [["evaluate"], ["tier3", "evaluate"]])
def test_evaluate_forwards_case_and_rerun_failed(monkeypatch: pytest.MonkeyPatch, command: list[str]) -> None:
    from skillevaluator.evaluation import EvaluationService

    captured: dict[str, Any] = {}

    def _fake_evaluate(self, options, *, progress_reporter=None):
        captured["options"] = options
        return {"execution_status": "succeeded", "execution_errors": []}

    monkeypatch.setattr(EvaluationService, "evaluate", _fake_evaluate, raising=True)
    runner = CliRunner()
    by_id = runner.invoke(
        cli,
        [*command, str(FIXTURE), "--progress", "off", "--case", "case-001", "--case", "api-*"],
    )
    assert by_id.exit_code == 0, by_id.output
    assert captured["options"].case_ids == ["case-001", "api-*"]
    assert captured["options"].rerun_failed is None

    rerun = runner.invoke(cli, [*command, str(FIXTURE), "--progress", "off", "--rerun-failed", "latest"])
    assert rerun.exit_code == 0, rerun.output
    assert captured["options"].case_ids is None
    assert captured["options"].rerun_failed == "latest"


def test_evaluate_rejects_case_with_max_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.evaluation import EvaluationService

    def _unreachable(self, options, *, progress_reporter=None):
        raise AssertionError("the engine must not run when case selectors conflict")

    monkeypatch.setattr(EvaluationService, "evaluate", _unreachable, raising=True)
    result = CliRunner().invoke(
        cli,
        ["tier3", "evaluate", str(FIXTURE), "--case", "case-001", "--max-cases", "1", "--progress", "off"],
    )

    assert result.exit_code == 2
    assert "--case and --max-cases are mutually exclusive" in result.output


def test_validate_forwards_case_and_rerun_failed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from skillevaluator import cli as cli_module
    from skillevaluator.models.result import ValidationResult

    captured: dict[str, Any] = {}

    def _tier3(*_args: Any, **kwargs: Any) -> ValidationResult:
        captured.update(kwargs)
        result = ValidationResult(validator_name="AGENT_EVAL")
        result.add_success("agent_eval", "ok")
        return result

    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", _tier3)
    base = [
        "validate",
        "--no-autopilot",
        str(FIXTURE),
        "--no-llm",
        "--no-tier2",
        "--tier3",
        "--checks",
        "schema",
        "--output-dir",
        str(tmp_path / "reports"),
    ]
    by_id = CliRunner().invoke(cli, [*base, "--case", "case-001", "--case", "b-*"])
    assert by_id.exit_code == 0, by_id.output
    assert captured["case_ids"] == ("case-001", "b-*")
    assert captured["rerun_failed"] is None

    captured.clear()
    rerun = CliRunner().invoke(cli, [*base, "--rerun-failed", "latest"])
    assert rerun.exit_code == 0, rerun.output
    assert captured["rerun_failed"] == "latest"
    assert captured["case_ids"] == ()

    conflict = CliRunner().invoke(cli, [*base, "--case", "case-001", "--max-cases", "1"])
    assert conflict.exit_code == 2
    assert "--case and --max-cases are mutually exclusive" in conflict.output


@pytest.mark.parametrize(
    ("selection", "expected_label"),
    [
        pytest.param(
            {"policy": "by_id", "total": 5, "selected": 3, "skipped": 2, "selected_ids": ["a", "b", "c"]},
            "Ran 3 of 5 cases (by_id); score and lift cover only these cases.",
            id="by-id",
        ),
        pytest.param(
            {
                "policy": "rerun_failed",
                "total": 5,
                "selected": 1,
                "skipped": 4,
                "selected_ids": ["a"],
                "source_run": {"run_id": "20260101_120000", "run_dir": "/tmp/20260101_120000"},
            },
            "Reran 1 of 5 cases from run 20260101_120000; score and lift cover only these cases.",
            id="rerun-failed",
        ),
        pytest.param(
            {"policy": "first_n", "limit": 2, "total": 5, "selected": 2, "skipped": 3},
            "Ran 2 of 5 cases (max_cases); score and lift cover only these cases.",
            id="max-cases",
        ),
    ],
)
def test_partial_case_selection_label_appears_in_cli_markdown_benchmark_and_html_reports(
    selection: dict[str, Any], expected_label: str
) -> None:
    import io

    from rich.console import Console

    from skillevaluator.models.result import ValidationResult
    from skillevaluator.reporting.benchmark import BenchmarkReporter
    from skillevaluator.reporting.cli import CLIReporter
    from skillevaluator.reporting.html import HTMLReporter
    from skillevaluator.reporting.markdown import MarkdownReporter
    from skillevaluator.tier3.result_display import render_evaluation_result

    agents = {
        "codex": {
            "model": "test-model",
            "execution_status": "succeeded",
            "with_skill": {"overall": 0.8},
            "without_skill": {"overall": 0.4},
        }
    }
    payload = build_agent_eval_payload("demo", agents, run_config={"case_selection": selection})
    assert payload is not None

    validation = ValidationResult(validator_name="AGENT_EVAL", metadata={"agent_eval": payload})
    validation.add_success("agent_eval", "Tier 3 completed")

    # 1. tier3 evaluate CLI summary (result_display)
    eval_console = Console(file=io.StringIO(), width=160, force_terminal=False)
    render_evaluation_result(
        {"execution_status": "succeeded", "agents": {}, "run_config": {"case_selection": selection}},
        console=eval_console,
    )
    assert expected_label in eval_console.file.getvalue()

    # 2. validate --tier3 CLI reporter
    cli_console = Console(file=io.StringIO(), width=160, force_terminal=False)
    CLIReporter(console=cli_console).print_all([validation])
    assert expected_label in cli_console.file.getvalue()

    # 3. Markdown report header
    markdown_out = MarkdownReporter().render_all([validation])
    assert expected_label in markdown_out

    # 4. tier3-benchmark.md
    benchmark_out = BenchmarkReporter(skill_name="demo", report_scope="tier3").render_all([validation])
    assert expected_label.replace("_", "\\_") in benchmark_out
    # The count also sits under the first line, so the top never reads as a full-suite pass.
    header = benchmark_out.split("# Skill Benchmark:", 1)[0]
    assert header.startswith("> **Tier 3")
    assert expected_label.replace("_", "\\_") in header

    # 5. HTML report
    html_out = HTMLReporter(report_scope="tier3", tabs=[{"id": "tier3", "label": "Tier 3"}]).render_all([validation])
    assert expected_label in html_out


def test_full_case_selection_omits_partial_run_label() -> None:
    import io

    from rich.console import Console

    from skillevaluator.models.result import ValidationResult
    from skillevaluator.reporting.markdown import MarkdownReporter
    from skillevaluator.tier3.result_display import render_evaluation_result

    full_selection = {"policy": "by_id", "total": 5, "selected": 5, "skipped": 0, "selected_ids": list(CASES)}
    agents = {
        "codex": {
            "model": "test-model",
            "execution_status": "succeeded",
            "with_skill": {"overall": 0.8},
            "without_skill": {"overall": 0.4},
        }
    }
    payload = build_agent_eval_payload("demo", agents, run_config={"case_selection": full_selection})
    assert payload is not None
    validation = ValidationResult(validator_name="AGENT_EVAL", metadata={"agent_eval": payload})
    validation.add_success("agent_eval", "Tier 3 completed")

    eval_console = Console(file=io.StringIO(), width=160, force_terminal=False)
    render_evaluation_result(
        {"execution_status": "succeeded", "agents": {}, "run_config": {"case_selection": full_selection}},
        console=eval_console,
    )
    assert "score and lift cover only these cases" not in eval_console.file.getvalue()
    assert "score and lift cover only these cases" not in MarkdownReporter().render_all([validation])


def test_offline_cli_validate_case_and_evaluate_rerun_failed_reach_harbor_eval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from functools import partial
    from types import SimpleNamespace

    from skillevaluator.evaluation import tier3_report
    from skillevaluator.evaluation.tier3_report import render_agent_eval_html_report
    from skillevaluator.tier3 import commands
    from tier3.test_private_runtime_report_acceptance import _harbor_result

    skill = tmp_path / "offline-skill"
    (skill / "evals").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: offline-skill\ndescription: Use this skill when testing offline CLI selection.\n---\n"
        "# Offline Skill\n\nFollow instructions.\n",
        encoding="utf-8",
    )
    (skill / "evals" / "evals.json").write_text(
        json.dumps(
            {
                "skill_name": "offline-skill",
                "evals": [
                    {"id": "case-001", "prompt": "First prompt.", "expected_output": "First output."},
                    {"id": "case-002", "prompt": "Second prompt.", "expected_output": "Second output."},
                    {"id": "case-003", "prompt": "Third prompt.", "expected_output": "Third output."},
                ],
            }
        ),
        encoding="utf-8",
    )

    provider = ProviderConfig(
        provider="anthropic",
        model="claude-sonnet-4-6",
        api_key="offline-fixture-credential",
        base_url="https://provider.example.invalid",
        litellm_model="anthropic/claude-sonnet-4-6",
    )
    monkeypatch.setattr(commands, "resolve_llm_provider", lambda: provider)
    monkeypatch.setattr(runner, "resolve_llm_provider", lambda: provider)
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kwargs: [])
    monkeypatch.setattr(
        runtime_preflight,
        "probe_model",
        lambda selected: SimpleNamespace(
            ok=True,
            provider=selected.provider,
            model=selected.model,
            detail="offline fixture",
            failure_kind=None,
            http_status=None,
        ),
    )
    monkeypatch.setattr(
        runner, "render_agent_eval_html_report", partial(render_agent_eval_html_report, use_llm_judge=False)
    )
    monkeypatch.setattr(
        tier3_report,
        "agent_eval_result_from_run",
        partial(tier3_report.agent_eval_result_from_run, use_llm_judge=False),
    )

    launches: list[tuple[str, list[str]]] = []

    def fake_harbor(**kwargs: Any) -> tuple[bool, str]:
        tasks = sorted(path for path in kwargs["dataset"].iterdir() if path.is_dir())
        launches.append((kwargs["job_name"].rsplit("-", 1)[-1], [path.name for path in tasks]))
        job = kwargs["jobs_dir"] / kwargs["job_name"]
        _harbor_result(job, tasks, kwargs["n_attempts"])
        return True, ""

    monkeypatch.setattr(runner, "_run_harbor", fake_harbor)

    results_root = tmp_path / "results"
    validate_outcome = CliRunner().invoke(
        cli,
        [
            "validate",
            "--no-autopilot",
            str(skill),
            "--no-llm",
            "--no-tier2",
            "--tier3",
            "--checks",
            "schema",
            "--agents",
            "claude-code",
            "--env-mode",
            "docker",
            "--n-attempts",
            "1",
            "--case",
            "case-002",
            "--results-dir",
            str(results_root),
            "--output-dir",
            str(tmp_path / "reports"),
        ],
    )
    assert validate_outcome.exit_code == 0, validate_outcome.output
    assert sorted(launches) == [("with", ["case-002"]), ("without", ["case-002"])]
    normalized_validate_output = " ".join(validate_outcome.output.replace("│", " ").split())
    assert "Ran 1 of 3 cases (by_id); score and lift cover only these cases." in normalized_validate_output

    # Now seed a completed retained run where only case-003 failed, and run `tier3 evaluate --rerun-failed latest`.
    rerun_results_root = tmp_path / "rerun-results"
    per_skill_root = rerun_results_root / "offline-skill"
    prior = per_skill_root / "20000101_000000"
    prior.mkdir(parents=True)
    (prior / "run_config.json").write_text(
        json.dumps({"agents": {"claude-code": {"model": "claude-sonnet-4-6"}}}),
        encoding="utf-8",
    )
    (prior / "result.json").write_text(
        json.dumps(
            {
                "run_id": prior.name,
                "skill_name": "offline-skill",
                "dataset_digest": "sha256:prior-digest",
                "expected_case_ids": ["case-001", "case-002", "case-003"],
                "agents": {
                    "claude-code": {
                        "output_dir": str(prior / "claude-code"),
                        "conditions": {"with_skill": {"execution_status": "succeeded"}},
                        "pass_at_k": {
                            "with_skill": {
                                "cases": {
                                    "case-001": {"passed": True, "attempts": [{"passed": True}]},
                                    "case-002": {"passed": True, "attempts": [{"passed": True}]},
                                    "case-003": {"passed": False, "attempts": [{"passed": False}]},
                                }
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    launches.clear()
    rerun_outcome = CliRunner().invoke(
        cli,
        [
            "tier3",
            "evaluate",
            str(skill),
            "--agents",
            "claude-code",
            "--env-mode",
            "docker",
            "--n-attempts",
            "1",
            "--rerun-failed",
            "latest",
            "--results-dir",
            str(rerun_results_root),
            "--progress",
            "off",
        ],
    )
    assert rerun_outcome.exit_code == 0, rerun_outcome.output
    assert sorted(launches) == [("with", ["case-003"]), ("without", ["case-003"])]
    assert f"Reran 1 of 3 cases from run {prior.name}; score and lift cover only these cases." in rerun_outcome.output


def test_offline_evaluate_plugin_bundle_with_case_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tier3.test_private_runtime_report_acceptance import _harbor_result, _offline_engine, _prepared, _trajectory

    bundle_root = tmp_path / "bundle"
    _prepared(bundle_root)
    _offline_engine(monkeypatch)

    launches: list[tuple[str, list[str]]] = []

    def launch_selected(**kwargs: Any) -> tuple[bool, str]:
        tasks = sorted(path for path in kwargs["dataset"].iterdir() if path.is_dir())
        variant = kwargs["job_name"].rsplit("-", 1)[-1]
        launches.append((variant, [path.name for path in tasks]))
        job = kwargs["jobs_dir"] / kwargs["job_name"]
        _harbor_result(job, tasks, kwargs["n_attempts"])
        for trial in job.iterdir():
            if not trial.is_dir():
                continue
            if variant != "without":
                startup_path = trial / "agent/claude-code.txt"
                startup = json.loads(startup_path.read_text(encoding="utf-8"))
                startup["skills"] = (
                    ["acceptance:member", "acceptance:support"] if variant == "with" else ["member", "support"]
                )
                startup_path.write_text(json.dumps(startup) + "\n", encoding="utf-8")
            (trial / "agent/trajectory.json").write_text(json.dumps(_trajectory(variant)), encoding="utf-8")
        return True, ""

    monkeypatch.setattr(runner, "_run_harbor", launch_selected)

    results_root = tmp_path / "results"
    outcome = CliRunner().invoke(
        cli,
        [
            "tier3",
            "evaluate-plugin",
            str(bundle_root),
            "-a",
            "claude-code",
            "--env-mode",
            "docker",
            "--n-attempts",
            "1",
            "--n-concurrent",
            "1",
            "--case",
            "member-case-1",
            "--case",
            "member-case-2",
            "--progress",
            "off",
            "--results-dir",
            str(results_root),
        ],
    )
    assert outcome.exit_code == 0, outcome.output
    assert launches
    assert all(task_names == ["member-case-1", "member-case-2"] for _variant, task_names in launches)
    [run_dir] = [path for path in (results_root / "bundle").iterdir() if path.is_dir() and not path.is_symlink()]
    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert run_config["case_selection"]["policy"] == "by_id"
    assert run_config["case_selection"]["selected_ids"] == ["member-case-1", "member-case-2"]
    assert "Ran 2 of 5 cases (by_id); score and lift cover only these cases." in outcome.output
