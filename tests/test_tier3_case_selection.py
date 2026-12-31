# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Case-id matching and failed-case extraction for Tier 3 selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillevaluator.evaluation.options import EvaluationOptions
from skillevaluator.tier3 import case_selection
from skillevaluator.tier3.harbor import runner
from skillevaluator.tier3.plugin_prepare import DatasetCase
from skillevaluator.tier3.plugin_workflow import _cases_the_run_will_use, _pin_rerun_source

KNOWN = ["case-001", "case-002", "api-1", "API-1", "other"]


def test_match_case_ids_preserves_dataset_order_and_is_case_sensitive() -> None:
    assert case_selection.match_case_ids(["api-*", "case-001"], KNOWN) == ["case-001", "api-1"]
    assert case_selection.match_case_ids(
        ["case-00[24]", "case-001"],
        ["case-001", "case-002", "case-003", "case-004"],
    ) == ["case-001", "case-002", "case-004"]
    with pytest.raises(ValueError, match=r"Unknown case id: nope") as raised:
        case_selection.match_case_ids(["case-001", "nope"], KNOWN)
    for case_id in KNOWN:
        assert case_id in str(raised.value)
    with pytest.raises(ValueError, match="API-\\*"):
        case_selection.match_case_ids(["API-*"], ["api-1"])


def test_match_case_ids_rejects_a_bare_string_and_an_empty_pattern() -> None:
    with pytest.raises(ValueError, match="list of patterns"):
        case_selection.normalize_case_patterns("case-001")
    with pytest.raises(ValueError, match="non-empty"):
        case_selection.normalize_case_patterns(["  "])
    assert case_selection.normalize_case_patterns(()) is None
    assert case_selection.normalize_rerun_failed("  latest  ") == "latest"
    with pytest.raises(ValueError, match="run id, path, or latest"):
        case_selection.normalize_rerun_failed("   ")


def test_select_staged_cases_prunes_only_skipped_selectors(tmp_path: Path) -> None:
    kept = tmp_path / "case-001"
    skipped = tmp_path / "case-002"
    unrelated = tmp_path / "notes"
    for path in (kept, skipped, unrelated):
        path.mkdir()
    record = runner._select_staged_cases(
        ["case-001", "case-002"],
        {"case-001": "alpha", "case-002": "beta"},
        [kept, skipped, unrelated],
        ["case-001"],
        policy="by_id",
    )

    assert kept.is_dir()
    assert unrelated.is_dir()
    assert not skipped.exists()
    assert record == {
        "policy": "by_id",
        "total": 2,
        "selected": 1,
        "skipped": 1,
        "selected_ids": ["alpha"],
    }
    limited = runner._limit_staged_cases(
        ["case-001"],
        {"case-001": "alpha"},
        [kept],
        max_cases=1,
    )
    assert limited["policy"] == "first_n"
    assert limited["limit"] == 1


def _write_run(
    root: Path,
    name: str,
    agents: dict,
    *,
    expected: list[str] | None = None,
) -> Path:
    run = root / name
    run.mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({"agents": {"opencode": {"model": "m"}}}), encoding="utf-8")
    payload = {
        "run_id": name,
        "expected_case_ids": expected if expected is not None else ["case-001", "case-002", "case-003"],
        "agents": agents,
    }
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    return run


def _agent(cases: dict, *, status: str = "succeeded", output_dir: str | None = None, truncated: bool = False) -> dict:
    variant: dict = {"cases": cases}
    if truncated:
        variant["case_details_truncated"] = True
    agent = {
        "conditions": {"with_skill": {"execution_status": status}},
        "pass_at_k": {"with_skill": variant},
    }
    if output_dir is not None:
        agent["output_dir"] = output_dir
    return agent


def test_failed_case_ids_keeps_failed_errored_and_unscored_cases(tmp_path: Path) -> None:
    cases = {
        "case-001": {"passed": False, "attempts": [{"passed": False}]},
        "case-002": {"passed": False, "attempts": [], "attempts_missing": 1},
        "case-003": {"passed": True, "attempts": [{"passed": True}], "attempts_skipped": 2},
        "extra": {"passed": False, "attempts": [{"passed": False}], "extra_case": True},
    }
    run = _write_run(tmp_path, "20260101_120000", {"opencode": _agent(cases)})

    assert case_selection.failed_case_ids(run, None) == ["case-001", "case-002"]
    assert case_selection.failed_case_ids(run, "opencode") == ["case-001", "case-002"]
    with pytest.raises(ValueError, match="Agent codex is not in run"):
        case_selection.failed_case_ids(run, "codex")


def test_failed_case_ids_unions_agents_and_includes_missing_expected_ids(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {
            "opencode": _agent({"case-001": {"passed": True, "attempts": [{"passed": True}]}}),
            "codex": _agent({"case-002": {"passed": False, "attempts": [{"passed": False}]}}),
        },
        expected=["case-001", "case-002", "case-003"],
    )

    # codex never scored case-001, so it is unscored for codex even though opencode passed it.
    assert case_selection.failed_case_ids(run, None) == ["case-001", "case-002", "case-003"]


def test_failed_case_ids_reads_only_the_named_agents(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {
            "opencode": _agent(
                {
                    "case-001": {"passed": True, "attempts": [{"passed": True}]},
                    "case-002": {"passed": True, "attempts": [{"passed": True}]},
                    "case-003": {"passed": False, "attempts": [{"passed": False}]},
                }
            ),
            "codex": _agent(
                {
                    "case-001": {"passed": False, "attempts": [{"passed": False}]},
                    "case-002": {"passed": True, "attempts": [{"passed": True}]},
                    "case-003": {"passed": True, "attempts": [{"passed": True}]},
                }
            ),
        },
    )

    assert case_selection.failed_case_ids(run, None) == ["case-001", "case-003"]
    assert case_selection.failed_case_ids(run, ["opencode"]) == ["case-003"]
    assert case_selection.failed_case_ids(run, ["codex"]) == ["case-001"]
    assert case_selection.failed_case_ids(run, ["codex", "opencode"]) == ["case-001", "case-003"]
    with pytest.raises(ValueError, match="Agent gemini is not in run"):
        case_selection.failed_case_ids(run, ["opencode", "gemini"])
    with pytest.raises(ValueError, match="Agents gemini, cursor are not in run"):
        case_selection.failed_case_ids(run, ["gemini", "cursor"])


def test_failed_case_ids_ignores_a_skipped_with_skill_arm(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}}, status="skipped")},
    )

    with pytest.raises(ValueError, match="no with-skill case outcomes"):
        case_selection.failed_case_ids(run, None)


def test_failed_case_ids_errors_when_nothing_failed(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": True, "attempts": [{"passed": True}]}})},
        expected=["case-001"],
    )

    with pytest.raises(ValueError, match="No failed, errored, or unscored"):
        case_selection.failed_case_ids(run, None)


def test_truncated_case_details_rebuild_passed_trials(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "20260101_120000", {})
    agent_dir = run / "opencode"
    for case_id, score in (("case-001", 1.0), ("case-002", 0.0)):
        trial = agent_dir / "with-skill" / "trials" / f"{case_id}__1"
        trial.mkdir(parents=True)
        (trial / "reward.json").write_text(
            json.dumps({"overall": score, "entry_id": case_id}),
            encoding="utf-8",
        )
    published = {
        "case-002": {"passed": False, "attempts": [{"passed": False}]},
    }
    payload = json.loads((run / "result.json").read_text(encoding="utf-8"))
    payload["agents"] = {"opencode": _agent(published, output_dir=str(agent_dir), truncated=True)}
    payload["expected_case_ids"] = ["case-001", "case-002"]
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    assert case_selection.failed_case_ids(run, None) == ["case-002"]


def test_resolve_retained_run_accepts_latest_id_and_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    older = _write_run(tmp_path, "20260101_120000", {"opencode": _agent({})})
    newer = _write_run(tmp_path, "20260102_120000", {"opencode": _agent({})})

    assert case_selection.resolve_retained_run(tmp_path, "latest") == newer
    assert case_selection.resolve_retained_run(tmp_path, "latest", exclude=newer) == older
    assert case_selection.resolve_retained_run(tmp_path, older.name) == older
    assert case_selection.resolve_retained_run(tmp_path, str(older)) == older
    monkeypatch.chdir(tmp_path)
    assert case_selection.resolve_retained_run(tmp_path, f"./{older.name}") == older

    link = tmp_path / "linked"
    link.symlink_to(older, target_is_directory=True)
    with pytest.raises(ValueError, match="Retained run not found"):
        case_selection.resolve_retained_run(tmp_path, "linked")
    with pytest.raises(ValueError, match="No completed retained run found"):
        case_selection.resolve_retained_run(tmp_path / "empty", "latest")
    with pytest.raises(ValueError, match="Retained run not found: missing"):
        case_selection.resolve_retained_run(tmp_path, "missing")


def test_plugin_readiness_uses_the_same_selectors(tmp_path: Path) -> None:
    entries = [
        DatasetCase("evals/evals.json", {"id": "case-001"}, "case-001"),
        DatasetCase("evals/evals.json", {"id": "case-002"}, "case-002"),
        DatasetCase("evals/evals.json", {"id": "api-1"}, "api-1"),
        DatasetCase("evals/evals.json", {"id": "notes"}, "notes"),
    ]
    selected = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, case_ids=["case-00*", "api-1"]),
        harbor={},
        results_dir=tmp_path,
        agents=["opencode"],
    )
    assert [case.entry["id"] for case in selected] == ["case-001", "case-002", "api-1"]

    limited = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, max_cases=2),
        harbor={},
        results_dir=tmp_path,
        agents=["opencode"],
    )
    assert [case.entry["id"] for case in limited] == ["case-001", "case-002"]
    overridden = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, case_ids=["api-1"]),
        harbor={"cases": ["case-001"]},
        results_dir=tmp_path,
        agents=["opencode"],
    )
    assert [case.entry["id"] for case in overridden] == ["api-1"]

    flag_over_config_limit = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, case_ids=["api-1"]),
        harbor={"max_cases": 1},
        results_dir=tmp_path,
        agents=["opencode"],
    )
    assert [case.entry["id"] for case in flag_over_config_limit] == ["api-1"]
    limit_over_config_cases = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, max_cases=1),
        harbor={"cases": ["api-1"]},
        results_dir=tmp_path,
        agents=["opencode"],
    )
    assert [case.entry["id"] for case in limit_over_config_cases] == ["case-001"]

    with pytest.raises(ValueError, match=r"--case and --max-cases are mutually exclusive"):
        _cases_the_run_will_use(
            entries,
            options=EvaluationOptions(skill_path=tmp_path, case_ids=["case-001"], max_cases=1),
            harbor={},
            results_dir=tmp_path,
            agents=["opencode"],
        )


def test_plugin_rerun_failed_reads_only_the_selected_agents(tmp_path: Path) -> None:
    entries = [
        DatasetCase("evals/evals.json", {"id": case_id}, case_id) for case_id in ("case-001", "case-002", "case-003")
    ]
    _write_run(
        tmp_path,
        "20260101_120000",
        {
            "opencode": _agent(
                {
                    "case-001": {"passed": True, "attempts": [{"passed": True}]},
                    "case-002": {"passed": False, "attempts": [{"passed": False}]},
                    "case-003": {"passed": True, "attempts": [{"passed": True}]},
                }
            ),
            "codex": _agent(
                {
                    "case-001": {"passed": False, "attempts": [{"passed": False}]},
                    "case-002": {"passed": True, "attempts": [{"passed": True}]},
                    "case-003": {"passed": True, "attempts": [{"passed": True}]},
                }
            ),
        },
    )

    selected = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, rerun_failed="latest"),
        harbor={},
        results_dir=tmp_path,
        agents=["opencode"],
    )
    assert [case.entry["id"] for case in selected] == ["case-002"]


def test_plugin_rerun_failed_matches_stored_ids_literally(tmp_path: Path) -> None:
    entries = [
        DatasetCase("evals/evals.json", {"id": case_id}, case_id) for case_id in ("case-001", "case-002", "case-003")
    ]
    _write_run(
        tmp_path,
        "20260101_120000",
        {
            "opencode": _agent(
                {
                    "*": {"passed": False, "attempts": [{"passed": False}]},
                    "case-002": {"passed": False, "attempts": [{"passed": False}]},
                }
            )
        },
        expected=["case-002"],
    )

    selected = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, rerun_failed="latest", max_cases=None),
        harbor={"max_cases": 1},
        results_dir=tmp_path,
        agents=["opencode"],
    )
    assert [case.entry["id"] for case in selected] == ["case-002"]


def _staged_bundle(root: Path):
    """A bundle whose member datasets the wrapper renames: ``{member}-{id}``, ``case-NNN``, and a suffix."""
    from skillevaluator.plugin_inventory import plugin_inventory_for_root
    from skillevaluator.tier3.plugin_prepare import prepare_runtime_package

    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin/plugin.json").write_text(json.dumps({"name": "demo"}), encoding="utf-8")
    datasets = {
        "a": [{"id": "one", "prompt": "A one."}, {"prompt": "No id."}, {"id": "One", "prompt": "A One."}],
        "b": [{"id": "one", "prompt": "B one."}],
    }
    for name, cases in datasets.items():
        (root / "skills" / name / "evals").mkdir(parents=True)
        (root / "skills" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Member {name}.\n---\nBody.\n", encoding="utf-8"
        )
        (root / "skills" / name / "evals/evals.json").write_text(json.dumps(cases), encoding="utf-8")
    inventory = plugin_inventory_for_root(root)
    assert inventory is not None
    return prepare_runtime_package(inventory)


def _select(entries, tmp_path: Path, *, harbor: dict | None = None, **options):
    selected = _cases_the_run_will_use(
        entries,
        options=EvaluationOptions(skill_path=tmp_path, **options),
        harbor=harbor or {},
        results_dir=tmp_path / "results",
        agents=["opencode"],
    )
    return [case.case_id for case in selected]


def test_plugin_bundle_selection_uses_the_ids_the_wrapper_stages(tmp_path: Path) -> None:
    from skillevaluator.tier3.plugin_prepare import read_dataset_entries, stage_wrapper_skill

    package = _staged_bundle(tmp_path / "bundle")
    entries = read_dataset_entries(package)
    wrapper = stage_wrapper_skill(package, tmp_path / "wrapper")
    staged = json.loads((wrapper.path / "evals/evals.json").read_text(encoding="utf-8"))
    # The readiness check sees the same ids, in the same order, as the dataset the runner reads.
    assert [case.case_id for case in entries] == [entry["id"] for entry in staged]
    assert [case.case_id for case in entries] == ["a-one", "a-case-002", "a-One-2", "b-one"]
    assert _select(entries, tmp_path, max_cases=2) == ["a-one", "b-one"]
    assert _select(entries, tmp_path, harbor={"max_cases": 3}) == ["a-one", "a-case-002", "b-one"]

    assert _select(entries, tmp_path, case_ids=["a-one"]) == ["a-one"]
    assert _select(entries, tmp_path, case_ids=["a-case-002"]) == ["a-case-002"]
    assert _select(entries, tmp_path, case_ids=["*-one"]) == ["a-one", "b-one"]
    assert _select(entries, tmp_path, harbor={"cases": ["b-*", "a-One-2"]}) == ["a-One-2", "b-one"]
    # An authored id is not what the runner or the reports know the case by.
    for authored in (["one"], ["case-002"]):
        with pytest.raises(ValueError, match=r"Unknown case id.*Known case ids: a-one"):
            _select(entries, tmp_path, case_ids=authored)
    with pytest.raises(ValueError, match=r"Unknown case id"):
        _select(entries, tmp_path, harbor={"cases": ["one"]})


def test_plugin_sample_balances_skills_and_keeps_negative_controls_in_dataset_order(tmp_path: Path) -> None:
    cases = [
        *({"expected_skill": "alpha"} for _ in range(5)),
        {"expected_skill": "Beta"},
        {"expected_skill": "beta"},
        {"expected_skill": "gamma"},
        {"expected_skill": None},
        {"expected_skill": "alpha", "should_trigger": False},
    ]
    entries = [DatasetCase("evals/evals.json", case, str(i)) for i, case in enumerate(cases)]
    assert _select(entries, tmp_path, max_cases=5) == ["0", "5", "7", "8", "9"]
    assert _select(entries, tmp_path, harbor={"max_cases": 7}) == ["0", "1", "5", "6", "7", "8", "9"]
    assert _select(entries, tmp_path, max_cases=2) == ["0", "8"]
    assert _select(entries, tmp_path, max_cases=1) == ["0"]
    assert _select(entries, tmp_path, max_cases=11) == [str(i) for i in range(10)]
    assert _select(entries[-2:], tmp_path, max_cases=1) == ["8"]


def test_root_cases_group_cross_component_targets_by_skill_set(tmp_path: Path) -> None:
    entries = [
        DatasetCase("evals/evals.json", {"cross_component": True, "expected_skills": skills}, str(i))
        for i, skills in enumerate((["a", "b"], ["B", " a "], ["a", "c"]))
    ]
    assert _select(entries, tmp_path, max_cases=2) == ["0", "2"]


def test_plugin_limit_applies_before_staging_member_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3 import plugin_prepare
    from skillevaluator.tier3.plugin_execution import evaluate_prepared_plugin

    package = _staged_bundle(tmp_path / "bundle")
    original = plugin_prepare._collect_case_inputs
    prepared = []

    def collect(dataset, entry, owner, fixtures, owners):
        prepared.append(owner)
        return original(dataset, entry, owner, fixtures, owners)

    def evaluate(options):
        rows = json.loads((options.skill_path / "evals/evals.json").read_text())
        assert [row["id"] for row in rows] == ["a-one", "b-one"]
        return {"execution_status": "succeeded"}

    monkeypatch.setattr(plugin_prepare, "_collect_case_inputs", collect)
    evaluate_prepared_plugin(
        package,
        EvaluationOptions(skill_path=tmp_path / "bundle", agents="codex", max_cases=2),
        work_dir=tmp_path,
        evaluate=evaluate,
    )
    assert prepared == ["a-one", "b-one"]


def test_configured_plugin_limit_selects_the_same_controls_for_preflight_and_staging(tmp_path: Path) -> None:
    from skillevaluator.evaluation.options import PluginOptions
    from skillevaluator.tier3.plugin_workflow import evaluate_plugin

    root = tmp_path / "bundle"
    _staged_bundle(root)
    (root / "evals").mkdir()
    (root / "evals/config.yml").write_text("schema_version: 1\nharbor:\n  max_cases: 5\n")
    cases = [{"id": f"a-{i}", "prompt": f"Request {i}", "expected_skill": "a"} for i in range(135)]
    cases[1]["expected_tools"] = "invalid on an unselected case"
    cases.extend(
        [
            {"id": "b", "prompt": "Use b.", "expected_skill": "b"},
            {"id": "either", "prompt": "Use a skill.", "expected_skill": None, "should_trigger": True},
            {"id": "negative", "prompt": "Unrelated.", "expected_skill": None},
            {"id": "opt-out", "prompt": "Do not use a.", "expected_skill": "a", "should_trigger": False},
        ]
    )
    (root / "evals/evals.json").write_text(json.dumps(cases))

    def evaluate(options):
        rows = json.loads((options.skill_path / "evals/evals.json").read_text())
        assert [row["id"] for row in rows] == ["a-0", "b", "either", "negative", "opt-out"]
        return {"execution_status": "succeeded"}

    result = evaluate_plugin(
        EvaluationOptions(skill_path=root, agents="codex", results_dir=tmp_path / "results"),
        plugin_options=PluginOptions(),
        evaluate=evaluate,
    )
    assert result["execution_status"] == "succeeded"
    assert len(result["plugin_provenance"]["case_sources"]) == 139


def test_plugin_bundle_rerun_failed_matches_staged_failed_ids(tmp_path: Path) -> None:
    from skillevaluator.tier3.plugin_prepare import read_dataset_entries

    entries = read_dataset_entries(_staged_bundle(tmp_path / "bundle"))
    staged = ["a-one", "a-case-002", "a-One-2", "b-one"]
    _write_run(
        tmp_path / "results",
        "20260101_120000",
        {
            "opencode": _agent(
                {
                    "a-one": {"passed": True, "attempts": [{"passed": True}]},
                    "a-case-002": {"passed": False, "attempts": [{"passed": False}]},
                    "a-One-2": {"passed": True, "attempts": [{"passed": True}]},
                    "b-one": {"passed": False, "attempts": [{"passed": False}]},
                }
            )
        },
        expected=staged,
    )
    assert _select(entries, tmp_path, rerun_failed="latest") == ["a-case-002", "b-one"]


def test_failed_case_ids_rejects_a_deeply_nested_result(tmp_path: Path) -> None:
    run = tmp_path / "20260101_120000"
    run.mkdir()
    (run / "result.json").write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")

    with pytest.raises(ValueError, match=r"missing or corrupt result\.json"):
        case_selection.failed_case_ids(run, None)


def test_plugin_rerun_source_is_pinned_before_setup_retries(tmp_path: Path) -> None:
    from skillevaluator.tier3.results_location import resolve_results_root

    plugin = tmp_path / "my-plugin"
    plugin.mkdir()
    base = tmp_path / "results"
    # The engine writes plugin runs under the per-plugin root, not the shared results dir.
    root = resolve_results_root(plugin, base)
    failing = {"case-001": {"passed": False, "attempts": [{"passed": False}]}}
    _write_run(root, "20260101_120000", {"opencode": _agent(failing)})

    pinned = _pin_rerun_source(EvaluationOptions(skill_path=plugin, rerun_failed="latest"), base, plugin)
    source = (root / "20260101_120000").resolve()
    assert pinned.rerun_failed == str(source)
    by_id = _pin_rerun_source(EvaluationOptions(skill_path=plugin, rerun_failed="20260101_120000"), base, plugin)
    assert by_id.rerun_failed == str(source)

    # A setup-only failure leaves a newer completed run behind; the retry must still read the pinned one.
    _write_run(root, "20260101_130000", {"opencode": _agent({})})
    assert case_selection.resolve_retained_run(root, pinned.rerun_failed) == source
    assert case_selection.resolve_retained_run(root, "latest") != source


def test_pin_rerun_source_leaves_other_selections_alone(tmp_path: Path) -> None:
    options = EvaluationOptions(skill_path=tmp_path, max_cases=2)
    assert _pin_rerun_source(options, tmp_path, tmp_path) is options


def test_latest_skips_a_run_that_failed_before_execution(tmp_path: Path) -> None:
    good = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}})},
    )
    failed_setup = _write_run(tmp_path, "20260101_130000", {})
    payload = json.loads((failed_setup / "result.json").read_text(encoding="utf-8"))
    payload["execution_status"] = "failed"
    (failed_setup / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    assert case_selection.resolve_retained_run(tmp_path, "latest") == good
    # An explicit run id still names the failed run, so its error stays visible.
    assert case_selection.resolve_retained_run(tmp_path, "20260101_130000") == failed_setup


def test_latest_skips_a_run_whose_every_with_skill_arm_was_budget_denied(tmp_path: Path) -> None:
    good = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}})},
    )
    denied = _agent({}, status="skipped")
    denied["conditions"]["with_skill"]["skip_reason"] = "budget_exhausted"
    _write_run(tmp_path, "20260101_130000", {"opencode": denied})

    assert case_selection.resolve_retained_run(tmp_path, "latest") == good
    # An explicit run id still names the denied run, so its budget error stays visible.
    with pytest.raises(ValueError, match="budget exhausted"):
        case_selection.failed_case_ids(case_selection.resolve_retained_run(tmp_path, "20260101_130000"), None)


def test_latest_keeps_a_run_where_one_agent_executed(tmp_path: Path) -> None:
    _write_run(tmp_path, "20260101_120000", {"opencode": _agent({})})
    denied = _agent({}, status="skipped")
    denied["conditions"]["with_skill"]["skip_reason"] = "budget_exhausted"
    mixed = _write_run(
        tmp_path,
        "20260101_130000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}}), "codex": denied},
    )

    assert case_selection.resolve_retained_run(tmp_path, "latest") == mixed


def test_rerun_failed_keeps_a_case_one_selected_agent_left_unscored(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "20260101_120000",
        {
            "opencode": _agent(
                {
                    "case-001": {"passed": True, "attempts": [{"passed": True}]},
                    "case-002": {"passed": True, "attempts": [{"passed": True}]},
                    "case-003": {"passed": True, "attempts": [{"passed": True}]},
                }
            ),
            "codex": _agent(
                {
                    "case-001": {"passed": True, "attempts": [{"passed": True}]},
                    "case-003": {"passed": True, "attempts": [{"passed": True}]},
                }
            ),
        },
    )

    assert case_selection.failed_case_ids(tmp_path / "20260101_120000", ["opencode", "codex"]) == ["case-002"]


def _write_trial(agent_dir: Path, name: str, reward: dict) -> None:
    trial = agent_dir / "with-skill" / "trials" / name
    trial.mkdir(parents=True)
    (trial / "reward.json").write_text(json.dumps(reward), encoding="utf-8")


def _set_truncated_agent(run: Path, agent: dict, expected: list[str]) -> None:
    payload = json.loads((run / "result.json").read_text(encoding="utf-8"))
    payload["agents"] = {"opencode": agent}
    payload["expected_case_ids"] = expected
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")


def test_truncated_rebuild_scores_a_multi_step_trial_once(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "20260101_120000", {})
    agent_dir = run / "opencode"
    # One logical trial with step scores 1, 0, 0 fails at threshold 0.5 once its steps are aggregated.
    for step, score in enumerate((1.0, 0.0, 0.0)):
        _write_trial(
            agent_dir,
            f"case-001__step{step}",
            {"overall": score, "entry_id": "case-001", "trial_id": "trial-a"},
        )
    published = {"case-002": {"passed": True, "attempts": [{"passed": True}]}}
    _set_truncated_agent(run, _agent(published, output_dir=str(agent_dir), truncated=True), ["case-001", "case-002"])

    assert case_selection.failed_case_ids(run, None) == ["case-001"]


def test_truncated_rebuild_reads_the_retained_run_not_its_original_output_dir(tmp_path: Path) -> None:
    original = tmp_path / "original" / "opencode"
    _write_trial(original, "case-001__1", {"overall": 1.0, "entry_id": "case-001"})
    run = _write_run(tmp_path / "copied", "20260101_120000", {})
    _write_trial(run / "opencode", "case-001__1", {"overall": 0.0, "entry_id": "case-001"})
    published = {"case-002": {"passed": True, "attempts": [{"passed": True}]}}
    _set_truncated_agent(run, _agent(published, output_dir=str(original), truncated=True), ["case-001", "case-002"])

    assert case_selection.failed_case_ids(run, None) == ["case-001"]
    assert case_selection._agent_dir(run, "opencode", {"output_dir": "../original/opencode"}) is None


def test_truncated_rebuild_ignores_failed_extra_trials_when_expected_ids_are_recorded(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "20260101_120000", {})
    agent_dir = run / "opencode"
    _write_trial(agent_dir, "case-001__1", {"overall": 0.0, "entry_id": "case-001"})
    _write_trial(agent_dir, "extra-case__1", {"overall": 0.0, "entry_id": "extra-case"})
    published = {"case-002": {"passed": True, "attempts": [{"passed": True}]}}
    _set_truncated_agent(run, _agent(published, output_dir=str(agent_dir), truncated=True), ["case-001", "case-002"])

    assert case_selection.failed_case_ids(run, None) == ["case-001"]


def test_truncated_rebuild_scores_metric_only_rewards(tmp_path: Path) -> None:
    from skillevaluator.tier3.harbor.metrics import DEFAULT_METRICS

    run = _write_run(tmp_path, "20260101_120000", {})
    agent_dir = run / "opencode"
    # No literal "overall": the collector scores these from the canonical metrics.
    _write_trial(agent_dir, "case-001__a", {**dict.fromkeys(DEFAULT_METRICS, 1.0), "entry_id": "case-001"})
    _write_trial(agent_dir, "case-002__a", {**dict.fromkeys(DEFAULT_METRICS, 0.0), "entry_id": "case-002"})
    _set_truncated_agent(run, _agent({}, output_dir=str(agent_dir), truncated=True), ["case-001", "case-002"])

    assert case_selection.failed_case_ids(run, None) == ["case-002"]


def test_normalize_case_patterns_accepts_non_bool_ints_and_rejects_bools() -> None:
    assert case_selection.normalize_case_patterns([1, 2, "api-*"]) == ["1", "2", "api-*"]
    with pytest.raises(ValueError, match="list of patterns"):
        case_selection.normalize_case_patterns([True])
    with pytest.raises(ValueError, match="list of patterns"):
        case_selection.normalize_case_patterns([False, "case-001"])


def test_match_case_ids_literal_matches_exact_ids_only() -> None:
    known = ["case-001", "case-002", "api-1"]
    assert case_selection.match_case_ids(["case-002", "case-001"], known, literal=True) == ["case-001", "case-002"]
    for wildcard in ("*", "case-00?", "api-*"):
        with pytest.raises(ValueError, match=r"Unknown case id"):
            case_selection.match_case_ids([wildcard], known, literal=True)


def test_match_case_ids_caps_known_id_list_in_unknown_errors() -> None:
    known = [f"case-{i:03d}" for i in range(1, 26)]
    with pytest.raises(ValueError, match=r"Unknown case id: missing") as raised:
        case_selection.match_case_ids(["missing"], known)
    message = str(raised.value)
    assert "case-001" in message
    assert "case-020" in message
    assert "case-021" not in message
    assert "(25 total)" in message


def test_read_rerun_source_validates_skill_name_and_records_traceable_metadata(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}})},
        expected=["case-001"],
    )
    payload = json.loads((run / "result.json").read_text(encoding="utf-8"))
    payload["skill_name"] = "other-skill"
    payload["dataset_digest"] = "sha256:abc123"
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=r"for skill 'other-skill', not 'my-skill'"):
        case_selection.read_rerun_source(run, None, expected_skill_name="my-skill")

    source = case_selection.read_rerun_source(run, None, expected_skill_name="other-skill")
    assert source.failed_ids == ["case-001"]
    assert source.source_run_record() == {
        "run_id": "20260101_120000",
        "run_dir": str(run.resolve()),
        "dataset_digest": "sha256:abc123",
    }


def test_read_rerun_source_matches_the_canonical_publication_target_name(tmp_path: Path) -> None:
    # A run started through a differently cased path on a case-insensitive
    # filesystem records that spelling at top level and the canonical entry
    # name in publication_target; the canonical name is the one compared.
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}})},
        expected=["case-001"],
    )
    payload = json.loads((run / "result.json").read_text(encoding="utf-8"))
    payload["skill_name"] = "FIVE-SKILL"
    payload["publication_target"] = {"skill_name": "five-skill"}
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    assert case_selection.read_rerun_source(run, None, expected_skill_name="five-skill").failed_ids == ["case-001"]
    with pytest.raises(ValueError, match=r"for skill 'five-skill', not 'other-skill'"):
        case_selection.read_rerun_source(run, None, expected_skill_name="other-skill")


@pytest.mark.parametrize(
    "recorded",
    ["x" * 20_000, "run\nid", "[click](https://example.com)", " ", "", 42],
)
def test_read_rerun_source_falls_back_to_dir_name_for_unexpected_run_id(tmp_path: Path, recorded: object) -> None:
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}})},
        expected=["case-001"],
    )
    payload = json.loads((run / "result.json").read_text(encoding="utf-8"))
    payload["run_id"] = recorded
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    source = case_selection.read_rerun_source(run, None)
    assert source.run_id == "20260101_120000"
    assert source.source_run_record()["run_id"] == "20260101_120000"


def test_read_rerun_source_keeps_an_id_shaped_recorded_run_id(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path,
        "copied-run",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}})},
        expected=["case-001"],
    )
    payload = json.loads((run / "result.json").read_text(encoding="utf-8"))
    payload["run_id"] = "20260101_120000_4242_abcdef012345"
    (run / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    assert case_selection.read_rerun_source(run, None).run_id == "20260101_120000_4242_abcdef012345"


def test_budget_exhausted_arm_counts_expected_cases_as_unscored_for_that_agent(tmp_path: Path) -> None:
    passing = {
        "case-001": {"passed": True, "attempts": [{"passed": True}]},
        "case-002": {"passed": True, "attempts": [{"passed": True}]},
    }
    denied = _agent({}, status="skipped")
    denied["conditions"]["with_skill"]["skip_reason"] = "budget_exhausted"
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent(passing), "codex": denied},
        expected=["case-001", "case-002"],
    )

    assert case_selection.failed_case_ids(run, ["opencode", "codex"]) == ["case-001", "case-002"]


def test_all_budget_exhausted_arms_raise_budget_exhausted_error(tmp_path: Path) -> None:
    denied_a = _agent({}, status="skipped")
    denied_a["conditions"]["with_skill"]["skip_reason"] = "budget_exhausted"
    denied_b = _agent({}, status="skipped")
    denied_b["conditions"]["with_skill"]["skip_reason"] = "budget_exhausted"
    run = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": denied_a, "codex": denied_b},
        expected=["case-001", "case-002"],
    )

    with pytest.raises(ValueError, match="budget exhausted"):
        case_selection.failed_case_ids(run, ["opencode", "codex"])


def test_rebuilt_verdict_rounds_score_before_pass_threshold_comparison(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "20260101_120000", {})
    agent_dir = run / "opencode"
    # Collector rounds to 4 decimals before checking >= threshold: 0.49996 -> 0.5000 (pass), 0.49994 -> 0.4999 (fail).
    _write_trial(agent_dir, "case-pass__1", {"overall": 0.49996, "entry_id": "case-pass"})
    _write_trial(agent_dir, "case-fail__1", {"overall": 0.49994, "entry_id": "case-fail"})
    _set_truncated_agent(
        run,
        _agent({}, output_dir=str(agent_dir), truncated=True),
        ["case-pass", "case-fail"],
    )

    assert case_selection.failed_case_ids(run, None) == ["case-fail"]


def test_rebuilt_trials_reject_symlinked_intermediate_components(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _write_trial(outside, "case-001__1", {"overall": 1.0, "entry_id": "case-001"})

    # Symlinked with-skill directory must not be traversed.
    run = _write_run(tmp_path / "runs", "20260101_120000", {})
    agent_dir = run / "opencode"
    agent_dir.mkdir(parents=True)
    (agent_dir / "with-skill").symlink_to(outside / "with-skill", target_is_directory=True)
    _set_truncated_agent(run, _agent({}, output_dir=str(agent_dir), truncated=True), ["case-001"])
    # Because with-skill symlink was rejected, case-001 is unscored rather than reading the outside pass.
    assert case_selection.failed_case_ids(run, None) == ["case-001"]


def test_rebuilt_trials_reject_scan_that_can_split_a_logical_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3 import case_summary

    run = _write_run(tmp_path, "20260101_120000", {})
    agent_dir = run / "opencode"
    for step, score in enumerate((1.0, 0.0, 0.0)):
        _write_trial(
            agent_dir, f"case-001__step{step}", {"overall": score, "entry_id": "case-001", "trial_id": "trial-a"}
        )
    _set_truncated_agent(
        run,
        _agent({"case-002": {"passed": False}}, output_dir=str(agent_dir), truncated=True),
        ["case-001", "case-002"],
    )
    monkeypatch.setattr(case_summary, "_MAX_TRIAL_PATHS_SCANNED", 3)
    assert case_selection.failed_case_ids(run, None) == ["case-001", "case-002"]

    monkeypatch.setattr(case_summary, "_MAX_TRIAL_PATHS_SCANNED", 1)
    with pytest.raises(ValueError, match=r"cannot rebuild case outcomes for opencode: trial path limit exceeded"):
        case_selection.failed_case_ids(run, None)


def test_resolve_retained_run_handles_legacy_interrupted_latest_link_and_expanduser_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.tier3.results_location import GENERATED_OUTPUT_MARKER

    usable = _write_run(
        tmp_path,
        "20260101_120000",
        {"opencode": _agent({"case-001": {"passed": False, "attempts": [{"passed": False}]}})},
    )

    # Newer legacy completed run (no root result.json, has run_config.json + agent summary.json).
    legacy = tmp_path / "20260102_120000"
    (legacy / "opencode" / "with-skill").mkdir(parents=True)
    (legacy / "run_config.json").write_text(json.dumps({"agents": {"opencode": {"model": "m"}}}), encoding="utf-8")
    (legacy / "opencode" / "with-skill" / "summary.json").write_text(
        json.dumps(
            {
                "agent": "opencode",
                "num_trials": 1,
                "metrics": ["goal_accuracy"],
                "scores": {"goal_accuracy": 0.5},
                "custom_scores": {},
                "pass_at_k": {"pass_at_1": 0.5},
            }
        ),
        encoding="utf-8",
    )

    # Interrupted run (marked, no result.json).
    interrupted = tmp_path / "20260103_120000"
    interrupted.mkdir()
    (interrupted / GENERATED_OUTPUT_MARKER).write_text("marker", encoding="utf-8")

    # latest skips both the interrupted run and the newer legacy run without result.json.
    assert case_selection.resolve_retained_run(tmp_path, "latest") == usable

    # Explicit legacy run explains it predates result.json.
    with pytest.raises(ValueError, match=r"predates the result\.json format"):
        case_selection.resolve_retained_run(tmp_path, legacy.name)

    # Explicit interrupted run explains it is incomplete/interrupted rather than not found.
    with pytest.raises(ValueError, match=r"incomplete or was interrupted"):
        case_selection.resolve_retained_run(tmp_path, interrupted.name)

    # The path of the `latest` symlink itself resolves as meaning latest.
    latest_link = tmp_path / "latest"
    latest_link.symlink_to(legacy, target_is_directory=True)
    assert case_selection.resolve_retained_run(tmp_path, str(latest_link)) == usable

    # Path.expanduser raising RuntimeError becomes "Retained run not found".
    def _broken_expanduser(self: Path) -> Path:
        raise RuntimeError("Could not determine home directory")

    monkeypatch.setattr(Path, "expanduser", _broken_expanduser)
    with pytest.raises(ValueError, match=r"Retained run not found: ~/missing-run"):
        case_selection.resolve_retained_run(tmp_path, "~/missing-run")
