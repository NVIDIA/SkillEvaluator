# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import hashlib
import io
import json
from functools import partial
from pathlib import Path

import click
import pytest
from click.testing import CliRunner
from rich.console import Console

from skillevaluator.cli import cli
from skillevaluator.evaluation.tier3_report import agent_eval_result_from_directory
from skillevaluator.provider_config import ProviderConfig
from skillevaluator.reporting.benchmark import BenchmarkReporter
from skillevaluator.reporting.cli import CLIReporter
from skillevaluator.reporting.html import HTMLReporter
from skillevaluator.reporting.markdown import MarkdownReporter
from skillevaluator.tier3.baseline_store import condition_eligibility
from skillevaluator.tier3.harbor import runner, runtime_preflight
from skillevaluator.tier3.result_display import render_evaluation_result
from skillevaluator.tier3.version_comparison import compare_versions, select_prior_version, version_comparison_lines
from test_baseline_store import _job, _write
from test_issue55_collector_truth import _default_reward, _write_complete_job_result, _write_reward


@pytest.fixture
def evaluation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    skill = tmp_path / "demo"
    _write(skill / "evals/evals.json", [])
    provider = ProviderConfig(
        provider="openai",
        model="test-model",
        api_key="test-key",
        base_url="https://provider.example/v1",
        litellm_model="openai/test-model",
    )
    monkeypatch.setattr(runner, "resolve_llm_provider", lambda: provider)
    monkeypatch.setattr(runner, "load_evals_config", lambda _path: ({"harbor": {"task_source": "evals_json"}}, None))
    monkeypatch.setattr(runner, "find_evals_file", lambda _path: skill / "evals/evals.json")
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kwargs: [])
    monkeypatch.setattr(
        runtime_preflight,
        "probe_model",
        lambda selected: runtime_preflight.ModelProbeResult(True, selected.provider, selected.model, "available"),
    )
    monkeypatch.setattr(runner, "render_agent_eval_html_report", lambda *_args, **_kwargs: tmp_path / "report.html")

    def emit(_skill, target, **_kwargs):
        tasks = []
        for case in active["cases"]:
            task = target / case
            task.mkdir(parents=True)
            (task / "task.toml").write_text(
                f'schema_version = "1.3"\n[task]\nname = "{case}"\n[metadata]\nentry_id = "{case}"\n'
            )
            tasks.append(task)
        return tasks

    monkeypatch.setattr(runner, "generate_harbor_tasks", emit)
    active = {}
    launches = []

    def set_activation(row, used):
        row.pop("overall", None)
        row["skill_execution"] = float(used)
        row.setdefault("details", {})["skill_execution"] = {"activation": {"passed": used, "score": float(used)}}

    def launch(**kwargs):
        launches.append(kwargs)
        for condition, suffix, score in (
            ("with_skill", "with", active["score"]),
            ("baseline", "without", active["baseline_score"]),
        ):
            if kwargs[condition] is None:
                continue
            agent = kwargs["agent"]
            job = kwargs["jobs_dir"] / f"demo-{agent}-{suffix}"
            if condition == "with_skill" and active["step_activation"]:
                _job(job, score)
                trial = job / "case-001__attempt"
                record = json.loads((trial / "result.json").read_text())
                for step, used in zip(record["step_results"], active["step_activation"], strict=True):
                    row = step["verifier_result"]["rewards"]
                    set_activation(row, used)
                    _write(trial / "steps" / step["step_name"] / "verifier/reward.json", row)
                _write(trial / "result.json", record)
                continue
            if active["custom"] is None:
                _job(job, score, grading_mode=active["grading"])
                if condition == "with_skill" and active["required_pass"]:
                    path = job / "case-001__attempt/verifier/reward.json"
                    _write(path, {**json.loads(path.read_text()), "goal_accuracy": 1.0, "security": 1.0})
                continue
            for case, metrics in active["custom"][suffix].items():
                trial = f"{case}__attempt"
                _write(
                    job / trial / "result.json", {"trial_name": trial, "task_id": {"path": str(job / "tasks" / case)}}
                )
                reward = _default_reward(case, score)
                if condition == "with_skill" and case in active["activation"]:
                    used = active["activation"][case]
                    set_activation(reward, used[agent] if isinstance(used, dict) else used)
                _write_reward(job, trial, {**reward, "custom_metrics": metrics})
            _write_complete_job_result(job, [f"{case}__attempt" for case in active["cases"]])
        return []

    monkeypatch.setattr(runner, "_run_agent_pair", launch)

    def evaluate(version="a", score=0.8, *, custom=None, baseline_score=0.5, **options):
        agents = options.pop("agents", ["opencode"])
        active["activation"] = options.pop("activation", {})
        active["step_activation"] = options.pop("step_activation", ())
        active["baseline_score"] = baseline_score
        active.update(custom=custom, cases=list(custom["with"]) if custom else ["case-001"])
        active.update(score=score, grading=options.get("grading_mode", "default"))
        (skill / "SKILL.md").write_text(f"---\nname: demo\ndescription: Arithmetic note\n---\nVersion {version}\n")
        active["required_pass"] = options.pop("required_pass", False)
        options.setdefault("evaluated_source", {"repository": "example/skill", "commit": version * 40})
        return runner.run_harbor_eval(
            skill,
            agents,
            output_dir=tmp_path / "results/demo",
            env_mode="docker",
            agent_runtime_preflight=False,
            agent_models=dict.fromkeys(agents, "openai/test-model"),
            **options,
        )

    evaluate.skill = skill
    evaluate.launches = launches
    return evaluate


@pytest.mark.parametrize("grading_mode", ["default", "custom_only"])
def test_live_and_readback_share_regression_math(evaluation, grading_mode):
    prior = evaluation(grading_mode=grading_mode)
    assert "error" not in prior, prior
    current = evaluation("b", 0.2, grading_mode=grading_mode, compare_to=prior["run_id"], reuse_baseline="latest")
    assert "error" not in current, current
    comparison = current["prior_version_comparison"]
    assert comparison["status"] == "available", comparison
    assert comparison["regression"] is True
    assert comparison["agents"]["opencode"]["delta"] == -0.6
    assert comparison["agents"]["opencode"]["current_overall"] == 0.2
    assert comparison["agents"]["opencode"]["prior_overall"] == 0.8
    if grading_mode == "default":
        assert current["agents"]["opencode"]["lift"]["overall"]["delta"] == -0.3
        assert comparison["agents"]["opencode"]["metrics"]["accuracy"]["delta"] == -0.6
    assert current["baseline"]["mode"] == "reused"
    assert evaluation.launches[-1]["baseline"] is None
    readback = compare_versions(Path(current["run_dir"]), Path(prior["run_dir"]))
    assert readback == {key: value for key, value in comparison.items() if key != "rejected_candidates"}


def test_sparse_custom_lift_survives_collection_report_and_version_readback(evaluation):
    # Both arms scored quality twice. Only case-a overlaps, and the sign reverses.
    # The attempt-like suffixes belong to distinct declared cases.
    treatment = {"case-a": {"quality": 0.4}, "case-a-attempt1": {"quality": 1, "cost": 1}, "case-a-attempt2": {}}
    control = {"case-a-attempt2": {"quality": 0, "cost": 0}, "case-a-attempt1": {}, "case-a": {"quality": 0.6}}
    prior = evaluation(custom={"with": control, "without": control})
    assert "error" not in prior, prior.get("error")
    current = evaluation("b", custom={"with": treatment, "without": control}, compare_to=prior["run_id"])
    assert "error" not in current, current.get("error")
    run = Path(current["run_dir"])
    agent = current["agents"]["opencode"]
    assert agent["custom_with_skill"] == {"quality": 0.7, "cost": 1.0}
    assert agent["custom_without_skill"] == {"quality": 0.3, "cost": 0.0}
    assert agent["custom_lift"] == {
        "cost": {"paired_cases": 0},
        "quality": {"with_skill": 0.4, "without_skill": 0.6, "delta": -0.2, "direction": "down", "paired_cases": 1},
    }
    assert json.loads((run / "opencode/custom_lift.json").read_text()) == agent["custom_lift"]
    result = agent_eval_result_from_directory(evaluation.skill, run, use_llm_judge=False)
    report = result.metadata["agent_eval"]
    cards = {card["id"]: card for card in report["agents"]["opencode"]["evaluator_cards"]}
    assert cards["quality"]["lift"] == -0.2
    assert cards["cost"]["lift"] is None
    assert cards["quality"]["comparison_basis"] == {"paired_cases": 1}
    assert cards["cost"]["comparison_basis"] == {"paired_cases": 0}
    html = HTMLReporter().render_all([result])
    assert "Lift compares 1 shared case. Arm scores include all scored trials." in html
    assert "No case was scored by both arms." in html
    # The caption must also survive without a standard lift basis.
    custom_only = copy.deepcopy(current)
    custom_only["metric_set"] = "custom-only"
    custom_only["agents"]["opencode"]["lift"] = {}
    stream = io.StringIO()
    render_evaluation_result(custom_only, console=Console(file=stream, width=200), verbose=True)
    text = stream.getvalue()
    assert "Named custom lift compares shared cases only" in text
    assert "quality (1 shared)" in text
    assert "cost (no shared cases)" in text
    for comparison in (current["prior_version_comparison"], compare_versions(run, Path(prior["run_dir"]))):
        # No shared case means no delta, but the metric must stay listed.
        assert comparison["agents"]["opencode"]["custom_metrics"] == {
            "cost": {"paired_cases": 0},
            "quality": {"current": 0.4, "prior": 0.6, "delta": -0.2, "paired_cases": 1},
        }


@pytest.mark.parametrize("agents,score", [(["opencode"], 1.0), (["codex", "opencode"], 0.2)])
def test_never_activated_current_withholds_all_agent_deltas(evaluation, agents, score):
    options = {"agents": agents, "custom": {"with": {"case": {}}, "without": {"case": {}}}}
    prior = evaluation("a", 0.5, activation={"case": True}, **options)
    activation = {"case": {name: name != "opencode" for name in agents}}
    current = evaluation("b", score, activation=activation, compare_to=prior["run_id"], **options)
    if "codex" in agents:
        assert current["agents"]["codex"]["skill_activation"]["status"] == "activated"
    agent = current["agents"]["opencode"]
    assert agent["skill_activation"]["status"] == "never_activated"
    assert agent["with_skill"]["accuracy"] == score and agent["lift"] == {}

    # Retained summaries can be stale. The checked reward rows still record non-activation.
    root = Path(current["run_dir"])
    for path in (root / "result.json", root / "opencode/with-skill/summary.json"):
        record = json.loads(path.read_text())
        target = record["agents"]["opencode"] if path.name == "result.json" else record
        target["skill_activation"]["status"] = "activated"
        _write(path, record)
    gated = _gate(evaluation, current, current["run_id"], prior["run_id"], "--json", "--fail-on-regression")
    assert gated.exit_code == 1, gated.output
    for comparison in (current["prior_version_comparison"], json.loads(gated.stdout)):
        assert comparison["status"] == "unavailable"
        assert comparison["agents"] == {} and "regression" not in comparison
        assert "current: opencode: skill never activated" in str(comparison["reasons"])


@pytest.mark.parametrize("latest", [False, True])
def test_repaired_trigger_compares_to_never_activated_prior(evaluation, latest):
    custom = {"with": {"case": {}}, "without": {"case": {}}}
    prior = evaluation("a", 0.5, custom=custom, activation={"case": False})
    assert prior["agents"]["opencode"]["skill_activation"]["status"] == "never_activated"
    selector = "latest" if latest else prior["run_id"]
    current = evaluation(
        "b", 0.9, custom=custom, activation={"case": True}, compare_to=selector, reuse_baseline=prior["run_id"]
    )
    assert current["baseline"]["mode"] == "reused"
    gated = _gate(evaluation, current, current["run_id"], selector, "--json", "--fail-on-regression")
    assert gated.exit_code == 0, gated.output
    for comparison in (current["prior_version_comparison"], json.loads(gated.stdout)):
        assert comparison["source_run_id"] == prior["run_id"]
        assert comparison["status"] == "available" and comparison["regression"] is False
        assert comparison["agents"]["opencode"]["delta"] == 0.52


@pytest.mark.parametrize(
    "options,status",
    [
        ({"step_activation": (False, False)}, "never_activated"),
        ({"step_activation": (False, True)}, "activated"),
        ({"activation": {"a": False, "b": True}}, "activated"),
        ({"activation": {"a": False}}, "unknown"),
    ],
)
def test_activation_before_averaging_steps_or_cases(evaluation, options, status):
    cases = {"a": {}, "b": {}}
    custom = None if "step_activation" in options else {"with": cases, "without": cases}
    prior = evaluation("a", 0.8, custom=custom)
    score = (0.1, 0.3) if custom is None else 0.2
    current = evaluation("b", score, custom=custom, compare_to=prior["run_id"], **options)
    assert current["agents"]["opencode"]["skill_activation"]["status"] == status
    gated = _gate(evaluation, current, current["run_id"], "latest", "--json", "--fail-on-regression")
    assert gated.exit_code == 1, gated.output
    for comparison in (current["prior_version_comparison"], json.loads(gated.stdout)):
        if status == "never_activated":
            assert comparison["status"] == "unavailable" and "regression" not in comparison
            assert "current: opencode: skill never activated" in str(comparison["reasons"])
        else:
            assert comparison["status"] == "available" and comparison["regression"] is True


def test_explicit_incompatible_refuses_before_execution(evaluation):
    prior = evaluation()
    current = evaluation("b", 0.2, compare_to=prior["run_id"], n_attempts=2)
    assert "attempt policy changed" in str(current["error"])
    assert len(evaluation.launches) == 1


@pytest.mark.parametrize("missing_config", [True, False])
def test_invalid_prior_reports_only_the_evidence_failure(evaluation, missing_config):
    prior = evaluation()
    current = evaluation("b")
    path = Path(prior["run_dir"])
    if missing_config:
        (path / "run_config.json").unlink()
        reason = "missing or corrupt result/config"
    else:
        path = path.rename(path.with_name("baseline-v1"))
        reason = "run is not completed under the current result contract"
    comparison = compare_versions(Path(current["run_dir"]), path)
    assert comparison["status"] == "unavailable"
    assert comparison["reasons"] == [f"prior: {reason}"]
    with pytest.raises(ValueError) as exc:
        select_prior_version(
            path.parent, path.name, current["comparison_identity"], current_run_dir=Path(current["run_dir"])
        )
    assert str(exc.value) == f"Cannot compare to {path.name}: {reason}"


def test_latest_requires_different_skill_and_can_be_unavailable(evaluation):
    prior = evaluation()
    same = evaluation(compare_to="latest")
    unavailable = same["prior_version_comparison"]
    assert unavailable["status"] == "unavailable"
    assert "unchanged" in str(unavailable["rejected_candidates"])
    assert "regression" not in unavailable
    different = evaluation("b", 0.2, compare_to="latest")
    assert different["prior_version_comparison"]["status"] == "available"
    assert different["prior_version_comparison"]["source_run_id"] in {same["run_id"], prior["run_id"]}


def test_latest_skips_a_run_without_a_recorded_revision(evaluation, monkeypatch):
    prior = evaluation("a", 0.8)
    with monkeypatch.context() as patch:
        patch.setattr(runner, "publication_target_from_path", lambda _path: None)
        unknown = evaluation("b", 0.1, evaluated_source=None)
    current = evaluation("c", 0.2, compare_to="latest")

    comparison = current["prior_version_comparison"]
    assert comparison["source_run_id"] == prior["run_id"]
    assert comparison["regression"] is True
    assert comparison["rejected_candidates"][0]["run_id"] == unknown["run_id"]
    assert "unrecorded" in str(comparison["rejected_candidates"])


@pytest.fixture(params=[("skill", "commit"), ("commit", "skill"), ("commit", "content"), ("content", "commit")])
def disjoint_revisions(request, evaluation, monkeypatch):
    def evaluate(kind, version, *args, **options):
        if kind == "skill":
            return evaluation(version, *args, evaluated_source=None, **options)
        if kind == "content":
            options["evaluated_source"] = {"content_digest": f"sha256:{version * 64}"}
        with monkeypatch.context() as patch:
            patch.setattr(runner, "publication_target_from_path", lambda _path: None)
            return evaluation(version, *args, **options)

    return tuple(partial(evaluate, kind) for kind in request.param)


def test_latest_rejects_disjoint_revision_fields(disjoint_revisions):
    first, second = disjoint_revisions
    first("a")
    comparison = second("a", compare_to="latest")["prior_version_comparison"]

    assert comparison["status"] == "unavailable"
    assert "no shared revision evidence" in comparison["rejected_candidates"][0]["reasons"][0]
    assert "regression" not in comparison


def test_prior_latest_skips_disjoint_revision_fields(evaluation, disjoint_revisions):
    comparable, other = disjoint_revisions
    prior = comparable("a", 0.8)
    skipped = other("b", 0.1)
    current = comparable("b", 0.2, compare_to="latest")

    result = _gate(evaluation, current, current["run_id"], "latest", "--json", "--fail-on-regression")
    assert result.exit_code == 1, result.output
    for comparison in (current["prior_version_comparison"], json.loads(result.stdout)):
        assert comparison["source_run_id"] == prior["run_id"]
        assert [item["run_id"] for item in comparison["rejected_candidates"]] == [skipped["run_id"]]
        assert comparison["agents"]["opencode"]["delta"] == -0.6
        assert comparison["regression"] is True


def test_identical_explicit_source_is_flagged(evaluation):
    prior = evaluation()
    same = evaluation(compare_to=prior["run_id"])
    comparison = same["prior_version_comparison"]
    assert comparison["status"] == "available"
    assert comparison["identical_skill"] is True
    assert comparison["regression"] is False
    assert "not a version change" in " ".join(version_comparison_lines(comparison))


def test_revision_fallback_is_used_when_publication_digest_is_missing(evaluation):
    prior = evaluation("a", 0.8)
    current = evaluation("b", 0.2)
    for run in (prior, current):
        result_path = Path(run["run_dir"]) / "result.json"
        result = json.loads(result_path.read_text())
        result["publication_target"]["skill_digest"] = None
        result["comparison_identity"]["skill"]["publication_target"]["skill_digest"] = None
        _write(result_path, result)

    comparison = compare_versions(Path(current["run_dir"]), Path(prior["run_dir"]))

    assert comparison["status"] == "available"
    assert comparison["identical_skill"] is False
    assert f"rev {'a' * 40}" in version_comparison_lines(comparison)[0]


@pytest.mark.parametrize("arm", ["prior", "current"])
@pytest.mark.parametrize("damage", ["missing", "corrupt", "unscored", "old", "partial", "failed"])
def test_missing_or_unscored_is_not_a_regression(evaluation, damage, arm):
    prior, current = evaluation(), evaluation("b", 0.2)
    damaged = prior if arm == "prior" else current
    reward = next((Path(damaged["run_dir"]) / "opencode/with-skill/trials").glob("*/reward.json"))
    row = json.loads(reward.read_text())
    if damage == "missing":
        reward.unlink()
    elif damage == "corrupt":
        reward.write_text("{")
    elif damage == "failed":
        damaged["agents"]["opencode"]["conditions"]["with_skill"]["execution_status"] = "failed"
        _write(Path(damaged["run_dir"]) / "result.json", damaged)
    else:
        if damage == "unscored":
            row["evaluation_status"] = "failed"
        elif damage == "old":
            row.pop("baseline_evidence")
        else:
            row["entry_id"] = "another-case"
        _write(reward, row)
    comparison = compare_versions(Path(current["run_dir"]), Path(prior["run_dir"]))
    assert comparison["status"] == "unavailable"
    assert comparison["reasons"]
    assert comparison["agents"] == {}
    assert "regression" not in comparison


def test_reused_no_skill_run_can_supply_prior_with_skill(evaluation):
    original = evaluation()
    prior = evaluation("b", 0.7, reuse_baseline=original["run_id"])
    current = evaluation("c", 0.2, compare_to=prior["run_id"])
    assert current["prior_version_comparison"]["status"] == "available"


def test_posthoc_is_read_only_and_prints_table_or_json(evaluation):
    prior, current = evaluation(), evaluation("b", 0.2)
    root = Path(current["run_dir"]).parent

    def snapshot():
        return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    args = [
        "tier3",
        "compare-versions",
        str(evaluation.skill),
        "--current",
        current["run_id"],
        "--prior",
        prior["run_id"],
        "--results-dir",
        str(root.parent),
    ]
    result = CliRunner().invoke(cli, [*args, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["regression"] is True
    table = CliRunner().invoke(cli, args)
    assert table.exit_code == 0, table.output
    assert "Regression" in table.output and "-0.6000" in table.output
    invalid_args = list(args)
    invalid_args[6] = "../outside"
    invalid = CliRunner().invoke(cli, [*invalid_args, "--json"])
    assert invalid.exit_code != 0
    assert snapshot() == before
    assert len(evaluation.launches) == 2


@pytest.mark.parametrize("arm", ["current", "prior"])
@pytest.mark.parametrize("grading_mode", ["default", "custom_only"])
def test_gate_rejects_changed_rewards_at_same_count(evaluation, arm, grading_mode):
    prior = evaluation("a", 0.8, grading_mode=grading_mode)
    current = evaluation("b", 0.2, grading_mode=grading_mode)
    damaged = current if arm == "current" else prior
    folder = Path(damaged["run_dir"]) / "opencode/with-skill"
    reward = next((folder / "trials").glob("*/reward.json"))
    row = json.loads(reward.read_text())

    def gate():
        return _gate(evaluation, current, current["run_id"], prior["run_id"], "--json", "--fail-on-regression")

    reward.write_text(json.dumps(row, sort_keys=True, indent=4))
    intact = gate()
    assert intact.exit_code == 1 and json.loads(intact.stdout)["regression"] is True
    # Each replacement remains scoreable and reverses the decision on its own.
    metrics = ["overall"] if grading_mode == "custom_only" else damaged["agents"]["opencode"]["metrics_with_skill"]
    for key in metrics:
        row[key] = 1.0 if arm == "current" else 0.0
    _write(reward, row)
    changed = gate()
    assert changed.exit_code == 1, changed.output
    payload = json.loads(changed.stdout)
    assert payload["status"] == "unavailable" and payload["agents"] == {}
    assert "regression" not in payload
    assert any(reason.startswith(arm) and "digest" in reason for reason in payload["reasons"])


@pytest.mark.parametrize("selection", ["explicit", "latest"])
def test_reuse_rejects_valid_arm_restored_after_selection(evaluation, monkeypatch, selection):
    import shutil

    other = evaluation("a", baseline_score=0.95)
    selected = evaluation("b")
    arm = Path("opencode/without-skill")
    source = Path(selected["run_dir"]) / arm
    replacement = Path(other["run_dir"]) / arm
    launch = runner._run_agent_pair

    def restore_during_launch(**kwargs):
        assert kwargs["baseline"] is None
        shutil.rmtree(source)
        shutil.copytree(replacement, source)
        return launch(**kwargs)

    monkeypatch.setattr(runner, "_run_agent_pair", restore_during_launch)
    requested = selected["run_id"] if selection == "explicit" else "latest"
    result = evaluation("c", 0.72, reuse_baseline=requested)
    assert result["execution_status"] == "failed"
    assert "Reward digest differs from the selected baseline" in str(result["execution_errors"])
    assert not result["agents"]["opencode"].get("lift")
    assert not list((Path(result["run_dir"]) / arm / "trials").glob("*/reward.json"))


@pytest.mark.parametrize("damage", ["annotation", "missing_digest", "invalid_digest", "other_arm", "legacy"])
def test_reuse_requires_matching_reward_evidence_before_launch(evaluation, damage):
    source = evaluation()
    agent = Path(source["run_dir"]) / "opencode"
    arm = agent / "without-skill"
    reward = next((arm / "trials").glob("*/reward.json"))
    summary = json.loads((arm / "summary.json").read_text())
    if damage == "annotation":
        row = json.loads(reward.read_text())
        row["baseline_evidence"]["annotations"]["_trial_root_name"] = "different-trial"
        _write(reward, row)
    elif damage == "other_arm":
        reward.write_bytes(next((agent / "with-skill/trials").glob("*/reward.json")).read_bytes())
        summary = json.loads((agent / "with-skill/summary.json").read_text())
    elif damage in {"missing_digest", "legacy"}:
        summary.pop("reward_rows_digest", None)
        if damage == "legacy":
            source["agents"]["opencode"]["conditions"]["without_skill"].pop("reward_rows_digest", None)
            _write(Path(source["run_dir"]) / "result.json", source)
    else:
        summary["reward_rows_digest"] = "bad"
    _write(arm / "summary.json", summary)
    refused = evaluation("b", reuse_baseline=source["run_id"])
    assert "digest" in str(refused.get("error", ""))
    assert len(evaluation.launches) == 1


def test_all_report_formats_keep_version_delta_separate(evaluation):
    prior = evaluation()
    current = evaluation("b", 0.2, compare_to=prior["run_id"])
    result = agent_eval_result_from_directory(
        evaluation.skill, Path(current["run_dir"]), engine_result=current, use_llm_judge=False
    )
    assert result is not None
    for reporter in (
        BenchmarkReporter(skill_name="demo", report_scope="tier3"),
        MarkdownReporter(),
        HTMLReporter(),
        CLIReporter(),
    ):
        rendered = reporter.render_all([result])
        assert "Versus prior version" in rendered
        assert "regression" in rendered
    stream = io.StringIO()
    render_evaluation_result(current, console=Console(file=stream, width=200), verbose=False)
    assert "Versus prior version" in stream.getvalue() and "regression" in stream.getvalue()


@pytest.mark.parametrize("changed", ["model", "environment", "judge", "cases", "agents"])
def test_version_compatibility_uses_shared_identity(evaluation, changed):
    prior = evaluation()
    identity = copy.deepcopy(prior["comparison_identity"])
    if changed == "model":
        identity["config"]["agents"]["opencode"]["model"] = "another-model"
    elif changed == "environment":
        identity["config"]["harbor"]["environment"] = "local"
    elif changed == "judge":
        identity["config"]["judge"]["model"] = "another-judge"
    elif changed == "cases":
        identity["expected_case_ids"] = ["another-case"]
    else:
        identity["config"]["agents"] = {}
    with pytest.raises(ValueError, match="Cannot compare to"):
        select_prior_version(
            Path(prior["run_dir"]).parent,
            prior["run_id"],
            identity,
            current_run_dir=Path(prior["run_dir"]).parent / "new",
        )


@pytest.mark.parametrize(
    ("prior_effort", "current_effort", "matches"),
    [
        ("absent", "high", True),  # The prior run was recorded before the effort was stored.
        (None, None, True),
        (None, "high", False),
    ],
)
def test_compare_to_matches_the_pinned_effort_unless_the_prior_run_predates_it(
    evaluation, prior_effort, current_effort, matches
):
    prior = evaluation()
    root = Path(prior["run_dir"]).parent
    identity = copy.deepcopy(prior["comparison_identity"])
    identity["config"]["agents"]["opencode"]["reasoning_effort"] = current_effort
    for name in ("run_config.json", "result.json"):
        path = Path(prior["run_dir"]) / name
        record = json.loads(path.read_text(encoding="utf-8"))
        configs = (
            [record] if name == "run_config.json" else [record["run_config"], record["comparison_identity"]["config"]]
        )
        for config in configs:
            entry = config["agents"]["opencode"]
            entry.pop("reasoning_effort") if prior_effort == "absent" else entry.update(reasoning_effort=prior_effort)
        path.write_text(json.dumps(record), encoding="utf-8")

    if not matches:
        with pytest.raises(ValueError, match="model changed for opencode"):
            select_prior_version(root, prior["run_id"], identity, current_run_dir=root / "new")
        return
    selection = select_prior_version(root, prior["run_id"], identity, current_run_dir=root / "new")
    assert selection["status"] == "available"


def test_latest_rejects_incompatible_candidates(evaluation):
    prior = evaluation()
    identity = dict(prior["comparison_identity"])
    identity["evaluator_version"] = "another-version"
    selection = select_prior_version(
        Path(prior["run_dir"]).parent, "latest", identity, current_run_dir=Path(prior["run_dir"]).parent / "new"
    )
    assert selection["status"] == "unavailable"
    assert "evaluator version changed" in str(selection["rejected_candidates"])


def test_latest_never_selects_a_run_newer_than_the_current_run(evaluation):
    current = evaluation("a", 0.8)
    evaluation("b", 0.2)

    selection = select_prior_version(
        Path(current["run_dir"]).parent,
        "latest",
        current["comparison_identity"],
        current_run_dir=Path(current["run_dir"]),
    )

    assert selection["status"] == "unavailable"
    assert selection["reasons"] == ["No compatible completed run of a different skill revision"]


def test_with_skill_eligibility_reasons_name_the_with_skill_arm(evaluation):
    run = evaluation()
    summary_path = Path(run["run_dir"]) / "opencode/with-skill/summary.json"
    summary = json.loads(summary_path.read_text())
    summary["execution_status"] = "failed"
    _write(summary_path, summary)

    reasons, _ = condition_eligibility(Path(run["run_dir"]), ["opencode"], run["comparison_identity"], "with_skill")

    assert "opencode: with-skill summary is incomplete or failed" in reasons
    assert not any("baseline" in reason for reason in reasons)


def test_malformed_display_scores_are_unavailable():
    assert "unavailable" in version_comparison_lines({"status": "available", "agents": {"agent": {}}})[0]


def test_compare_versions_fail_on_regression_gates_regressions(evaluation):
    prior = evaluation("a", 0.8)
    current = evaluation("b", 0.2)
    root = Path(current["run_dir"]).parent
    args = [
        "tier3",
        "compare-versions",
        str(evaluation.skill),
        "--current",
        current["run_id"],
        "--prior",
        prior["run_id"],
        "--results-dir",
        str(root.parent),
    ]
    runner_cli = CliRunner()

    # Default behavior without --fail-on-regression remains exit 0.
    default_json = runner_cli.invoke(cli, [*args, "--json"])
    assert default_json.exit_code == 0, default_json.output
    default_payload = json.loads(default_json.stdout)
    assert default_payload["status"] == "available"
    assert default_payload["regression"] is True
    assert default_payload["current_run_id"] == current["run_id"]
    assert default_json.stderr == ""

    default_table = runner_cli.invoke(cli, args)
    assert default_table.exit_code == 0, default_table.output
    assert "Regression" in default_table.stdout and "-0.6000" in default_table.stdout
    assert f"Current run: {current['run_id']}" in default_table.stdout

    # With --fail-on-regression, both JSON and human output are emitted unchanged and exit 1,
    # with the reason on stderr.
    gated_json = runner_cli.invoke(cli, [*args, "--json", "--fail-on-regression"])
    assert gated_json.exit_code == 1, gated_json.output
    assert json.loads(gated_json.stdout) == default_payload
    assert gated_json.stderr == "Regression: opencode -0.6000\n"

    gated_table = runner_cli.invoke(cli, [*args, "--fail-on-regression"])
    assert gated_table.exit_code == 1, gated_table.output
    assert gated_table.stdout == default_table.stdout
    assert gated_table.stderr == "Regression: opencode -0.6000\n"


@pytest.mark.parametrize("current_score", [0.8, 0.9])
def test_compare_versions_fail_on_regression_passes_without_regression(evaluation, current_score):
    prior = evaluation("a", 0.8)
    current = evaluation("b", current_score)
    root = Path(current["run_dir"]).parent
    args = [
        "tier3",
        "compare-versions",
        str(evaluation.skill),
        "--current",
        current["run_id"],
        "--prior",
        prior["run_id"],
        "--results-dir",
        str(root.parent),
        "--fail-on-regression",
    ]
    runner_cli = CliRunner()

    json_result = runner_cli.invoke(cli, [*args, "--json"])
    assert json_result.exit_code == 0, json_result.output
    payload = json.loads(json_result.stdout)
    assert payload["status"] == "available"
    assert payload["regression"] is False
    assert json_result.stderr == ""

    table_result = runner_cli.invoke(cli, args)
    assert table_result.exit_code == 0, table_result.output
    assert "Regression" in table_result.stdout and "False" in table_result.stdout


def test_compare_versions_fail_on_regression_unavailable_exits_one(evaluation):
    prior = evaluation("a", 0.8)
    current = evaluation("b", 0.9)
    reward = next((Path(current["run_dir"]) / "opencode/with-skill/trials").glob("*/reward.json"))
    reward.unlink()
    root = Path(current["run_dir"]).parent
    args = [
        "tier3",
        "compare-versions",
        str(evaluation.skill),
        "--current",
        current["run_id"],
        "--prior",
        prior["run_id"],
        "--results-dir",
        str(root.parent),
        "--fail-on-regression",
    ]
    runner_cli = CliRunner()

    json_result = runner_cli.invoke(cli, [*args, "--json"])
    assert json_result.exit_code == 1, json_result.output
    payload = json.loads(json_result.stdout)
    assert payload["status"] == "unavailable"
    assert payload["reasons"]
    assert "regression" not in payload
    assert json_result.stderr == "Regression gate failed: comparison unavailable\n"

    table_result = runner_cli.invoke(cli, args)
    assert table_result.exit_code == 1, table_result.output
    assert "unavailable" in table_result.stdout

    # Unavailable via --prior latest with no prior different revision also emits full output and exits 1.
    no_prior_result = runner_cli.invoke(
        cli,
        [
            "tier3",
            "compare-versions",
            str(evaluation.skill),
            "--current",
            prior["run_id"],
            "--prior",
            "latest",
            "--results-dir",
            str(root.parent),
            "--json",
            "--fail-on-regression",
        ],
    )
    assert no_prior_result.exit_code == 1, no_prior_result.output
    no_prior_payload = json.loads(no_prior_result.stdout)
    assert no_prior_payload["status"] == "unavailable"
    assert "regression" not in no_prior_payload


def test_compare_versions_fail_on_regression_multi_agent_partial_regression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from skillevaluator.tier3 import version_comparison

    skill = tmp_path / "demo"
    skill.mkdir()
    comparison = {
        "status": "available",
        "reasons": [],
        "source_run_id": "run-prior",
        "source_skill_identity": {"publication_target": {"skill_digest": "sha256:prior"}},
        "identical_skill": False,
        "regression": True,
        "agents": {
            "codex": {"prior_overall": 0.6, "current_overall": 0.8, "delta": 0.2, "regression": False},
            "opencode": {"prior_overall": 0.8, "current_overall": 0.7, "delta": -0.1, "regression": True},
        },
    }
    monkeypatch.setattr(version_comparison, "compare_retained_runs", lambda *_args: comparison)
    args = ["tier3", "compare-versions", str(skill), "--current", "run-cur", "--prior", "run-prior"]
    runner_cli = CliRunner()

    default_res = runner_cli.invoke(cli, [*args, "--json"])
    assert default_res.exit_code == 0, default_res.output
    assert json.loads(default_res.stdout) == comparison

    gated_res = runner_cli.invoke(cli, [*args, "--json", "--fail-on-regression"])
    assert gated_res.exit_code == 1, gated_res.output
    assert json.loads(gated_res.stdout) == comparison
    assert gated_res.stderr == "Regression: opencode -0.1000\n"


def _gate(evaluation, run, current, prior, *extra):
    root = Path(run["run_dir"]).parent
    return CliRunner().invoke(
        cli,
        [
            "tier3",
            "compare-versions",
            str(evaluation.skill),
            "--current",
            current,
            "--prior",
            prior,
            "--results-dir",
            str(root.parent),
            *extra,
        ],
    )


@pytest.mark.parametrize("damaged", ["current", "prior"])
def test_regression_gate_refuses_a_missing_step_even_when_all_attempts_remain(evaluation, damaged):
    prior = evaluation("a", 0.8 if damaged == "current" else (1.0, 0.0))
    current = evaluation("b", (0.0, 1.0) if damaged == "current" else 0.2)

    def gate(*extra):
        return _gate(evaluation, current, current["run_id"], prior["run_id"], "--json", "--fail-on-regression", *extra)

    intact = gate()
    assert intact.exit_code == 1, intact.output
    assert json.loads(intact.stdout)["agents"]["opencode"]["delta"] == -0.3

    # Losing the current failure or prior success would turn -0.3 into +0.2.
    run = current if damaged == "current" else prior
    arm = Path(run["run_dir"]) / "opencode/with-skill"
    summary = json.loads((arm / "summary.json").read_text())
    assert (summary["num_trials"], summary["num_reward_rows"]) == (1, 2)
    (arm / "trials/case-001__attempt__step-0/reward.json").unlink()
    # An externally pinned comparison must also reject incomplete evidence before scoring.
    evidence = json.loads(intact.stdout)["evidence"]
    pinned = gate("--expect-evidence", evidence["current_sha256"], evidence["prior_sha256"])
    assert pinned.exit_code == 1, pinned.output
    rejected = json.loads(pinned.stdout)
    assert rejected["status"] == "unavailable" and not rejected["agents"]
    assert "regression" not in rejected and "evidence" not in rejected
    assert "reward row count" in str(rejected["reasons"])
    partial = gate()
    assert partial.exit_code == 1, partial.output
    payload = json.loads(partial.stdout)
    assert payload["status"] == "unavailable"
    assert payload["agents"] == {}
    assert "regression" not in payload
    assert any(reason.startswith(damaged) and "reward row count" in reason for reason in payload["reasons"])


@pytest.mark.parametrize("count", [True, 1.0, "1", None, 0, 2])
def test_reuse_refuses_invalid_or_mismatched_reward_row_counts(evaluation, count):
    run = evaluation()
    path = Path(run["run_dir"]) / "opencode/without-skill/summary.json"
    summary = json.loads(path.read_text())
    if count is None:
        del summary["num_reward_rows"]
    else:
        summary["num_reward_rows"] = count
    _write(path, summary)
    refused = evaluation("b", reuse_baseline=run["run_id"])
    assert "reward row count" in str(refused.get("error", ""))
    assert len(evaluation.launches) == 1


@pytest.mark.parametrize("activated", [False, True])
def test_first_run_self_comparison_only_returns_digests_when_available(evaluation, activated):
    custom = {"with": {"case": {}}, "without": {"case": {}}}
    run = evaluation(custom=custom, activation={"case": activated})
    result = _gate(evaluation, run, run["run_id"], run["run_id"], "--json")
    comparison = json.loads(result.stdout)
    if activated:
        assert result.exit_code == 0 and comparison["status"] == "available"
        evidence = comparison["evidence"]
        assert len(evidence["current_sha256"]) == 64
        assert evidence["current_sha256"] == evidence["prior_sha256"]
    else:
        assert result.exit_code == 1 and comparison["status"] == "unavailable"
        assert "current: opencode: skill never activated" in str(comparison["reasons"])
        assert comparison["agents"] == {} and "evidence" not in comparison
        saved = json.loads((Path(run["run_dir"]) / "result.json").read_text())
        assert saved["agents"]["opencode"]["with_skill"]["accuracy"] == 0.8


def test_fail_on_regression_rejects_a_run_compared_with_itself(evaluation):
    run = evaluation("a", 0.8)

    # Without the flag the comparison stays available and flagged as not a version change.
    default = _gate(evaluation, run, run["run_id"], run["run_id"])
    assert default.exit_code == 0, default.output
    assert "not a version change" in default.stdout

    gated = _gate(evaluation, run, run["run_id"], run["run_id"], "--json", "--fail-on-regression")
    assert gated.exit_code == 1, gated.output
    assert json.loads(gated.stdout)["regression"] is False
    assert f"both resolve to run {run['run_id']}; nothing was compared" in gated.stderr


def test_missing_current_run_is_not_named_as_the_current_run(evaluation):
    run = evaluation("a", 0.8)
    missing = "20991231_000000_1_abcdefabcdef"

    payload_result = _gate(evaluation, run, missing, run["run_id"], "--json", "--fail-on-regression")
    assert payload_result.exit_code == 1, payload_result.output
    payload = json.loads(payload_result.stdout)
    assert payload["status"] == "unavailable"
    assert "current_run_id" not in payload
    assert payload_result.stderr == "Regression gate failed: comparison unavailable\n"

    table = _gate(evaluation, run, missing, run["run_id"])
    assert table.exit_code == 1, table.output
    assert "Current run:" not in table.stdout
    assert table.stdout.startswith("Versus prior version: unavailable")


def test_fail_on_regression_latest_does_not_fall_back_to_the_prior_run(evaluation):
    prior = evaluation("a", 0.8)
    newer = evaluation("b", 0.2)
    (Path(newer["run_dir"]) / "result.json").unlink()  # the new run did not finish

    result = _gate(evaluation, prior, "latest", prior["run_id"], "--fail-on-regression")

    assert result.exit_code == 1, result.output
    assert f"Current run: {prior['run_id']}" in result.stdout
    assert "nothing was compared" in result.stderr
    assert f"newer run has no completed result ({newer['run_id']})" in result.stderr


def test_fail_on_regression_latest_latest_does_not_pass_on_older_runs(evaluation):
    evaluation("a", 0.5)
    middle = evaluation("b", 0.8)
    newest = evaluation("c", 0.1)
    (Path(newest["run_dir"]) / "result.json").unlink()  # the newest run did not finish

    default = _gate(evaluation, middle, "latest", "latest", "--json")
    assert default.exit_code == 0, default.output
    assert json.loads(default.stdout)["current_run_id"] == middle["run_id"]

    gated = _gate(evaluation, middle, "latest", "latest", "--json", "--fail-on-regression")
    assert gated.exit_code == 1, gated.output
    assert json.loads(gated.stdout) == json.loads(default.stdout)
    assert gated.stderr == (
        f"Regression gate failed: --current latest resolved to run {middle['run_id']}, but a newer run has no "
        f"completed result ({newest['run_id']}); pass the id of the run to check as --current\n"
    )


@pytest.mark.parametrize(("current_score", "exit_code"), [(0.7, 1), (0.9, 0)])
def test_fail_on_regression_latest_latest_gates_the_newest_finished_run(evaluation, current_score, exit_code):
    prior = evaluation("a", 0.8)
    current = evaluation("b", current_score)

    result = _gate(evaluation, current, "latest", "latest", "--json", "--fail-on-regression")

    assert result.exit_code == exit_code, result.output
    payload = json.loads(result.stdout)
    assert payload["current_run_id"] == current["run_id"]
    assert payload["source_run_id"] == prior["run_id"]
    assert ("Regression: opencode" in result.stderr) is bool(exit_code)


@pytest.mark.parametrize(("rerun_score", "exit_code"), [(0.78, 1), (0.8, 0), (0.9, 0)])
def test_fail_on_regression_gates_a_rerun_of_the_same_revision_by_score(evaluation, rerun_score, exit_code):
    first = evaluation("a", 0.8)
    rerun = evaluation("a", rerun_score)

    result = _gate(evaluation, rerun, rerun["run_id"], first["run_id"], "--fail-on-regression")

    assert result.exit_code == exit_code, result.output
    assert "not a version change" in result.stdout


def test_prior_latest_lists_the_candidates_it_skipped(evaluation):
    oldest = evaluation("a", 0.3)
    damaged = evaluation("b", 0.9)
    current = evaluation("c", 0.5)
    next((Path(damaged["run_dir"]) / "opencode/with-skill/trials").glob("*/reward.json")).unlink()

    result = _gate(evaluation, current, current["run_id"], "latest", "--json", "--fail-on-regression")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["source_run_id"] == oldest["run_id"]
    assert [candidate["run_id"] for candidate in payload["rejected_candidates"]] == [damaged["run_id"]]


def _replace_recording(evaluation, monkeypatch, run, version, score):
    """Produce a second complete run at the same path and keep the original for replay."""
    slot = Path(run["run_dir"])
    original = slot.rename(slot.parent / "_original")

    def reserve(root, timestamp):
        assert root == slot.parent
        slot.mkdir()
        runner.mark_generated_output_root(slot)
        return slot

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_reserve_run_dir", reserve)
        replacement = evaluation(version, score)
    assert replacement["run_id"] == slot.name
    return original


@pytest.mark.parametrize("mode", ["live-id", "live-latest", "cli-latest", "cli-current"])
def test_selection_rejects_a_different_recording_at_the_same_path(evaluation, monkeypatch, mode):
    from skillevaluator.tier3 import version_comparison

    prior = evaluation("a", 0.8)
    current = evaluation("b", 0.5) if mode.startswith("cli") else None
    run, version, score = (current, "b", 1.0) if mode == "cli-current" else (prior, "c", 0.2)
    slot = Path(run["run_dir"])
    original = _replace_recording(evaluation, monkeypatch, run, version, score)
    replacement = slot.rename(slot.parent / "_replay")
    original.rename(slot)

    def restore():
        slot.rename(original)
        replacement.rename(slot)

    if current is not None:
        args = evaluation, current, current["run_id"], "latest", "--json", "--fail-on-regression"
        before = _gate(*args)
        assert before.exit_code == 1
        assert json.loads(before.stdout)["agents"]["opencode"]["delta"] == -0.3
        select = version_comparison.select_prior_version

        def restore_after_selection(*args, **kwargs):
            selection = select(*args, **kwargs)
            restore()
            return selection

        monkeypatch.setattr(version_comparison, "select_prior_version", restore_after_selection)
        result = _gate(*args)
        comparison = json.loads(result.stdout)
        assert result.exit_code == 1, comparison.get("agents")
    else:
        launch = runner._run_agent_pair

        def restore_during_launch(**kwargs):
            restore()
            return launch(**kwargs)

        monkeypatch.setattr(runner, "_run_agent_pair", restore_during_launch)
        current = evaluation("b", 0.5, compare_to="latest" if mode == "live-latest" else prior["run_id"])
        assert current["execution_status"] == "succeeded"
        comparison = current["prior_version_comparison"]
    assert comparison["status"] == "unavailable", comparison.get("agents")
    assert "changed" in str(comparison["reasons"])
    assert comparison["source_run_id"] == prior["run_id"]
    assert comparison["source_run_dir"] == str(prior["run_dir"])
    assert comparison["source_skill_identity"] == prior["comparison_identity"]["skill"]
    assert "selected_prior_sha256" not in comparison
    assert not comparison["agents"] and "regression" not in comparison and "evidence" not in comparison


@pytest.mark.parametrize("change", ["format", "summary", "reward"])
def test_live_selection_checks_parsed_evidence_even_with_unchanged_result(evaluation, monkeypatch, change):
    prior = evaluation()
    arm = Path(prior["run_dir"]) / "opencode/with-skill"
    target = arm / "summary.json" if change == "summary" else next((arm / "trials").glob("*/reward.json"))
    launch = runner._run_agent_pair

    def rewrite(**kwargs):
        data = json.loads(target.read_text())
        if change != "format":
            data["note"] = "changed"
        target.write_text(json.dumps(data, sort_keys=True, indent=4))
        return launch(**kwargs)

    monkeypatch.setattr(runner, "_run_agent_pair", rewrite)
    comparison = evaluation("b", 0.5, compare_to=prior["run_id"])["prior_version_comparison"]
    assert "evidence" not in comparison and "selected_prior_sha256" not in comparison
    if change == "format":
        assert comparison["agents"]["opencode"]["delta"] == -0.3
    else:
        assert comparison["status"] == "unavailable" and "regression" not in comparison


def test_unrecordable_prior_is_rejected_before_selection(evaluation):
    older, prior = evaluation("a"), evaluation("b")
    path = Path(prior["run_dir"]) / "opencode/with-skill/summary.json"
    _write(path, {**json.loads(path.read_text()), "extra": float("nan")})
    refused = evaluation("c", compare_to=prior["run_id"])
    assert any("cannot record the selected prior evidence: Out of range float" in reason for reason in refused["error"])
    assert len(evaluation.launches) == 2
    comparison = evaluation("c", compare_to="latest")["prior_version_comparison"]
    assert comparison["source_run_id"] == older["run_id"]
    assert prior["run_id"] in str(comparison["rejected_candidates"])
    assert "Out of range float" in str(comparison["rejected_candidates"])


@pytest.mark.parametrize("role", ["current", "prior"])
def test_external_evidence_rejects_a_complete_replacement_under_the_same_run_id(evaluation, monkeypatch, role):
    prior, current = evaluation("a", 0.8), evaluation("b", 0.2)

    def gate(*extra):
        return _gate(evaluation, current, current["run_id"], prior["run_id"], "--json", "--fail-on-regression", *extra)

    original = gate()
    assert original.exit_code == 1 and json.loads(original.stdout)["regression"] is True
    record = json.loads(original.stdout)["evidence"]
    assert record["status"] == "observed"
    pins = ("--expect-evidence", record["current_sha256"], record["prior_sha256"])
    matched = gate(*pins)
    assert matched.exit_code == 1 and json.loads(matched.stdout)["evidence"]["status"] == "matched"
    assert "Regression: opencode" in matched.stderr

    run = current if role == "current" else prior
    _replace_recording(
        evaluation, monkeypatch, run, "b" if role == "current" else "a", 1.0 if role == "current" else 0.0
    )
    observed = gate()
    assert observed.exit_code == 0
    # Recomputing both reference values from the replacement itself cannot expose it.
    local = json.loads(observed.stdout)["evidence"]
    assert gate("--expect-evidence", local["current_sha256"], local["prior_sha256"]).exit_code == 0
    refused = gate(*pins)
    assert refused.exit_code == 1, refused.output
    payload = json.loads(refused.stdout)
    assert payload["status"] == "unavailable" and payload["agents"] == {}
    assert "regression" not in payload and "evidence" not in payload
    assert role in str(payload["reasons"]) and "evidence" in str(payload["reasons"])


@pytest.mark.parametrize("change", ["reverse", "empty", "result", "summary", "reward", "latest"])
def test_evidence_pins_bind_both_resolved_runs(evaluation, change):
    evaluation("a", 0.2)
    current = evaluation("b", 0.8)
    args = (evaluation, current, "latest", "latest", "--json")
    evidence = json.loads(_gate(*args).stdout)["evidence"]
    pins = [evidence["current_sha256"], evidence["prior_sha256"]]
    root = Path(current["run_dir"])
    summary = root / "opencode/with-skill/summary.json"
    summary.write_text(json.dumps(json.loads(summary.read_text()), indent=4, sort_keys=True))
    valid = _gate(*args, "--expect-evidence", *pins)
    assert valid.exit_code == 0 and json.loads(valid.stdout)["evidence"]["status"] == "matched"
    human = _gate(*args[:-1], "--expect-evidence", *pins)
    assert human.exit_code == 0 and "match the supplied evidence digests" in human.stdout
    if change == "reverse":
        pins.reverse()
    elif change == "empty":
        pins[0] = ""
    elif change == "latest":
        evaluation("c", 0.9)
    elif change == "reward":
        reward = next((summary.parent / "trials").glob("*/reward.json"))
        _write(reward, {**json.loads(reward.read_text()), "note": "changed"})
    else:
        path = summary if change == "summary" else root / "result.json"
        _write(path, {**json.loads(path.read_text()), "note": "changed"})
    refused = _gate(*args, "--expect-evidence", *pins)
    assert refused.exit_code == 1 and json.loads(refused.stdout)["status"] == "unavailable"


def test_compare_scores_the_reward_rows_it_checked(evaluation, monkeypatch):
    from skillevaluator.tier3 import version_comparison

    prior, current = evaluation("a", 0.8), evaluation("b", 0.2)
    current_dir = Path(current["run_dir"])
    reward = next((current_dir / "opencode/with-skill/trials").glob("*/reward.json"))
    original = version_comparison._eligible

    def checked(directory, *args, **kwargs):
        outcome = original(directory, *args, **kwargs)
        if directory == current_dir:
            row = json.loads(reward.read_text())
            row.update(dict.fromkeys(current["agents"]["opencode"]["metrics_with_skill"], 1.0))
            _write(reward, row)
        return outcome

    monkeypatch.setattr(version_comparison, "_eligible", checked)
    result = _gate(evaluation, current, current["run_id"], prior["run_id"], "--json", "--fail-on-regression")
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["agents"]["opencode"]["delta"] == -0.6


def test_compare_versions_help_documents_fail_on_regression():
    command = cli.get_command(click.Context(cli), "tier3").get_command(click.Context(cli), "compare-versions")
    option = next(param for param in command.params if param.name == "fail_on_regression")
    assert option.is_flag
    result = CliRunner().invoke(cli, ["tier3", "compare-versions", "--help"])
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.stdout.split())
    assert "Exits 1 when the comparison is unavailable" in help_text
    assert "when --fail-on-regression is set and its gate fails" in help_text
    assert f"--fail-on-regression {option.help}" in " ".join(result.stdout.split())
    assert "overall score only, any drop" in option.help


@pytest.mark.parametrize("score,threshold,passed", [(0.49996, 0.5, True), (0.50001, 0.50001, False)])
def test_published_boundary_in_statistics_plugin_and_live_results(tmp_path, score, threshold, passed):
    from types import SimpleNamespace

    from skillevaluator.tier3 import case_summary, plugin_comparisons
    from skillevaluator.tier3.harbor import stats
    from skillevaluator.tier3.harbor.metrics import CUSTOM_ONLY_METRIC_SET, CUSTOM_SCORE_POLICY
    from skillevaluator.tier3.nemo_gym.results import rollout_verdict

    reward = {"metric_set": CUSTOM_ONLY_METRIC_SET, "score_policy": CUSTOM_SCORE_POLICY, "overall": score}
    trial = stats.TrialObservation("a", reward)
    assert stats._scored_pass_flags([trial], threshold) == {"a": [passed]}
    record = SimpleNamespace(case_id="a", reward=reward, usage={}, first_turn_usage={})
    arm = plugin_comparisons.arm_observations(
        [record], expected_case_ids=["a"], n_attempts=2, stop_on_pass=True, pass_threshold=threshold
    )
    assert arm.observations_complete is passed
    directory = tmp_path / "trial"
    _write(directory / "result.json", {"finished_at": "done", "verifier_result": {"rewards": reward}})
    assert case_summary._live_mark(directory, tmp_path, threshold) == (
        case_summary.PASS if passed else case_summary.FAIL
    )
    _write(directory / "verifier/reward.json", reward)
    row = {"task_id": "a", "verifier_return_code": 0, "verifier_logs_dir": str(directory / "verifier")}
    assert rollout_verdict(row, "a", "a", threshold) is passed


@pytest.mark.parametrize("score,threshold,passed", [(0.49996, 0.5, True), (0.50001, 0.50001, False), (0.5, 0.5, True)])
def test_attempt_policy_matches_early_stop_coverage_and_pass_at_k(tmp_path, score, threshold, passed):
    job = tmp_path / "jobs/demo-opencode-with"
    _job(job, score, grading_mode="custom_only")
    result = runner.collect_harbor_results(
        "demo",
        ["opencode"],
        tmp_path / "out",
        job.parent,
        skip_baseline=True,
        expected_case_ids=["case-001"],
        n_attempts=2,
        stop_on_pass=True,
        pass_threshold=threshold,
        grading_mode="custom_only",
    )
    arm = result["agents"]["opencode"]
    case = arm["pass_at_k"]["with_skill"]["cases"]["case-001"]
    assert case["passed"] is passed
    assert runner.harbor_job_passed(job, threshold) is passed
    assert (arm["execution_status"] == "succeeded") is passed
    assert arm["conditions"]["with_skill"]["expected_attempts"] == (1 if passed else 2)


@pytest.mark.parametrize(
    "field,value", [("pass_threshold", 0.9), ("n_attempts", 2), ("stop_on_pass", True), ("arm", 0.9)]
)
def test_attempt_policy_drift_during_collection_fails_run(evaluation, monkeypatch, field, value):
    prior = evaluation("a", 0.2, grading_mode="custom_only")
    collect = runner.collect_harbor_results

    def drift(**options):
        if field == "arm":
            result = collect(**options)
            result["agents"]["opencode"]["pass_at_k"]["with_skill"]["pass_threshold"] = value
            return result
        return collect(**{**options, field: value})

    monkeypatch.setattr(runner, "collect_harbor_results", drift)
    current = evaluation("b", 0.8, grading_mode="custom_only", compare_to=prior["run_id"])
    assert current["execution_status"] == "failed"
    assert "attempt policy" in str(current["execution_errors"])
    assert current["prior_version_comparison"]["status"] == "unavailable"
    assert current["comparison_identity"]["attempt_policy"] == prior["comparison_identity"]["attempt_policy"]


@pytest.mark.parametrize("arm", ["with_skill", "without_skill"])
@pytest.mark.parametrize(
    "change", ["threshold", "cap", "stop", "formula", "agent", "file", "missing", "decision", "denominator", "flag"]
)
def test_attempt_policy_disagreement_blocks_comparison_or_reuse(evaluation, arm, change):
    prior = evaluation("a", 0.2, grading_mode="custom_only")
    current = evaluation("b", 0.8, grading_mode="custom_only")
    folder = Path(prior["run_dir"])
    path = folder / "opencode" / arm.replace("_", "-") / "summary.json"
    summary = json.loads(path.read_text())
    if change == "missing":
        (folder / "attempt_policy.json").unlink()
    elif change == "file":
        _write(folder / "attempt_policy.json", {**prior["attempt_policy"], "pass_threshold": 0.9})
    elif change == "agent":
        prior["agents"]["opencode"]["pass_at_k"][arm]["pass_threshold"] = 0.9
        _write(folder / "result.json", prior)
    else:
        if change == "formula":
            summary["score_policy"] = "other"
        elif change in {"decision", "denominator", "flag"}:
            for record in (summary["pass_at_k"], prior["agents"]["opencode"]["pass_at_k"][arm]):
                attempt = record["cases"]["case-001"]["attempts"][0]
                if change == "denominator":
                    record["total_cases"] += 1
                else:
                    attempt["passed"] = int(attempt["passed"]) if change == "flag" else not attempt["passed"]
            _write(folder / "result.json", prior)
        else:
            summary["pass_at_k"].update(
                {"threshold": {"pass_threshold": 0.9}, "cap": {"k": True}, "stop": {"stop_on_pass": 0}}[change]
            )
        _write(path, summary)
    if arm == "with_skill":
        gate = _gate(evaluation, current, current["run_id"], prior["run_id"], "--json", "--fail-on-regression")
        assert gate.exit_code == 1
        comparison = json.loads(gate.stdout)
        assert comparison["status"] == "unavailable" and not comparison["agents"]
        assert "regression" not in comparison and "policy" in str(comparison["reasons"])
    else:
        refused = evaluation("c", grading_mode="custom_only", reuse_baseline=prior["run_id"])
        assert "policy" in str(refused.get("error"))
        assert len(evaluation.launches) == 2


def test_compact_result_replays_summary_cases_and_checks_both_records(evaluation, monkeypatch):
    rows = {f"case-{i:03}": {} for i in reversed(range(20))}
    custom = {"with": rows, "without": rows}
    with monkeypatch.context() as patch:
        patch.setattr(runner, "FINAL_RESULT_MAX_BYTES", 50_000)
        prior = evaluation(custom=custom)
    root = Path(prior["run_dir"])
    result = json.loads((root / "result.json").read_text())
    published = result["agents"]["opencode"]["pass_at_k"]
    for arm in ("with_skill", "without_skill"):
        assert published[arm]["cases"] == {}
        assert published[arm]["detail_projection"]["artifact"] == f"{arm}_summary"
    current = evaluation("b", custom=custom, reuse_baseline=prior["run_id"], compare_to=prior["run_id"])
    assert current["baseline"]["mode"] == "reused"
    assert current["prior_version_comparison"]["status"] == "available"
    current_dir = Path(current["run_dir"])
    assert compare_versions(current_dir, root)["status"] == "available"
    for record in ("result.json", "opencode/with-skill/summary.json"):
        path = root / record
        original = path.read_bytes()
        for field in ("total_cases", "required_checks", "detail"):
            data = json.loads(original)
            policy = (
                data["agents"]["opencode"]["pass_at_k"]["with_skill"] if record == "result.json" else data["pass_at_k"]
            )
            if field == "total_cases":
                policy["total_cases"] += 1
            elif field == "required_checks":
                policy["required_checks"]["passed"] += 1
            elif record == "result.json":
                policy["detail_projection"]["artifact"] = "without_skill_summary"
            else:
                policy["cases"].clear()
            _write(path, data)
            assert compare_versions(current_dir, root)["status"] == "unavailable"
        path.write_bytes(original)


def test_pass_replay_preserves_launch_order_at_case_limit(evaluation, monkeypatch):
    from skillevaluator.tier3.harbor import collector

    monkeypatch.setattr(collector, "PUBLISHED_CASE_DETAILS_MAX", 2)
    rows = {"case-z": {}, "case-b": {}, "case-a": {}}
    prior = evaluation(custom={"with": rows, "without": rows})
    assert set(prior["agents"]["opencode"]["pass_at_k"]["with_skill"]["cases"]) == {"case-z", "case-b"}
    root = Path(prior["run_dir"])
    assert compare_versions(root, root)["status"] == "available"


def test_attributed_reward_digest_matches_saved_rows(evaluation, monkeypatch):
    launch = runner._run_agent_pair

    def add_finding(**kwargs):
        result = launch(**kwargs)
        path = kwargs["jobs_dir"] / "demo-opencode-with/case-001__attempt/verifier/reward.json"
        reward = json.loads(path.read_text())
        finding = {"type": "unsafe_action", "score_impact": True, "message": "fixture"}
        reward.update(security=0.0, details={"security": {"score": 0.0, "findings": [finding]}})
        _write(path, reward)
        return result

    monkeypatch.setattr(runner, "_run_agent_pair", add_finding)
    prior = evaluation()
    root = Path(prior["run_dir"])
    saved = json.loads(next((root / "opencode/with-skill/trials").glob("*/reward.json")).read_text())
    assert saved["details"]["security"]["findings"][0]["attribution"]
    assert compare_versions(root, root)["status"] == "available"


def test_restore_changes_required_checks_without_changing_failed_attempt(evaluation):
    prior = evaluation("a", 0.8, pass_threshold=0.99, required_pass=True)
    current = evaluation("b", 0.50, pass_threshold=0.99)
    other = evaluation("c", 0.20, pass_threshold=0.99)
    args = evaluation, current, current["run_id"], prior["run_id"], "--json", "--fail-on-regression"
    intact = _gate(*args)
    assert intact.exit_code == 1
    assert json.loads(intact.stdout)["agents"]["opencode"]["delta"] == -0.36
    before, after = (run["agents"]["opencode"]["pass_at_k"]["with_skill"] for run in (prior, other))
    assert before["passed_cases"] == after["passed_cases"] == 0
    assert before["required_checks"]["passed"] == 1 and after["required_checks"]["passed"] == 0
    target, replacement = (
        next((Path(run["run_dir"]) / "opencode/with-skill/trials").glob("*/reward.json")) for run in (prior, other)
    )
    target.write_bytes(replacement.read_bytes())
    refused = _gate(*args)
    assert refused.exit_code == 1, refused.output
    report = json.loads(refused.stdout)
    assert report["status"] == "unavailable" and "regression" not in report
    assert not report["agents"] and any(reason.startswith("prior") for reason in report["reasons"])


@pytest.mark.parametrize("record", ["summary", "result"])
@pytest.mark.parametrize("change", ["count", "attempt"])
def test_reuse_checks_required_outcomes_in_each_record(evaluation, record, change):
    prior = evaluation()
    root = Path(prior["run_dir"])
    path = root / ("opencode/without-skill/summary.json" if record == "summary" else "result.json")
    data = json.loads(path.read_text())
    policy = data["pass_at_k"] if record == "summary" else data["agents"]["opencode"]["pass_at_k"]["without_skill"]
    if change == "count":
        policy["required_checks"]["scored"] += 1
    else:
        policy["cases"]["case-001"]["attempts"][0]["required_failure"] = "security"
    _write(path, data)
    refused = evaluation("b", reuse_baseline=prior["run_id"])
    assert "policy replay" in str(refused.get("error"))
    assert len(evaluation.launches) == 1
