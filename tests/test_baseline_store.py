# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.evaluation.tier3_report import agent_eval_result_from_directory
from skillevaluator.provider_config import ProviderConfig
from skillevaluator.reporting.benchmark import BenchmarkReporter
from skillevaluator.tier3 import baseline_store
from skillevaluator.tier3.harbor import collector, runner, runtime_preflight
from skillevaluator.tier3.harbor.metrics import CUSTOM_ONLY_METRIC_SET, CUSTOM_SCORE_POLICY, DEFAULT_METRICS


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _job(path: Path, score: float | tuple[float, ...], *, grading_mode: str = "default") -> None:
    steps = ()
    if isinstance(score, tuple):
        steps = score
        score = sum(steps) / len(steps)
    trial = "case-001__attempt"
    _write(
        path / "result.json",
        {
            "n_total_trials": 1,
            "stats": {
                "n_completed_trials": 1,
                "n_errored_trials": 0,
                "n_running_trials": 0,
                "n_pending_trials": 0,
                "n_cancelled_trials": 0,
                "n_retries": 0,
                "evals": {"eval": {"n_trials": 1, "n_errors": 0, "reward_stats": {"reward": {str(score): [trial]}}}},
            },
        },
    )
    result = {"trial_name": trial, "task_id": {"path": str(path / "tasks/case-001")}}
    if steps:
        step_results = []
        for index, value in enumerate(steps):
            name = f"step-{index}"
            reward = {"entry_id": "case-001", **dict.fromkeys(DEFAULT_METRICS, value)}
            _write(path / trial / "steps" / name / "verifier/reward.json", reward)
            step_results.append({"step_name": name, "verifier_result": {"rewards": reward}})
        _write(path / trial / "result.json", {**result, "task_name": "case-001", "step_results": step_results})
        return
    _write(path / trial / "result.json", result)
    reward = {"entry_id": "case-001", **dict.fromkeys(DEFAULT_METRICS, score)}
    if grading_mode == "custom_only":
        reward = {
            "entry_id": "case-001",
            "metric_set": CUSTOM_ONLY_METRIC_SET,
            "score_policy": CUSTOM_SCORE_POLICY,
            "overall": score,
        }
    _write(path / trial / "verifier" / "reward.json", reward)


def _identity() -> dict:
    return baseline_store.comparison_identity(
        {
            "agents": {"codex": {"model": "model-a", "source": "explicit"}},
            "harbor": {"environment": "docker"},
            "judge": {"model": "judge-a"},
        },
        {
            "dataset_digest": "sha256:one",
            "expected_case_ids": ["case-001"],
            "evaluator_version": "1",
            "attempt_policy": {"max_attempts": 1, "stop_on_pass": False, "pass_threshold": 0.5},
        },
    )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("expected_case_ids", ["case-002"], "dataset changed"),
        ("attempt_policy", {"max_attempts": 3}, "attempt policy changed"),
        ("score_policy", "custom", "score policy changed"),
        ("evaluator_version", "2", "evaluator version changed"),
        ("baseline_task_tree_digest", "sha256:new", "staged baseline task tree changed"),
        ("baseline_task_tree_digest", "sha256-v2:new", "source run predates the current task-tree identity format"),
    ],
)
def test_identity_reasons(field: str, value: object, reason: str) -> None:
    old = _identity()
    old["baseline_task_tree_digest"] = "sha256:old"
    current = copy.deepcopy(old)
    current[field] = value
    assert any(reason in item for item in baseline_store.comparison_mismatches(current, old))


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("agents", {"codex": {"model": "model-b", "source": "explicit"}}, "model changed for codex"),
        ("harbor", {"environment": "local"}, "environment"),
        ("judge", {"model": "judge-b"}, "judge/scorer"),
        ("new_setting", True, "new_setting changed"),
    ],
)
def test_config_identity_reasons(field: str, value: object, reason: str) -> None:
    old = _identity()
    current = copy.deepcopy(old)
    current["config"][field] = value
    assert any(reason in item for item in baseline_store.comparison_mismatches(current, old))


@pytest.mark.parametrize(
    ("old_effort", "new_effort", "matches"),
    [
        ("absent", "high", True),  # Recorded before the effort was stored.
        ("absent", None, True),
        ("absent", "medium", False),
        ("low", "absent", False),
        ("high", "absent", True),  # The same runs compared in the other direction.
        (None, "absent", True),
        ("high", "high", True),
        (None, None, True),
        ("high", "medium", False),
        (None, "high", False),  # An agent with no pinned effort does not match a pinned one.
        ("high", None, False),
    ],
)
def test_an_agent_entry_recorded_before_the_effort_still_matches(
    old_effort: str | None, new_effort: str | None, matches: bool
) -> None:
    old, current = _identity(), _identity()
    for identity, effort in ((old, old_effort), (current, new_effort)):
        if effort != "absent":
            identity["config"]["agents"]["codex"]["reasoning_effort"] = effort
    assert (baseline_store.comparison_mismatches(current, old) == []) is matches


def test_identity_separates_skill_and_ignores_only_operational_settings() -> None:
    config = {
        "harbor": {"n_concurrent": 1},
        "evaluated_source": {"revision": "one"},
        "budget": {"max_attempts_total": 1},
    }
    old = baseline_store.comparison_identity(config, {})
    config["harbor"]["n_concurrent"] = 8
    config["evaluated_source"]["revision"] = "two"
    config["budget"]["max_attempts_total"] = 8
    current = baseline_store.comparison_identity(config, {})
    assert current["skill"] != old["skill"]
    assert baseline_store.comparison_mismatches(current, old) == []


def test_identity_tracks_effective_runtime_settings_without_raw_environment_values() -> None:
    config = {
        "harbor": {
            "resources": {"cpus": 4, "memory_mb": 8192},
            "agent_workdir": "/workspace/project",
            "custom_dockerfile_mode": "rebase",
            "runtime_env": {"keys": ["MODEL_TOKEN"], "values_sha256": "a" * 64},
            "environment_kwargs": {"keys": ["credential"], "values_sha256": "b" * 64},
        }
    }
    old = baseline_store.comparison_identity(config, {})
    changed = copy.deepcopy(config)
    changed["harbor"]["runtime_env"]["values_sha256"] = "c" * 64
    current = baseline_store.comparison_identity(changed, {})
    assert baseline_store.comparison_mismatches(current, old)
    assert "MODEL_TOKEN" in str(old["config"])
    assert "credential-value" not in str(old["config"])


def test_identity_uses_arm_neutral_dataset_digest_without_replacing_snapshot_digest() -> None:
    old = baseline_store.comparison_identity(
        {},
        {
            "dataset_digest": "sha256:arm-specific",
            "identity_dataset_digest": "sha256:neutral",
            "baseline_task_tree_digest": "sha256:tree",
        },
    )
    current = baseline_store.comparison_identity(
        {},
        {
            "dataset_digest": "sha256:other-arm-specific",
            "identity_dataset_digest": "sha256:neutral",
            "baseline_task_tree_digest": "sha256:tree",
        },
    )
    assert old["dataset_digest"] == "sha256:arm-specific"
    assert baseline_store.comparison_mismatches(current, old) == []
    current["identity_dataset_digest"] = "sha256:changed"
    assert any("dataset changed" in item for item in baseline_store.comparison_mismatches(current, old))


def test_arm_neutral_dataset_and_staged_task_digests(tmp_path: Path) -> None:
    paired = tmp_path / "paired" / "case-001-without-skill"
    baseline = tmp_path / "baseline" / "case-001"
    with_skill = tmp_path / "with" / "case-001-with-skill"
    for task, has_skill, suffix in (
        (paired, False, "-without-skill"),
        (baseline, False, ""),
        (with_skill, True, "-with-skill"),
    ):
        _write(task / "tests/entry.json", {"id": "case-001", "has_skill": has_skill, "evaluated_skill": "demo"})
        (task / "task.toml").parent.mkdir(parents=True, exist_ok=True)
        (task / "task.toml").write_text(
            f'[task]\nname = "nvidia/skillevaluator-case-001{suffix}"\n',
            encoding="utf-8",
        )
        _write(task / "environment/repo-context.json", {"metadata": task.parent.name})
        (task / "environment/Dockerfile").write_text("FROM python:3.12\n", encoding="utf-8")
        (task / "repo/tools/helper.py").parent.mkdir(parents=True, exist_ok=True)
        (task / "repo/tools/helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    assert baseline_store.identity_dataset_digest([paired]) == baseline_store.identity_dataset_digest([with_skill])
    first_tree = baseline_store.baseline_task_tree_digest({"codex": [paired]})
    assert first_tree == baseline_store.baseline_task_tree_digest({"codex": [baseline]})
    (baseline / "repo/tools/helper.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert first_tree != baseline_store.baseline_task_tree_digest({"codex": [baseline]})


def _baseline_tasks(root: Path, name: str, *, plant: bool) -> list[Path]:
    from skillevaluator.tier3.harbor.adapter import generate_harbor_tasks

    skill = root / "demo"
    if not skill.exists():
        (skill / "evals").mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Fixture.\n---\n# Demo\n", encoding="utf-8")
        cases = [{"id": f"case-{index}", "question": "Say hello.", "ground_truth": "Hello."} for index in range(2)]
        _write(skill / "evals/evals.json", {"skill_name": "demo", "evals": cases})
    return generate_harbor_tasks(skill, root / name, with_skill=False, arm_suffix="-without-skill", plant_canary=plant)


@pytest.mark.skipif(os.name != "posix", reason="planting the decoy needs a POSIX host")
def test_baselines_planted_with_different_tokens_have_the_same_digests(tmp_path: Path) -> None:
    first, second = (_baseline_tasks(tmp_path, name, plant=True) for name in ("first", "second"))
    plain = _baseline_tasks(tmp_path, "plain", plant=False)

    def tokens(tasks: list[Path]) -> set[str]:
        return {
            json.loads((task / "tests/entry.json").read_text("utf-8"))["skilleval_canary"]["token"] for task in tasks
        }

    assert tokens(first).isdisjoint(tokens(second))
    tree = baseline_store.baseline_task_tree_digest({"codex": first}, planted_canary=True)
    assert tree == baseline_store.baseline_task_tree_digest({"codex": second}, planted_canary=True)
    identity = baseline_store.identity_dataset_digest(first, planted_canary=True)
    assert identity == baseline_store.identity_dataset_digest(second, planted_canary=True)
    assert identity == baseline_store.identity_dataset_digest(plain)
    # A baseline staged without a canary is a different environment, so it cannot be reused for a planted run.
    assert tree != baseline_store.baseline_task_tree_digest({"codex": plain})
    # What the token does not touch still counts.
    entry_path = first[0] / "tests/entry.json"
    entry = json.loads(entry_path.read_text("utf-8")) | {"question": "Say goodbye."}
    entry_path.write_text(json.dumps(entry), encoding="utf-8")
    assert tree != baseline_store.baseline_task_tree_digest({"codex": first}, planted_canary=True)
    assert identity != baseline_store.identity_dataset_digest(first, planted_canary=True)


def test_an_entry_that_holds_no_canary_is_hashed_byte_for_byte(tmp_path: Path) -> None:
    (task,) = _baseline_tasks(tmp_path, "plain", plant=False)[:1]
    before = baseline_store.baseline_task_tree_digest({"codex": [task]})
    entry_path = task / "tests/entry.json"
    entry_path.write_text(json.dumps(json.loads(entry_path.read_text("utf-8"))), encoding="utf-8")
    assert baseline_store.baseline_task_tree_digest({"codex": [task]}) != before


def test_unplanted_baselines_hash_authored_canary_named_context_and_settings(tmp_path: Path) -> None:
    (task,) = _baseline_tasks(tmp_path, "plain", plant=False)[:1]
    authored = task / "environment/skilleval-canary/build-input.txt"
    authored.parent.mkdir()
    authored.write_text("before", encoding="utf-8")
    before = baseline_store.baseline_task_tree_digest({"codex": [task]})
    authored.write_text("after", encoding="utf-8")
    after = baseline_store.baseline_task_tree_digest({"codex": [task]})
    assert after != before

    entry_path = task / "tests/entry.json"
    entry = json.loads(entry_path.read_text(encoding="utf-8"))
    entry_path.write_text(json.dumps({**entry, "skilleval_canary": {"note": "original"}}), encoding="utf-8")
    content_digest = baseline_store.baseline_task_tree_digest({"codex": [task]})
    identity = baseline_store.identity_dataset_digest([task])
    entry_path.write_text(json.dumps({**entry, "skilleval_canary": {"note": "changed"}}), encoding="utf-8")
    assert baseline_store.identity_dataset_digest([task]) != identity
    assert baseline_store.baseline_task_tree_digest({"codex": [task]}) != content_digest


@pytest.mark.parametrize(
    ("mode", "baseline", "message"),
    [
        ("reused", {"mode": "reused"}, "source run reused a baseline"),
        ("skipped", {"mode": "skipped"}, "source run skipped its baseline"),
        ("missing", None, "source run predates baseline provenance"),
        ("format", {"mode": "fresh"}, "source run predates the current task-tree identity format"),
    ],
)
def test_baseline_eligibility_explains_source_mode(tmp_path: Path, monkeypatch, mode, baseline, message) -> None:
    monkeypatch.setattr(baseline_store, "run_directory_sort_key", lambda *_args, **_kwargs: "complete")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    identity = baseline_store.comparison_identity(
        {},
        {
            "dataset_digest": "sha256:one",
            "expected_case_ids": [],
            "evaluator_version": "1",
            "attempt_policy": {"max_attempts": 1, "pass_threshold": 0.5, "stop_on_pass": False},
            "score_policy": "policy",
        },
    )
    result = {
        "dataset_digest": "sha256:one",
        "evaluator_version": "1",
        "attempt_policy": {"max_attempts": 1, "pass_threshold": 0.5, "stop_on_pass": False},
        "score_policy": "policy",
        "comparison_identity": identity,
    }
    config = {}
    if baseline is not None:
        result["baseline"] = baseline
        config["baseline"] = baseline
    if mode == "format":
        identity["baseline_task_tree_digest"] = result["baseline_task_tree_digest"] = "sha256:old"
    _write(run_dir / "result.json", result)
    _write(run_dir / "run_config.json", config)
    if mode == "format":
        identity["baseline_task_tree_digest"] = "sha256-v2:new"
    reasons, _ = baseline_store.baseline_eligibility(run_dir, [], identity)
    assert any(message in reason for reason in reasons), (mode, reasons)
    if mode == "format":
        assert reasons == [message]
        assert baseline_store.condition_eligibility(run_dir, [], identity, "with_skill")[0] == [message]
        with pytest.raises(ValueError, match=message):
            baseline_store.select_baseline(tmp_path, "run", [], identity)
        monkeypatch.setattr(baseline_store, "ordered_run_directories", lambda *_args, **_kwargs: [run_dir])
        selected = baseline_store.select_baseline(tmp_path, "latest", [], identity)
        assert selected["mode"] == "fresh"
        assert selected["rejected_candidates"] == [{"run_id": "run", "reasons": [message]}]


@pytest.mark.parametrize(
    ("reference_flag", "skip"),
    [
        ("--reuse-baseline", "--skip-baseline"),
        ("--reuse-baseline", "--skip-with-skill"),
        ("--compare-to", "--skip-with-skill"),
    ],
)
def test_cli_mutual_exclusion(tmp_path: Path, reference_flag: str, skip: str) -> None:
    result = CliRunner().invoke(cli, ["tier3", "evaluate", str(tmp_path), reference_flag, "latest", skip])
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


@pytest.mark.parametrize("swap", ["scores", "files"])
def test_reward_digest_binds_scores_to_cases_and_files(tmp_path: Path, swap: str) -> None:
    from test_issue55_collector_truth import _default_reward, _write_complete_job_result, _write_reward

    jobs = tmp_path / "jobs"
    job = jobs / "demo-codex-without"
    cases = ["case-a", "case-b"]
    for case, value in zip(cases, [0.0, 1.0], strict=True):
        _write_reward(job, case + "__attempt", _default_reward(case, value))
    _write_complete_job_result(job, [case + "__attempt" for case in cases])
    run = tmp_path / "fresh"
    collector.collect_harbor_results("demo", ["codex"], run, jobs, expected_case_ids=cases, skip_with_skill=True)
    assert len(baseline_store.load_baseline_rows(run, "codex")) == 2
    left, right = sorted((run / "codex/without-skill/trials").glob("*/reward.json"))
    a, b = json.loads(left.read_text()), json.loads(right.read_text())
    # Both substitutions preserve the number of rows and every metric mean.
    if swap == "scores":
        for name in (*DEFAULT_METRICS, "overall"):
            a[name], b[name] = b[name], a[name]
    else:
        a, b = b, a
    _write(left, a)
    _write(right, b)
    with pytest.raises(ValueError, match="digest"):
        baseline_store.load_baseline_rows(run, "codex")


def test_reuse_preserves_verified_bytes_when_source_changes(monkeypatch, tmp_path):
    jobs = tmp_path / "jobs"
    _job(jobs / "demo-codex-with", 0.75)
    _job(jobs / "demo-codex-without", 0.25)
    fresh = tmp_path / "fresh"
    collector.collect_harbor_results("demo", ["codex"], fresh, jobs, expected_case_ids=["case-001"])
    source = next((fresh / "codex/without-skill/trials").glob("*/reward.json"))
    original = source.read_bytes()
    reuse = collector.reuse_baseline_rows

    def change_after_read(*args, **kwargs):
        verified = reuse(*args, **kwargs)
        source.write_bytes(b"{}")
        return verified

    monkeypatch.setattr(collector, "reuse_baseline_rows", change_after_read)
    target = tmp_path / "reused"
    collector.collect_harbor_results(
        "demo", ["codex"], target, jobs, expected_case_ids=["case-001"], reused_baseline_dir=fresh
    )
    assert source.read_bytes() != original
    assert (target / source.relative_to(fresh)).read_bytes() == original
    assert baseline_store.load_baseline_rows(target, "codex")


def test_collector_reuses_same_rows_and_lift(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    _job(jobs / "demo-codex-with", 0.75)
    _job(jobs / "demo-codex-without", 0.25)
    fresh = collector.collect_harbor_results(
        "demo", ["codex"], tmp_path / "fresh", jobs, expected_case_ids=["case-001"]
    )

    def guard(name):
        original = getattr(collector, name)

        def checked(*args, **kwargs):
            assert "without" not in str(args), name
            return original(*args, **kwargs)

        monkeypatch.setattr(collector, name, checked)

    for name in (
        "_staged_task_entry_id_map",
        "_extract_rewards",
        "_can_preserve_partial_rewards",
        "_extract_agent_runtime_failures",
        "_extract_trial_failures",
        "_observe_private_trials",
        "_recovered_timeout_attempts",
        "_recovered_job_failure",
    ):
        guard(name)
    reused = collector.collect_harbor_results(
        "demo",
        ["codex"],
        tmp_path / "reuse",
        jobs,
        expected_case_ids=["case-001"],
        reused_baseline_dir=tmp_path / "fresh",
    )
    for key in ("without_skill", "lift", "custom_lift", "pass_at_k", "security_attribution", "conditions"):
        assert reused["agents"]["codex"][key] == fresh["agents"]["codex"][key]
    assert reused["agents"]["codex"]["execution_counts"] == {
        "fresh": {"with_skill": 1, "without_skill": 0},
        "reused": {"without_skill": 1},
    }
    summary = json.loads((tmp_path / "reuse/codex/without-skill/summary.json").read_text())
    assert summary["reused"] is True
    assert baseline_store.load_baseline_rows(tmp_path / "reuse", "codex")


def test_baseline_reload_requires_the_recorded_reward_rows(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    _job(jobs / "demo-codex-with", 0.75)
    _job(jobs / "demo-codex-without", (0.0, 1.0))
    run = tmp_path / "fresh"
    collector.collect_harbor_results("demo", ["codex"], run, jobs, expected_case_ids=["case-001"])
    assert len(baseline_store.load_baseline_rows(run, "codex")) == 2
    next((run / "codex/without-skill/trials").glob("*/reward.json")).unlink()
    with pytest.raises(ValueError, match="without-skill reward row count"):
        baseline_store.load_baseline_rows(run, "codex")


@pytest.mark.parametrize(
    "baseline", [{"mode": "fresh"}, {"mode": "reused", "source_run_id": "source", "source_evaluated_at": "time"}]
)
def test_generated_benchmark_reports_baseline(tmp_path: Path, baseline: dict) -> None:
    jobs, output = tmp_path / "jobs", tmp_path / "output"
    _job(jobs / "demo-codex-with", 0.75)
    _job(jobs / "demo-codex-without", 0.25)
    result = collector.collect_harbor_results("demo", ["codex"], output, jobs, expected_case_ids=["case-001"])
    _write(output / "run_config.json", {"baseline": baseline})
    report_result = agent_eval_result_from_directory(
        tmp_path / "demo", output, engine_result=result, use_llm_judge=False
    )
    assert report_result is not None
    report = BenchmarkReporter(skill_name="demo", report_scope="tier3").render(report_result)
    assert baseline_store.baseline_description(baseline) in report


def test_reused_rows_with_conflicting_policy_fail_collection(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    _job(jobs / "demo-codex-without", 0.25, grading_mode="custom_only")
    collector.collect_harbor_results(
        "demo",
        ["codex"],
        tmp_path / "source",
        jobs,
        skip_with_skill=True,
        expected_case_ids=["case-001"],
        grading_mode="custom_only",
    )
    _job(jobs / "demo-codex-with", 0.75)
    result = collector.collect_harbor_results(
        "demo",
        ["codex"],
        tmp_path / "reuse",
        jobs,
        expected_case_ids=["case-001"],
        reused_baseline_dir=tmp_path / "source",
    )
    agent = result["agents"]["codex"]
    assert agent["execution_status"] == "failed"
    assert "Conflicting score policies across conditions" in str(agent["execution_errors"])
    assert not agent["lift"]


def test_unobserved_policy_defers_to_collection() -> None:
    current, source = _identity(), _identity()
    source["score_policy"] = CUSTOM_SCORE_POLICY
    assert baseline_store.comparison_mismatches(current, source) == []


def test_execution_counts_include_unscoreable_trials(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    _job(jobs / "demo-codex-with", 0.75)
    _job(jobs / "demo-codex-without", 0.25)
    reward = jobs / "demo-codex-with/case-001__attempt/verifier/reward.json"
    _write(reward, {"entry_id": "case-001", "evaluation_status": "failed", "error": "judge unavailable"})
    result = collector.collect_harbor_results(
        "demo", ["codex"], tmp_path / "output", jobs, expected_case_ids=["case-001"]
    )
    agent = result["agents"]["codex"]
    assert agent["execution_status"] == "failed"
    assert agent["execution_counts"]["fresh"] == {"with_skill": 1, "without_skill": 1}


def test_active_failed_trials_count_as_started_and_make_usage_unavailable(monkeypatch, tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    _job(jobs / "demo-codex-with", 0.75)
    _job(jobs / "demo-codex-without", 0.25)
    extract = collector._extract_trial_failures

    def extract_with_crash(job_dir: Path, **kwargs: Any):
        if job_dir.name == "demo-codex-with":
            return [{"trial": "case-002__attempt", "reason": "RuntimeError"}]
        return extract(job_dir, **kwargs)

    monkeypatch.setattr(collector, "_extract_trial_failures", extract_with_crash)
    result = collector.collect_harbor_results(
        "demo", ["codex"], tmp_path / "output", jobs, expected_case_ids=["case-001", "case-002"]
    )
    agent = result["agents"]["codex"]
    assert agent["execution_counts"]["fresh"] == {"with_skill": 2, "without_skill": 1}
    assert agent["measured_usage"]["fresh"]["with_skill"] is None


@pytest.mark.parametrize(
    ("reference_option", "skip"),
    [
        ("reuse_baseline", "skip_baseline"),
        ("reuse_baseline", "skip_with_skill"),
        ("compare_to", "skip_with_skill"),
    ],
)
def test_runner_mutual_exclusion_emits_configuration_failure(tmp_path: Path, reference_option: str, skip: str) -> None:
    events = []
    result = runner._run_harbor_eval_impl(
        tmp_path,
        ["opencode"],
        **{reference_option: "latest", skip: True},
        progress_reporter=SimpleNamespace(emit=events.append),
    )
    assert result["error"]
    assert [(event.stage, event.state) for event in events] == [("configuration", "failed")]


def test_latest_empty_falls_back_and_explicit_missing_rejects(tmp_path: Path) -> None:
    result = baseline_store.select_baseline(tmp_path, "latest", ["codex"], _identity())
    assert result["mode"] == "fresh"
    assert result["rejected_candidates"] == []
    with pytest.raises(ValueError, match="missing or corrupt"):
        baseline_store.select_baseline(tmp_path, "missing", ["codex"], _identity())
    with pytest.raises(ValueError, match="run id"):
        baseline_store.select_baseline(tmp_path, "../outside", ["codex"], _identity())


@pytest.mark.parametrize("grading_mode", ["default", "custom_only"])
def test_runner_fresh_reused_and_incompatible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, grading_mode: str
) -> None:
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
        task = target / "case-001"
        task.mkdir(parents=True)
        (task / "task.toml").write_text(
            'schema_version = "1.3"\n[task]\nname = "case-001"\n[metadata]\nentry_id = "case-001"\n'
        )
        return [task]

    launched = []

    def launch(**kwargs):
        launched.append(kwargs["baseline"] is not None)
        for condition, suffix, score in (("with_skill", "with", 0.75), ("baseline", "without", 0.25)):
            if kwargs[condition] is not None:
                _job(kwargs["jobs_dir"] / f"demo-opencode-{suffix}", score, grading_mode=grading_mode)
        return []

    monkeypatch.setattr(runner, "generate_harbor_tasks", emit)
    monkeypatch.setattr(runner, "_run_agent_pair", launch)
    kwargs = {
        "output_dir": tmp_path / "results",
        "env_mode": "docker",
        "agent_runtime_preflight": False,
        "agent_models": {"opencode": "openai/test-model"},
        "grading_mode": grading_mode,
    }
    fresh = runner.run_harbor_eval(skill, ["opencode"], **kwargs)
    assert "error" not in fresh, fresh
    reused = runner.run_harbor_eval(
        skill,
        ["opencode"],
        reuse_baseline=fresh["run_id"],
        max_attempts_total=1,
        **kwargs,
    )
    assert "error" not in reused, reused
    assert launched == [True, False]
    assert reused["baseline"]["mode"] == "reused"
    assert reused["budget"]["planned_attempts"] == 1
    assert fresh["comparison_identity"]["score_policy"] == reused["comparison_identity"]["score_policy"]
    assert fresh["agents"]["opencode"]["lift"] == reused["agents"]["opencode"]["lift"]
    assert (
        baseline_store.select_baseline(tmp_path / "results", "latest", ["opencode"], fresh["comparison_identity"])[
            "source_run_id"
        ]
        == fresh["run_id"]
    )
    incompatible = runner.run_harbor_eval(skill, ["opencode"], reuse_baseline=fresh["run_id"], n_attempts=3, **kwargs)
    assert incompatible["error"]
    assert "attempt" in str(incompatible["error"])
    assert launched == [True, False]

    source = Path(fresh["run_dir"])
    identity = fresh["comparison_identity"]
    result_path = source / "result.json"
    original_result = result_path.read_text()
    changed = json.loads(original_result)
    changed["baseline"] = {"mode": "reused"}
    result_path.write_text(json.dumps(changed))
    assert any("reused" in reason for reason in baseline_store.baseline_eligibility(source, ["opencode"], identity)[0])
    result_path.write_text(original_result)
    assert baseline_store.baseline_eligibility(source, ["missing-agent"], identity)[0]
    reward = next((source / "opencode/without-skill/trials").glob("*/reward.json"))
    original_reward = reward.read_text()
    for invalid in ("{", "{}"):
        reward.write_text(invalid)
        assert baseline_store.baseline_eligibility(source, ["opencode"], identity)[0]
    partial = json.loads(original_reward)
    partial["entry_id"] = "unexpected-case"
    reward.write_text(json.dumps(partial))
    assert any(
        "coverage" in reason for reason in baseline_store.baseline_eligibility(source, ["opencode"], identity)[0]
    )
    reward.write_text(original_reward)
    summary = source / "opencode/without-skill/summary.json"
    summary.write_text(json.dumps({"execution_status": "failed"}))
    assert any("failed" in reason for reason in baseline_store.baseline_eligibility(source, ["opencode"], identity)[0])
    fallback = baseline_store.select_baseline(tmp_path / "results", "latest", ["opencode"], identity)
    assert fallback["mode"] == "fresh"
    assert {candidate["run_id"] for candidate in fallback["rejected_candidates"]} == {fresh["run_id"], reused["run_id"]}
    reward.unlink()
    assert baseline_store.baseline_eligibility(source, ["opencode"], identity)[0]


@pytest.mark.skipif(os.name != "posix", reason="POSIX verifier input modes")
@pytest.mark.parametrize("scope", ["task", "step"])
def test_native_verifier_input_mode_invalidates_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scope: str
) -> None:
    monkeypatch.chdir(tmp_path)
    skill = tmp_path / "demo"
    evals = skill / "evals"
    task = evals / "harbor" / "case-001"
    task.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Demo skill\n---\n# Demo\n", encoding="utf-8")
    (evals / "config.yaml").write_text(
        "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n",
        encoding="utf-8",
    )
    (task / "instruction.md").write_text("Solve the task.\n", encoding="utf-8")
    task_config = 'schema_version = "1.3"\n[metadata]\nentry_id = "case-001"\n[task]\nname = "nvidia/case-001"\n'
    if scope == "step":
        task_config += '\n[[steps]]\nname = "step-one"\n[steps.verifier]\nenvironment_mode = "separate"\n'
        step = task / "steps" / "step-one"
        step.mkdir(parents=True)
        (step / "instruction.md").write_text("Run step one.\n", encoding="utf-8")
        context = step / "tests"
    else:
        task_config += '\n[verifier]\nenvironment_mode = "separate"\n'
        context = task / "tests"
    (task / "task.toml").write_text(task_config, encoding="utf-8")
    context.mkdir()
    (context / "Dockerfile").write_text(
        "FROM scratch\nCOPY fixture.txt /fixture.txt\nUSER 10001:10001\n", encoding="utf-8"
    )
    (context / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    verifier_input = context / "fixture.txt"
    verifier_input.write_text("unchanged input\n", encoding="utf-8")
    verifier_input.chmod(0o644)

    provider = ProviderConfig(
        provider="openai",
        model="test-model",
        api_key="test-key",
        base_url="https://provider.example/v1",
        litellm_model="openai/test-model",
    )
    monkeypatch.setattr(runner, "resolve_llm_provider", lambda: provider)
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kwargs: [])
    monkeypatch.setattr(
        runtime_preflight,
        "probe_model",
        lambda selected: runtime_preflight.ModelProbeResult(True, selected.provider, selected.model, "available"),
    )
    monkeypatch.setattr(runner, "render_agent_eval_html_report", lambda *_args, **_kwargs: tmp_path / "report.html")
    launched = []

    def launch(**kwargs):
        launched.append(kwargs["baseline"] is not None)
        for condition, suffix, score in (("with_skill", "with", 0.75), ("baseline", "without", 0.25)):
            if kwargs[condition] is not None:
                _job(kwargs["jobs_dir"] / f"demo-opencode-{suffix}", score, grading_mode="custom_only")
        return []

    monkeypatch.setattr(runner, "_run_agent_pair", launch)
    kwargs = {
        "output_dir": Path("results") if scope == "step" else tmp_path / "results",
        "env_mode": "docker",
        "agent_runtime_preflight": False,
        "agent_models": {"opencode": "openai/test-model"},
    }
    fresh = runner.run_harbor_eval(skill, ["opencode"], **kwargs)
    assert "error" not in fresh, fresh
    reused = runner.run_harbor_eval(skill, ["opencode"], reuse_baseline=fresh["run_id"], **kwargs)
    assert "error" not in reused, reused
    assert reused["baseline"]["mode"] == "reused"

    verifier_input.chmod(0o600)
    changed = runner.run_harbor_eval(skill, ["opencode"], reuse_baseline=fresh["run_id"], **kwargs)

    assert "staged baseline task tree changed" in str(changed.get("error"))
    assert launched == [True, False]


def test_usage_separates_missing_and_measured_counters(tmp_path: Path) -> None:
    assert all(value is None for value in baseline_store.measured_condition_usage(tmp_path).values())
    trial = tmp_path / "trials/one"
    _write(trial / "reward.json", {"trial_id": "one"})
    _write(
        trial / "trajectory.json",
        {"final_metrics": {"total_prompt_tokens": 10, "total_completion_tokens": 4, "total_cost_usd": 0.05}},
    )
    usage = baseline_store.measured_condition_usage(tmp_path)
    assert usage["total_prompt_tokens"] == 10
    assert usage["total_completion_tokens"] == 4
    assert usage["total_cost_usd"] == 0.05
    assert usage["total_cached_tokens"] is None


def test_usage_is_unavailable_when_trial_has_multiple_step_rewards(tmp_path: Path) -> None:
    for step, prompt, cost in (("finish", 300, 0.3), ("prepare", 100, 0.1)):
        trial = tmp_path / "trials" / f"case-001__{step}"
        _write(trial / "reward.json", {"trial_id": "case-001"})
        _write(
            trial / "trajectory.json",
            {"final_metrics": {"total_prompt_tokens": prompt, "total_cost_usd": cost}},
        )
    assert all(value is None for value in baseline_store.measured_condition_usage(tmp_path).values())


def test_provenance_description() -> None:
    assert (
        baseline_store.baseline_description({"mode": "reused", "source_run_id": "run", "source_evaluated_at": "time"})
        == "Baseline: reused from run run (time)"
    )
    assert (
        baseline_store.baseline_description({"mode": "fresh", "reuse_reason": "no match"})
        == "Baseline: fresh (reuse not possible: no match)"
    )
