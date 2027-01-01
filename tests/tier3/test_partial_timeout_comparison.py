# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An agent timeout leaves a comparison of the paired cases, with coverage still incomplete."""

import json
from pathlib import Path

import pytest
from tests.tier3.test_baseline_timeouts import CASES as TOLERANCE_CASES
from tests.tier3.test_baseline_timeouts import LAUNCH_ERROR, SCORES, SKILL, _activation, _arm, _scored_trial
from tests.tier3.test_baseline_timeouts import _collect as _collect_with_peer

from skillevaluator.evaluation.tier3_report import build_agent_eval_payload, render_agent_eval_html_report
from skillevaluator.reporting.plugin_runtime import project_plugin_runtime
from skillevaluator.reporting.tier3_coverage import partial_comparison_message
from skillevaluator.tier3.harbor import baseline_timeouts, collector
from skillevaluator.tier3.harbor.collector import collect_harbor_results
from skillevaluator.tier3.harbor.report_data import load_agent_data
from skillevaluator.tier3.harbor.stats import RUN_STATISTICS_FIELDS
from skillevaluator.tier3.result_display import render_result

CASES = [f"case-{i:03d}" for i in range(1, 6)]
PERFECT = dict.fromkeys(SCORES, 1.0)
ZERO = dict.fromkeys(SCORES, 0.0)


def _collect(tmp_path: Path):
    return collect_harbor_results(
        SKILL,
        ["codex"],
        tmp_path / "results",
        tmp_path / "jobs",
        expected_case_ids=CASES,
        case_id_by_task_selector={case: case for case in CASES},
        expected_cases=5,
        expected_trials=5,
    )


def test_matching_timeouts_keep_case_comparison_in_live_and_saved_reports(tmp_path: Path) -> None:
    outcomes = [(case, "scored") for case in CASES[:-1]] + [(CASES[-1], "timeout")]
    _arm(tmp_path / "jobs", "codex", "with", outcomes, scores=PERFECT)
    _arm(tmp_path / "jobs", "codex", "without", outcomes, scores=ZERO)
    result = _collect(tmp_path)
    agent = result["agents"]["codex"]
    assert result["execution_status"] == agent["execution_status"] == "failed"
    assert (agent["scored_attempts"], agent["expected_attempts"]) == (8, 10)
    partial = agent["partial_comparison"]
    assert partial["paired_cases"] == 4
    assert partial["expected_cases"] == 5
    assert partial["verdict"] == "pass"
    assert partial["pass_at_k"]["with_skill"]["rate"] == 1.0
    assert partial["pass_at_k"]["without_skill"]["rate"] == 0.0
    assert partial["lift"] == 1.0
    assert agent["pass_at_k"]["with_skill"]["cases"][CASES[-1]]["attempts_missing"] == 1

    run = tmp_path / "results"
    loaded = build_agent_eval_payload(SKILL, load_agent_data(run), use_llm_judge=False)
    assert loaded["agents"]["codex"]["partial_comparison"] == partial
    assert loaded["execution_status"] == "failed"
    assert loaded["overall_score"] is None
    runtime = project_plugin_runtime(result, provenance={"plugin": SKILL})
    assert runtime is not None
    report = render_agent_eval_html_report(tmp_path, run, use_llm_judge=False, include_benchmark=True)
    html = report.read_text(encoding="utf-8")
    assert "4 of 5 paired cases" in html.split('id="tier3-agent-scorecards"')[1].split("</details>")[0]
    pass_table = html.split('id="tier3-pass-at-k"')[1].split("</table>")[0]
    assert "4 of 5 paired cases" in pass_table and "<td>100%</td>" in pass_table
    for rendered in (
        render_result(result),
        str(runtime.payload()),
        html,
        (run / "tier3-benchmark.md").read_text(encoding="utf-8"),
    ):
        text = " ".join(rendered.split())
        assert "4 of 5 paired cases" in text
        assert "verdict PASS" in text
        assert "100.0%" in text
        assert "lift +1.00" in text


@pytest.mark.parametrize("change", ["verifier", "inactive", "security", "lift", "baseline", "nonfinite"])
def test_replay_withholds_a_comparison_from_different_evidence(tmp_path: Path, change: str) -> None:
    outcomes = [(case, "scored") for case in CASES[:-1]] + [(CASES[-1], "timeout")]
    for root in (tmp_path / "original", tmp_path / "new"):
        for variant in ("with", "without"):
            replacement = root.name == "new"
            scores = PERFECT if variant == "with" else ZERO
            if replacement and change == "security" and variant == "with":
                scores = {**PERFECT, "security": 0}
            if replacement and change == "baseline" and variant == "without":
                scores = PERFECT
            _arm(
                root / "jobs",
                "codex",
                variant,
                outcomes,
                scores=scores,
                exception_type="VerifierTimeoutError" if replacement and change == "verifier" else "AgentTimeoutError",
                details=_activation(False) if replacement and change == "inactive" else None,
            )
        _collect(root)
    stale = json.loads((tmp_path / "original/results/codex/statistics.json").read_text(encoding="utf-8"))
    assert stale["partial_comparison"]["verdict"] == "pass"
    if change == "lift":
        stale["partial_comparison"]["lift"] = -1.0
    if change == "nonfinite":
        stale["partial_comparison"]["lift"] = float("nan")
    run = tmp_path / "new/results"
    (run / "codex/statistics.json").write_text(json.dumps(stale), encoding="utf-8")

    reloaded = load_agent_data(run)
    assert reloaded["codex"]["execution_status"] == "failed"
    assert "partial_comparison" not in reloaded["codex"]
    assert "reliability" in reloaded["codex"]


def test_multi_agent_summary_shows_timeout_comparison_before_the_case_table(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    scored = [(case, "scored") for case in CASES]
    for variant, scores in (("with", PERFECT), ("without", ZERO)):
        _arm(jobs, "claude-code", variant, scored, scores=scores)
        _arm(jobs, "codex", variant, [*scored[:-1], (CASES[-1], "timeout")], scores=scores)
    result = collect_harbor_results(
        SKILL,
        ["claude-code", "codex"],
        tmp_path / "results",
        jobs,
        expected_case_ids=CASES,
        expected_cases=5,
        expected_trials=5,
        case_id_by_task_selector={case: case for case in CASES},
    )
    assert "partial_comparison" not in result["agents"]["claude-code"]
    text = render_result(result)
    headline, _, _ = text.partition(CASES[0])
    assert "codex" in headline and "4 of 5 paired cases" in headline
    assert "verdict PASS" in headline and "lift +1.00" in headline
    assert text.count("4 of 5 paired cases") == 1


def test_different_timeouts_use_intersection_and_retain_required_failure(tmp_path: Path) -> None:
    for variant, missing in (("with", 1), ("without", 2)):
        outcomes = [(case, "timeout" if i == missing else "scored") for i, case in enumerate(CASES)]
        _arm(tmp_path / "jobs", "codex", variant, outcomes, scores=PERFECT if variant == "with" else ZERO)
    # A security failure on case 3 still fails quality. Only the baseline missed that case.
    _scored_trial(tmp_path / "jobs/demo-codex-with", f"{CASES[2]}__with2", CASES[2], {**PERFECT, "security": 0})
    partial = _collect(tmp_path)["agents"]["codex"]["partial_comparison"]
    assert partial["paired_cases"] == 3
    assert partial["verdict"] == "fail"
    assert partial["pass_at_k"]["with_skill"]["rate"] == 1.0
    assert partial["lift"] == 1.0


@pytest.mark.parametrize("timeout_arm", ["with", "without"])
def test_one_missing_attempt_excludes_the_entire_pair_from_pass_at_two(tmp_path: Path, timeout_arm: str) -> None:
    for variant in ("with", "without"):
        outcomes = [(case, "scored") for case in CASES for _ in range(2)]
        if variant == timeout_arm:
            outcomes[-1] = (CASES[-1], "timeout")
        _arm(tmp_path / "jobs", "codex", variant, outcomes, scores=PERFECT if variant == "with" else ZERO)
    results = collect_harbor_results(
        SKILL,
        ["codex"],
        tmp_path / "results",
        tmp_path / "jobs",
        n_attempts=2,
        expected_case_ids=CASES,
        case_id_by_task_selector={case: case for case in CASES},
        expected_cases=5,
        expected_trials=10,
    )
    agent = results["agents"]["codex"]
    assert agent["scored_attempts"] == 19
    partial = agent["partial_comparison"]
    assert partial["paired_cases"] == 4
    assert partial["pass_at_k"]["with_skill"] == {"k": 2, "total_cases": 4, "passed_cases": 4, "rate": 1.0}
    assert partial["pass_at_k"]["without_skill"] == {"k": 2, "total_cases": 4, "passed_cases": 0, "rate": 0.0}


def _collect_tolerance_case(root: Path, *, tolerate: bool) -> dict:
    """opencode's baseline times out on case-002; codex completes both arms, so tolerance can keep opencode."""
    first, second = TOLERANCE_CASES
    _arm(root / "jobs", "opencode", "with", [(first, "scored"), (second, "scored")], scores=PERFECT)
    _arm(root / "jobs", "opencode", "without", [(first, "scored"), (second, "timeout")], scores=ZERO)
    for variant in ("with", "without"):
        _arm(root / "jobs", "codex", variant, [(case, "scored") for case in TOLERANCE_CASES])
    launch_errors = [LAUNCH_ERROR.format(agent="opencode", count=1)]
    return _collect_with_peer(root, launch_errors, tolerate_baseline_timeouts=tolerate)


def test_tolerated_baseline_timeout_keeps_no_comparison(tmp_path: Path) -> None:
    failed = _collect_tolerance_case(tmp_path / "failed", tolerate=False)["agents"]["opencode"]
    assert failed["execution_status"] == "failed"
    assert failed["partial_comparison"]["verdict"] == "pass"
    stale = (tmp_path / "failed/results/opencode/statistics.json").read_text(encoding="utf-8")

    agent = _collect_tolerance_case(tmp_path / "tolerated", tolerate=True)["agents"]["opencode"]
    assert agent["execution_status"] == "succeeded"
    assert agent["lift"] == {}
    assert "partial_comparison" not in agent
    run = tmp_path / "tolerated/results"
    statistics = json.loads((run / "opencode/statistics.json").read_text(encoding="utf-8"))
    assert statistics == {field: agent[field] for field in RUN_STATISTICS_FIELDS}
    payload = build_agent_eval_payload(SKILL, load_agent_data(run), use_llm_judge=False)["agents"]["opencode"]
    assert payload["baseline"] is None
    assert "partial_comparison" not in payload

    # statistics.json from an earlier version still holds a comparison whose evidence matches.
    (run / "opencode/statistics.json").write_text(stale, encoding="utf-8")
    reloaded = load_agent_data(run)
    assert reloaded["opencode"]["execution_status"] == "succeeded"
    assert "partial_comparison" in reloaded["opencode"]
    payload = build_agent_eval_payload(SKILL, reloaded, use_llm_judge=False)["agents"]["opencode"]
    assert "partial_comparison" not in payload


def test_failed_statistics_rewrite_does_not_stop_a_tolerated_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = collector._write_generated_root_json
    statistics_writes: list[dict] = []

    def fail_rewrite(path: Path, output_root: Path, payload: dict) -> None:
        if path.parts[-2:] == ("opencode", "statistics.json"):
            statistics_writes.append(payload)
            if len(statistics_writes) == 2:
                raise OSError("disk full")
        write(path, output_root, payload)

    monkeypatch.setattr(collector, "_write_generated_root_json", fail_rewrite)
    results = _collect_tolerance_case(tmp_path, tolerate=True)

    assert ["partial_comparison" in payload for payload in statistics_writes] == [True, False]
    agent = results["agents"]["opencode"]
    assert agent["execution_status"] == "succeeded"
    assert "partial_comparison" not in agent
    assert (
        "statistics.json of opencode was not rewritten after baseline-timeout tolerance (OSError); "
        "reports omit its partial comparison."
    ) in results["warnings"]
    run = tmp_path / "results"
    assert (run / "opencode" / baseline_timeouts.RECORD_ARTIFACT).is_file()
    assert (run / "comparison.json").is_file()
    # The file keeps the first write's comparison; the reloaded report still omits it.
    reloaded = load_agent_data(run)
    assert reloaded["opencode"]["execution_status"] == "succeeded"
    payload = build_agent_eval_payload(SKILL, reloaded, use_llm_judge=False)["agents"]["opencode"]
    assert "partial_comparison" not in payload


def test_saved_comparison_cannot_claim_more_pairs_than_scored_cases(tmp_path: Path) -> None:
    for variant in ("with", "without"):
        outcomes = [(case, "scored") for case in CASES[:-1]] + [(CASES[-1], "timeout")]
        _arm(tmp_path / "jobs", "codex", variant, outcomes, scores=PERFECT)
    agent = _collect(tmp_path)["agents"]["codex"]
    agent["conditions"]["with_skill"]["scored_cases"] = 3
    assert partial_comparison_message(agent) is None


@pytest.mark.parametrize("reason", ["judge", "disjoint", "inactive"])
def test_no_comparison_with_untrusted_or_unpaired_evidence(tmp_path: Path, reason: str) -> None:
    for variant in ("with", "without"):
        scored = CASES[:-1] if reason != "disjoint" or variant == "with" else CASES[-1:]
        _arm(
            tmp_path / "jobs",
            "codex",
            variant,
            [(case, "scored" if case in scored else "timeout") for case in CASES],
            scores=PERFECT,
            exception_type="VerifierTimeoutError" if reason == "judge" else "AgentTimeoutError",
            details=_activation(False) if reason == "inactive" else None,
        )
    assert "partial_comparison" not in _collect(tmp_path)["agents"]["codex"]
