# SPDX-License-Identifier: Apache-2.0
"""The Tier 3 command with a lift mode, driven through the real engine without a live agent.

Only the Harbor launch, provider resolution, prerequisites and the model probe are faked, as in the other
offline tests of the command. Task emission, native staging, collection, the evidence observer, the paired
comparisons and every report writer are real. Which arms launch is read from the fake launch; nothing here
proves that a live agent behaves the way the fake trials do, or what a real ladder run costs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.publication_identity import publication_source_digest
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import SNAPSHOT, _offline_engine, _prepared

ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--n-concurrent", "2", "--max-cases", "5"]
WRAPPER_NOT_MEASURED = "loose parts not measured: needs native loading (--plugin-load native)"


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)


def _bundle(tmp_path: Path, *, cross_component: bool = True) -> Path:
    """Two member skills and five cases that each name both of them (the fixture of the other offline tests)."""
    root = tmp_path / "bundle"
    _prepared(root)
    if not cross_component:
        dataset = root / "skills/member/evals/evals.json"
        cases = json.loads(dataset.read_text(encoding="utf-8"))
        for case in cases:
            case["cross_component"] = False
        dataset.write_text(json.dumps(cases), encoding="utf-8")
    return root


def _run(bundle: Path, results: Path, *extra: str):
    return CliRunner().invoke(
        cli,
        ["tier3", "evaluate-plugin", str(bundle), *ARGS, "--progress", "off", "--results-dir", str(results), *extra],
    )


def _run_dir(results: Path) -> Path:
    (run_dir,) = (path for path in (results / "bundle").iterdir() if path.is_dir() and not path.is_symlink())
    return run_dir


def _sections(run_dir: Path) -> dict[str, dict]:
    snapshot = json.loads((run_dir / SNAPSHOT).read_text(encoding="utf-8"))
    return {section["key"]: section for section in snapshot["sections"]}


def _arms(launches) -> set[str]:
    return {variant for variant, _tasks in launches}


def test_both_under_the_default_wrapper_loading_compares_the_bundle_with_its_member_skills(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    results = tmp_path / "results"

    outcome = _run(bundle, results, "--lift-mode", "both")

    assert outcome.exit_code == 0, outcome.output
    assert _arms(launches) == {"with", "without", "sumofparts"}
    # Before the run: the arms and what they multiply.
    assert "  claude-code: full bundle, baseline, member skills (3 arms, 30 trials, 1.5x an effectiveness run)" in (
        outcome.output
    )
    run_dir = _run_dir(results)
    assert (run_dir / "private_comparisons.json").is_file()
    sections = _sections(run_dir)
    # The comparison of the full bundle with its member skills, and the claim it can and cannot make.
    measures = {row[1] for row in sections["comparisons"]["rows"]}
    assert "Bundle lift (full minus member skills)" in measures
    assert "Effectiveness lift (full minus baseline)" in measures
    # No loose-parts arm ran, so there is no integration claim to make, and the control was not requested.
    eligibility = {row[1]: row for row in sections["eligibility"]["rows"]}
    assert eligibility["Integration lift"][2:] == [None, None, "claim unavailable"]
    assert eligibility["Loose-parts control"][2:] == ["no", "not measured", "not requested"]
    report = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Paired comparisons" in report and "Bundle lift (full minus member skills)" in report
    # After the run: no verdict, and where the comparison with the member skills is. Loose parts were not asked for.
    assert "Integration verdict (claude-code): not measured; a verdict needs --lift-mode ladder with native" in (
        outcome.output
    )
    assert "Loose parts (claude-code)" not in outcome.output


def test_integration_runs_the_full_bundle_against_its_member_skills_without_a_baseline(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)

    outcome = _run(bundle, tmp_path / "results", "--lift-mode", "integration")

    assert outcome.exit_code == 0, outcome.output
    assert _arms(launches) == {"with", "sumofparts"}
    assert "  claude-code: full bundle, member skills (2 arms, 20 trials)" in outcome.output


def test_ladder_under_native_loading_adds_the_loose_parts_arm_and_reads_the_integration_claim(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    results = tmp_path / "results"
    digest = publication_source_digest(bundle)

    outcome = _run(bundle, results, "--lift-mode", "ladder", "--plugin-load", "native")

    assert outcome.exit_code == 0, outcome.output
    assert _arms(launches) == {"with", "without", "sumofparts", "looseparts"}
    # Every arm ran the same five cases.
    assert len({tuple(tasks) for _variant, tasks in launches}) == 1
    assert publication_source_digest(bundle) == digest
    assert (
        "  claude-code: full bundle, baseline, member skills, loose parts (4 arms, 40 trials, 2x an effectiveness run)"
        in outcome.output
    )
    assert "loose parts not measured" not in outcome.output
    run_dir = _run_dir(results)
    sections = _sections(run_dir)
    eligibility = {row[1]: row for row in sections["eligibility"]["rows"]}
    _agent, _measure, eligible, verdict, reason = eligibility["Integration lift"]
    # The console says what the retained rows say, whichever claim the fixture's numbers support.
    expected = (
        f"Integration verdict (claude-code): {verdict}"
        if eligible == "yes"
        else f"Integration verdict (claude-code): {verdict or 'not measured'}; not eligible: {reason}"
    )
    assert expected in outcome.output
    steps = {row[1] for row in sections["comparisons"]["rows"]}
    assert {"skill", "capability", "integration", "plugin"} <= steps


def test_ladder_under_wrapper_loading_launches_three_arms_and_says_loose_parts_were_not_measured(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)

    outcome = _run(bundle, tmp_path / "results", "--lift-mode", "ladder")

    assert outcome.exit_code == 0, outcome.output
    assert _arms(launches) == {"with", "without", "sumofparts"}
    assert "  claude-code: full bundle, baseline, member skills (3 arms, 30 trials, 1.5x an effectiveness run)" in (
        outcome.output
    )
    # Said before the run, and again with the reason the run recorded.
    assert WRAPPER_NOT_MEASURED in outcome.output
    assert "Loose parts (claude-code): not measured:" in outcome.output


def test_a_dataset_without_a_cross_component_case_falls_back_to_effectiveness_with_two_arms(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, cross_component=False)
    launches = _offline_engine(monkeypatch)

    outcome = _run(bundle, tmp_path / "results", "--lift-mode", "ladder")

    assert outcome.exit_code == 0, outcome.output
    assert _arms(launches) == {"with", "without"}
    assert "Lift mode 'ladder' falls back to effectiveness" in outcome.output
    assert "Lift mode: effectiveness. Arms per agent" in outcome.output
    assert "Integration verdict" not in outcome.output


def test_a_run_without_a_lift_mode_still_launches_exactly_two_arms(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    results = tmp_path / "results"

    outcome = _run(bundle, results)

    assert outcome.exit_code == 0, outcome.output
    assert _arms(launches) == {"with", "without"}
    assert "  claude-code: full bundle, baseline (2 arms, 20 trials)" in outcome.output
    assert "Integration verdict" not in outcome.output
    assert not (_run_dir(results) / "private_comparisons.json").exists()


def test_the_signals_view_of_a_run_shows_tool_selection_precision_recall_and_decoy_calls(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    _offline_engine(monkeypatch)
    results = tmp_path / "results"

    assert _run(bundle, results).exit_code == 0

    rows = {(row[0], row[1], row[2]): row for row in _sections(_run_dir(results))["signals"]["rows"]}
    # The fixture's cases expect two skills and one MCP tool, and the fake trials call all of them.
    assert rows[("claude-code", "with_skill", "tool_selection")][3] == "scored"
    assert rows[("claude-code", "with_skill", "tool_selection precision")][6] == 1.0
    assert rows[("claude-code", "with_skill", "tool_selection recall")][6] == 1.0
    assert rows[("claude-code", "with_skill", "tool_selection decoy calls")][6] == 0
    report = (_run_dir(results) / "report.html").read_text(encoding="utf-8")
    assert "tool_selection precision" in report and "tool_selection decoy calls" in report
