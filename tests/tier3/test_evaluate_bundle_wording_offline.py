# SPDX-License-Identifier: Apache-2.0
"""A run on a prepared runtime package names its arms and lift after the bundle, and a skill run keeps its words.

The run is driven through the real command and engine with only the Harbor launch, provider resolution,
prerequisites and the model probe faked, as the private runtime report acceptance tests fake them. The console
summary, the run directory's HTML report and the Markdown card are read as a bundle author reads them.
"""

from __future__ import annotations

import html
import io
import json
import re
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner
from rich.console import Console

from skillevaluator.cli import cli
from skillevaluator.evaluation.tier3_report import render_agent_eval_html_report
from skillevaluator.tier3.result_display import render_evaluation_result
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import SNAPSHOT, _offline_engine, _prepared

ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--n-concurrent", "2", "--max-cases", "5"]

# Names of the arms and of the lift, and the legend sentences that define them, written the way a skill run
# writes them. Run directory names such as ``claude-code/with-skill/trials`` are paths, not wording, and arm
# identifiers have an underscore.
SKILL_WORDING = re.compile(
    r"OVERALL SKILL LIFT|Skill Lift|Skill Uplift|skill lift"
    r"|\b[Ww]ith(?:out)? [Ss]kill\b|\bNo [Ss]kill\b|(?<![\w/-])(?:no|with|With)-[Ss]kill(?![\w/-])"
    r"|question about the skill|result with the skill|scores with the skill|whether the skill helped"
    r"|skill-only passes"
)
BUNDLE_WORDING = re.compile(
    r"LIFT OVER BASELINE|Lift over baseline|Bundle Uplift|with bundle|With bundle|without bundle"
)


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)


@pytest.fixture
def bundle_run(tmp_path, monkeypatch):
    """Run the command offline once: the bundle root, the run directory and the console output."""
    root = tmp_path / "bundle"
    _prepared(root)
    _offline_engine(monkeypatch)
    results = tmp_path / "results"
    outcome = CliRunner().invoke(
        cli,
        ["tier3", "evaluate-plugin", str(root), *ARGS, "--progress", "off", "--results-dir", str(results)],
    )
    assert outcome.exit_code == 0, outcome.output
    [run_dir] = [path for path in (results / "bundle").iterdir() if path.is_dir() and not path.is_symlink()]
    return root, run_dir, outcome.output


@pytest.fixture
def skill_run(bundle_run, tmp_path):
    """The same saved run without the package's runtime snapshot, so it is read as a skill run."""
    _root, run_dir, _output = bundle_run
    copy = tmp_path / "skill-run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns(SNAPSHOT, "plugin_runtime_evidence.json"))
    return copy


def saved_result(run_dir: Path) -> dict:
    return json.loads((run_dir / "result.json").read_text(encoding="utf-8"))


def console_text(result: dict, *, width: int = 120, verbose: bool = True, skill_path: Path | None = None) -> str:
    """The console summary of a result as a reader sees it."""
    console = Console(file=io.StringIO(), width=width, force_terminal=False)
    render_evaluation_result(result, console=console, verbose=verbose, skill_path=skill_path)
    return console.file.getvalue()


def visible_text(document: str) -> str:
    """The text a reader sees in an HTML document: no scripts, styles or markup."""
    document = re.sub(r"<(script|style)\b.*?</\1>", "", document, flags=re.DOTALL)
    return html.unescape(re.sub(r"<[^>]+>", "\n", document))


def test_console_summary_names_the_arms_and_the_lift_after_the_bundle(bundle_run):
    _root, _run_dir, output = bundle_run

    assert "OVERALL LIFT OVER BASELINE" in output
    assert "with bundle" in output and "without bundle" in output
    assert SKILL_WORDING.findall(output) == []


def test_html_report_names_the_arms_and_the_lift_after_the_bundle(bundle_run):
    _root, run_dir, _output = bundle_run
    text = visible_text((run_dir / "report.html").read_text(encoding="utf-8"))

    assert "Lift over baseline" in text and "With bundle" in text and "Without bundle" in text
    assert "Dimension Scores and Lift over baseline" in text
    assert "result with the bundle" in text and "whether the bundle helped" in text
    assert SKILL_WORDING.findall(text) == []
    # The documents still describe the member skills as skills.
    assert "Skill Execution" in text


def test_markdown_card_names_the_arms_and_the_lift_after_the_bundle(bundle_run):
    _root, run_dir, _output = bundle_run
    card = (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")

    assert re.search(r"^Lift over baseline: \*\*[+-]\d", card, flags=re.MULTILINE)
    assert "(Baseline → Bundle Uplift)" in card
    assert "- Bundle: `bundle`" in card
    assert "checks whether the bundle:" in card
    assert "| With bundle | Baseline |" in card
    assert SKILL_WORDING.findall(card) == []


def test_saved_json_keeps_its_field_names_and_its_wording(bundle_run):
    _root, run_dir, _output = bundle_run
    result = saved_result(run_dir)

    assert {"with_skill", "without_skill", "overall_with_skill", "lift"} <= set(result["agents"]["claude-code"])
    for name in ("result.json", SNAPSHOT, "plugin_runtime_evidence.json", "what_to_fix.json"):
        assert BUNDLE_WORDING.findall((run_dir / name).read_text(encoding="utf-8")) == [], name


def test_a_skill_run_of_the_same_results_keeps_its_wording(bundle_run, skill_run):
    root, _run_dir, _output = bundle_run
    output = console_text(saved_result(skill_run), skill_path=root)

    assert "OVERALL SKILL LIFT" in output and "with skill" in output and "without skill" in output
    assert "With Skill" in output and "No Skill" in output
    assert BUNDLE_WORDING.findall(output) == [] and "BUNDLE" not in output

    render_agent_eval_html_report(
        root,
        skill_run,
        output_path=skill_run / "report.html",
        env_mode="docker",
        use_llm_judge=False,
        include_benchmark=True,
    )
    text = visible_text((skill_run / "report.html").read_text(encoding="utf-8"))
    card = (skill_run / "tier3-benchmark.md").read_text(encoding="utf-8")
    for document in (text, card):
        assert "Skill Lift" in document and "With skill" in document
        assert BUNDLE_WORDING.findall(document) == []
    assert "Skill Uplift" in card and "- Skill: `bundle`" in card


def test_one_process_renders_bundle_then_skill_then_bundle_without_leaking_wording(bundle_run, skill_run):
    """The HTML template compiles once per process, so its wording must follow each render, not the first."""
    root, run_dir, _output = bundle_run

    def lift_label(directory: Path) -> str:
        render_agent_eval_html_report(
            root, directory, output_path=directory / "again.html", env_mode="docker", use_llm_judge=False
        )
        text = visible_text((directory / "again.html").read_text(encoding="utf-8"))
        return (
            "Lift over baseline" if "Lift over baseline" in text else "Skill Lift" if "Skill Lift" in text else "none"
        )

    assert [lift_label(run_dir), lift_label(skill_run), lift_label(run_dir)] == [
        "Lift over baseline",
        "Skill Lift",
        "Lift over baseline",
    ]


@pytest.mark.parametrize("width", [80, 120])
def test_the_result_tables_widen_their_arm_columns_for_the_bundle_label(bundle_run, width):
    root, run_dir, _output = bundle_run
    result = saved_result(run_dir)
    result["plugin_provenance"] = {"complete": True}
    output = console_text(result, width=width, skill_path=root)

    assert "With Bundle" in output and "No Bundle" in output
    assert "Lift over baseline" in output
    assert SKILL_WORDING.findall(output) == []


def test_view_rebuilds_a_missing_report_with_the_bundle_wording(bundle_run, tmp_path, monkeypatch):
    from skillevaluator.tier3 import commands

    root, run_dir, _output = bundle_run
    (run_dir / "report.html").unlink()
    opened: list[str] = []
    monkeypatch.setattr(commands.webbrowser, "open", opened.append)

    viewed = CliRunner().invoke(cli, ["tier3", "view", str(root), "--results-dir", str(run_dir.parent.parent)])

    assert viewed.exit_code == 0, viewed.output
    text = visible_text((run_dir / "report.html").read_text(encoding="utf-8"))
    assert "Lift over baseline" in text and SKILL_WORDING.findall(text) == []


def test_several_agents_get_the_bundle_wording_in_the_per_agent_grid(bundle_run):
    root, run_dir, _output = bundle_run
    result = saved_result(run_dir)
    result["agents"]["codex"] = json.loads(json.dumps(result["agents"]["claude-code"]))
    result["plugin_provenance"] = {"complete": True}
    output = console_text(result, width=140, verbose=False, skill_path=root)

    assert "(without → with bundle)" in output
    assert "OVERALL LIFT OVER BASELINE" in output
    assert SKILL_WORDING.findall(output) == []


@pytest.mark.parametrize(("provenance", "noun"), [(None, "skill"), ({"complete": True}, "bundle")])
def test_the_effect_verdict_line_names_what_was_measured(bundle_run, provenance, noun):
    """The first line after the timing: a clear gain reads "bundle helps" for a bundle run, "skill helps" otherwise."""
    root, run_dir, _output = bundle_run
    result = saved_result(run_dir)
    for case in result["agents"]["claude-code"]["pass_at_k"]["with_skill"]["cases"].values():
        for attempt in case["attempts"]:
            attempt["passed"] = True
    if provenance is not None:
        result["plugin_provenance"] = provenance

    output = console_text(result, skill_path=root)

    other = "skill" if noun == "bundle" else "bundle"
    assert f"✔ {noun} helps" in output and f"{other} helps" not in output


@pytest.mark.parametrize(("provenance", "measure"), [(None, "skill lift"), ({"complete": True}, "lift over baseline")])
def test_a_run_that_did_not_complete_names_what_was_not_measured(provenance, measure):
    result = {
        "execution_status": "failed",
        "execution_errors": ["The evaluation could not start."],
        "agents": {"claude-code": {"execution_status": "failed"}},
    }
    if provenance is not None:
        result["plugin_provenance"] = provenance

    assert f"Evaluation did not complete; {measure} was not measured." in console_text(result, width=100, verbose=False)
