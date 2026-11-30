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
from skillevaluator.subject_wording import _BUNDLE_PHRASES
from skillevaluator.tier3.result_display import render_evaluation_result
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import SNAPSHOT, _offline_engine, _prepared

ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--n-concurrent", "2", "--max-cases", "5"]


# Names of the arms and of the lift, and the legend sentences that define them, written the way a skill run
# writes them. Run directory names such as ``claude-code/with-skill/trials`` are paths, not wording, and arm
# identifiers have an underscore.
def phrase_pattern(phrases):
    return re.compile(r"(?<![\w/-])(?:" + "|".join(re.escape(p) for p in phrases) + r")(?![\w/-])")


SKILL_WORDING = phrase_pattern(
    [
        *_BUNDLE_PHRASES,
        "skill 10/10",
        "question about the skill",
        "result with the skill",
        "scores with the skill",
        "whether the skill helped",
        "skill-only passes",
    ]
)
# Lowercase "lift over baseline" also occurs in pre-existing scored feedback for skill runs.
BUNDLE_WORDING = phrase_pattern(value for value in _BUNDLE_PHRASES.values() if value != "lift over baseline")


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)


@pytest.fixture
def bundle_run(tmp_path, monkeypatch, request):
    """Run the command offline once: the bundle root, the run directory and the console output."""
    root = tmp_path / "bundle"
    _prepared(root)
    _offline_engine(monkeypatch)
    results = tmp_path / "results"
    outcome = CliRunner().invoke(
        cli,
        [
            "tier3",
            "evaluate-plugin",
            str(root),
            *ARGS,
            *getattr(request, "param", []),
            "--progress",
            "off",
            "--results-dir",
            str(results),
        ],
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


def flattened(console_output: str) -> str:
    """Console text on one line: the terminal's wrapping and the panels' borders removed."""
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", console_output).split())


def test_console_summary_names_the_arms_and_the_lift_after_the_bundle(bundle_run):
    _root, _run_dir, output = bundle_run

    assert "OVERALL LIFT OVER BASELINE" in output
    assert "with bundle" in output and "without bundle" in output
    # The run-level next steps name the bundle too; the console wraps them to the terminal's width.
    flat = flattened(output)
    for sentence in ("the bundle showed no clear gain", "without loading the bundle", "pass with the bundle installed"):
        assert sentence in flat, sentence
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
    normalized = " ".join(text.split())
    for sentence in (
        "Each dimension answers one question about the bundle",
        "Score is the agent's result with the bundle",
        "Lift over baseline compares Overall on the metrics and cases both arms scored",
        "the equal-weight mean of the five dimension scores with the bundle",
        "without loading the bundle",
        "bundle 10/10",
    ):
        assert sentence in normalized
    # These labels live in scripts, which visible_text deliberately excludes.
    steps = json.loads(re.search(r"var chart = (.*);", document_text(run_dir)).group(1))
    tokens = json.loads(re.search(r"var recordedTokenData = (.*);", document_text(run_dir)).group(1))
    assert [series["label"] for series in steps["datasets"]] == [
        "claude-code · With bundle",
        "claude-code · Without bundle",
    ]
    assert tokens["labels"] == ["claude-code · With bundle", "claude-code · Without bundle"]


def test_markdown_card_names_the_arms_and_the_lift_after_the_bundle(bundle_run):
    _root, run_dir, _output = bundle_run
    card = (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")

    assert re.search(r"^Lift over baseline: \*\*[+-]\d", card, flags=re.MULTILINE)
    assert "(Baseline → Bundle Uplift)" in card
    assert "- Bundle: `bundle`" in card
    assert "checks whether the bundle:" in card
    assert "| With bundle | Baseline |" in card
    for sentence in (
        "Regenerate this benchmark when the bundle",
        "whether the evidence supports publishing the bundle",
        "when it had the bundle, from 0% to 100%",
        "baseline is the same task attempted without the target bundle",
        "Uplift is `bundle score - baseline score`",
        "the bundle-assisted run scored",
        "by the same agent without the bundle",
        "Lift over baseline compares Overall on the metrics and cases both arms scored",
        "bundle 10/10; baseline 10/10",
    ):
        assert sentence in card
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
def test_result_tables_show_bundle_labels_and_align_stacked_scores(bundle_run, width):
    root, run_dir, _output = bundle_run
    result = saved_result(run_dir)
    result["plugin_provenance"] = {"complete": True}
    output = console_text(result, width=width, skill_path=root)

    assert "With Bundle" in output and "No Bundle" in output
    assert "Lift over baseline compares Overall on the metrics and cases both arms scored" in flattened(output)
    assert SKILL_WORDING.findall(output) == []
    if width == 120:
        # Neither table cuts the longer column label short: Results by Evaluator and Dimension Scores both show it.
        assert (
            sum("With Bundle" in line for line in output.splitlines() if "Evaluator" in line or "Dimension" in line)
            == 2
        )
    if width == 80:
        rows = [line for line in output.splitlines() if re.search(r"(?:With Bundle|No Bundle|Lift)\s+[-+0-9]", line)]
        assert {re.search(r"With Bundle|No Bundle|Lift", row).group() for row in rows} == {
            "With Bundle",
            "No Bundle",
            "Lift",
        }
        assert len(rows) % 3 == 0
        for index in range(0, len(rows), 3):
            assert len({re.search(r"[-+0-9]", row).start() for row in rows[index : index + 3]}) == 1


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


def rerender(root, run_dir, result=None):
    render_agent_eval_html_report(
        root,
        run_dir,
        output_path=run_dir / "report.html",
        env_mode="docker",
        use_llm_judge=False,
        include_benchmark=True,
        engine_result=result,
    )
    return (
        (run_dir / "report.html").read_text(encoding="utf-8"),
        (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8"),
    )


def test_budget_exhausted_bundle_names_the_measure_in_every_summary(bundle_run):
    root, run_dir, _ = bundle_run
    result = saved_result(run_dir)
    result["plugin_provenance"] = {"complete": True}
    result["budget"] = {
        "status": "exhausted",
        "partial": True,
        "planned_attempts": 20,
        "started_attempts": 12,
        "attempts_not_run": 8,
        "not_run": [{"reason": "budget_exhausted"}] * 8,
    }
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    document, card = rerender(root, run_dir, result)
    for text in (console_text(result, skill_path=root), visible_text(document), card):
        assert "Lift over baseline cover only admitted attempts" in text
        assert "Skill Lift" not in text


def test_failed_arm_messages_keep_skill_as_documented(bundle_run):
    root, run_dir, _ = bundle_run
    summary = run_dir / "claude-code/with-skill/summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    data.update(
        execution_status="failed",
        job_failure="Fixture job failure",
        trial_failures=[{"trial": "member-case-1__attempt-1", "reason": "AgentTimeoutError: fixture"}],
    )
    summary.write_text(json.dumps(data), encoding="utf-8")
    document, _ = rerender(root, run_dir)
    text = visible_text(document)
    assert "With skill aggregate job: Fixture job failure" in text
    assert "With skill trial member-case-1__attempt-1: AgentTimeoutError: fixture" in text
    assert "With bundle aggregate job:" not in text and "With bundle trial" not in text


@pytest.mark.parametrize("bundle_run", [["--lift-mode", "integration"], ["--skip-baseline"]], indirect=True)
def test_no_baseline_trials_use_bundle_wording(bundle_run):
    _, run_dir, output = bundle_run
    text = visible_text((run_dir / "report.html").read_text(encoding="utf-8"))
    assert "with-bundle only" in text
    assert SKILL_WORDING.findall(text) == []
    assert "lift not measured" in output


def document_text(run_dir):
    return (run_dir / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "deltas,expected",
    [
        ([-1], "bundle hurts"),
        ([-1, 0], "mixed: bundle hurts on some agents"),
        ([1, 0], "mixed: bundle helps on some agents"),
    ],
)
def test_negative_and_mixed_effect_verdicts_name_the_bundle(bundle_run, deltas, expected):
    root, run_dir, _ = bundle_run
    result = saved_result(run_dir)
    result["plugin_provenance"] = {"complete": True}
    original = result["agents"]["claude-code"]
    result["agents"] = {}
    for index, delta in enumerate(deltas):
        agent = json.loads(json.dumps(original))
        for arm, passed in (("with_skill", delta > 0), ("without_skill", delta < 0)):
            for case in agent["pass_at_k"][arm]["cases"].values():
                for attempt in case["attempts"]:
                    attempt["passed"] = passed
        result["agents"][f"agent-{index}"] = agent
    assert expected in console_text(result, skill_path=root)


def test_recovered_timeout_line_names_the_bundle_arm(bundle_run):
    root, run_dir, _ = bundle_run
    result = saved_result(run_dir)
    result["plugin_provenance"] = {"complete": True}
    result["agents"]["claude-code"]["conditions"]["with_skill"]["recovered_attempts_total"] = 1
    output = console_text(result, width=160, skill_path=root)
    assert "attempt (1 with bundle)" in output


def test_harbor_job_labels_name_the_bundle_without_rewriting_agent_names():
    from skillevaluator.reporting.harbor_viewer import harbor_job_display_links
    from skillevaluator.subject_wording import bundle_run_wording

    trials = [{"harbor_viewer": {"job_url": "https://harbor.example.invalid/with"}}]
    baseline = [{"harbor_viewer": {"job_url": "https://harbor.example.invalid/without"}}]
    viewer = {"jobs": [{"url": trial["harbor_viewer"]["job_url"]} for trial in [*trials, *baseline]]}
    payload = {"harbor_viewer": viewer, "agents": {"No Skill": {"trials": trials, "trials_baseline": baseline}}}
    with bundle_run_wording():
        labels = [job["display_label"] for job in harbor_job_display_links(payload)]
        top = harbor_job_display_links({"harbor_viewer": viewer, "trials": [{**trials[0], "agent": "No Skill"}]})
    assert labels == ["No Skill · With bundle", "No Skill · Without bundle"]
    assert top[0]["display_label"] == "No Skill · With bundle"
