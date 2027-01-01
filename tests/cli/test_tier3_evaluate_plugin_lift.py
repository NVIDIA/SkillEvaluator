# SPDX-License-Identifier: Apache-2.0
"""What a bundle run measures beyond effectiveness: the lift mode option, its refusals and fallbacks.

The mode is resolved, checked against the dataset and planned by the real workflow; only the engine behind it is
replaced, so a refused run that reaches the engine fails the test.
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner
from pydantic import TypeAdapter

from skillevaluator.cli import cli
from skillevaluator.cli_plugin_evaluation import LIFT_MODE_CHOICES, print_lift_results
from skillevaluator.evaluation import EvaluationService, PluginOptions
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_plugin_preflight import CROSS
from tier3.test_plugin_preflight import _bundle as two_skill_bundle
from tier3.test_public_plugin_workflow import _scored_run

ENGINE_MARKER = "ENGINE STARTED"


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)
    monkeypatch.setattr("skillevaluator.cli._offer_local_runtime_install", lambda _agents: None)


def _bundle(root: Path, cases: list[dict] | None = None, *, authored: str | None = None) -> Path:
    """A bundle with member skills ``a`` and ``b``; its default dataset has one cross-component case."""
    cases = [{"id": "one", "prompt": "Use a and b.", **CROSS}] if cases is None else cases
    two_skill_bundle(root, {"a": cases})
    if authored is not None:
        (root / "evals").mkdir()
        (root / "evals/config.yml").write_text(yaml.safe_dump({"schema_version": 1, "plugin": {"lift_mode": authored}}))
    return root


def _invoke(bundle: Path, *args: str, agents: str = "opencode"):
    return CliRunner().invoke(cli, ["tier3", "evaluate-plugin", str(bundle), "-a", agents, "--progress", "off", *args])


def _engine(monkeypatch, tmp_path: Path) -> list[dict]:
    """Replace the engine. It writes a marker into the same output stream, so the order of text is observable."""
    run_dir = _scored_run(tmp_path / "results" / "bundle" / "20261110_010001")
    seen: list[dict] = []

    def engine(self, options, *, progress_reporter=None):
        click.echo(ENGINE_MARKER)
        seen.append({"skip_baseline": options.skip_baseline, "agents": options.agents})
        return {
            "execution_status": "succeeded",
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "agents": {agent: {"with_skill": {}} for agent in options.agents.split(",")},
        }

    monkeypatch.setattr(EvaluationService, "evaluate", engine)
    return seen


def _no_engine(monkeypatch) -> None:
    def never(*_args, **_kwargs):
        pytest.fail("A refused run reached the engine")

    monkeypatch.setattr(EvaluationService, "evaluate", never)


# The option ------------------------------------------------------------------------------------------


def test_the_option_is_offered_by_the_bundle_commands_and_matches_the_modes_the_options_accept():
    # ``validate`` offers it too, from the same definition; the skill command ``tier3 evaluate`` does not.
    for command in (cli.commands["tier3"].commands["evaluate-plugin"], cli.commands["validate"]):
        (option,) = (param for param in command.params if "--lift-mode" in param.opts)

        assert isinstance(option.type, click.Choice) and option.default is None
        # The command keeps its own copy of the choices to stay cheap to load: each must be a mode the workflow
        # accepts.
        assert tuple(option.type.choices) == LIFT_MODE_CHOICES == ("effectiveness", "integration", "both", "ladder")
    for mode in LIFT_MODE_CHOICES:
        assert PluginOptions(lift_mode=mode).lift_mode == mode
    assert "--lift-mode" not in CliRunner().invoke(cli, ["tier3", "evaluate", "--help"]).output


@pytest.mark.parametrize(
    ("authored", "given", "mode", "baseline"),
    [
        (None, None, "effectiveness", True),
        ("both", None, "both", True),
        ("integration", None, "integration", False),
        ("both", "effectiveness", "effectiveness", True),
        ("effectiveness", "integration", "integration", False),
        ("ladder", "both", "both", True),
    ],
)
def test_the_option_beats_the_authored_mode_and_the_default_is_effectiveness(
    tmp_path, monkeypatch, authored, given, mode, baseline
):
    seen = _engine(monkeypatch, tmp_path)

    outcome = _invoke(_bundle(tmp_path / "bundle", authored=authored), *(["--lift-mode", given] if given else []))

    assert outcome.exit_code == 0, outcome.output
    assert f"Lift mode: {mode}. Arms per agent" in outcome.output
    # Integration runs no baseline arm, whatever else was asked.
    assert seen == [{"skip_baseline": not baseline, "agents": "opencode"}]


def test_the_options_stay_plain_data_and_the_command_still_says_the_plan_before_the_first_agent(tmp_path, monkeypatch):
    # A callable field on the options once made this raise PydanticInvalidForJsonSchema.
    TypeAdapter(PluginOptions).json_schema()
    _engine(monkeypatch, tmp_path)

    outcome = _invoke(_bundle(tmp_path / "bundle"), "--lift-mode", "both", "--n-attempts", "2")

    plan = "  opencode: full bundle, baseline, member skills (3 arms, 6 trials, 1.5x an effectiveness run)"
    assert outcome.exit_code == 0, outcome.output
    assert outcome.output.index(plan) < outcome.output.index(ENGINE_MARKER)


# What stops a run, and what changes it ----------------------------------------------------------------


@pytest.mark.parametrize(("given", "authored"), [("both", None), ("ladder", None), (None, "ladder")])
def test_skip_baseline_with_both_or_ladder_is_a_usage_error_before_anything_runs(
    tmp_path, monkeypatch, given, authored
):
    _no_engine(monkeypatch)

    outcome = _invoke(
        _bundle(tmp_path / "bundle", authored=authored), *(["--lift-mode", given] if given else []), "--skip-baseline"
    )

    assert outcome.exit_code == 2
    assert f"--skip-baseline cannot be combined with lift mode '{given or authored}'" in outcome.output
    assert "Usage:" in outcome.output and ENGINE_MARKER not in outcome.output


NO_CROSS = [{"id": "one", "prompt": "Use a."}, {"id": "two", "prompt": "Use b.", "cross_component": True}]


def test_integration_is_refused_before_any_trial_when_no_case_is_cross_component(tmp_path, monkeypatch):
    _no_engine(monkeypatch)

    outcome = _invoke(_bundle(tmp_path / "bundle", NO_CROSS), "--lift-mode", "integration")

    assert outcome.exit_code == 1
    assert "Integration needs cross-component cases" in outcome.output
    assert "None of the 2 cases is one." in outcome.output


LATE_CROSS = [
    {"id": "one", "prompt": "Use a."},
    {"id": "two", "prompt": "Use b."},
    {"id": "three", "prompt": "Use a and b.", **CROSS},
]


@pytest.mark.parametrize(
    ("authored", "flag", "cases_run"),
    [(None, 2, 2), (2, None, 2), (2, 3, 3)],
    ids=["flag", "authored harbor.max_cases", "flag wins over authored"],
)
def test_the_fallback_and_the_planned_trials_follow_the_cases_the_run_will_use(
    tmp_path, monkeypatch, authored, flag, cases_run
):
    _engine(monkeypatch, tmp_path)
    root = _bundle(tmp_path / "bundle", LATE_CROSS)
    if authored:
        (root / "evals").mkdir()
        (root / "evals/config.yml").write_text(yaml.safe_dump({"schema_version": 1, "harbor": {"max_cases": authored}}))
    limit = ["--max-cases", str(flag)] if flag else []

    outcome = _invoke(root, "--lift-mode", "both", "--n-attempts", "2", *limit)

    assert outcome.exit_code == 0, outcome.output
    mode = "both" if cases_run == len(LATE_CROSS) else "effectiveness"
    arms = f"Lift mode: {mode}. Arms per agent (trials = {cases_run} cases x 2 x arms):"
    assert arms in outcome.output
    note = outcome.output.find("falls back to effectiveness")
    # A fallback is explained first, and everything is said before the engine starts.
    assert (note != -1) is (mode == "effectiveness")
    assert note < outcome.output.index(arms) < outcome.output.index(ENGINE_MARKER)


def test_a_bundle_without_a_dataset_still_gets_the_dataset_guidance(tmp_path, monkeypatch):
    _no_engine(monkeypatch)
    root = _bundle(tmp_path / "bundle", [])
    (root / "skills/a/evals/evals.json").unlink()

    outcome = _invoke(root, "--lift-mode", "integration")

    assert outcome.exit_code == 1
    assert "No evaluation cases were found for this bundle." in outcome.output
    assert "cross-component" not in outcome.output


def test_the_fields_are_checked_on_the_dataset_the_wrapper_stages(tmp_path, monkeypatch):
    _engine(monkeypatch, tmp_path)
    root = _bundle(tmp_path / "bundle", [{"id": "member", "prompt": "Use a.", "expected_tools": "Read"}])
    # A root dataset replaces the member datasets, so the invalid member case never reaches an agent.
    (root / "evals").mkdir()
    (root / "evals/evals.json").write_text(json.dumps([{"id": "root", "prompt": "Root task."}]), encoding="utf-8")

    assert _invoke(root).exit_code == 0

    (root / "evals/evals.json").write_text(
        json.dumps([{"id": "root", "prompt": "Root task.", "decoy_tools": [1]}]), encoding="utf-8"
    )
    # The default mode is checked too: the fields are scored in every run.
    refused = _invoke(root)
    assert refused.exit_code == 1 and ENGINE_MARKER not in refused.output
    assert "1 field problem. No agent was started." in refused.output
    assert "evals/evals.json, case 'root': decoy_tools" in refused.output


@pytest.mark.parametrize("selection", [["--case", "one"], ["--max-cases", "1"]], ids=["case", "max-cases"])
def test_signal_fields_are_checked_on_selected_rows_and_should_trigger_on_all_rows(tmp_path, monkeypatch, selection):
    seen = _engine(monkeypatch, tmp_path)
    rows = [
        {"id": "one", "prompt": "Root task."},
        {"id": "two", "prompt": "Other task.", "expected_tools": "Read"},
    ]
    root = _bundle(tmp_path / "bundle", rows)
    (root / "evals").mkdir(exist_ok=True)
    (root / "evals/evals.json").write_text(json.dumps(rows), encoding="utf-8")

    selected = _invoke(root, *selection)
    assert selected.exit_code == 0, selected.output
    assert ENGINE_MARKER in selected.output and len(seen) == 1

    rows[1] = {"id": "two", "prompt": "Other task.", "should_trigger": "false"}
    (root / "evals/evals.json").write_text(json.dumps(rows), encoding="utf-8")
    _no_engine(monkeypatch)

    refused = _invoke(root, *selection)
    assert refused.exit_code == 1 and ENGINE_MARKER not in refused.output
    assert "should_trigger must be true or false, got str." in " ".join(refused.output.split())


# What the run found -------------------------------------------------------------------------------------

VERDICT = "Integration verdict (claude-code): "
NO_CLAIM = ["Integration lift", None, None, "claim unavailable"]
LOOSE = ["Loose-parts control", "no", "not measured", "native loading is required"]
BAD_REASON = ["Integration lift", "no", None, "bad \x1b[31m reason"]
NOT_ASKED = (
    "a verdict needs --lift-mode ladder with native Claude Code loading. The report's Paired comparisons section"
)


@pytest.mark.parametrize(
    ("mode", "row", "lines"),
    [
        ("ladder", ["Integration lift", "yes", "real_integration", None], [VERDICT + "real_integration"]),
        (
            "ladder",
            ["Integration lift", "no", "inconclusive", "The shared comparison is partial."],
            [VERDICT + "inconclusive; not eligible: The shared comparison is partial."],
        ),
        ("both", BAD_REASON, [VERDICT + "not measured; not eligible: bad  reason"]),
        ("both", NO_CLAIM, [VERDICT + f"not measured; {NOT_ASKED} has the lift of the bundle over its member skills."]),
        (
            "ladder",
            NO_CLAIM,
            [
                VERDICT
                + "not measured; the loose-parts arm did not run, so integration could not be separated from the parts."
            ],
        ),
        ("ladder", LOOSE, ["Loose parts (claude-code): not measured: native loading is required"]),
        ("both", LOOSE, []),
        ("effectiveness", NO_CLAIM, []),
        (None, NO_CLAIM, []),
    ],
)
def test_the_integration_verdict_and_the_loose_parts_are_printed_after_the_run(mode, row, lines):
    result = {
        "plugin_provenance": {"lift_mode": mode} if mode else {},
        "plugin_runtime_report": {"sections": [{"key": "eligibility", "rows": [["claude-code", *row]]}]},
    }
    printed: list[str] = []

    print_lift_results(printed.append, result)

    assert printed == lines


@pytest.mark.parametrize(
    "report", [None, {}, {"sections": None}, {"sections": ["x", {"key": "eligibility", "rows": ["y", [1]]}]}]
)
def test_a_missing_or_malformed_report_prints_nothing(report):
    printed: list[str] = []

    print_lift_results(printed.append, {"plugin_provenance": {"lift_mode": "both"}, "plugin_runtime_report": report})

    assert printed == []
