# SPDX-License-Identifier: Apache-2.0
"""``validate`` takes the bundle run options of ``tier3 evaluate-plugin`` and runs a bundle's Tier 3 the same way.

The options are declared once and shared by both commands. They are checked when the command line is parsed or
before any tier starts, so a refused request never costs a trial. For a bundle that asks for Tier 3, ``validate``
runs the live bundle workflow and reads the run the workflow returned; a refusal or a failed run becomes a Tier 3
result instead of an exception, so the Tier 1 and Tier 2 results and the combined report are never lost.

The engine behind the workflow is replaced: either the workflow itself (``EvaluationService.evaluate_plugin``), or
only the Harbor engine under the real workflow (``EvaluationService.evaluate``). The run directories are written
by ``_scored_run``. Tier 1 is real and limited to the schema check, so no scanner is installed.
"""

from __future__ import annotations

import dataclasses
import io
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner
from rich.console import Console

from skillevaluator import cli as cli_module
from skillevaluator import cli_plugin_evaluation
from skillevaluator.cli import _TIER3_GROUP, cli, validate
from skillevaluator.cli_help import GroupedOption
from skillevaluator.cli_plugin_evaluation import (
    BUNDLE_RUN_OPTION_NAMES,
    NO_DATASET_GUIDANCE,
    build_evaluate_plugin_command,
    bundle_run_given,
    bundle_run_options,
)
from skillevaluator.evaluation import EvaluationService, PluginOptions
from skillevaluator.reporting.console_ui import ViewProgressReporter
from skillevaluator.tier3 import plugin_evidence, results_location
from skillevaluator.tier3.plugin_native import PluginLoadError
from skillevaluator.tier3.plugin_preflight import LiftModeUsageError
from skillevaluator.tier3.plugin_prepare import MissingDatasetError, PreparationError
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_plugin_preflight import CROSS
from tier3.test_plugin_preflight import _bundle as two_skill_bundle
from tier3.test_public_plugin_workflow import _scored_run

ENGINE_MARKER = "ENGINE STARTED"
RUN_NAME = "20261110_010001"
# The bundle options, in the order both commands list them.
OPTIONS = ("plugin_load", "lift_mode", "skip_skill_deps", "probe_mcp", "probe_mcp_env", "trial_retries")
REQUIRES_BUNDLE = "require a bundle target (--type plugin)."
# Each option as it is written on the command line, and the flag text a refusal names for it.
GIVEN = {
    "--plugin-load": ["--plugin-load", "native"],
    "--lift-mode": ["--lift-mode", "both"],
    "--skip-skill-deps": ["--skip-skill-deps"],
    "--install-skill-deps": ["--install-skill-deps"],
    "--probe-mcp": ["--probe-mcp"],
    "--no-probe-mcp": ["--no-probe-mcp"],
    "--trial-retries": ["--trial-retries", "0"],
}
EVALUATE_PLUGIN = cli.commands["tier3"].commands["evaluate-plugin"]


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)
    monkeypatch.delenv("SKILLEVALUATOR_PROFILE", raising=False)
    # A shell or a runner that forces colour must not change the text these tests read: Rich draws on a
    # terminal that FORCE_COLOR or TTY_COMPATIBLE declares, and NO_COLOR turns the colour off for good.
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("TTY_COMPATIBLE", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr("skillevaluator.cli._offer_local_runtime_install", lambda _agents: None)


# Fixtures -----------------------------------------------------------------------------------------------


def _bundle(root: Path, cases: list[dict] | None = None, *, root_dataset: list[dict] | None = None) -> Path:
    """A bundle with member skills ``a`` and ``b`` and one cross-component case, with the heading Tier 1 asks for."""
    cases = [{"id": "one", "prompt": "Use a and b.", **CROSS}] if cases is None else cases
    two_skill_bundle(root, {"a": cases} if cases else {}, root_dataset=root_dataset)
    for name in ("a", "b"):
        member = root / "skills" / name / "SKILL.md"
        member.write_text(member.read_text(encoding="utf-8") + "\n# Title\n", encoding="utf-8")
    return root


def _skill(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text("---\nname: sample\ndescription: Test skill\n---\n# Title\n", encoding="utf-8")
    return root


def _scored(run_dir: Path, *, with_score: float = 0.8, baseline: float = 0.8) -> Path:
    """A scored run for one agent, with the given overall score per arm."""
    _scored_run(run_dir)
    for arm, score in (("with-skill", with_score), ("without-skill", baseline)):
        summary = run_dir / "opencode" / arm / "summary.json"
        document = json.loads(summary.read_text(encoding="utf-8"))
        document["scores"] = dict.fromkeys(document["scores"], score)
        summary.write_text(json.dumps(document), encoding="utf-8")
    return run_dir


def _engine_result(run_dir: Path, **extra) -> dict:
    return {
        "execution_status": "succeeded",
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "agents": {"opencode": {"with_skill": {}}},
        **extra,
    }


def _validate(target, out: Path, *args: str, agents: str = "opencode", reports: str = "json"):
    # The width is pinned, so what the console wraps does not depend on the terminal that runs the tests.
    return CliRunner().invoke(
        cli,
        ["validate", str(target), "--checks", "schema", "--no-llm", "-a", agents, "-r", reports, "-o", str(out), *args],
        env={"COLUMNS": "120"},
    )


def _report(out: Path) -> dict:
    [path] = out.glob("skillevaluator-output-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _tier3_entry(report: dict) -> dict:
    return next(entry for entry in report["results"] if entry["validator"] == "AGENT_EVAL")


def _plain(text: str) -> str:
    """The text without colour codes. The console of the command is made when the package is imported, and reads
    FORCE_COLOR then: no fixture can undo that, so the text read from it is stripped instead."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _text(outcome) -> str:
    """The console output on one line: where Rich wrapped it does not matter."""
    return " ".join(_plain(outcome.output).split())


def _workflow(monkeypatch, behaviour=None) -> list[SimpleNamespace]:
    """Replace the bundle workflow. ``behaviour`` is the engine result, or an exception to raise."""
    calls: list[SimpleNamespace] = []

    def evaluate_plugin(self, options, *, plugin_options=None, progress_reporter=None):
        calls.append(SimpleNamespace(options=options, plugin_options=plugin_options, reporter=progress_reporter))
        outcome = behaviour() if callable(behaviour) else behaviour
        if isinstance(outcome, BaseException):
            raise outcome
        return {"execution_status": "succeeded"} if outcome is None else outcome

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", evaluate_plugin)
    return calls


def _harbor(monkeypatch, run_dir: Path) -> list[dict]:
    """Replace only the Harbor engine under the real bundle workflow. It writes a marker into the output."""
    seen: list[dict] = []

    def engine(self, options, *, progress_reporter=None):
        click.echo(ENGINE_MARKER)
        seen.append({"skill_path": options.skill_path, "skip_baseline": options.skip_baseline})
        return _engine_result(run_dir)

    monkeypatch.setattr(EvaluationService, "evaluate", engine)
    return seen


def _nothing_runs(monkeypatch, *, policy: bool = False) -> None:
    """Fail the test when any tier, the dataset generation or either engine starts, and with ``policy`` when the
    validation policy is read."""

    def forbidden(name):
        def fail(*_args, **_kwargs):
            pytest.fail(f"{name} ran")

        return fail

    for name in ("run_validation", "_run_dedup_or_skip", "_run_agent_eval_or_skip", "_ensure_autopilot_dataset"):
        monkeypatch.setattr(cli_module, name, forbidden(name))
    for name in ("evaluate", "evaluate_plugin"):
        monkeypatch.setattr(EvaluationService, name, forbidden(f"EvaluationService.{name}"))
    if policy:
        monkeypatch.setattr("skillevaluator.validators.policy.resolve_policy", forbidden("resolve_policy"))


def _tiers_12_stubs(monkeypatch) -> dict[str, int]:
    """Count Tier 1 (the real one) and Tier 2 (a stub, as it needs no embeddings here) calls."""
    calls = {"tier1": 0, "tier2": 0}
    real = cli_module.run_validation

    def tier1(path, **kwargs):
        calls["tier1"] += 1
        return real(path, **kwargs)

    def tier2(path, **_kwargs):
        calls["tier2"] += 1
        return []

    monkeypatch.setattr(cli_module, "run_validation", tier1)
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", tier2)
    return calls


# The shared definition ------------------------------------------------------------------------------------


def test_bundle_run_option_names_are_plugin_options_fields_and_disjoint_from_tier3_evaluate():
    fields = {field.name for field in dataclasses.fields(PluginOptions)}
    own = {"policy_path", "profile", "repo_root", "block_on_incomplete"}
    skill_command = cli.commands["tier3"].commands["evaluate"]
    skill_params = {param.name for param in skill_command.params}

    assert BUNDLE_RUN_OPTION_NAMES == OPTIONS
    # Each name is a field the workflow reads, and the command forwards the rest to ``tier3 evaluate`` as it is.
    assert set(OPTIONS) <= fields
    assert not set(OPTIONS) & skill_params and not set(OPTIONS) & own
    # ``validate`` declares each exactly once, so the keyword arguments it collects hold the group and nothing else.
    validate_names = [param.name for param in validate.params]
    assert [validate_names.count(name) for name in OPTIONS] == [1] * len(OPTIONS)


def test_validate_and_evaluate_plugin_share_one_definition():
    here = {param.name: param for param in validate.params}
    there = {param.name: param for param in EVALUATE_PLUGIN.params}

    for name in OPTIONS:
        assert here[name].to_info_dict() == there[name].to_info_dict(), name
        assert here[name].callback is there[name].callback, name
    # ``validate`` lists them in its Tier 3 panel; the command has no panels.
    for name in OPTIONS:
        assert isinstance(here[name], GroupedOption) and here[name].help_group == _TIER3_GROUP, name
        assert type(there[name]) is click.Option, name
    # They are the bundle workflow's, so neither skill command offers them.
    for command in (cli.commands["tier3"].commands["evaluate"], cli.commands["evaluate"]):
        assert not {param.name for param in command.params} & set(OPTIONS)


def test_every_row_of_the_table_defaults_to_none_or_an_empty_tuple():
    # An option counts as given when its value is neither, so a row with any other default (a plain flag defaults
    # to False) would read as given on every ``validate`` of a skill and refuse it. What a row defaults to is read
    # from the value the command receives: click's own default of an option that is not given varies by version.
    received: list[dict] = []

    @click.command()
    @bundle_run_options()
    def probe(**bundle_run):
        received.append(dict(bundle_run))

    assert CliRunner().invoke(probe, []).exit_code == 0
    assert set(received[0]) == {name for name, _declaration, _settings in cli_plugin_evaluation._BUNDLE_RUN_OPTIONS}
    for name, value in received[0].items():
        assert value in (None, ()), name
    assert not bundle_run_given(received[0])


def test_an_option_added_to_the_table_appears_on_both_commands(monkeypatch, tmp_path):
    # A row defaults to None, as every row must: an option counts as given when it is not None or ().
    extra = ("extra_probe", "--extra-probe", {"is_flag": True, "default": None, "help": "A table row."})
    monkeypatch.setattr(
        cli_plugin_evaluation, "_BUNDLE_RUN_OPTIONS", (*cli_plugin_evaluation._BUNDLE_RUN_OPTIONS, extra)
    )
    built: list[dict] = []
    monkeypatch.setattr(
        cli_plugin_evaluation,
        "build_plugin_options",
        lambda bundle_run, **_kwargs: built.append(dict(bundle_run)) or PluginOptions(),
    )
    seen = _workflow(monkeypatch)
    rebuilt = build_evaluate_plugin_command(
        cli.commands["tier3"].commands["evaluate"], console=Console(file=io.StringIO())
    )

    @click.command()
    @bundle_run_options(cls=GroupedOption, help_group="Extra")
    def throwaway(**bundle_run):
        built.append(dict(bundle_run))

    for command in (rebuilt, throwaway):
        help_text = CliRunner().invoke(command, ["--help"])
        assert help_text.exit_code == 0, help_text.output
        assert "--extra-probe" in help_text.output
        assert [param.name for param in command.params][-(len(OPTIONS) + 1) :] == [*OPTIONS, "extra_probe"]
    # The table is the only place a name is listed: the command pops it before it reaches the skill command.
    bundle = _bundle(tmp_path / "bundle")
    ran = CliRunner().invoke(rebuilt, [str(bundle), "-a", "opencode", "--progress", "off", "--extra-probe"])
    assert ran.exit_code == 0, ran.output
    assert len(seen) == 1 and built[0]["extra_probe"] is True and set(built[0]) == {*OPTIONS, "extra_probe"}
    assert CliRunner().invoke(throwaway, ["--extra-probe", "--trial-retries", "2"]).exit_code == 0
    assert built[1]["extra_probe"] is True and built[1]["trial_retries"] == 2


def test_validate_help_lists_the_bundle_options_in_the_tier_3_panel():
    output = CliRunner().invoke(cli, ["validate", "--help"]).output.splitlines()
    heading = next(index for index, line in enumerate(output) if line.startswith(f"{_TIER3_GROUP}:"))
    # The panel ends at the next heading, which starts in the first column.
    end = next(index for index in range(heading + 1, len(output)) if output[index] and not output[index][0].isspace())
    panel = "\n".join(output[heading:end])

    names = [
        "--tolerate-baseline-timeouts",
        "--plugin-load",
        "--lift-mode",
        "--skip-skill-deps",
        "--install-skill-deps",
        "--probe-mcp",
        "--probe-mcp-env",
        "--trial-retries",
    ]
    positions = [panel.index(name) for name in names]
    assert positions == sorted(positions)
    assert "--no-probe-mcp" in panel
    # The options sit with the other Tier 3 options and not under Options: the heading above names the panel.
    assert "--evaluated-source-repository" not in panel


def test_validate_help_says_what_a_bundle_does_for_tier_3():
    flat = _flat(CliRunner().invoke(cli, ["validate", "--help"]).output)

    for phrase in (
        # The Tier 3 panel, the Tiers section, the example, the command's own paragraph and three options.
        "For a bundle it runs only when requested, with the bundle run options below.",
        "A bundle runs Tier 3 only on request (--tiers 1,3); it uses the live bundle workflow of tier3 "
        "evaluate-plugin, a paid run.",
        "skillevaluator validate ./my-bundle --tiers 1,3 --lift-mode both",
        "Rules and workflows run Tier 3 only when you ask (--tiers 1,3, --tier3, --autopilot, or --full) and use "
        "the skill engine. A bundle (a directory with a supported manifest) runs Tier 3 only when you ask "
        "(--tiers 1,3, --tier3, or --full), and then runs the live bundle workflow of 'tier3 evaluate-plugin' on "
        "the unchanged tree: a paid run, advisory unless --block-on-agent-eval. Autopilot does not apply to a bundle.",
        "A bundle runs its bundle workflow, without autopilot.",
        "A bundle runs the live bundle workflow of tier3 evaluate-plugin, only when requested.",
        "Not for a bundle: asking for it with Tier 3 is a usage error.",
    ):
        assert _flat(phrase) in flat, phrase


@pytest.mark.parametrize(
    ("given", "expected"),
    [((), None), (("--skip-skill-deps",), True), (("--install-skill-deps",), False)],
)
def test_skill_dependency_choice_reaches_plugin_options_on_both_commands(tmp_path, monkeypatch, given, expected):
    bundle = _bundle(tmp_path / "bundle")
    calls = _workflow(monkeypatch)

    through_validate = _validate(bundle, tmp_path / "out", "--tiers", "1,3", *given)
    through_command = CliRunner().invoke(
        cli, ["tier3", "evaluate-plugin", str(bundle), "-a", "opencode", "--progress", "off", *given]
    )

    assert through_validate.exit_code == 0, through_validate.output
    assert through_command.exit_code == 0, through_command.output
    assert [call.plugin_options.skip_skill_deps for call in calls] == [expected, expected]


# --trial-retries --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [((), None), (("--trial-retries", "0"), 0), (("--trial-retries", "3"), 3), (("--trial-retries=5",), 5)],
)
def test_trial_retries_reaches_plugin_options_on_both_commands(tmp_path, monkeypatch, given, expected):
    bundle = _bundle(tmp_path / "bundle")
    calls = _workflow(monkeypatch)

    through_validate = _validate(bundle, tmp_path / "out", "--tiers", "1,3", *given)
    through_command = CliRunner().invoke(
        cli, ["tier3", "evaluate-plugin", str(bundle), "-a", "opencode", "--progress", "off", *given]
    )

    assert through_validate.exit_code == 0, through_validate.output
    assert through_command.exit_code == 0, through_command.output
    assert [call.plugin_options.trial_retries for call in calls] == [expected, expected]


@pytest.mark.parametrize("value", ["6", "-1", "many"])
def test_trial_retries_outside_zero_to_five_exits_2_on_both_commands(tmp_path, monkeypatch, value):
    bundle = _bundle(tmp_path / "bundle")
    _nothing_runs(monkeypatch)

    for argv in (
        ["validate", str(bundle), "--tiers", "1,3", f"--trial-retries={value}"],
        ["tier3", "evaluate-plugin", str(bundle), f"--trial-retries={value}"],
    ):
        outcome = CliRunner().invoke(cli, argv)
        assert outcome.exit_code == 2, outcome.output
        assert "Invalid value for '--trial-retries'" in outcome.output


# Rules checked when the command line is parsed ----------------------------------------------------------------


@pytest.mark.parametrize(
    "case", ["absent", "probe-off", "skill-target", "tier-1-only", "unreadable-policy", "unknown-harness"]
)
def test_probe_mcp_env_without_probe_mcp_exits_2_before_any_tier(tmp_path, monkeypatch, case):
    bundle = _bundle(tmp_path / "bundle")
    unreadable = tmp_path / "policy.yaml"
    unreadable.write_text("severity_overrides: [unclosed\n", encoding="utf-8")
    target, extra = {
        "absent": (bundle, []),
        "probe-off": (bundle, ["--no-probe-mcp"]),
        "skill-target": (_skill(tmp_path / "skill"), []),
        "tier-1-only": (bundle, ["--tiers", "1"]),
        "unreadable-policy": (bundle, ["--policy", str(unreadable)]),
        "unknown-harness": (bundle, ["--harness", "no-such-harness"]),
    }[case]
    _nothing_runs(monkeypatch, policy=True)

    outcome = CliRunner().invoke(
        cli, ["validate", str(target), "--probe-mcp-env", "TOKEN", *extra, "-o", str(tmp_path / "out")]
    )

    assert outcome.exit_code == 2, outcome.output
    assert "--probe-mcp-env requires --probe-mcp" in _text(outcome)
    assert not (tmp_path / "out").exists()


def test_probe_mcp_env_with_the_probe_is_accepted(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    calls = _workflow(monkeypatch)

    outcome = _validate(
        bundle, tmp_path / "out", "--tiers", "1,3", "--probe-mcp", "--probe-mcp-env", "TOKEN=docs.example.com"
    )

    assert outcome.exit_code == 0, outcome.output
    assert calls[0].plugin_options.probe_mcp is True
    assert calls[0].plugin_options.probe_mcp_env == ("TOKEN=docs.example.com",)


@pytest.mark.parametrize(
    "error",
    [OSError("the repository root cannot be read"), ValueError("a run control is out of range")],
    ids=["os-error", "value-error"],
)
def test_run_controls_the_options_refuse_stop_the_command_before_any_tier_starts(tmp_path, monkeypatch, error):
    def refuse(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(cli_plugin_evaluation, "build_plugin_options", refuse)
    _nothing_runs(monkeypatch)

    outcome = _validate(_bundle(tmp_path / "bundle"), tmp_path / "out", "--tiers", "1,3")

    # A message and exit status 1, as the command gives, and not a traceback.
    assert outcome.exit_code == 1 and f"Error: {error}" in outcome.output, outcome.output
    assert isinstance(outcome.exception, SystemExit) and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("grant", "problem"),
    [
        ("", "is not an environment variable name"),
        ("TOKEN=host.example:443", "give the host without a port"),
        ("TOKEN@", "is not an environment variable name"),
        ("A" * 513, "each grant is at most 512 characters; got one of 513"),
        ("OPENAI_API_KEY", "names a model-provider, agent or cloud credential"),
    ],
    ids=["empty", "host-with-port", "missing-server", "oversized", "provider-credential"],
)
def test_bad_grants_and_choices_exit_2(tmp_path, monkeypatch, grant, problem):
    bundle = _bundle(tmp_path / "bundle")
    _nothing_runs(monkeypatch)
    base = ["validate", str(bundle), "--tiers", "1,3"]

    outcome = CliRunner().invoke(cli, [*base, "--probe-mcp", "--probe-mcp-env", grant])

    assert outcome.exit_code == 2, outcome.output
    assert problem in _text(outcome)
    # At most 64 grants, and only the listed loading and lift modes.
    many = [part for index in range(65) for part in ("--probe-mcp-env", f"TOKEN_{index}")]
    assert CliRunner().invoke(cli, [*base, "--probe-mcp", *many]).exit_code == 2
    for option, value in (("--plugin-load", "hybrid"), ("--lift-mode", "everything")):
        refused = CliRunner().invoke(cli, [*base, option, value])
        assert refused.exit_code == 2, refused.output
        assert f"Invalid value for '{option}'" in refused.output


# Bundle options on a target that is not a bundle ------------------------------------------------------------


def _non_bundle_target(tmp_path: Path, kind: str) -> tuple[Path, list[str]]:
    if kind == "skill":
        return _skill(tmp_path / "skill"), []
    if kind == "forced-skill":
        # A bundle read as a skill is not a bundle to the command.
        return _bundle(tmp_path / "bundle"), ["--type", "skill"]
    if kind == "catalog":
        catalog = tmp_path / "catalog"
        _skill(catalog / "one")
        _skill(catalog / "two")
        return catalog, []
    folder = tmp_path / "content"
    folder.mkdir()
    return folder, ["--type", kind]


@pytest.mark.parametrize("kind", ["skill", "forced-skill", "rules", "workflows", "catalog"])
@pytest.mark.parametrize("option", list(GIVEN))
def test_bundle_options_on_non_bundle_targets_exit_2(tmp_path, monkeypatch, kind, option):
    target, type_args = _non_bundle_target(tmp_path, kind)
    _nothing_runs(monkeypatch)

    outcome = CliRunner().invoke(
        cli, ["validate", str(target), *type_args, *GIVEN[option], "-o", str(tmp_path / "out")]
    )

    assert outcome.exit_code == 2, outcome.output
    assert f"{option} requires a bundle target (--type plugin)." in _text(outcome)
    assert not (tmp_path / "out").exists()


def test_the_refusal_names_every_bundle_option_given_and_only_those(tmp_path, monkeypatch):
    skill = _skill(tmp_path / "skill")
    _nothing_runs(monkeypatch)

    outcome = CliRunner().invoke(
        cli, ["validate", str(skill), "--trial-retries", "2", "--lift-mode", "both", "--probe-mcp", "--no-probe-mcp"]
    )

    # The table's order, and the off form when that is what was given last.
    assert outcome.exit_code == 2, outcome.output
    assert f"--lift-mode, --no-probe-mcp, --trial-retries {REQUIRES_BUNDLE}" in _text(outcome)


def test_repo_root_on_a_skill_keeps_its_message(tmp_path, monkeypatch):
    skill = _skill(tmp_path / "skill")
    repo = tmp_path / "repo"
    repo.mkdir()
    _nothing_runs(monkeypatch)

    for extra in ([], ["--lift-mode", "both"]):
        outcome = CliRunner().invoke(cli, ["validate", str(skill), "--repo-root", str(repo), *extra])

        assert outcome.exit_code == 2, outcome.output
        assert "Component and bundle context controls require a plugin target (--type plugin)." in _text(outcome)


@pytest.mark.parametrize("tiers", [["--tiers", "1"], ["--tiers", "1,2"], []], ids=["tier-1", "tiers-1-2", "default"])
def test_bundle_options_without_tier_3_are_ignored(tmp_path, monkeypatch, tiers):
    bundle = _bundle(tmp_path / "bundle")
    calls = _tiers_12_stubs(monkeypatch)

    def forbidden(name):
        def fail(*_args, **_kwargs):
            pytest.fail(f"{name} ran")

        return fail

    monkeypatch.setattr(cli_plugin_evaluation, "build_plugin_options", forbidden("build_plugin_options"))
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", forbidden("_run_agent_eval_or_skip"))
    monkeypatch.setattr(EvaluationService, "evaluate_plugin", forbidden("evaluate_plugin"))

    outcome = _validate(
        bundle,
        tmp_path / "out",
        *tiers,
        *("--plugin-load", "native", "--lift-mode", "both", "--probe-mcp", "--probe-mcp-env", "TOKEN"),
        *("--trial-retries", "2", "--copy-repo", "--include-skills", str(tmp_path)),
        # Alone, --autopilot asks for Tier 3 (it is an alias of --tier3), which a bundle refuses below.
        *([] if not tiers else ["--autopilot"]),
    )

    assert outcome.exit_code == 0, outcome.output
    assert calls["tier1"] == 1 and calls["tier2"] == (0 if tiers == ["--tiers", "1"] else 1)
    assert "tier3" not in _report(tmp_path / "out")


# What a bundle's Tier 3 refuses before any work starts ----------------------------------------------------------


@pytest.mark.parametrize("trigger", [["--tiers", "1,3"], ["--tier3"]], ids=["tiers-1-3", "tier3-flag"])
@pytest.mark.parametrize("flag", ["--autopilot", "--include-skills", "--copy-repo"])
def test_include_skills_copy_repo_and_explicit_autopilot_are_refused(tmp_path, monkeypatch, trigger, flag):
    bundle = _bundle(tmp_path / "bundle")
    _nothing_runs(monkeypatch)
    value = [str(tmp_path)] if flag == "--include-skills" else []

    outcome = CliRunner().invoke(cli, ["validate", str(bundle), *trigger, flag, *value, "-o", str(tmp_path / "out")])

    assert outcome.exit_code == 2, outcome.output
    assert flag in _text(outcome) and "tier3 evaluate-plugin" in _text(outcome)
    assert not (tmp_path / "out").exists() and not (bundle / "evals").exists()


def test_autopilot_alone_asks_for_tier_3_and_is_refused_for_a_bundle(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    _nothing_runs(monkeypatch)

    outcome = CliRunner().invoke(cli, ["validate", str(bundle), "--autopilot", "-o", str(tmp_path / "out")])

    assert outcome.exit_code == 2, outcome.output
    assert "--autopilot does not apply to a bundle" in _text(outcome)
    assert not (bundle / "evals").exists()


@pytest.mark.parametrize("mode", ["both", "ladder"])
def test_skip_baseline_with_lift_mode_both_or_ladder_is_a_usage_error(tmp_path, monkeypatch, mode):
    bundle = _bundle(tmp_path / "bundle")
    _nothing_runs(monkeypatch)

    outcome = CliRunner().invoke(
        cli, ["validate", str(bundle), "--tiers", "1,3", "--lift-mode", mode, "--skip-baseline"]
    )

    assert outcome.exit_code == 2, outcome.output
    assert f"--skip-baseline cannot be combined with lift mode '{mode}'" in _text(outcome)


@pytest.mark.parametrize("mode", ["effectiveness", "integration"])
def test_skip_baseline_with_the_other_lift_modes_reaches_the_workflow(tmp_path, monkeypatch, mode):
    bundle = _bundle(tmp_path / "bundle")
    calls = _workflow(monkeypatch)

    outcome = _validate(bundle, tmp_path / "out", "--tiers", "1,3", "--lift-mode", mode, "--skip-baseline")

    assert outcome.exit_code == 0, outcome.output
    assert calls[0].options.skip_baseline is True and calls[0].plugin_options.lift_mode == mode


def test_autopilot_and_full_do_not_generate_a_dataset_for_a_bundle(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    calls = _workflow(monkeypatch)
    tiers = _tiers_12_stubs(monkeypatch)

    def generated(*_args, **_kwargs):
        pytest.fail("a bundle never gets a generated dataset")

    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", generated)

    full = _validate(bundle, tmp_path / "full", "--full")
    ignored = _validate(bundle, tmp_path / "ignored", "--tiers", "1,2", "--autopilot")

    assert full.exit_code == 0 and ignored.exit_code == 0, (full.output, ignored.output)
    # --full asks for Tier 3, which runs the bundle workflow; --autopilot cannot turn Tier 3 on for a bundle.
    assert len(calls) == 1 and tiers["tier1"] == 2 and tiers["tier2"] == 2
    assert not (bundle / "evals").exists()


def test_tier3_alone_on_a_bundle_runs_tier_1_and_the_bundle_workflow(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    calls = _workflow(monkeypatch)
    tiers = _tiers_12_stubs(monkeypatch)

    outcome = _validate(bundle, tmp_path / "out", "--tier3")

    assert outcome.exit_code == 0, outcome.output
    assert len(calls) == 1 and tiers["tier1"] == 1
    assert "tier3" in _report(tmp_path / "out") and not (bundle / "evals").exists()


# What reaches the workflow ----------------------------------------------------------------------------------------


def test_validate_forwards_the_run_options_to_the_bundle_workflow(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    # Given with a ``..`` in it, the path is not the one that resolving it would give.
    (tmp_path / "elsewhere").mkdir()
    given = tmp_path / "elsewhere" / ".." / "bundle"
    repo = tmp_path / "repo"
    repo.mkdir()
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "mcp:\n  allowed_private_hosts: [localhost]\nhooks:\n  allowed_urls: ['https://hooks.example.test/']\n",
        encoding="utf-8",
    )
    from skillevaluator.tier3.harbor.run_budget import PriceBook

    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps({"claude-sonnet-4-6": {"input_per_mtok": 3.0, "output_per_mtok": 15.0}}), encoding="utf-8"
    )
    # The file is one the run budget accepts, so a refusal of it would not hide the option under test.
    assert PriceBook.load(prices).price_for("claude-sonnet-4-6").output_per_mtok == 15.0
    calls = _workflow(monkeypatch)
    tier1 = []
    real = cli_module.run_validation
    monkeypatch.setattr(cli_module, "run_validation", lambda path, **kw: tier1.append(kw) or real(path, **kw))
    run_options = [
        *("--plugin-load", "native", "--lift-mode", "both", "--probe-mcp", "--probe-mcp-env", "TOKEN=docs.example.com"),
        *("--trial-retries", "2", "--repo-root", str(repo), "--policy", str(policy)),
        # The caps on a paid run, and the run controls: every one of them is the bundle run's too.
        *("--max-cost-usd", "1.5", "--max-attempts-total", "7", "--price-file", str(prices)),
        *("--max-agent-tokens", "1000", "--max-judge-calls", "3", "--n-concurrent", "2"),
        *("--timeout-multiplier", "2", "--harbor-keep-jobs", "--pass-threshold", "0.5"),
    ]

    through_validate = _validate(
        given,
        tmp_path / "out",
        *("--tiers", "1,3", "--max-cases", "3", "--n-attempts", "2", "--results-dir", str(tmp_path / "results")),
        *run_options,
    )
    through_command = CliRunner().invoke(
        cli,
        ["tier3", "evaluate-plugin", str(given), "-a", "opencode", "--progress", "off", *run_options],
    )

    assert through_validate.exit_code == 0 and through_command.exit_code == 0, through_command.output
    (validated, commanded) = calls
    assert validated.plugin_options == commanded.plugin_options
    assert validated.plugin_options.repo_root == repo
    assert validated.plugin_options.allowed_private_hosts == ("localhost",)
    assert validated.plugin_options.hook_allowed_urls == ("https://hooks.example.test/",)
    assert (validated.plugin_options.plugin_load, validated.plugin_options.lift_mode) == ("native", "both")
    # The path stays lexical, as the command keeps it (a manifest file is never resolved to what it links to),
    # and the run controls of Tier 3 come along.
    assert validated.options.skill_path == given.absolute() == commanded.options.skill_path
    assert validated.options.skill_path != bundle.resolve()
    assert validated.options.results_dir == tmp_path / "results"
    # The command passes no repository context folders and offers no --copy-repo: neither does a bundle's Tier 3.
    assert validated.options.repo_context_exclude_paths == () == commanded.options.repo_context_exclude_paths
    assert (validated.options.agents, validated.options.max_cases, validated.options.n_attempts) == ("opencode", 3, 2)
    # The caps are the only guard on a run that spends money: each one reaches the workflow, on both commands.
    caps = {
        "max_cost_usd": 1.5,
        "max_attempts_total": 7,
        "price_file": prices,
        "max_agent_tokens": 1000,
        "max_judge_calls": 3,
        "n_concurrent": 2,
        "timeout_multiplier": 2.0,
        "harbor_keep_jobs": True,
        "pass_threshold": 0.5,
    }
    for name, value in caps.items():
        assert getattr(validated.options, name) == value, name
        assert getattr(commanded.options, name) == value, name
    # The static checks still take the repository root.
    assert tier1[0]["repo_root"] == repo


def _npx_bundle(root: Path, package: str) -> Path:
    """The bundle with one MCP server started by ``npx``: no pinned version is a MEDIUM finding and ``@latest`` a
    HIGH one, and the workflow stops before any trial on a HIGH or CRITICAL finding."""
    _bundle(root)
    manifest = {"name": "demo", "mcpServers": {"server": {"command": "npx", "args": [package]}}}
    (root / ".claude-plugin/plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("package", "overrides", "finding", "runs_by_default"),
    [
        ("some-package", {"MCP_DECLARATION.mcp_unpinned_package": "critical"}, "mcp_unpinned_package", True),
        ("some-package@latest", {"MCP_DECLARATION.*": "medium"}, "mcp_command_floating_version", False),
    ],
    ids=["promoted-to-blocking", "demoted-from-blocking"],
)
def test_the_policy_given_to_validate_decides_which_findings_stop_the_bundle_run(
    tmp_path, monkeypatch, package, overrides, finding, runs_by_default
):
    bundle = _npx_bundle(tmp_path / "bundle", package)
    policy = tmp_path / "policy.yaml"
    policy.write_text(json.dumps({"severity_overrides": overrides}), encoding="utf-8")
    seen = _harbor(monkeypatch, _scored(tmp_path / "results" / "bundle" / RUN_NAME))
    blocked = f"policy blocks runtime evaluation: {finding}"

    def run(name: str, *extra: str) -> tuple[bool, bool]:
        """Whether the workflow launched the engine, and whether Tier 3 was skipped for this finding."""
        before = len(seen)
        _validate(bundle, tmp_path / name, "--tiers", "1,3", "--results-dir", str(tmp_path / "results"), *extra)
        errors = " ".join(_report(tmp_path / name)["tier3"]["execution_errors"])
        return len(seen) > before, blocked in errors

    # The finding's own severity decides without a policy, and the policy of the command line turns it around.
    assert run("default") == (runs_by_default, not runs_by_default)
    assert run("given", "--policy", str(policy)) == (not runs_by_default, runs_by_default)


@pytest.mark.parametrize("given", ["claude-manifest", "codex-manifest"])
def test_manifest_file_argument_selects_that_manifest_in_a_multi_manifest_bundle(tmp_path, monkeypatch, given):
    bundle = _bundle(tmp_path / "bundle")
    codex = bundle / ".codex-plugin/plugin.json"
    codex.parent.mkdir()
    codex.write_text('{"name": "codex-demo"}', encoding="utf-8")
    manifest = codex if given == "codex-manifest" else bundle / ".claude-plugin/plugin.json"
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    seen = _harbor(monkeypatch, run_dir)

    outcome = _validate(manifest, tmp_path / "out", "--tiers", "1,3", "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 0, outcome.output
    assert len(seen) == 1
    snapshot = json.loads((run_dir / "plugin_runtime_report.json").read_text(encoding="utf-8"))
    assert snapshot["source"]["manifest"] == manifest.relative_to(bundle).as_posix()
    # The folder names the bundle in every tier, whichever manifest was passed.
    report = _report(tmp_path / "out")
    assert report["tier3"]["skill_name"] == "bundle"
    targets = [entry["publication_target"] for entry in report["results"] if entry.get("publication_target")]
    assert targets and {target["skill_name"] for target in targets} == {"bundle"}
    assert report["plugin_runtime"] == snapshot


@pytest.mark.parametrize("given", ["root", "manifest"])
def test_a_refused_run_is_named_for_the_bundle_folder_whichever_manifest_was_passed(tmp_path, monkeypatch, given):
    bundle = _bundle(tmp_path / "bundle")
    _workflow(monkeypatch, ValueError("refused"))
    target = bundle / ".claude-plugin/plugin.json" if given == "manifest" else bundle

    outcome = _validate(target, tmp_path / "out", "--tiers", "1,3")

    assert outcome.exit_code == 0, outcome.output
    assert _report(tmp_path / "out")["tier3"]["skill_name"] == "bundle"


def test_the_report_reads_the_run_the_engine_returned_not_the_newest(tmp_path, monkeypatch):
    from skillevaluator.evaluation import tier3_report

    bundle = _bundle(tmp_path / "bundle")
    results = tmp_path / "results" / "bundle"
    run_dir = _scored(results / RUN_NAME, with_score=0.8, baseline=0.4)
    # A newer run of another execution, with other scores, sits in the same folder.
    _scored(results / "20261110_235959", with_score=0.2, baseline=0.2)
    _workflow(monkeypatch, _engine_result(run_dir))

    def newest(*_args, **_kwargs):
        pytest.fail("a bundle report reads the run the engine returned, never the latest run")

    monkeypatch.setattr(results_location, "resolve_latest_results", newest)
    normalized: list[tuple[Path, object]] = []
    real = tier3_report.agent_eval_result_from_directory

    def spy(source, directory, **kwargs):
        normalized.append((Path(directory), kwargs.get("use_llm_judge")))
        return real(source, directory, **kwargs)

    monkeypatch.setattr(tier3_report, "agent_eval_result_from_directory", spy)

    outcome = _validate(bundle, tmp_path / "out", "--tiers", "1,3", "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 0, outcome.output
    tier3 = _report(tmp_path / "out")["tier3"]
    assert tier3["run_id"] == RUN_NAME and tier3["overall_score"] == pytest.approx(0.8)
    assert tier3["overall_lift"] == pytest.approx(0.4)
    # The environment the run was asked for is the one the report names.
    assert tier3["environment"] == "docker"
    # Only the run the engine named is read, and without a second model call for the insights: the run's own
    # report.html keeps the ones it saved.
    assert normalized == [(run_dir, False)]


# A refusal, a failed run and an unreadable result each become a Tier 3 result --------------------------------------


def _combined_gate(tmp_path: Path, monkeypatch, behaviour, *extra: str, tiers: str = "1,2,3", reports: str = "json"):
    """Run ``validate`` on a bundle through all three tiers, with the workflow replaced by ``behaviour``."""
    from skillevaluator.models.result import ValidationResult

    bundle = _bundle(tmp_path / "bundle")
    calls = _workflow(monkeypatch, behaviour)

    def tier2(_path, **_kwargs):
        result = ValidationResult(validator_name="Tier 2 Fixture")
        result.add_success("deduplication", "No duplicates")
        return [result]

    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", tier2)
    outcome = _validate(bundle, tmp_path / "out", "--tiers", tiers, *extra, reports=reports)
    return outcome, _report(tmp_path / "out"), calls


def _tiers_1_and_2_were_kept(report: dict) -> None:
    names = [entry["validator"] for entry in report["results"]]
    assert "Plugin Schema & Component Checks" in names and "Tier 2 Fixture" in names and "AGENT_EVAL" in names


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
def test_a_bundle_without_cases_is_dataset_required_and_blocks_only_on_request(tmp_path, monkeypatch, blocking):
    outcome, report, _calls = _combined_gate(
        tmp_path, monkeypatch, MissingDatasetError("no cases"), *(["--block-on-agent-eval"] if blocking else [])
    )

    assert outcome.exit_code == (1 if blocking else 0), outcome.output
    applicability = report["tier3_applicability"]
    assert applicability["reason_code"] == "eval_dataset_required" and applicability["source_kind"] == "plugin"
    assert applicability["applicability"] == ("required" if blocking else "not_required")
    # The guidance names the places a bundle's cases come from, not a skill's evals/ directory, and the folder
    # the author is told to fix is the evals/ folder of the bundle.
    assert NO_DATASET_GUIDANCE in json.dumps(report["tier3"])
    folder = json.dumps(str(tmp_path / "bundle" / "evals"))[1:-1]
    assert f"under {folder} and rerun validation" in json.dumps(report)
    assert report["gating"]["tiers"]["3"]["blocking"] is blocking
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize(
    "case", ["no-dataset", "refused", "failed-run", "no-results", "normalizer-raises"], ids=lambda case: case
)
def test_a_tier_3_result_with_no_scores_is_named_as_every_report_names_the_bundle(tmp_path, monkeypatch, case):
    # On a filesystem that ignores case, the folder is recorded under the spelling it has on disk, which may not
    # be the one given on the command line. The name is stubbed, so the test does not depend on the filesystem.
    monkeypatch.setattr("skillevaluator.publication_identity.publication_target_name", lambda _path: "Canonical-Name")
    never_written = _engine_result(tmp_path / "results" / "bundle" / RUN_NAME)
    behaviour = {
        "no-dataset": MissingDatasetError("no cases"),
        "refused": RuntimeError("refused"),
        "failed-run": {"execution_status": "failed", "error": "it crashed"},
        "no-results": never_written,
        "normalizer-raises": never_written,
    }[case]
    if case == "normalizer-raises":
        from skillevaluator.evaluation import tier3_report

        def raises(*_args, **_kwargs):
            raise ValueError("the summary is not readable")

        monkeypatch.setattr(tier3_report, "agent_eval_result_from_engine_run", raises)

    _outcome, report, _calls = _combined_gate(tmp_path, monkeypatch, behaviour)

    assert report["tier3"]["skill_name"] == report["tier3"]["summary"]["skill_name"] == "Canonical-Name"


REFUSALS = [
    (PreparationError, "policy blocks runtime evaluation: an MCP server is not pinned"),
    (LiftModeUsageError, "integration needs a cross-component case"),
    (PluginLoadError, "native loading is not available for this agent"),
    (ValueError, "the results directory is inside the bundle"),
    (RuntimeError, "no model provider is configured"),
]


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
@pytest.mark.parametrize(("error", "message"), REFUSALS, ids=[error.__name__ for error, _ in REFUSALS])
def test_a_refused_run_becomes_a_tier_3_skip_and_blocks_only_on_request(
    tmp_path, monkeypatch, blocking, error, message
):
    outcome, report, calls = _combined_gate(
        tmp_path, monkeypatch, error(message), *(["--block-on-agent-eval"] if blocking else [])
    )

    assert len(calls) == 1
    assert outcome.exit_code == (1 if blocking else 0), outcome.output
    entry = _tier3_entry(report)
    assert f"Tier 3 live evaluation skipped: {message}" in report["tier3"]["execution_errors"]
    # Advisory it is a skip; a blocking gate counts the skip as a failed check.
    assert (entry["status"], entry["skipped"]) == (("failed", False) if blocking else ("skipped", True))
    assert report["gating"]["tiers"]["3"]["blocking"] is blocking
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize(
    ("result", "reason"),
    [("text", "returned a non-mapping result"), ({}, "returned an empty result")],
    ids=["not-a-mapping", "empty"],
)
def test_a_result_that_is_not_a_run_becomes_a_skip(tmp_path, monkeypatch, result, reason):
    outcome, report, _calls = _combined_gate(tmp_path, monkeypatch, result)

    assert outcome.exit_code == 0, outcome.output
    assert _tier3_entry(report)["skipped"] is True
    assert f"Tier 3 live evaluation did not complete: Tier 3 evaluation {reason}" in report["tier3"]["execution_errors"]
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
def test_a_failure_with_scored_agents_keeps_the_run_and_adds_each_error_once(tmp_path, monkeypatch, blocking):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    failed = _engine_result(
        run_dir, execution_status="failed", execution_errors=["agent b crashed", "agent b crashed", "disk full"]
    )

    outcome, report, _calls = _combined_gate(
        tmp_path,
        monkeypatch,
        failed,
        "--results-dir",
        str(tmp_path / "results"),
        *(["--block-on-agent-eval"] * blocking),
    )

    assert outcome.exit_code == (1 if blocking else 0), outcome.output
    # The scores of the run are kept next to its errors, and the normalizer's errors are not added again.
    tier3 = report["tier3"]
    assert tier3["run_id"] == RUN_NAME and tier3["agents_run"] == ["opencode"] and tier3["overall_score"] > 0
    assert tier3["execution_errors"] == ["agent b crashed", "disk full"]
    assert _tier3_entry(report)["legacy"]["errors"] == ["agent b crashed", "disk full"]
    # The partial run is normalized for the environment it was asked for, as a completed one is.
    assert tier3["environment"] == "docker"
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
def test_a_failure_with_scored_agents_and_no_error_list_still_says_why(tmp_path, monkeypatch, blocking):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    failed = _engine_result(run_dir, execution_status="failed")

    outcome, report, _calls = _combined_gate(
        tmp_path,
        monkeypatch,
        failed,
        "--results-dir",
        str(tmp_path / "results"),
        *(["--block-on-agent-eval"] * blocking),
    )

    assert outcome.exit_code == (1 if blocking else 0), outcome.output
    entry = _tier3_entry(report)
    # The run is kept with its scores and fails, and the reason the engine gave for it is among the errors.
    assert report["tier3"]["run_id"] == RUN_NAME and (entry["status"], entry["skipped"]) == ("failed", False)
    assert "Tier 3 evaluation execution status is failed" in entry["legacy"]["errors"]
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize(
    ("given", "errors"),
    [
        # An engine result the workflow cannot read as a list of errors is no reason to lose the run.
        ({"execution_errors": 5}, ["5"]),
        ({"execution_errors": {"agent": "b"}}, ["{'agent': 'b'}"]),
    ],
    ids=["a-number", "a-mapping"],
)
def test_a_failure_with_scored_agents_reads_the_errors_the_engine_gave_in_any_shape(
    tmp_path, monkeypatch, given, errors
):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    failed = _engine_result(run_dir, execution_status="failed", **given)

    outcome, report, _calls = _combined_gate(tmp_path, monkeypatch, failed, "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 0, outcome.output
    assert report["tier3"]["run_id"] == RUN_NAME and report["tier3"]["execution_errors"] == errors
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize("state", ["missing", "empty", "unreadable"])
def test_a_run_directory_that_cannot_be_scored_becomes_a_skip(tmp_path, monkeypatch, state):
    run_dir = tmp_path / "results" / "bundle" / RUN_NAME
    if state == "empty":
        run_dir.mkdir(parents=True)
    if state == "unreadable":
        _scored(run_dir)
        (run_dir / "opencode" / "with-skill" / "summary.json").write_text("{not json", encoding="utf-8")

    outcome, report, _calls = _combined_gate(
        tmp_path, monkeypatch, _engine_result(run_dir), "--results-dir", str(tmp_path / "results")
    )

    assert outcome.exit_code == 0, outcome.output
    assert _tier3_entry(report)["skipped"] is True
    assert report["tier3"]["execution_errors"] == ["Tier 3 live evaluation produced no parseable results."]
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize("value", ["file", "embedded-nul", "number"])
def test_a_run_that_is_not_a_directory_becomes_a_skip_with_no_parseable_results(tmp_path, monkeypatch, value):
    run_dir = tmp_path / "results" / "bundle" / RUN_NAME
    run_dir.parent.mkdir(parents=True)
    run_dir.write_text("a file, not a run", encoding="utf-8")
    given = {"file": str(run_dir), "embedded-nul": f"{run_dir}\x00", "number": 123}[value]

    outcome, report, _calls = _combined_gate(
        tmp_path, monkeypatch, {**_engine_result(run_dir), "run_dir": given}, "--results-dir", str(tmp_path / "results")
    )

    # A path the engine gave that is no folder of a run is nothing to read, whatever it is: a skip with this text
    # and not a normalization failure, which is for a run that was read and broke.
    assert outcome.exit_code == 0, outcome.output
    assert _tier3_entry(report)["skipped"] is True
    assert report["tier3"]["execution_errors"] == ["Tier 3 live evaluation produced no parseable results."]
    _tiers_1_and_2_were_kept(report)


@pytest.mark.parametrize(
    "named",
    ["text", None, 5, ["run_dir"], {}, {"run_dir": None}, {"run_dir": 123}, {"run_dir": "x\x00y"}, "file", "missing"],
    ids=["str", "none", "int", "list", "empty", "no-run", "number", "embedded-nul", "file", "missing-folder"],
)
def test_the_result_of_an_engine_run_is_built_only_from_a_folder_the_run_names(tmp_path, named):
    from skillevaluator.evaluation.tier3_report import agent_eval_result_from_engine_run

    (tmp_path / "a-file").write_text("not a run", encoding="utf-8")
    if named in ("file", "missing"):
        named = {"run_dir": str(tmp_path / ("a-file" if named == "file" else "no-such-folder"))}

    assert agent_eval_result_from_engine_run(tmp_path, named, env_mode="docker") is None


@pytest.mark.parametrize("status", ["succeeded", "failed"])
def test_a_normalizer_that_raises_becomes_a_skip_for_any_run(tmp_path, monkeypatch, status):
    from skillevaluator.evaluation import tier3_report

    def raises(*_args, **_kwargs):
        raise ValueError("the summary is not readable")

    monkeypatch.setattr(tier3_report, "agent_eval_result_from_engine_run", raises)
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    errors = {"execution_errors": ["engine exploded"]} if status == "failed" else {}
    engine = _engine_result(run_dir, execution_status=status, **errors)

    outcome, report, _calls = _combined_gate(tmp_path, monkeypatch, engine, "--results-dir", str(tmp_path / "results"))

    # A succeeded run that cannot be read says so; a failed one keeps the engine's own explanation. Neither is lost.
    assert outcome.exit_code == 0, outcome.output
    assert _tier3_entry(report)["skipped"] is True
    expected = (
        "Tier 3 result normalization failed: the summary is not readable"
        if status == "succeeded"
        else "Tier 3 live evaluation did not complete: engine exploded"
    )
    assert report["tier3"]["execution_errors"] == [expected]
    _tiers_1_and_2_were_kept(report)


def _runtime_snapshot() -> dict:
    from skillevaluator.reporting.plugin_runtime import project_plugin_runtime

    result = {"run_dir": "/retained/run-1", "execution_status": "failed", "execution_errors": ["engine exploded"]}
    return project_plugin_runtime(result, provenance={"plugin": "demo", "complete": True}).payload()


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
def test_a_failure_without_a_run_is_a_skip_that_keeps_the_runtime_evidence(tmp_path, monkeypatch, blocking):
    snapshot = _runtime_snapshot()
    failed = {"execution_status": "failed", "execution_errors": ["engine exploded"], "plugin_runtime_report": snapshot}

    outcome, report, _calls = _combined_gate(tmp_path, monkeypatch, failed, *(["--block-on-agent-eval"] * blocking))

    assert outcome.exit_code == (1 if blocking else 0), outcome.output
    assert "Tier 3 live evaluation did not complete: engine exploded" in report["tier3"]["execution_errors"]
    assert (_tier3_entry(report)["skipped"] is True) is (not blocking)
    # The snapshot is a valid one, and the combined report carries it although no run was scored.
    assert report["plugin_runtime"] == snapshot
    _tiers_1_and_2_were_kept(report)


# Each is one of the provenance's own notes about how the run ended; the workflow keeps them out of ``warnings``.
PROVENANCE_ERRORS = ["cleanup_error", "publication_error", "runtime_report_render_error"]


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
@pytest.mark.parametrize("error", PROVENANCE_ERRORS)
def test_an_incomplete_package_is_marked_and_fails_the_gate_only_on_request(tmp_path, monkeypatch, blocking, error):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    provenance = {
        "complete": False,
        "incomplete_reasons": ["a referenced rule was not staged", "a referenced skill was not staged"],
        error: f"OSError: the {error} text",
        "load": "wrapper",
        "lift_mode": "effectiveness",
    }
    engine = _engine_result(
        run_dir, plugin_provenance=provenance, warnings=["a run warning", "a referenced rule was not staged"]
    )

    outcome, report, _calls = _combined_gate(
        tmp_path,
        monkeypatch,
        engine,
        "--results-dir",
        str(tmp_path / "results"),
        *(["--block-on-agent-eval"] * blocking),
    )

    assert outcome.exit_code == (1 if blocking else 0), outcome.output
    entry = _tier3_entry(report)
    assert entry["incomplete_scans"] == ["plugin-components"] and entry["status"] == "incomplete"
    # Every reason, the run's warnings and the error the provenance holds reach the report, each once.
    warnings = entry["legacy"]["warnings"]
    notes = (*provenance["incomplete_reasons"], "a run warning", provenance[error])
    for note in notes:
        assert warnings.count(note) == 1, (note, warnings)
    # They come in the order the report lists them: why the package is incomplete, the warnings, then the errors.
    assert [warnings.index(note) for note in notes] == sorted(warnings.index(note) for note in notes)
    _tiers_1_and_2_were_kept(report)
    # The run says so where it says where it was kept, and points at the flag that makes it fail.
    assert "INCOMPLETE" in outcome.output


def test_a_run_warning_given_as_one_string_is_one_warning(tmp_path, monkeypatch):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)

    outcome, report, _calls = _combined_gate(
        tmp_path,
        monkeypatch,
        _engine_result(run_dir, warnings="one warning given as a string"),
        "--results-dir",
        str(tmp_path / "results"),
    )

    assert outcome.exit_code == 0, outcome.output
    warnings = _tier3_entry(report)["legacy"]["warnings"]
    # Not one warning per character of the string.
    assert warnings.count("one warning given as a string") == 1 and all(len(note) > 1 for note in warnings), warnings


def test_the_reasons_and_warnings_of_a_run_are_redacted_and_bounded_in_the_reports_and_on_screen(tmp_path, monkeypatch):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    # Reasons and warnings come from the bundle's manifest and the run, so they are untrusted: the credential is
    # one that the redaction knows and no secret scanner flags, and the terminal controls are an escape sequence
    # and a window title.
    credential = "sk-" + "abcdefghijk"
    reason = f"bad \x1b[31mreason\x1b[0m {credential}"
    warning = "w \x1b]0;title\x07 end " + "x" * 600
    provenance = {"complete": False, "incomplete_reasons": [reason], "load": "wrapper", "lift_mode": "effectiveness"}
    engine = _engine_result(run_dir, plugin_provenance=provenance, warnings=[warning, f"also {credential}"])

    outcome, report, _calls = _combined_gate(
        tmp_path,
        monkeypatch,
        engine,
        "--results-dir",
        str(tmp_path / "results"),
        "--verbose",
        reports="cli,json",
    )

    assert outcome.exit_code == 0, outcome.output
    warnings = _tier3_entry(report)["legacy"]["warnings"]
    assert "bad reason sk-<redacted>" in warnings and "also sk-<redacted>" in warnings
    # The long warning is kept, cut to the bound, with its escape sequence gone.
    [bounded] = [note for note in warnings if note.startswith("w ")]
    assert 0 < len(bounded) <= 400 and "\x1b" not in bounded
    assert all(len(note) <= 400 and "\x1b" not in note for note in warnings)
    # No report holds the credential, and the console says the reason as the report does.
    assert credential not in json.dumps(report) and credential not in outcome.output
    assert "  - bad reason sk-<redacted>" in outcome.output
    assert "\x1b" not in next(line for line in outcome.output.splitlines() if "bad reason" in line)


# What the run says while it runs -----------------------------------------------------------------------------------

TOKEN_VALUE = "docs-token-sentinel-value"
PROBE_STARTED = "FAKE PROBE STARTED"


def _url_bundle(root: Path) -> Path:
    """The bundle with one URL server whose header names a variable, approved the way a run approves it."""
    _bundle(root)
    server = {"url": "https://docs.example.com/mcp", "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"}}
    (root / ".claude-plugin/plugin.json").write_text(
        json.dumps({"name": "demo", "mcpServers": {"docs": {"type": "http", **server}}}), encoding="utf-8"
    )
    (root / "evals").mkdir()
    (root / "evals/config.yml").write_text(
        "schema_version: 1\nharbor:\n  runtime_env:\n    - DOCS_TOKEN\n", encoding="utf-8"
    )
    return root


def _fake_probe(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    def probe(targets, *, allowed_private_hosts=(), expand_env=(), environ=None, resolver=None, total_timeout=20.0):
        click.echo(PROBE_STARTED)
        calls.append({"targets": [dict(target) for target in targets], "expand_env": tuple(expand_env)})
        return {
            "docs": {"status": "reachable-host", "tools": ["search"], "detail": "initialize and tools/list succeeded"}
        }

    monkeypatch.setattr(plugin_evidence, "probe_mcp_servers", probe)
    return calls


@pytest.mark.parametrize("verbose", [[], ["--verbose"]], ids=["compact-view", "verbose"])
def test_plan_and_mcp_probe_lines_are_announced_before_the_first_trial_and_never_show_values(
    tmp_path, monkeypatch, verbose
):
    from skillevaluator.tier3.plugin_preflight import announcer

    bundle = _url_bundle(tmp_path / "bundle")
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "DOCS_TOKEN")
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_HOSTS", "docs.example.com")
    monkeypatch.setenv("DOCS_TOKEN", TOKEN_VALUE)
    seen = _harbor(monkeypatch, _scored(tmp_path / "results" / "bundle" / RUN_NAME))
    probes = _fake_probe(monkeypatch)

    outcome = _validate(
        bundle,
        tmp_path / "out",
        *("--tiers", "1,3", "--lift-mode", "both", "--n-attempts", "2", "--results-dir", str(tmp_path / "results")),
        *("--probe-mcp", "--probe-mcp-env", "DOCS_TOKEN=docs.example.com"),
        *verbose,
        reports="cli,json" if verbose else "json",
    )

    assert outcome.exit_code == 0, outcome.output
    assert len(seen) == 1 and len(probes) == 1 and probes[0]["expand_env"] == ("DOCS_TOKEN=docs.example.com",)
    output = outcome.output
    plan = [
        "Host probe (--probe-mcp): 1 URL MCP server will be contacted from this host",
        "Header variables the probe would send (names only; this plan never shows values):",
        "  docs -> docs.example.com: DOCS_TOKEN",
    ]
    for line in plan:
        assert output.index(line) < output.index(PROBE_STARTED), line
    # The arms the run is about to launch are said before the first agent starts, and the probe before the arms.
    arms = "  opencode: full bundle, baseline, member skills (3 arms, 6 trials, 1.5x an effectiveness run)"
    assert output.index(PROBE_STARTED) < output.index(arms) < output.index(ENGINE_MARKER)
    assert "Lift mode: both. Arms per agent" in output
    # The verbose run says what the probe proved, from the report's own MCP proof section; the compact one leaves
    # that to the report.
    for line in ("MCP proof docs: reachable-host (initialize and tools/list succeeded)", "MCP proof: 1 of 1 URL MCP"):
        assert (line in output) is bool(verbose), line
    # Variable values are never printed, and the announcer is back to silent for the next caller.
    assert TOKEN_VALUE not in output
    assert all(TOKEN_VALUE not in path.read_text(encoding="utf-8") for path in (tmp_path / "out").glob("*.json"))
    assert announcer.get() is None


def test_a_refused_run_leaves_no_announcer_behind(tmp_path, monkeypatch):
    from skillevaluator.tier3.plugin_preflight import announcer

    _workflow(monkeypatch, ValueError("refused"))

    outcome = _validate(_bundle(tmp_path / "bundle"), tmp_path / "out", "--tiers", "1,3")

    assert outcome.exit_code == 0, outcome.output
    assert announcer.get() is None


def test_the_announcer_carries_the_lines_to_the_console_in_order(tmp_path, monkeypatch):
    from skillevaluator.tier3.plugin_preflight import announcer

    lines = ["first line of the plan", "second line of the plan \x1b[31mred\x1b[0m"]

    def evaluate_plugin(self, options, *, plugin_options=None, progress_reporter=None):
        say = announcer.get()
        assert say is not None, "the run must find the announcer set for the length of the run"
        for line in lines:
            say(line)
        click.echo(ENGINE_MARKER)
        return {"execution_status": "succeeded"}

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", evaluate_plugin)

    outcome = _validate(_bundle(tmp_path / "bundle"), tmp_path / "out", "--tiers", "1,3")

    assert outcome.exit_code == 0, outcome.output
    # Terminal controls in a line are stripped, and every line precedes the first trial. The line is read on its
    # own: what else the console draws is not what is under test.
    announced = next(line for line in outcome.output.splitlines() if "second line of the plan" in line)
    assert announced.strip() == "second line of the plan red" and "\x1b" not in announced
    assert outcome.output.index("first line of the plan") < outcome.output.index("second line of the plan red")
    assert outcome.output.index("second line of the plan red") < outcome.output.index(ENGINE_MARKER)


@pytest.mark.parametrize("verbose", [[], ["--verbose"]], ids=["compact-view", "verbose"])
def test_the_announced_lines_go_where_the_view_writes_in_the_compact_run_and_to_the_console_in_a_verbose_one(
    tmp_path, monkeypatch, verbose
):
    from skillevaluator.tier3.plugin_preflight import announcer

    # The console of the command is another stream here, so a line that went to it can be told from one that
    # went to the view (which writes to the standard output, where the runner captures it).
    elsewhere = io.StringIO()
    monkeypatch.setattr(
        cli_module, "console", Console(file=elsewhere, width=120, highlight=False, emoji=False, color_system=None)
    )
    line = "a line the run announces"

    def evaluate_plugin(self, options, *, plugin_options=None, progress_reporter=None):
        announcer.get()(line)
        return {"execution_status": "succeeded"}

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", evaluate_plugin)

    outcome = _validate(_bundle(tmp_path / "bundle"), tmp_path / "out", "--tiers", "1,3", *verbose)

    assert outcome.exit_code == 0, outcome.output
    if verbose:
        assert line in elsewhere.getvalue() and line not in outcome.output
    else:
        assert line in outcome.output and line not in elsewhere.getvalue()


ARMS_END = "Every arm runs every case and attempt, and --max-attempts-total counts all of them."


def _configured(bundle: Path, config: str) -> Path:
    (bundle / "evals").mkdir(exist_ok=True)
    (bundle / "evals/config.yml").write_text(config, encoding="utf-8")
    return bundle


@pytest.mark.parametrize("verbose", [[], ["--verbose"]], ids=["compact-view", "verbose"])
@pytest.mark.parametrize(
    ("given", "lines"),
    [
        (
            [],
            [
                "Loading mode: native (evals/config.yml).",
                "Setup retries: up to 2 (evals/config.yml); each retry repeats every arm.",
            ],
        ),
        (
            ["--plugin-load", "auto", "--trial-retries", "1"],
            [
                "Loading mode: auto (--plugin-load).",
                "Setup retries: up to 1 (--trial-retries); each retry repeats every arm.",
            ],
        ),
        (["--plugin-load", "wrapper", "--trial-retries", "0"], []),
    ],
    ids=["from-config", "from-options", "options-back-to-defaults"],
)
def test_a_non_default_loading_mode_and_retries_follow_the_arms_through_the_view_with_their_source(
    tmp_path, monkeypatch, verbose, given, lines
):
    bundle = _configured(
        _bundle(tmp_path / "bundle"), "schema_version: 1\nplugin:\n  load: native\nharbor:\n  trial_retries: 2\n"
    )
    _harbor(monkeypatch, _scored(tmp_path / "results" / "bundle" / RUN_NAME))

    outcome = _validate(
        bundle, tmp_path / "out", "--tiers", "1,3", "--results-dir", str(tmp_path / "results"), *given, *verbose
    )

    assert outcome.exit_code == 0, outcome.output
    # They are said once, after the arms and before the first trial, in the order of the loading mode, then retries.
    output = outcome.output
    positions = [output.index(text) for text in (ARMS_END, *lines, ENGINE_MARKER)]
    assert positions == sorted(positions)
    assert output.count("Loading mode:") + output.count("Setup retries:") == len(lines)


def _rows(rows) -> str:
    """The case rows the view shows, label first, one row per line."""
    return "\n".join(f"{row.label} " + "".join(segment for segment, _style in row.segments) for row in rows)


def _flat(text: str) -> str:
    """The text without spaces and panel borders: a long path that Rich folded over several rows reads whole."""
    return re.sub(r"[│\s]+", "", _plain(text))


def test_quiet_view_rows_say_bundle(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    _harbor(monkeypatch, run_dir)

    outcome = _validate(bundle, tmp_path / "out", "--tiers", "1,3", "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 0, outcome.output
    text = _text(outcome)
    assert "running bundle trials…" in text and "running with-skill and baseline trials" not in text
    # The Tier 3 block names the arms after the bundle, and says how the bundle was loaded and where the run is.
    assert "with-bundle 0.80" in text and "with-skill" not in text
    assert "bundle loading wrapper · lift effectiveness" in text
    assert "lift over baseline +0.00" in text and "skill lift" not in text
    assert _flat(f"run {run_dir}") in _flat(outcome.output)
    assert _flat(f"card {run_dir / 'tier3-benchmark.md'}") in _flat(outcome.output)
    # The compact view leaves the run's own lines to those rows.
    assert "Run directory:" not in outcome.output and "Bundle loading (requested" not in outcome.output
    # The defaults (wrapper loading, no retries) are not announced: only the arms are.
    assert "Lift mode: effectiveness. Arms per agent" in outcome.output
    assert "Loading mode:" not in outcome.output and "Setup retries:" not in outcome.output


def test_a_run_path_longer_than_the_panel_keeps_its_value_column_and_every_character(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path / "bundle")
    # Far longer than the panel, whatever the terminal and the temporary folder are.
    results = tmp_path / ("a-results-folder-longer-than-the-panel-" + "x" * 31)
    run_dir = _scored(results / "bundle" / RUN_NAME)
    _harbor(monkeypatch, run_dir)

    outcome = _validate(bundle, tmp_path / "out", "--tiers", "1,3", "--results-dir", str(results))

    assert outcome.exit_code == 0, outcome.output
    paths = {"run": run_dir, "card": run_dir / "tier3-benchmark.md"}
    for label, path in paths.items():
        assert _flat(f"{label} {path}") in _flat(outcome.output)
    # The path folds inside the value column: every line after its label's own line leaves the label column blank,
    # and the lines read back as the path. Without the wrapping, Rich folds the value under the label.
    lines = [line for line in _plain(outcome.output).splitlines() if line.startswith("│")]
    column = next(line for line in lines if line[1:].lstrip().startswith("bundle ")).index("loading wrapper")
    for label, path in paths.items():
        start = next(index for index, line in enumerate(lines) if line[1:column].strip() == label)
        row = [lines[start]]
        for line in lines[start + 1 :]:
            if line[1:column].strip():
                break
            row.append(line)
        assert row[0][column:].strip(" │"), f"the {label} row starts with its label alone"
        assert len(row) > 1, f"the {label} path fits on one line"
        assert "".join(line[column:].rstrip(" │") for line in row) == str(path)
    # The rows come after the agent and the lift, in the order of the bundle, the run and the card.
    panel = _plain(outcome.output).split("Live Agent Eval")[1].split("╰")[0].splitlines()
    assert [line[1:].split()[0] for line in panel if line.startswith("│") and line[1:column].strip()] == [
        "agent",
        "lift",
        "bundle",
        "run",
        "card",
    ]


def test_verbose_mode_prints_the_run_facts_and_the_bundle_wording(tmp_path, monkeypatch):
    from skillevaluator.cli_plugin_evaluation import quote_argument

    bundle = _bundle(tmp_path / "bundle")
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    _harbor(monkeypatch, run_dir)
    results = tmp_path / "results"

    outcome = _validate(
        bundle,
        tmp_path / "out",
        *("--tiers", "1,3", "--results-dir", str(results), "--verbose"),
        reports="cli,json,markdown",
    )

    assert outcome.exit_code == 0, outcome.output
    output = _plain(outcome.output)
    assert f"Run directory: {run_dir}" in output
    assert f"--results-dir {quote_argument(results)}" in output
    assert f"skillevaluator tier3 report-plugin {quote_argument(run_dir)} -r cli" in output
    # The commands that read the run again name the bundle (as the run resolved it), not the reports folder.
    for command in ("view", "compare", "history"):
        hint = (
            f"skillevaluator tier3 {command} {quote_argument(bundle.resolve())} --results-dir {quote_argument(results)}"
        )
        assert hint in output, command
    assert "Bundle loading (requested: wrapper):" in output
    # The combined reports name the arms and the lift after the bundle, where a skill run says "skill". The console
    # wraps at the terminal's width, so its table is read from the markdown report and its sentence unwrapped.
    assert _flat("Verdict: PASS (Lift over baseline = +0.00)") in _flat(output)
    [combined] = [path for path in (tmp_path / "out").glob("*.md") if path.name != "BENCHMARK.md"]
    markdown = combined.read_text(encoding="utf-8")
    assert "| Evaluator | With Bundle | Baseline | Lift |" in markdown
    text = _text(outcome) + markdown
    assert "Skill Lift" not in text and "With Skill" not in text and "without skill" not in text
    # ...and carries the run's retained runtime evidence, as ``tier3 report-plugin -r cli`` prints it.
    assert "Plugin runtime evidence" in output and "opencode loading | wrapper" in output


def test_a_verbose_run_without_the_probe_prints_no_mcp_proof_and_no_probe_plan(tmp_path, monkeypatch):
    bundle = _url_bundle(tmp_path / "bundle")
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "DOCS_TOKEN")
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_HOSTS", "docs.example.com")
    monkeypatch.setenv("DOCS_TOKEN", TOKEN_VALUE)
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    _harbor(monkeypatch, run_dir)
    probes = _fake_probe(monkeypatch)

    outcome = _validate(
        bundle, tmp_path / "out", *("--tiers", "1,3", "--results-dir", str(tmp_path / "results"), "--verbose")
    )

    # The bundle declares a URL server, and the run's report records it as declared only. The console says nothing
    # of proof: no host probe was asked for, as the run with the probe, which says it, shows.
    assert outcome.exit_code == 0, outcome.output
    assert f"Run directory: {run_dir}" in outcome.output and probes == []
    assert "MCP proof" not in outcome.output and "Host probe" not in outcome.output


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
@pytest.mark.parametrize(
    ("reasons", "count"),
    [
        (["a referenced rule was not staged"], "1 reason"),
        (["a referenced rule was not staged", "a referenced skill was not staged"], "2 reasons"),
    ],
    ids=["one-reason", "two-reasons"],
)
def test_an_incomplete_package_is_said_with_the_flag_that_fails_the_run(
    tmp_path, monkeypatch, blocking, reasons, count
):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    provenance = {"complete": False, "incomplete_reasons": reasons, "load": "wrapper", "lift_mode": "effectiveness"}
    _workflow(monkeypatch, _engine_result(run_dir, plugin_provenance=provenance))
    extra = ["--block-on-agent-eval"] if blocking else []
    args = ("--tiers", "1,3", "--results-dir", str(tmp_path / "results"), *extra)

    verbose = _validate(_bundle(tmp_path / "bundle"), tmp_path / "verbose", *args, "--verbose", reports="cli,json")
    quiet = _validate(_bundle(tmp_path / "quiet-bundle"), tmp_path / "quiet", *args)

    assert verbose.exit_code == quiet.exit_code == (1 if blocking else 0), (verbose.output, quiet.output)
    output = verbose.output
    assert "Package status: INCOMPLETE. Scores cover only the components that were staged:" in output
    for reason in reasons:
        assert f"  - {reason}" in output
    expected = (
        "--block-on-agent-eval is set, so this run exits with status 1."
        if blocking
        else "Pass --block-on-agent-eval to fail a run in this state."
    )
    assert expected in output
    # ``validate`` has no --block-on-incomplete: it never points at one.
    assert "--block-on-incomplete" not in output and "--block-on-incomplete" not in quiet.output
    # The compact view counts the reasons, in the singular for one.
    assert _flat(f"INCOMPLETE: {count}, see report") in _flat(quiet.output)


def test_the_rows_a_bundle_adds_to_the_compact_block_never_carry_terminal_controls():
    # The run folder is named after the bundle and the provenance holds what its manifest said.
    facts = {
        "plugin_provenance": {
            "load": "native\x1b]0;title\x07",
            "lift_mode": "both",
            "complete": False,
            "incomplete_reasons": ["a rule was not staged"],
        },
        "run_dir": "/results/bu\x1b[31mndle/run\x07",
        "benchmark_path": "/results/bundle/run/tier3-benchmark.md",
    }

    rows = cli_plugin_evaluation.bundle_rows(facts)

    assert [label for label, _text in rows] == ["bundle", "run", "card"]
    assert not any(ord(character) < 32 for _label, text in rows for character in text), rows
    assert rows[1][1].endswith("ndle/run") and rows[2][1] == facts["benchmark_path"]
    assert rows[0][1].endswith("lift both · INCOMPLETE: 1 reason, see report")
    assert cli_plugin_evaluation.bundle_rows({}) == []


@pytest.mark.parametrize("status", [{"complete": True}, {}], ids=["complete", "no-status"])
def test_a_package_that_is_complete_or_records_no_status_prints_no_package_status(tmp_path, monkeypatch, status):
    run_dir = _scored(tmp_path / "results" / "bundle" / RUN_NAME)
    provenance = {**status, "load": "wrapper", "lift_mode": "effectiveness"}
    _workflow(monkeypatch, _engine_result(run_dir, plugin_provenance=provenance))
    args = ("--tiers", "1,3", "--results-dir", str(tmp_path / "results"))

    verbose = _validate(_bundle(tmp_path / "bundle"), tmp_path / "verbose", *args, "--verbose", reports="cli,json")
    quiet = _validate(_bundle(tmp_path / "quiet-bundle"), tmp_path / "quiet", *args)

    assert verbose.exit_code == quiet.exit_code == 0, (verbose.output, quiet.output)
    assert f"Run directory: {run_dir}" in verbose.output
    for output in (verbose.output, quiet.output):
        assert "Package status" not in output and "INCOMPLETE" not in output
        assert "Pass --block-on-agent-eval" not in output


def test_view_progress_reporter_labels_conditions_with_the_bundle_wording_from_its_thread(tmp_path):
    for variant in ("with", "without"):
        (tmp_path / "_harbor-tasks" / "claude-code" / variant / "case-1").mkdir(parents=True)
    pushed: list[tuple[str, str]] = []
    from_thread = threading.Event()

    def on_cases(rows):
        pushed.append((threading.current_thread().name, _rows(rows)))
        if threading.current_thread().name == "tier3-case-poller":
            from_thread.set()

    plan = SimpleNamespace(
        output_dir=str(tmp_path), agents=("claude-code",), baseline=True, attempts=1, matrix_trials=2
    )
    reporter = ViewProgressReporter(lambda _lines: None, on_cases=on_cases, poll_seconds=0.01, bundle=True)
    reporter.start(plan)
    try:
        # A result that appears after the first poll changes the rows, so the poller thread pushes them again.
        trial = tmp_path / "_harbor-jobs" / "case-claude-code-with" / "case-1__a"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps({"finished_at": "t", "verifier_result": {"rewards": {"overall": 0.9}}}), encoding="utf-8"
        )
        assert from_thread.wait(timeout=60), "the poller thread never pushed rows"
    finally:
        reporter.close()

    thread_rows = [text for name, text in pushed if name == "tier3-case-poller"]
    # The condition that is named after the skill is named after the bundle, in every push and in the thread's.
    assert thread_rows and all("with bundle" in text for text in thread_rows)
    assert all("with skill" not in text for _name, text in pushed)


@pytest.mark.parametrize("target", ["bundle", "skill"])
def test_validate_tells_the_view_reporter_whether_the_run_is_a_bundle(tmp_path, monkeypatch, target):
    created: list[dict] = []
    reporters: list[ViewProgressReporter] = []

    class Recording(ViewProgressReporter):
        def __init__(self, *args, **kwargs):
            created.append(kwargs)
            reporters.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(cli_module, "ViewProgressReporter", Recording)
    if target == "bundle":
        calls = _workflow(monkeypatch)
        subject, args = _bundle(tmp_path / "bundle"), ["--tiers", "1,3"]
    else:
        seen = _record_tier3(monkeypatch)
        subject, args = _skill(tmp_path / "skill"), ["--tiers", "1,3", "--no-autopilot"]

    # Tier 1 is limited to the schema check, so no scanner starts (the skill run replaces Tier 1 altogether).
    outcome = CliRunner().invoke(
        cli, ["validate", str(subject), "--checks", "schema", "--no-llm", *args, "-o", str(tmp_path / "out")]
    )

    assert outcome.exit_code == 0, outcome.output
    assert [kwargs.get("bundle", False) for kwargs in created] == [target == "bundle"]
    # The reporter the Tier 3 step is given is the one that drives the live rows.
    given = calls[0].reporter if target == "bundle" else seen[0][1]["progress_reporter"]
    assert given is reporters[0]


def test_a_verbose_run_has_no_live_view_and_gives_the_workflow_no_reporter(tmp_path, monkeypatch):
    calls = _workflow(monkeypatch)

    outcome = _validate(_bundle(tmp_path / "bundle"), tmp_path / "out", "--tiers", "1,3", "--verbose")

    assert outcome.exit_code == 0, outcome.output
    assert calls[0].reporter is None


def test_a_closed_view_reporter_polls_again_when_the_run_starts_it_again(tmp_path):
    for variant in ("with", "without"):
        (tmp_path / "_harbor-tasks" / "claude-code" / variant / "case-1").mkdir(parents=True)
    from_thread = threading.Event()

    def on_cases(_rows):
        if threading.current_thread().name == "tier3-case-poller":
            from_thread.set()

    plan = SimpleNamespace(
        output_dir=str(tmp_path), agents=("claude-code",), baseline=True, attempts=1, matrix_trials=2
    )
    reporter = ViewProgressReporter(lambda _lines: None, on_cases=on_cases, poll_seconds=0.01, bundle=True)

    # A retry of the run closes the reporter at the end of each attempt, and starts it for the next.
    reporter.start(plan)
    reporter.close()
    reporter.start(plan)
    try:
        trial = tmp_path / "_harbor-jobs" / "case-claude-code-with" / "case-1__a"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps({"finished_at": "t", "verifier_result": {"rewards": {"overall": 0.9}}}), encoding="utf-8"
        )
        # A result of the second attempt changes the rows, and the poller of that attempt is the one that pushes them.
        assert from_thread.wait(timeout=60), "the poller of the second start never pushed rows"
    finally:
        reporter.close()


# The two places where the combined summary names the arm or the subject outside a table of arms --------------------


def _printed(agent_eval: dict) -> str:
    from skillevaluator.reporting.cli import CLIReporter

    output = io.StringIO()
    CLIReporter._print_agent_eval_tables(agent_eval, Console(file=output, width=140, color_system=None))
    return output.getvalue()


def test_the_case_table_of_a_baseline_only_run_is_titled_after_the_bundle():
    from skillevaluator.subject_wording import bundle_run_wording

    cases = {"case-1": {"best_score": 0.5, "passed": True, "attempts_used": 1}}
    # With no case of the with-bundle arm, the table is the baseline's.
    agent_eval = {"verdict": "pass", "pass_at_k": {"without_skill": {"cases": cases}}}

    with bundle_run_wording():
        assert "Tier 3 Cases (without bundle)" in _printed(agent_eval)
    assert "Tier 3 Cases (without skill)" in _printed(agent_eval)


def test_an_inconclusive_verdict_names_the_bundle_in_the_compact_summary():
    from skillevaluator.models.result import ValidationResult
    from skillevaluator.reporting.console_ui import summarize_tier3
    from skillevaluator.subject_wording import bundle_run_wording

    result = ValidationResult(validator_name="AGENT_EVAL")
    result.metadata["agent_eval"] = {"verdict": "inconclusive", "agents_run": ["opencode"]}

    def verdict_rows() -> list[str]:
        return [
            "".join(text for text, _style in row.segments)
            for row in summarize_tier3(result)[2]
            if row.label == "verdict"
        ]

    with bundle_run_wording():
        assert verdict_rows() == ["Bundle activation unverified"]
    assert verdict_rows() == ["INCONCLUSIVE: skill never activated"]


def test_view_progress_reporter_keeps_the_skill_wording_by_default(tmp_path):
    for variant in ("with", "without"):
        (tmp_path / "_harbor-tasks" / "claude-code" / variant / "case-1").mkdir(parents=True)
    pushed: list[str] = []
    plan = SimpleNamespace(
        output_dir=str(tmp_path), agents=("claude-code",), baseline=True, attempts=1, matrix_trials=2
    )
    reporter = ViewProgressReporter(
        lambda _lines: None,
        on_cases=lambda rows: pushed.append(_rows(rows)),
        poll_seconds=60,
    )

    reporter.start(plan)
    reporter.close()

    assert pushed and "with skill" in pushed[-1] and "bundle" not in pushed[-1]


# Skills, rules and workflows keep the skill engine ---------------------------------------------------------------------


def _record_tier3(monkeypatch) -> list[tuple[Path, dict]]:
    """Replace the tiers with stubs, and record what Tier 3 is called with."""
    from skillevaluator.models.result import ValidationResult

    seen: list[tuple[Path, dict]] = []

    def evaluate(path, **kwargs):
        seen.append((path, kwargs))
        result = ValidationResult(validator_name="AGENT_EVAL")
        result.metadata["agent_eval"] = {"agents": {}}
        return result

    monkeypatch.setattr(cli_module, "run_validation", lambda _path, **_kwargs: [])
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda _path, **_kwargs: [])
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", evaluate)
    monkeypatch.setattr(
        EvaluationService, "evaluate_plugin", lambda *_a, **_k: pytest.fail("the bundle workflow was reached")
    )
    return seen


def test_skill_tiers_1_3_calls_the_skill_engine_with_the_old_kwargs(tmp_path, monkeypatch):
    skill = _skill(tmp_path / "skill")
    seen = _record_tier3(monkeypatch)
    out = tmp_path / "out"

    outcome = CliRunner().invoke(cli, ["validate", str(skill), "--tiers", "1,3", "--no-autopilot", "-o", str(out)])

    assert outcome.exit_code == 0, outcome.output
    ((path, kwargs),) = seen
    # No bundle, and the skill's own source preflight and its report folder keep their old values.
    assert path == skill and "bundle" not in kwargs
    assert kwargs["validate_source"] is True
    assert kwargs["repo_context_exclude_paths"] == (out.resolve(),)


def test_tiers_3_alone_on_a_skill_still_asks_for_tier_1(tmp_path, monkeypatch):
    skill = _skill(tmp_path / "skill")
    seen = _record_tier3(monkeypatch)

    outcome = CliRunner().invoke(cli, ["validate", str(skill), "--tiers", "3"])

    assert outcome.exit_code == 1 and seen == []
    assert "Tier 1 always runs and gates the exit code" in _text(outcome)


@pytest.mark.parametrize("kind", ["rules", "workflows"])
def test_rules_and_workflows_tier_3_still_use_the_skill_engine(tmp_path, monkeypatch, kind):
    content = tmp_path / "content"
    content.mkdir()
    seen = _record_tier3(monkeypatch)
    out = tmp_path / "out"

    outcome = CliRunner().invoke(cli, ["validate", str(content), "--type", kind, "--tiers", "1,3", "-o", str(out)])

    assert outcome.exit_code == 0, outcome.output
    ((path, kwargs),) = seen
    assert path == content and "bundle" not in kwargs
    # They have no dataset preflight of a skill, and keep the report folder out of the evaluated tree as before.
    assert kwargs["validate_source"] is False
    assert kwargs["repo_context_exclude_paths"] == (out.resolve(),)
