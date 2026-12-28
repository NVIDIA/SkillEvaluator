# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command line interface for SkillEvaluator."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from skillevaluator import __version__
from skillevaluator.cli_help import GroupedOption, RichGroup
from skillevaluator.cli_plugin_evaluation import (
    NEMO_GYM_AGENTS_HELP,
    BundleTier3,
    build_evaluate_plugin_command,
    bundle_rows,
    bundle_run_options,
    check_bundle_tier3_request,
    console_printer,
    print_incomplete_package,
    print_run_facts,
    require_probe_for_grants,
    run_bundle_tier3,
)
from skillevaluator.cli_plugin_reporting import build_report_plugin_command
from skillevaluator.config import load_pii_patterns
from skillevaluator.constants import (
    CONTENT_TYPE_PLUGIN,
    QUALITY_DEFAULT_MIN_SCORE,
    SIMILARITY_DEFAULT_MAX_ENTRIES,
    SIMILARITY_DEFAULT_MAX_SCALAR_COMPARISONS,
    SIMILARITY_MAX_ENTRIES,
)
from skillevaluator.doctor import (
    DEFAULT_PROBE_TIMEOUT_SEC,
    MAX_PROBE_TIMEOUT_SEC,
    TIER3_EXTRA_MISSING,
    TIER3_EXTRA_MISSING_ROWS,
    failed_readiness,
    print_readiness_table,
    readiness_payload,
)
from skillevaluator.harness.report import harness_block, harness_note, harness_panel, write_json_block
from skillevaluator.logging_config import route_logs_to, setup_logging
from skillevaluator.models.result import ValidationResult
from skillevaluator.plugin_quality_config import load_plugin_quality_config
from skillevaluator.precommit import CHECKS
from skillevaluator.quality_config import QualityConfigError, load_quality_config
from skillevaluator.reporting.console_ui import (
    TierRow,
    ValidateView,
    ViewProgressReporter,
    check_ticker_row,
    detail_row,
    engine_feed_rows,
    sanitize_tier3_console_text,
    stage_hint_row,
    summarize_tier1,
    summarize_tier2,
    summarize_tier3,
)
from skillevaluator.reporting.github_reporter import (
    catalog_annotation,
    collect_annotations,
    print_collected_annotations,
)
from skillevaluator.reporting.naming import report_basename
from skillevaluator.subject_wording import bundle_run_wording, reword

# Tier 1 (static validation) is the base install surface and is safe to import
# eagerly. Tier 2 (embeddings/LLM) and Tier 3 (Harbor and its environments)
# pull heavy, extras-only dependencies, so their command implementations are
# imported lazily inside the command callbacks. This keeps `import skillevaluator.cli`
# and the CLI surface available on a base install without those extras.
from skillevaluator.tier1.commands import (
    RECOGNIZED_CHECKS,
    console,
    emit_reports,
    enabled_check_lineup,
    run_lint_scripts,
    run_pii_scan,
    run_quality_check,
    run_rubric_eval,
    run_security_scan,
    run_validation,
    runs_schema_check,
)
from skillevaluator.tier3_environments import all_env_modes
from skillevaluator.tier_group import TierGroup
from skillevaluator.utils.helpers import resolve_git_root
from skillevaluator.utils.json_output import json_needs_ascii
from skillevaluator.utils.path_security import canonicalize_trusted_root_alias, resolve_repo_context_root
from skillevaluator.utils.redaction import redact_printable_text
from skillevaluator.utils.rich_markup import escape_markup, strip_terminal_controls
from skillevaluator.utils.tier2_paths import (
    is_link_or_reparse,
    paths_refer_to_same_location,
    sanitize_tier2_results,
)
from skillevaluator.validators.pii_waivers import (
    PIIWaiverError,
    configured_pii_categories,
    load_pii_waivers,
    today_utc,
)
from skillevaluator.watch import DEFAULT_INTERVAL_SECONDS, MAX_INTERVAL_SECONDS

if TYPE_CHECKING:
    from collections.abc import Callable

    from skillevaluator.evaluation.options import PluginOptions
    from skillevaluator.reporting.presentation import FinalRenderContext
    from skillevaluator.validators.policy import ValidationPolicy


CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


ENV_MODE_CHOICE = click.Choice(list(all_env_modes()))


class _FiniteFloatRange(click.FloatRange):
    """Click float range that also rejects NaN and infinities."""

    def convert(self, value, param, ctx):
        converted = super().convert(value, param, ctx)
        if not math.isfinite(converted):
            self.fail(f"{value!r} is not a finite number", param, ctx)
        return converted


class _AliasChoice(click.Choice):
    """Expose current names in help while accepting retired aliases."""

    def __init__(self, choices: list[str], aliases: dict[str, str]) -> None:
        super().__init__(choices)
        self.aliases = aliases

    def convert(self, value, param, ctx):
        if isinstance(value, str):
            value = self.aliases.get(value, value)
        return super().convert(value, param, ctx)


GRADING_MODE_CHOICE = _AliasChoice(
    ["default", "default_plus_custom", "custom_only"],
    {
        "aces_default": "default",
        "aces_plus_custom": "default_plus_custom",
    },
)
CUSTOM_GRADING_MODE_CHOICE = _AliasChoice(
    ["default_plus_custom", "custom_only"],
    {"aces_plus_custom": "default_plus_custom"},
)


class _QualityConfigPath(click.Path):
    """A ``--quality-config`` or ``--plugin-quality-config`` file, validated while arguments are parsed."""

    def __init__(self, load: Callable[[Path], object] = load_quality_config) -> None:
        super().__init__(exists=True, dir_okay=False, path_type=Path)
        self._load = load

    def convert(self, value, param, ctx):
        path = super().convert(value, param, ctx)
        try:
            self._load(path)
        except QualityConfigError as exc:
            self.fail(str(exc), param, ctx)
        return path


QUALITY_CONFIG_PATH = _QualityConfigPath()
PLUGIN_QUALITY_CONFIG_PATH = _QualityConfigPath(load_plugin_quality_config)
# Resolved so parallel catalog children receive the same absolute file.
SKILLSPECTOR_BASELINE_PATH = click.Path(exists=True, dir_okay=False, readable=True, resolve_path=True, path_type=Path)
_SKILLSPECTOR_BASELINE_HELP = (
    "Apply an audited SkillSpector YAML/JSON suppression baseline. Never discovered from the scanned skill."
)
# Keep the lexical path so the waiver loader can reject links.
HOOK_WAIVERS_PATH = click.Path(exists=True, dir_okay=False, readable=True, path_type=Path)
_HOOK_WAIVERS_HELP = "Apply explicit, reviewed command hook waivers from this file."


class _PIIWaiversPath(click.Path):
    """A ``--pii-waivers`` file, validated while arguments are parsed."""

    def __init__(self) -> None:
        super().__init__(exists=True, dir_okay=False, path_type=Path)

    def convert(self, value, param, ctx):
        path = super().convert(value, param, ctx)
        try:
            load_pii_waivers(path, configured_pii_categories(load_pii_patterns()), today=today_utc())
        except PIIWaiverError as exc:
            self.fail(f"{path}: {exc}", param, ctx)
        return path


PII_WAIVERS_PATH = _PIIWaiversPath()
_PII_WAIVERS_HELP = "Apply reviewed, expiring PII waivers from this YAML file to the PII check."


def _validate_similarity_threshold(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise click.BadParameter("must be finite and within [0, 1]")
    return value


def _validate_progress_interval(_ctx: click.Context, _param: click.Parameter, value: float | None) -> float | None:
    if value is None:
        return None
    from skillevaluator.tier3.harbor.progress import MAX_REFRESH_INTERVAL_SECONDS, MIN_REFRESH_INTERVAL_SECONDS

    # NaN passes every range comparison, so check finiteness explicitly.
    if not math.isfinite(value) or not MIN_REFRESH_INTERVAL_SECONDS <= value <= MAX_REFRESH_INTERVAL_SECONDS:
        raise click.BadParameter(
            f"must be finite and within [{MIN_REFRESH_INTERVAL_SECONDS:g}, {MAX_REFRESH_INTERVAL_SECONDS:g}] seconds"
        )
    return value


# Heading + intro for the grouped Tier 3 options in ``validate --help``.
_RUN_GROUP = "Run & Reports"
_RUN_GROUP_DESC = "Applies to the whole run: target typing, policy profile, reports, tier selection."
_TIER1_GROUP = "Tier 1 · Static & Security"
_TIER1_GROUP_DESC = "Static checks; LLM-free by default. Tier 1 gates the exit code and always runs."
_TIER2_GROUP = "Tier 2 · Deduplication"
_TIER2_GROUP_DESC = "Embedding + LLM dedup; on by default, skips gracefully without a provider key."
_TIER3_GROUP = "Tier 3 · Live Agent Evaluation"
_TIER3_GROUP_DESC = (
    "On by default for skills, with automatic dataset preparation; advisory unless made blocking. "
    "For a bundle it runs only when requested, with the bundle run options below."
)

# Detailed, sectioned epilog for ``validate --help`` (parity with
# ``skill-evaluator validate -h``). Authored pre-formatted and rendered raw.
_VALIDATE_EPILOG = """
Content types (--type):
  skill      SKILL.md in skills/ or team-skills/
  rules      .mdc files in team-rules/
  workflows  workflow-rules.mdc in a workflow directory
  plugin     Bundle-reference manifest (agent_plugin.yaml/.yml) or
             contained plugin (.claude-plugin/plugin.json)

Report formats (-r/--report):
  cli        Rich terminal output (default)
  json       Machine-readable JSON (skillevaluator-output-<timestamp>-<run-id>.json)
  html       Standalone HTML report (skillevaluator-output-<timestamp>-<run-id>.html)
  markdown   Markdown for PR comments (skillevaluator-output-<timestamp>-<run-id>.md)

Tiers:
  Tier 1  Static, security, and quality validation (gates the exit code).
  Tier 2  Embedding similarity + deduplication (on by default; --no-dedup).
  Tier 3  Live agent evaluation (on by default for skills; advisory).
          Reuses an existing dataset or creates one when missing.
          Use --no-tier3 to skip, or --no-autopilot to require an existing dataset.
          A bundle runs Tier 3 only on request (--tiers 1,3); it uses the live
          bundle workflow of tier3 evaluate-plugin, a paid run.

LLM analysis:
  Configure SKILL_EVAL_LLM_PROVIDER and its provider credential for Tier 2/3.
  Tier 1 LLM security analysis is off by default; enable it with --llm.
  Add --llm-verify for a second pass that suppresses false positives.

Examples:
  skillevaluator validate ./my-skill                        # all three tiers + autopilot
  skillevaluator validate ./my-skill --llm                  # add LLM security scan
  skillevaluator validate ./my-skill -r cli -r json -r html # multiple reports (repeat -r)
  skillevaluator validate ./my-skill -r cli,json,html       # comma-separated too
  skillevaluator validate ./my-skill -o reports/            # custom output dir
  skillevaluator validate ./my-skill --no-dedup             # skip Tier 2 dedup
  skillevaluator validate ./my-skill --profile default      # standard validation policy
  skillevaluator validate ./my-skill -c                     # continue on failure (record all issues)
  skillevaluator validate ./my-skill -a codex               # choose the Tier 3 agent
  skillevaluator validate ./my-skill --no-autopilot         # require an existing dataset
  skillevaluator validate ./my-skill --tiers 1,2            # omit live evaluation
  skillevaluator validate ./my-skill --tiers 1,3            # explicit tier selection
  skillevaluator validate ./my-bundle --tiers 1,3 --lift-mode both  # live bundle run
  skillevaluator validate ./skills-folder                   # whole catalog, serially
  skillevaluator validate ./my-skill -a codex,claude-code \\
      --env-mode docker --harbor-keep-jobs                 # retain Harbor jobs
"""


_TOP_LEVEL_COMMAND_HELP_GROUPS = (
    ("Tier workflows", ("tier1", "tier2", "tier3")),
    ("Core workflows", ("validate", "health-check", "doctor", "models", "ui", "dashboard")),
    ("Repository CI", ("ci",)),
    (
        "Tier 1 · Static and security",
        (
            "quality-check",
            "rubric-eval",
            "security-scan",
            "draft-hook-waivers",
            "pii-scan",
            "lint-scripts",
            "harness-check",
            "watch",
        ),
    ),
    (
        "Tier 2 · Deduplication",
        ("similarity-check", "context-optimization-check", "dedup-scan"),
    ),
    (
        "Tier 3 · Live evaluation",
        ("create-eval-dataset", "init-custom-grader", "init-harbor-task", "compare", "view", "harbor-view"),
    ),
    ("Reports", ("report-diff",)),
)


class _EncodingSafeGroup(RichGroup):
    """Configure output before Click parses eager options such as --help."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="replace")
        return super().parse_args(ctx, args)


@click.group(
    cls=_EncodingSafeGroup,
    context_settings=CONTEXT_SETTINGS,
    help_command_groups=_TOP_LEVEL_COMMAND_HELP_GROUPS,
    show_banner=True,
)
@click.version_option(version=__version__, prog_name="skillevaluator")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def cli(verbose: bool) -> None:
    """SKILLEVALUATOR: SkillEvaluator for AI agent skills.

    Three-tier quality gatekeeper for AI agent skills and plugins.

    Documentation: https://docs.nvidia.com/skills/skillevaluator/
    """
    setup_logging(verbose=verbose)


@cli.group(cls=TierGroup)
def tier1() -> None:
    """Run Tier 1 checks: tier1 PATH. LLM checks join automatically when configured.

    With no path, show help. Expert commands remain available below.
    """


@cli.group(cls=TierGroup)
def tier2() -> None:
    """Run Tier 2 deduplication: tier2 PATH [--catalog FILE].

    Compare content within the skill, and against other skills when a saved
    catalog is supplied. With no path, show help.
    """


@cli.group(cls=TierGroup)
def tier3() -> None:
    """Run Tier 3 evaluation: tier3 PATH. Prepare a missing dataset automatically.

    Reuse valid existing tasks; otherwise create one starter case and evaluate
    with and without the skill. With no path, show help.
    """


@tier3.command("compass-traces")
@click.argument("export", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--model", help="Compass analysis model (LiteLLM name); defaults to COMPASS_MODEL.")
@click.option("--api-base", help="OpenAI-compatible endpoint; defaults to COMPASS_API_BASE.")
@click.option("--max-tokens", default=16384, show_default=True, type=int)
def tier3_compass_traces(export: Path, output_dir: Path, model: str | None, api_base: str | None, max_tokens: int):
    """Find recurring behavior across a trace export with NeMo Compass (triage only).

    Session content is sent to the configured model. Feed patterns.json to import-traces --compass-patterns.
    """
    import subprocess

    from skillevaluator.tier3.trace_compass import analyze_export

    try:
        result = analyze_export(export, output_dir, model=model, api_base=api_base, max_tokens=max_tokens)
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"sessions: {result['sessions']}  skipped: {len(result['skipped'])}")
    for pattern in result["patterns"]:
        click.echo(f"{pattern['id']} [{pattern['severity']}] {pattern['name']}: {len(pattern['sessions'])} sessions")
    click.echo(
        f"Next: skillevaluator tier3 import-traces SKILL {export} --compass-patterns {output_dir / 'patterns.json'}"
    )


@tier3.command("import-traces")
@click.argument("skill_path", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("export", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--output",
    "-o",
    type=click.Path(file_okay=False, path_type=Path),
    help="Review bundle directory outside the skill (default: ./<skill-dir-name>-trace-review).",
)
@click.option("--force", is_flag=True, help="Overwrite an existing candidates file.")
@click.option("--dry-run", is_flag=True, help="Print the summary without writing files.")
@click.option(
    "--compass-patterns",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="patterns.json from tier3 compass-traces on this export; import only sessions behind recurring patterns.",
)
@click.option("--per-pattern", default=3, show_default=True, type=click.IntRange(min=1))
@click.option("--controls", default=2, show_default=True, type=click.IntRange(min=0), help="Unflagged successes.")
def tier3_import_traces(
    skill_path: Path,
    export: Path,
    output: Path | None,
    force: bool,
    dry_run: bool,
    compass_patterns: Path | None,
    per_pattern: int,
    controls: int,
) -> None:
    """Import a production trace export into redacted review candidates."""
    from skillevaluator.tier3.trace_import import import_traces

    output = output or Path.cwd() / f"{skill_path.resolve().name}-trace-review"
    try:
        document = import_traces(
            skill_path,
            export,
            output,
            force=force,
            dry_run=dry_run,
            compass_patterns=compass_patterns,
            per_pattern=per_pattern,
            controls=controls,
        )
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"candidate: {len(document['candidates'])}")
    for reason in ("duplicate", "incomplete", "unsupported", "other skill"):
        click.echo(f"{reason}: {sum(s['reason'] == reason for s in document['skipped'])}")
    for item in document["skipped"]:
        click.echo(json.dumps(item, ensure_ascii=False))
    for candidate in document["candidates"]:
        click.echo(f"{candidate['id']}: redactions={candidate['redactions']} warnings={candidate['warnings']}")
    click.echo(
        f"Next: review {output / 'candidates.json'}, then run skillevaluator tier3 accept-traces {skill_path} {output}"
    )


@tier3.command("accept-traces")
@click.argument("skill_path", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("review_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="Report additions without writing files.")
@click.option(
    "--allow-native-harbor",
    is_flag=True,
    help="Explicitly accept traces when native Harbor tasks are selected.",
)
def tier3_accept_traces(skill_path: Path, review_dir: Path, dry_run: bool, allow_native_harbor: bool) -> None:
    """Promote only human-reviewed trace candidates into evals/evals.json."""
    from skillevaluator.tier3.trace_import import accept_traces

    try:
        result = accept_traces(skill_path, review_dir, dry_run=dry_run, allow_native_harbor=allow_native_harbor)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    for key in ("added", "already present", "skipped"):
        click.echo(f"{'would add' if dry_run and key == 'added' else key}: {len(result[key])} {', '.join(result[key])}")
    for check in result["validation"]:
        click.echo(str(check))
    if any(check.status == "error" for check in result["validation"]):
        raise click.ClickException("Dataset validation failed; no files were written")


def _target_argument(func):
    return click.argument("target_path", type=click.Path(exists=True, resolve_path=True, path_type=Path))(func)


def _validate_target_argument(func):
    """Keep the lexical validate root until the default Tier 2 guard runs."""
    return click.argument("target_path", type=click.Path(exists=True, resolve_path=False, path_type=Path))(func)


def _skill_argument(func):
    return click.argument("skill_path", type=click.Path(exists=True, resolve_path=True, path_type=Path))(func)


def _tier2_skill_argument(func):
    """Keep the lexical Tier 2 root so linked roots can be rejected safely."""
    return click.argument("skill_path", type=click.Path(exists=True, resolve_path=False, path_type=Path))(func)


def _plugin_context_options(*, grouped=False):
    from skillevaluator.deduplication.plugin.context_budget import (
        PLUGIN_CONTEXT_CHUNK_CEILING,
        PLUGIN_CONTEXT_SCALAR_CEILING,
    )

    attrs = {"cls": GroupedOption, "help_group": _TIER2_GROUP} if grouped else {}

    def decorate(func):
        func = click.option(
            "--plugin-context-max-chunks",
            "max_chunks",
            type=click.IntRange(1, PLUGIN_CONTEXT_CHUNK_CEILING),
            help="Maximum context chunks across bundled skills.",
            **attrs,
        )(func)
        return click.option(
            "--plugin-context-max-scalar-comparisons",
            "max_scalar_comparisons",
            type=click.IntRange(1, PLUGIN_CONTEXT_SCALAR_CEILING),
            help="Maximum context comparisons multiplied by embedding dimensions across bundled skills.",
            **attrs,
        )(func)

    return decorate


def _reject_linked_tier2_root(path: Path) -> None:
    if is_link_or_reparse(path):
        raise click.UsageError(f"Tier 2 target root is a symlink or reparse point: {path.name or '.'}")


def _tier2_report_target(path: Path, content_type: str) -> tuple[Path, bool]:
    from skillevaluator.cli_core import resolve_plugin_path
    from skillevaluator.tier2.plugin_commands import plugin_target

    _reject_linked_tier2_root(path)
    plugin = plugin_target(path, content_type)
    if plugin is None:
        return path, False
    root = resolve_plugin_path(plugin)
    _reject_linked_tier2_root(root)
    return root, True


def _require_hook_review_target(path: Path) -> None:
    from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot

    path = canonicalize_trusted_root_alias(path.absolute())
    try:
        if any(is_link_or_reparse(parent) for parent in path.parents):
            raise SecurePathError("unsafe_root", "Plugin root passes through a symlink or reparse point.")
        path = Path(os.path.normpath(path))
        with SecureRoot(path):
            pass
    except SecurePathError as exc:
        raise click.UsageError(f"--hook-waivers requires a secure packaged plugin directory: {exc}") from exc


_FILE_REPORT_EXTENSIONS = {
    "json": ".json",
    "html": ".html",
    "markdown": ".md",
    "sarif": ".sarif.json",
    "junit": ".junit.xml",
    "badge": ".badge.json",
}


def _reject_catalog_report_collisions(
    catalog_path: Path | None,
    *,
    report_formats: tuple[str, ...],
    output_dir: Path,
    basename: str,
) -> None:
    if catalog_path is None:
        return
    for report_format in report_formats:
        extension = _FILE_REPORT_EXTENSIONS.get(report_format)
        if extension is None:
            continue
        report_path = output_dir / f"{basename}{extension}"
        if paths_refer_to_same_location(catalog_path, report_path):
            raise click.UsageError(
                f"Catalog path conflicts with the generated {report_format} report: {report_path.name}"
            )


class _MultiValueOption(click.Option):
    """A ``multiple`` option that also accepts comma- and space-separated values.

    Click's native ``multiple`` only supports repeating the flag
    (``-r cli -r json``). This subclass additionally accepts a single flag with
    space-separated values (``-r cli json html``) and comma-separated values
    (``-r cli,json,html``), so all three forms behave identically.

    Tokens after the flag are only consumed while they look like valid choices,
    so a following option or positional argument (e.g. ``-r cli json ./path``)
    cleanly ends the value list. Per-value validation and error messages are
    still produced by the option's ``click.Choice`` type.
    """

    def _looks_like_value(self, raw: str) -> bool:
        choices = getattr(self.type, "choices", None)
        if not choices:
            # Without an explicit choice set we cannot tell a value from a
            # positional, so only accept the single token Click already parsed.
            return False
        parts = [part.strip() for part in raw.split(",")]
        return bool(parts) and all(part in choices for part in parts)

    def add_to_parser(self, parser: click.parser.OptionParser, ctx: click.Context):  # type: ignore[name-defined]
        retval = super().add_to_parser(parser, ctx)

        internal = None
        for opt in self.opts:
            internal = parser._long_opt.get(opt) or parser._short_opt.get(opt)
            if internal is not None:
                break
        if internal is None:
            return retval

        previous_process = internal.process

        def process(value: str, state: click.parser.ParsingState) -> None:  # type: ignore[name-defined]
            tokens = [value]
            # Greedily eat following tokens that still look like report formats.
            while state.rargs and self._looks_like_value(state.rargs[0]):
                tokens.append(state.rargs.pop(0))
            # Append each comma-split value individually so Click's Choice type
            # validates and stores them as a flat sequence.
            for token in tokens:
                for part in token.split(","):
                    part = part.strip()
                    if part:
                        previous_process(part, state)

        internal.process = process  # type: ignore[assignment]
        return retval


def _report_options(func):
    func = click.option(
        "-o",
        "--output-dir",
        type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
        default=Path("reports"),
        show_default=True,
        help="Directory for generated reports.",
    )(func)
    return click.option(
        "-r",
        "--report",
        "report_formats",
        cls=_MultiValueOption,
        multiple=True,
        type=click.Choice(["cli", "json", "html", "markdown", "sarif", "junit", "github", "badge"]),
        default=("cli",),
        show_default=True,
        help="Report format(s). Accepts comma- or space-separated values "
        "(-r cli,json,html or -r cli json html) and may be repeated. "
        "The compact default view writes html+json unless -r is passed "
        "explicitly, which is honored exactly (including cli).",
    )(func)


def _path_is_within(candidate: Path, root: Path) -> bool:
    """Check containment using both path text and existing filesystem aliases."""
    for path, path_root in (
        (candidate.absolute(), root.absolute()),
        (candidate.resolve(strict=False), root.resolve(strict=True)),
    ):
        try:
            path.relative_to(path_root)
            return True
        except ValueError:
            pass

    current = candidate.absolute()
    while True:
        try:
            current.lstat()
            break
        except FileNotFoundError:
            parent = current.parent
            if parent == current:
                return False
            current = parent
        except OSError:
            return False

    while True:
        try:
            if current.samefile(root):
                return True
        except (OSError, ValueError):
            return False
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _default_report_output_error(directory: Path, cause: BaseException) -> click.ClickException:
    """Say why the default report directory was refused and how to choose another."""
    reason = str(cause).removesuffix(f": {directory}").strip() or type(cause).__name__
    return click.ClickException(
        f"Cannot safely reserve default report output directory: {directory} ({reason}). "
        "Choose a report directory with -o/--output-dir."
    )


def _resolve_report_output_location(target_path: Path, output_dir: Path) -> Path:
    """Keep report writes outside the source tree whose identity they describe."""
    if not target_path.is_dir():
        return output_dir
    try:
        lexical_target = target_path.absolute()
        resolved_target = target_path.resolve(strict=True)
        lexical_output = output_dir.absolute()
        resolved_output = output_dir.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise click.ClickException(f"Cannot resolve report output directory: {output_dir}") from exc

    output_is_in_target = _path_is_within(lexical_output, lexical_target) or _path_is_within(
        resolved_output,
        resolved_target,
    )
    from click.core import ParameterSource

    context = click.get_current_context(silent=True)
    parameter_source = context.get_parameter_source("output_dir") if context is not None else None
    output_is_default = parameter_source is ParameterSource.DEFAULT
    catalog_root = context.meta.get("skillevaluator_catalog_report_root") if context is not None else None
    catalog_child_output = False
    if isinstance(catalog_root, Path) and not output_is_in_target:
        try:
            output_dir.absolute().relative_to(catalog_root.absolute())
            catalog_child_output = True
        except ValueError:
            if catalog_root.exists():
                catalog_child_output = _path_is_within(output_dir, catalog_root)
    if not output_is_in_target and (not output_is_default or catalog_child_output):
        return output_dir

    if not output_is_in_target:
        from skillevaluator.tier3.output_provenance import (
            is_generated_output_root,
            mark_generated_output_root,
        )

        try:
            output_is_real_directory = output_dir.is_dir() and not is_link_or_reparse(output_dir)
            output_is_empty = output_is_real_directory and next(output_dir.iterdir(), None) is None
            if (not output_dir.exists() and not is_link_or_reparse(output_dir)) or output_is_empty:
                mark_generated_output_root(output_dir)
                return output_dir
            if output_is_real_directory and is_generated_output_root(output_dir):
                return output_dir
        except (OSError, RuntimeError, ValueError) as exc:
            raise _default_report_output_error(output_dir, exc) from exc

    if output_is_default:
        relocated = target_path.with_name(f"{target_path.name}-reports")
        try:
            if not _path_is_within(relocated, resolved_target):
                from skillevaluator.tier3.output_provenance import mark_generated_output_root

                mark_generated_output_root(relocated)
                return relocated
        except (OSError, RuntimeError, ValueError) as exc:
            raise _default_report_output_error(relocated, exc) from exc
    raise click.ClickException(
        f"Report output must be outside the publication target; use an external --output-dir: {output_dir}"
    )


def _report_roots(target_path: Path) -> dict[str, Path]:
    """Return the scan and repository roots SARIF, JUnit, and GitHub paths are made relative to.

    The repository root is the Git root containing *target_path*, so a finding
    reads the same repository-relative ``file`` from every command; outside Git
    it falls back to the target folder.
    """
    repository_root = resolve_git_root(target_path)
    if repository_root is None:
        repository_root = target_path if target_path.is_dir() else target_path.parent
    return {"scan_root": target_path, "repository_root": repository_root}


def _resolve_file_report_output_location(
    target_path: Path,
    output_dir: Path,
    report_formats: tuple[str, ...],
) -> Path:
    """Resolve and reserve report storage only when a file reporter needs it."""
    if not any(report_format in _FILE_REPORT_EXTENSIONS for report_format in report_formats):
        return output_dir
    return _resolve_report_output_location(target_path, output_dir)


def _reject_copy_repo_root_output(
    target_path: Path,
    output_dir: Path,
    *,
    copy_repo: bool,
    agent_eval: bool,
    include_skills: tuple[Path, ...] = (),
) -> None:
    """Reject or reserve report storage inside any Tier 3 repo context."""
    if not agent_eval:
        return
    mode_label = "--copy-repo" if copy_repo else "Tier 3 linked-context staging"
    try:
        context_roots = [(resolve_repo_context_root(target_path), "repository root")]
        context_roots.extend(
            (included_skill.resolve(strict=True), "runtime source root") for included_skill in include_skills
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(f"Cannot validate {mode_label} report output directory: {output_dir}") from exc
    overlaps_context = False
    seen_roots: set[Path] = set()
    for context_root, root_label in context_roots:
        if context_root in seen_roots:
            continue
        seen_roots.add(context_root)
        try:
            output_is_context_root = paths_refer_to_same_location(output_dir, context_root)
            output_is_in_context = _path_is_within(output_dir, context_root)
        except (OSError, RuntimeError, ValueError) as exc:
            raise click.ClickException(f"Cannot validate {mode_label} report output directory: {output_dir}") from exc
        if output_is_context_root:
            raise click.UsageError(
                f"With {mode_label}, report output cannot be the {root_label}; "
                f"choose a dedicated path such as ./reports instead of: {output_dir}"
            )
        overlaps_context = overlaps_context or output_is_in_context
    if not overlaps_context:
        return

    # Tier 3 staging excludes this whole directory so prior reports cannot
    # influence the agent. Linked-context staging can follow authored files
    # anywhere in the repository, so it needs the same ownership check as a
    # full-repository copy before omitting a subtree wholesale.
    from skillevaluator.tier3.output_provenance import mark_generated_output_root

    try:
        mark_generated_output_root(output_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.UsageError(
            f"With {mode_label}, an in-repository report output must be a dedicated "
            "SkillEvaluator generated-output directory; choose a new or authenticated "
            f"report directory instead of: {output_dir}"
        ) from exc


_validate_json_report_var: ContextVar[str | None] = ContextVar(
    "_validate_json_report_var",
    default=None,
)


def _effective_report_formats(report_formats: tuple[str, ...], *, quiet: bool) -> tuple[str, ...]:
    """Resolve the report formats ``validate`` will actually emit."""
    if quiet and not _report_formats_explicit():
        return tuple(dict.fromkeys([fmt for fmt in report_formats if fmt != "cli"] + ["html", "json"]))
    return report_formats


def _record_validate_json_report(report_name: str | None) -> None:
    _validate_json_report_var.set(report_name)


def _consume_validate_json_report() -> str | None:
    report_name = _validate_json_report_var.get()
    _validate_json_report_var.set(None)
    return report_name


def _report_formats_explicit() -> bool:
    """True when the user passed ``-r``/``--report`` on the command line.

    Catalog mode re-invokes ``validate`` through a child context that records
    no parameter sources, so the walk climbs to the original invocation.
    """
    from click.core import ParameterSource

    ctx = click.get_current_context(silent=True)
    while ctx is not None:
        source = ctx.get_parameter_source("report_formats")
        if source is not None:
            return source == ParameterSource.COMMANDLINE
        ctx = ctx.parent
    return False


def _run_dedup_or_skip(target_path: Path, **options) -> list[ValidationResult]:
    """Run Tier 2 dedup when possible, else return a non-failing skipped result.

    Dedup is on by default for ``validate`` but needs the ``tier2`` extra and an
    configured public embedding provider. When either is missing it degrades
    gracefully to a warning so a lightweight ``validate`` keeps working.
    """
    import importlib.util

    def _skip(message: str) -> list[ValidationResult]:
        from skillevaluator.cli_core import resolve_plugin_path
        from skillevaluator.publication_identity import stamp_publication_target

        result = ValidationResult(
            validator_name="Tier 2 Deduplication",
            validator_description="Embedding-based duplicate detection",
        )
        result.add_warning(message)
        result.metadata["skipped"] = True
        root = resolve_plugin_path(target_path) if options.get("content_type") == CONTENT_TYPE_PLUGIN else target_path
        stamp_publication_target([result], root)
        return [result]

    def _available(module: str) -> bool:
        # find_spec does not import the module (so nothing leaks into a base
        # install) and may raise if a meta-path blocker is active; treat any
        # failure as "unavailable" so dedup degrades to a warning.
        try:
            return importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            return False

    if not _available("openai"):
        return _skip("Skipped: install the Tier 2 extra (make install EXTRAS=tier2), or pass --no-dedup.")
    try:
        from skillevaluator.provider_config import ProviderConfigurationError, resolve_embedding_provider
        from skillevaluator.tier2.commands import run_dedup_scan
    except ImportError:
        return _skip("Skipped: install the Tier 2 extra (make install EXTRAS=tier2), or pass --no-dedup.")
    try:
        resolve_embedding_provider()
    except ProviderConfigurationError as exc:
        return _skip(f"Tier 2 skipped: embedding setup is required.\n\n{exc}\n\nTo skip Tier 2, pass --no-dedup.")
    return run_dedup_scan(target_path, **options)


def _partial_agent_eval_result(
    target_path: Path,
    *,
    engine_result: object,
    failure: str,
    results_dir: Path | None,
    env_mode: str,
) -> ValidationResult | None:
    """Normalize an engine run that produced usable results alongside errors.

    A run where one agent crashed but another scored is still a run: discarding
    it as a skip throws away real results. Tier 3 stays advisory -- the errors
    are carried on the result, rendered red in the pipeline view and combined
    report, but never gate the exit code. Returns ``None`` unless the engine
    mapping can be proven to be THIS run's fresh output (in-memory agents data
    plus a ``latest`` results dir matching the engine's ``run_dir``), so a
    stale earlier run is never reported as fresh.
    """
    from skillevaluator.evaluation.tier3_report import agent_eval_result_from_run
    from skillevaluator.tier3.results_location import resolve_latest_results

    if not isinstance(engine_result, dict) or not engine_result.get("agents"):
        return None
    run_dir_value = engine_result.get("run_dir")
    if not run_dir_value or not Path(str(run_dir_value)).is_dir():
        return None
    try:
        latest = resolve_latest_results(target_path, results_dir)
        latest = latest.resolve() if latest.is_symlink() else latest
        if latest.resolve() != Path(str(run_dir_value)).resolve():
            return None
        result = agent_eval_result_from_run(
            target_path,
            results_dir=results_dir,
            env_mode=env_mode,
            engine_result=engine_result,
        )
    except Exception:
        return None
    if result is None:
        return None
    errors = engine_result.get("execution_errors") or engine_result.get("error") or []
    if isinstance(errors, str):
        errors = [errors]
    error_messages = [str(error) for error in errors if str(error).strip()] if isinstance(errors, list) else []
    for message in dict.fromkeys(error_messages or [failure]):
        result.add_error(message)
    return result


def _finalize_evaluated_source(
    results: list[ValidationResult],
    evaluated_source: dict[str, str] | None,
) -> None:
    """Resolve one source identity onto every result before a report is written.

    Provenance is part of every report, not just the card, so it has to be
    finalized ahead of ``emit_reports``. Resolving it afterwards published a JSON
    report that recorded neither the source repository nor its revision while
    BENCHMARK.md recorded both, and let a contradictory identity reach disk as
    JSON and HTML before benchmark generation failed the run.

    The supplied identity is one carrier among the ones the run recorded, not a
    default the results get to override. The fold either raises, when two
    carriers disagree, so a run that cannot say what it evaluated writes nothing
    at all, or yields the union of every carrier, and that union is written back
    so each report reads one complete identity rather than whichever fragment a
    producer happened to record. Leaving a recorded identity in place instead
    let a partial carrier shadow the rest: a result naming only the repository
    published a card calling the revision and the container not recorded, though
    the operator had supplied both.

    The identity rides on the results themselves, for every content type, because
    a PASS can be published without a completed Tier 3 run and so cannot rely on
    the Tier 3 payload as its carrier. A run that recorded no identity anywhere
    has none written, so an absent identity stays absent rather than becoming an
    empty one.
    """
    from skillevaluator.source_identity import (
        EvaluatedSourceConflict,
        merge_evaluated_sources,
        recorded_evaluated_source,
    )

    try:
        identity = merge_evaluated_sources(
            (evaluated_source, recorded_evaluated_source(result.metadata for result in results))
        )
    except EvaluatedSourceConflict as exc:
        # Name the values that disagreed rather than letting a report guess.
        raise click.ClickException(
            f"No report was written because the run records more than one evaluated source ({exc})."
        ) from exc
    if not identity:
        return
    for result in results:
        if isinstance(result.metadata, dict):
            # A fresh dict per result, so mutating one result's identity later
            # cannot rewrite what another result or the caller is holding.
            result.metadata["evaluated_source"] = dict(identity)


def _evaluated_source_from_options(
    repository: str | None,
    revision: str | None,
    container_revision: str | None,
) -> dict[str, str] | None:
    """Build the evaluated-source identity from the orchestration input.

    The identity is supplied rather than inferred, because the tree running the
    evaluator is not the tree being evaluated. A value that is not in its
    canonical shape is rejected here rather than dropped, so a card never says
    ``not recorded`` for a field the operator believed they had supplied.
    """
    from skillevaluator.source_identity import normalized_evaluated_source

    supplied = {
        "repository": repository,
        # One option covers both immutable revision shapes the card accepts,
        # matching its single "Evaluated source revision" line.
        "commit": revision,
        "content_digest": revision,
        "evaluator_container_revision": container_revision,
    }
    identity = normalized_evaluated_source({key: value for key, value in supplied.items() if value}) or {}
    for option, value, accepted, expected in (
        ("--evaluated-source-repository", repository, ("repository",), "a forge name such as owner/repository"),
        (
            "--evaluated-source-revision",
            revision,
            ("commit", "content_digest"),
            "a full Git object id (40 or 64 hex characters) or a digest such as sha256:<64 hex characters>",
        ),
        (
            "--evaluator-container-revision",
            container_revision,
            ("evaluator_container_revision",),
            "an image reference such as ghcr.io/org/image@sha256:<64 hex characters>",
        ),
    ):
        if value and not any(field in identity for field in accepted):
            raise click.BadParameter(f"expected {expected}.", param_hint=option)
    return identity or None


def _validate_skip(_ctx: click.Context, _param: click.Parameter, value: str | None) -> str | None:
    """Reject ``--skip`` values that name no known Tier 1 check."""
    from skillevaluator.tier1.commands import SKIPPABLE_CHECKS, skipped_checks

    if value is None:
        return None
    names = skipped_checks(value)
    if not names or names - SKIPPABLE_CHECKS:
        unknown = ", ".join(sorted(names - SKIPPABLE_CHECKS)) or repr(value)
        raise click.BadParameter(f"unknown check {unknown}; choose from {', '.join(sorted(SKIPPABLE_CHECKS))}")
    return value


def _offer_scanner_install(checks: str | None = None, skip: str | None = None) -> None:
    """Before Tier 1, install the pinned, checksum-verified SkillSpector and Gitleaks when missing."""
    from skillevaluator.tier1.commands import runs_secrets_scan, runs_security_scan
    from skillevaluator.utils.scanner_install import (
        GITLEAKS_VERSION,
        SKILLSPECTOR_VERSION,
        ensure_gitleaks,
        managed_skillspector_wheel,
        prepare_skillspector,
    )
    from skillevaluator.utils.tool_runner import Tools

    steps = []
    wheel = managed_skillspector_wheel()
    if (
        runs_security_scan(checks, skip)
        and Tools.skillspector.resolution_source == "uv tool run"
        and wheel is not None
        and not wheel.is_file()
    ):
        uv = Tools.skillspector.path
        steps.append((f"SkillSpector {SKILLSPECTOR_VERSION}", lambda: prepare_skillspector(uv)))
    path = Tools.gitleaks.path
    if (
        runs_secrets_scan(checks, skip)
        and Tools.gitleaks.resolution_source == "managed"
        and path is not None
        and not Path(path).is_file()
    ):
        steps.append((f"Gitleaks {GITLEAKS_VERSION}", ensure_gitleaks))
    for label, install in steps:
        with console.status(f"Installing {label}…"):
            error = install()
        if error:
            console.print(f"[red]✗ {error[:1].upper()}{error[1:]}[/red]", highlight=False)
        else:
            console.print(f"[dim]✓ {label} installed (checksum-verified)[/dim]", highlight=False)


def _reject_conflicting_case_selection(
    case_ids: tuple[str, ...] | list[str] | None,
    rerun_failed: str | None,
    max_cases: int | None,
) -> None:
    """Reject more than one of --case, --rerun-failed, and --max-cases before a run starts.

    Any of them overrides ``harbor.cases`` and ``harbor.max_cases``, so config is not consulted.
    """
    from skillevaluator.tier3.case_selection import active_case_selection

    try:
        _patterns, _rerun, _limit, conflict = active_case_selection(
            case_ids=case_ids,
            rerun_failed=rerun_failed,
            max_cases=max_cases,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    if conflict:
        raise click.UsageError(conflict)


def _run_agent_eval_or_skip(
    target_path: Path,
    *,
    agents: str | None,
    env_mode: str,
    environment_kwarg: tuple[str, ...] = (),
    skip_baseline: bool,
    n_concurrent: int | None,
    max_agents: int | None,
    max_cases: int | None = None,
    case_ids: tuple[str, ...] | list[str] | None = None,
    rerun_failed: str | None = None,
    n_attempts: int | None = None,
    max_agent_tokens: int | None = None,
    max_judge_calls: int | None = None,
    max_attempts_total: int | None = None,
    max_cost_usd: float | None = None,
    price_file: Path | None = None,
    pass_threshold: float | None = None,
    stop_on_pass: bool | None = None,
    model: str | None = None,
    agent_model: tuple[str, ...] = (),
    grading_mode: str | None = None,
    results_dir: Path | None = None,
    include_skills: tuple[Path, ...] = (),
    copy_repo: bool = False,
    timeout_multiplier: float | None = None,
    harbor_keep_jobs: bool = False,
    agent_runtime_preflight: bool | None = None,
    tolerate_baseline_timeouts: bool | None = None,
    block_on_agent_eval: bool = False,
    validate_source: bool = True,
    repo_context_exclude_paths: tuple[Path, ...] = (),
    evaluated_source: dict[str, str] | None = None,
    progress_reporter=None,
    bundle: BundleTier3 | None = None,
) -> ValidationResult:
    """Run Tier 3 live agent evaluation and fold the result into the combined report.

    Returns an ``AGENT_EVAL`` :class:`ValidationResult` carrying the canonical
    ``metadata["agent_eval"]`` payload on success, or a structured result
    describing why Tier 3 could not run. Tier 3 remains advisory by default,
    and callers can opt into blocking behavior.
    """
    from skillevaluator.publication_identity import publication_target_name

    # Persist the entry name that publication targets record, not a lexical
    # alias that a case- or normalization-insensitive filesystem accepted.
    skill_name = publication_target_name(target_path) or target_path.name
    if validate_source:
        from skillevaluator.evaluation.tier3_report import dataset_required_result
        from skillevaluator.tier3.evals_spec import validate_tier3_source

        source_kind, source_checks = validate_tier3_source(target_path)
        source_errors = [check for check in source_checks if check.status in {"missing", "error"}]
        if source_errors:
            return dataset_required_result(
                target_path / "evals" / "evals.json",
                source_errors,
                blocking=block_on_agent_eval,
                skill_name=skill_name,
                source_kind=source_kind,
            )

    from skillevaluator.evaluation import EvaluationOptions, EvaluationService
    from skillevaluator.evaluation.tier3_report import (
        advisory_skip_result,
        agent_eval_result_from_run,
    )

    options = EvaluationOptions(
        skill_path=target_path,
        agents=agents,
        env_mode=env_mode,
        environment_kwarg=environment_kwarg,
        skip_baseline=skip_baseline,
        n_concurrent=n_concurrent,
        max_agents=max_agents,
        max_cases=max_cases,
        case_ids=list(case_ids) if case_ids else None,
        rerun_failed=rerun_failed,
        n_attempts=n_attempts,
        max_agent_tokens=max_agent_tokens,
        max_judge_calls=max_judge_calls,
        max_attempts_total=max_attempts_total,
        max_cost_usd=max_cost_usd,
        price_file=price_file,
        pass_threshold=pass_threshold,
        stop_on_pass=stop_on_pass,
        model=model,
        agent_model=agent_model,
        grading_mode=grading_mode,
        results_dir=results_dir,
        include_skills=include_skills,
        copy_repo=copy_repo,
        timeout_multiplier=timeout_multiplier,
        harbor_keep_jobs=harbor_keep_jobs,
        agent_runtime_preflight=agent_runtime_preflight,
        tolerate_baseline_timeouts=tolerate_baseline_timeouts,
        evaluated_source=evaluated_source,
        repo_context_exclude_paths=repo_context_exclude_paths,
    )
    if bundle is not None:
        # A bundle runs the live bundle workflow of ``tier3 evaluate-plugin``, not the skill engine.
        return run_bundle_tier3(
            options, bundle, block_on_agent_eval=block_on_agent_eval, progress_reporter=progress_reporter
        )
    try:
        service = EvaluationService()
        if progress_reporter is not None:
            engine_result = service.evaluate(options, progress_reporter=progress_reporter)
        else:
            engine_result = service.evaluate(options)
    except Exception as exc:
        # Preserve a reportable Tier 3 result rather than aborting after the
        # earlier tiers have already completed. The caller's gating metadata
        # decides whether this failure is advisory or blocking.
        return advisory_skip_result(
            f"Tier 3 live evaluation skipped: {exc}",
            skill_name=skill_name,
        )

    if failure := service.failure_reason(engine_result):
        partial = _partial_agent_eval_result(
            target_path,
            engine_result=engine_result,
            failure=failure,
            results_dir=results_dir,
            env_mode=env_mode,
        )
        if partial is not None:
            return partial
        return advisory_skip_result(
            f"Tier 3 live evaluation did not complete: {failure}",
            skill_name=skill_name,
        )

    try:
        result = agent_eval_result_from_run(
            target_path,
            results_dir=results_dir,
            env_mode=env_mode,
            engine_result=engine_result if isinstance(engine_result, dict) else None,
        )
    except Exception as exc:
        return advisory_skip_result(
            f"Tier 3 result normalization failed: {exc}",
            skill_name=skill_name,
        )
    if result is None:
        return advisory_skip_result(
            "Tier 3 live evaluation produced no parseable results.",
            skill_name=skill_name,
        )
    return result


# Per-tier section headings printed by ``validate`` as each tier runs. They give
# the CLI/CI stream the same progressive, labeled structure SkillEvaluator emitted, so
# Tier 1 (and Tier 2) are visibly reported as they execute instead of only
# surfacing in the single combined report rendered at the very end.
_TIER_BANNERS = {
    "tier1": "Tier 1: Security and Static Validation",
    "tier2": "Tier 2: Deduplication",
    "tier3": "Tier 3: Live Agent Evaluation",
}


def _offer_local_runtime_install(raw_agents: str | None) -> None:
    """Before a local-mode run, offer to install each missing agent CLI (pinned, managed root)."""
    import shlex
    import sys

    from skillevaluator.provider_config import ProviderConfigurationError, resolve_llm_provider
    from skillevaluator.tier3.commands import resolve_agents
    from skillevaluator.tier3.harbor.local_runtime import (
        install_local_runtime,
        managed_install_argv,
        managed_runtime_prefix,
        missing_local_runtimes,
    )

    # Without a provider Tier 3 cannot run, so there is nothing to install yet; Tier 3 reports why.
    try:
        agents = resolve_agents(raw_agents, provider=resolve_llm_provider().provider)
    except (ProviderConfigurationError, ValueError):
        return
    for agent in missing_local_runtimes(agents):
        argv = managed_install_argv(agent)
        console.print(f"[yellow]Local mode needs the {agent} CLI, and it is not installed.[/yellow]")
        console.print(f"  [dim]{shlex.join(argv)}[/dim]", highlight=False, soft_wrap=True)
        if not sys.stdin.isatty():
            console.print("  [dim]Run the command above, or use --env-mode docker.[/dim]")
            continue
        if not click.confirm(f"  Install it into {managed_runtime_prefix(agent)}?", default=True):
            continue
        with console.status(f"Installing {agent}…"):
            error = install_local_runtime(agent)
        if error:
            console.print(f"  [red]✗ {error}[/red]", highlight=False)
        else:
            console.print(f"  [green]✓ {agent} installed[/green]")


def _ensure_autopilot_dataset(
    skill_path: Path,
    *,
    quiet: bool = False,
    progress: str = "auto",
    evaluation_params: dict[str, Any] | None = None,
    prepare_environment: Callable[[], None] | None = None,
) -> str | None:
    """Ensure an evaluation source exists, generating one when missing.

    Mirrors the standalone ``evaluate --autopilot`` behavior: reuse an existing
    source unchanged; otherwise generate one case with the configured provider,
    falling back to a deterministic case when no provider key is available.
    Returns a short note describing what happened (for the pipeline view), or
    raises ``click.ClickException`` when generation cannot produce a source.
    """
    from skillevaluator.evaluation import EvaluationService
    from skillevaluator.evaluation.results import DatasetGenerationError
    from skillevaluator.inference.diagnostics import llm_failure_diagnostic, safe_llm_labels
    from skillevaluator.provider_config import ProviderConfigurationError, resolve_llm_provider
    from skillevaluator.tier3.dataset_coverage import starter_guidance
    from skillevaluator.tier3.dataset_progress import dataset_generation_progress
    from skillevaluator.tier3.harbor.adapter import find_evals_file

    def echo(message: str) -> None:
        if not quiet:
            click.echo(message, err=True)

    def eval_source_exists() -> bool:
        return find_evals_file(skill_path) is not None or (skill_path / "evals" / "harbor").exists()

    service = EvaluationService()
    try:
        if eval_source_exists():
            echo("Autopilot: reusing the existing evaluation source unchanged.")
            return "existing evaluation source — autopilot generation not needed"
        try:
            provider = resolve_llm_provider()
        except ProviderConfigurationError:
            no_llm = True
            if evaluation_params is not None and evaluation_params.get("backend") == "nemo-gym":
                from skillevaluator.tier3.workflow import _source_snapshot, nemo_gym_preflight_errors

                params = {**evaluation_params, "skill_path": skill_path}
                with _source_snapshot(skill_path) as source_path:
                    errors = nemo_gym_preflight_errors(source_path, params)
                if errors:
                    raise click.UsageError("; ".join(errors)) from None
            echo("Autopilot: no public provider key is configured; generating one deterministic case.")
        else:
            no_llm = False
            if evaluation_params is not None:
                from skillevaluator.tier3.workflow import (
                    _preflight_environment,
                    _preflight_nemo_gym,
                    _preflight_options,
                    _source_snapshot,
                )

                # Match the direct Tier 3 workflow before spending a generation
                # request. Keep keyless deterministic starters available, and
                # leave existing authored sources untouched above.
                params = {**evaluation_params, "skill_path": skill_path}
                with _source_snapshot(skill_path) as source_path:
                    if params.get("backend") == "nemo-gym":
                        _preflight_nemo_gym(source_path, params)
                    else:
                        environment_kwargs = _preflight_options(source_path, params)
                if params.get("backend") != "nemo-gym":
                    if prepare_environment is not None:
                        prepare_environment()
                    _preflight_environment(params, environment_kwargs=environment_kwargs)
            from skillevaluator.tier3.generate_dataset import skill_md_truncation_notice

            # Read before the fallback below: an unusable budget setting is an error, not a reason for a template case.
            skill_md_notice = skill_md_truncation_notice(skill_path)
            provider_name, model_name = safe_llm_labels(provider.provider, provider.model)
            echo(f"Autopilot: generating one case with {provider_name} / {model_name}.")
            if skill_md_notice is not None:
                echo(f"Autopilot: {skill_md_notice}")

        dataset_note = "auto-generated by autopilot — review evals/"
        generated = False
        with dataset_generation_progress(
            enabled=not quiet and progress != "off", stream=click.get_text_stream("stderr")
        ):
            try:
                if no_llm:
                    service.create_autopilot_dataset(
                        skill_path,
                        use_llm=False,
                        fallback_reason="public LLM provider is not configured",
                    )
                else:
                    service.create_autopilot_dataset(skill_path, use_llm=True)
                generated = True
            except FileExistsError:
                echo("Autopilot: an evaluation source appeared concurrently; reusing it unchanged.")
            except Exception as exc:
                if no_llm:
                    raise
                cause = exc.__cause__ if isinstance(exc, DatasetGenerationError) else None
                diagnostic = llm_failure_diagnostic(cause if isinstance(cause, Exception) else exc)
                echo(f"Warning: Autopilot LLM generation failed.\n  Reason: {diagnostic}")
                echo("  Falling back to one deterministic starter case; review evals/ before using it as a benchmark.")
                dataset_note = f"deterministic starter — LLM generation failed: {diagnostic} Review evals/."
                if not eval_source_exists():
                    service.create_autopilot_dataset(skill_path, use_llm=False, fallback_reason=diagnostic)
                    generated = True
            if not eval_source_exists():
                raise click.ClickException("Autopilot dataset generation did not produce an evaluation source.")
        if generated:
            guidance = starter_guidance(skill_path)
            if guidance is not None:
                echo(strip_terminal_controls(guidance))
        return dataset_note
    except click.ClickException:
        raise
    except ImportError as exc:
        from skillevaluator.tier3.extras import is_missing_tier3_extra

        if is_missing_tier3_extra(exc):
            raise click.ClickException(
                "Tier 3 dependencies are not installed. Install skillevaluator[tier3] and try again."
            ) from exc
        raise click.ClickException(str(exc)) from exc
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


def _print_catalog_divider(index: int, total: int, name: str) -> None:
    """A full-width rule announcing the next per-skill job in a catalog run."""
    from rich.text import Text

    from skillevaluator.reporting.console_ui import FAINT, GREEN, WIDTH, make_view_console

    console_ = make_view_console()
    width = max(60, min(WIDTH, console_.width))
    label = Text.assemble(
        ("━━ ", FAINT),
        (f"skill {index}/{total}", f"bold {GREEN}"),
        (" · ", FAINT),
        (strip_terminal_controls(name), "bold"),
        (" ", ""),
    )
    fill = max(0, width - label.cell_len)
    console_.print()
    console_.print(label + Text("━" * fill, style=FAINT))
    console_.print()


def _print_catalog_summary(total: int, failures: list[tuple[str, str]], reports_root: Path) -> None:
    """The catalog scoreboard: per-skill verdict counts and where reports live."""
    from rich import box
    from rich.console import Group
    from rich.panel import Panel
    from rich.text import Text

    from skillevaluator.reporting.console_ui import (
        GREEN,
        MUTED,
        RED,
        TEXT,
        WIDTH,
        make_view_console,
    )

    console_ = make_view_console()
    width = max(60, min(WIDTH, console_.width))
    passed = total - len(failures)
    if failures:
        headline = Text.assemble(
            (f" ✗ {len(failures)} FAILED ", f"bold #1C0605 on {RED}"),
            ("  ", ""),
            (f"{passed}/{total} skills passed", f"bold {TEXT}"),
        )
        lines: list = [headline, Text()]
        for name, reason in failures[:10]:
            # Strip before padding and truncating, so controls neither print nor count toward the widths.
            name_text = f"{strip_terminal_controls(name):<28}"
            lines.append(
                Text.assemble(("  ✗ ", f"bold {RED}"), (name_text, TEXT), (strip_terminal_controls(reason)[:56], MUTED))
            )
        if len(failures) > 10:
            lines.append(Text(f"  … {len(failures) - 10} more — see per-skill reports", style=MUTED))
        body = Group(*lines)
        border = RED
    else:
        body = Text.assemble(
            (" ✓ PASS ", f"bold #101403 on {GREEN}"),
            ("  ", ""),
            (f"all {total} skills passed", f"bold {TEXT}"),
        )
        border = GREEN
    console_.print()
    console_.print(
        Panel(
            body,
            box=box.ROUNDED,
            border_style=border,
            width=width,
            padding=(0, 2),
            title="[bold]Catalog Result[/bold]",
            title_align="left",
        )
    )
    reports = f"{strip_terminal_controls(str(reports_root))}/<skill>/"
    console_.print(Text.assemble(("      reports     ", MUTED), (reports, MUTED)))


CATALOG_SUMMARY_FILENAME = "catalog-summary.json"


def _catalog_results_dir(ctx: click.Context, skill_dir: Path, catalog_root: Path) -> Path | None:
    """Preserve catalog-relative parents under an external Tier 3 results root."""
    import os

    from skillevaluator.tier3.results_location import ENV_RESULTS_DIR

    configured = ctx.params.get("results_dir")
    if configured is None:
        configured = os.environ.get(ENV_RESULTS_DIR)
    if not configured:
        return None
    return Path(configured).expanduser() / skill_dir.relative_to(catalog_root).parent


def _catalog_child_argv_from_ctx(
    ctx: click.Context, skill_dir: Path, output_dir: Path, *, catalog_root: Path | None = None
) -> list[str]:
    """Rebuild ``validate`` argv from the active Click context (pytest-safe)."""
    params = ctx.params
    argv: list[str] = ["validate", str(skill_dir), "--type", "skill"]

    if params.get("verbose"):
        argv.append("--verbose")
    if params.get("full"):
        argv.append("--full")
    if params.get("tiers"):
        argv.extend(["--tiers", str(params["tiers"])])
    if params.get("checks"):
        argv.extend(["--checks", str(params["checks"])])
    if params.get("skip"):
        argv.extend(["--skip", str(params["skip"])])
    if params.get("previous_version"):
        argv.extend(["--previous-version", str(params["previous_version"])])
    if params.get("harness"):
        argv.extend(["--harness", str(params["harness"])])
    if params.get("harness_profiles"):
        argv.extend(["--harness-profiles", str(params["harness_profiles"])])
    if params.get("fail_fast"):
        argv.append("--fail-fast")
    if params.get("continue_on_failure"):
        argv.append("-c")
    if params.get("llm"):
        argv.append("--llm")
    else:
        argv.append("--no-llm")
    if params.get("llm_verify"):
        argv.append("--llm-verify")
    if params.get("skillspector_baseline"):
        argv.extend(["--skillspector-baseline", str(params["skillspector_baseline"])])
    if params.get("hook_waivers"):
        argv.extend(["--hook-waivers", str(Path(params["hook_waivers"]).absolute())])
    if not params.get("dedup", True):
        argv.append("--no-dedup")
    block_on_dedup = params.get("block_on_dedup")
    if block_on_dedup is True:
        argv.append("--block-on-dedup")
    elif block_on_dedup is False:
        argv.append("--no-block-on-dedup")
    min_score = params.get("min_score", QUALITY_DEFAULT_MIN_SCORE)
    if min_score != QUALITY_DEFAULT_MIN_SCORE:
        argv.extend(["--min-score", str(min_score)])
    if params.get("quality_config"):
        argv.extend(["--quality-config", str(Path(params["quality_config"]).resolve())])
    if params.get("pii_waivers"):
        # Not resolved: a waiver file's entries are relative to the directory the file (or the
        # symlink to it) is in, so a child must see the same path the parent was given.
        argv.extend(["--pii-waivers", str(Path(params["pii_waivers"]).absolute())])
    if params.get("external"):
        argv.append("--external")
    if params.get("policy_path"):
        argv.extend(["--policy", str(params["policy_path"])])
    if params.get("profile"):
        argv.extend(["--profile", str(params["profile"])])
    if params.get("agent_eval") is True:
        argv.append("--tier3")
    elif params.get("agent_eval") is False:
        argv.append("--no-tier3")
    block_on_agent_eval = params.get("block_on_agent_eval")
    if block_on_agent_eval is True:
        argv.append("--block-on-agent-eval")
    elif block_on_agent_eval is False:
        argv.append("--no-block-on-agent-eval")
    if params.get("autopilot") is True:
        argv.append("--autopilot")
    elif params.get("autopilot") is False:
        argv.append("--no-autopilot")
    agents = params.get("agents")
    if agents:
        argv.extend(["--agents", str(agents)])
    env_mode = params.get("env_mode", "docker")
    if env_mode != "docker":
        argv.extend(["--env-mode", str(env_mode)])
    for environment_kwarg in params.get("environment_kwarg") or ():
        argv.extend(["--environment-kwarg", str(environment_kwarg)])
    if params.get("skip_baseline"):
        argv.append("--skip-baseline")
    if params.get("n_concurrent") is not None:
        argv.extend(["--n-concurrent", str(params["n_concurrent"])])
    if params.get("max_agents") is not None:
        argv.extend(["--max-agents", str(params["max_agents"])])
    if params.get("max_cases") is not None:
        argv.extend(["--max-cases", str(params["max_cases"])])
    for case_id in params.get("case_ids") or ():
        argv.extend(["--case", str(case_id)])
    if params.get("rerun_failed"):
        argv.extend(["--rerun-failed", str(params["rerun_failed"])])
    if params.get("n_attempts") is not None:
        argv.extend(["--n-attempts", str(params["n_attempts"])])
    if params.get("max_agent_tokens") is not None:
        argv.extend(["--max-agent-tokens", str(params["max_agent_tokens"])])
    if params.get("max_judge_calls") is not None:
        argv.extend(["--max-judge-calls", str(params["max_judge_calls"])])
    if params.get("max_attempts_total") is not None:
        argv.extend(["--max-attempts-total", str(params["max_attempts_total"])])
    if params.get("max_cost_usd") is not None:
        argv.extend(["--max-cost-usd", str(params["max_cost_usd"])])
    if params.get("price_file") is not None:
        argv.extend(["--price-file", str(Path(params["price_file"]).resolve())])
    if params.get("pass_threshold") is not None:
        argv.extend(["--pass-threshold", str(params["pass_threshold"])])
    stop_on_pass = params.get("stop_on_pass")
    if stop_on_pass is True:
        argv.append("--stop-on-pass")
    elif stop_on_pass is False:
        argv.append("--no-stop-on-pass")
    if params.get("model"):
        argv.extend(["--model", str(params["model"])])
    for override in params.get("agent_model") or ():
        argv.extend(["--agent-model", str(override)])
    if params.get("grading_mode"):
        argv.extend(["--grading-mode", str(params["grading_mode"])])
    results_dir = _catalog_results_dir(ctx, skill_dir, catalog_root) if catalog_root else params.get("results_dir")
    if results_dir is not None:
        argv.extend(["--results-dir", str(results_dir)])
    for skill in params.get("include_skills") or ():
        argv.extend(["--include-skills", str(skill)])
    if params.get("copy_repo"):
        argv.append("--copy-repo")
    if params.get("timeout_multiplier") is not None:
        argv.extend(["--timeout-multiplier", str(params["timeout_multiplier"])])
    if params.get("harbor_keep_jobs"):
        argv.append("--harbor-keep-jobs")
    agent_runtime_preflight = params.get("agent_runtime_preflight")
    if agent_runtime_preflight is True:
        argv.append("--agent-runtime-preflight")
    elif agent_runtime_preflight is False:
        argv.append("--no-agent-runtime-preflight")
    tolerate_baseline_timeouts = params.get("tolerate_baseline_timeouts")
    if tolerate_baseline_timeouts is True:
        argv.append("--tolerate-baseline-timeouts")
    elif tolerate_baseline_timeouts is False:
        argv.append("--no-tolerate-baseline-timeouts")
    # Every child renders its own BENCHMARK.md, so the identity has to reach
    # each one: dropping it here would publish a catalog of cards that all say
    # the evaluated source was never recorded.
    if params.get("evaluated_source_repository"):
        argv.extend(["--evaluated-source-repository", str(params["evaluated_source_repository"])])
    if params.get("evaluated_source_revision"):
        argv.extend(["--evaluated-source-revision", str(params["evaluated_source_revision"])])
    if params.get("evaluator_container_revision"):
        argv.extend(["--evaluator-container-revision", str(params["evaluator_container_revision"])])
    if _report_formats_explicit():
        for fmt in params.get("report_formats") or ():
            argv.extend(["-r", fmt])
    if catalog_root is not None:
        argv.extend(["--catalog-root", str(catalog_root)])
    argv.extend(["-o", str(output_dir)])
    return argv


class _ValidationGateFailure(click.ClickException):
    """Validation completed and reported its results, but the required checks did not pass."""


def _run_catalog_skill_worker(job: dict[str, Any]) -> tuple[str, str | None, bool, str | None, list[dict]]:
    """Run one catalog skill validation in a child process.

    The child's output is captured, so its GitHub annotations are collected and
    returned for the parent to print as one stream for the whole catalog.
    """
    import os

    from click.testing import CliRunner

    workdir = job.get("cwd")
    if workdir:
        os.chdir(workdir)

    skill_name = str(job["skill_name"])
    raw_workspace_root = job.get("workspace_root")
    workspace_root = Path(raw_workspace_root) if isinstance(raw_workspace_root, str) and raw_workspace_root else None
    with collect_annotations(workspace_root=workspace_root) as annotations:
        result = CliRunner().invoke(cli, job["argv"], standalone_mode=False)
    json_report_name = _consume_validate_json_report()
    if result.exit_code == 0:
        return skill_name, None, False, json_report_name, annotations
    exc = result.exception
    if isinstance(exc, click.ClickException):
        reason = exc.format_message()
    elif exc is None or isinstance(exc, SystemExit):
        reason = "validation failed"
    else:
        reason = f"unexpected error: {exc}"
    execution_failed = not isinstance(exc, _ValidationGateFailure)
    return skill_name, reason, execution_failed, json_report_name, annotations


def _catalog_skill_entry(
    skill_name: str,
    skill_report_dir: Path,
    *,
    passed: bool,
    reason: str,
    json_report_name: str | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "name": skill_name,
        "passed": passed,
        "report_dir": skill_name,
    }
    if not passed:
        entry["reason"] = reason

    if json_report_name:
        json_report = skill_report_dir / json_report_name
    else:
        return entry

    if not json_report.is_file():
        return entry

    entry["json_report"] = json_report.name
    entry["report_scope"] = "single_skill"
    try:
        payload = json.loads(json_report.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return entry
    if not isinstance(payload, dict):
        return entry

    for key in ("overall_passed", "overall_status", "incomplete_scans", "severity_counts"):
        if key in payload:
            entry[key] = payload[key]
    entry["report_verdict"] = {key: payload[key] for key in ("overall_passed", "overall_status") if key in payload}
    return entry


def _catalog_entry_with_metadata_id_conflicts(
    skill: dict[str, object], conflicts: list[dict[str, object]]
) -> dict[str, object]:
    """Project catalog findings onto a member, retaining its independent report verdict.

    The findings themselves are listed under ``catalog_findings`` so the
    verdict and the severity bump above can be traced back to what caused
    them: a catalog validates each skill on its own, so these findings exist
    nowhere else in that skill's output.
    """
    entry = dict(skill)
    recorded: list[dict[str, object]] = []
    for conflict in conflicts:
        members = conflict.get("skills")
        if not isinstance(members, list) or entry.get("name") not in members:
            continue
        names = [str(member) for member in members]
        others = ", ".join(name for name in names if name != entry.get("name"))
        recorded.append(
            {
                "category": "SCHEMA",
                "check_name": "metadata_id_duplicate",
                "severity": conflict.get("severity"),
                "blocking": bool(conflict.get("blocking")),
                "message": f"metadata.id '{conflict.get('metadata_id')}' is also declared by {others}",
            }
        )
        severity = conflict.get("severity")
        if severity in ("critical", "high", "medium", "low"):
            raw_counts = entry.get("severity_counts")
            counts = dict(raw_counts) if isinstance(raw_counts, dict) else {}
            previous = counts.get(severity, 0)
            counts[severity] = (previous if isinstance(previous, int) else 0) + 1
            entry["severity_counts"] = counts
        if conflict.get("blocking"):
            entry["passed"] = False
            entry["overall_passed"] = False
            entry["overall_status"] = "failed"
    if recorded:
        entry["catalog_findings"] = recorded
    return entry


def _write_catalog_summary(
    output_dir: Path,
    skills: list[dict[str, object]],
    *,
    metadata_id_conflicts: list[dict[str, object]] | None = None,
) -> Path:
    """Write catalog-context verdicts and counts; linked leaf reports retain single-skill scope."""
    from skillevaluator.reporting.base import _write_report_atomically

    skills = [_catalog_entry_with_metadata_id_conflicts(skill, metadata_id_conflicts or []) for skill in skills]
    total = len(skills)
    passed = sum(1 for skill in skills if skill.get("passed"))
    failed = total - passed
    severity_totals = {
        "critical": 0,
        "high": 0,
        "medium": 0,
        "low": 0,
    }
    for skill in skills:
        counts = skill.get("severity_counts")
        if not isinstance(counts, dict):
            continue
        for key in severity_totals:
            value = counts.get(key)
            if isinstance(value, int):
                severity_totals[key] += value

    summary: dict[str, object] = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "overall_passed": failed == 0,
        "reports_root": output_dir.name,
        "summary_path": CATALOG_SUMMARY_FILENAME,
        "severity_totals": severity_totals,
        "skills": skills,
        "metadata_id_conflicts": metadata_id_conflicts or [],
        "generated_at": datetime.now(tz=UTC).isoformat(),
    }
    output_path = output_dir / CATALOG_SUMMARY_FILENAME
    payload = json.dumps(summary, indent=2, default=str, allow_nan=False).encode("utf-8")
    _write_report_atomically(output_path, payload)
    return output_path


def _catalog_metadata_id_conflicts(
    policy: ValidationPolicy | None,
    skill_dirs: list[Path],
    catalog_root: Path,
    discovery_problems: dict[Path, str],
    *,
    schema_enabled: bool = True,
) -> tuple[list[dict[str, object]], list[tuple[str, str]]]:
    """Find ``metadata.id`` values shared by catalog skills.

    Catalog runs validate each skill on its own, so uniqueness across the
    catalog is checked here. Returns the conflicts for the catalog summary and,
    when the policy makes a duplicate blocking, one failure per affected skill.

    This is part of the schema check, so it runs only when that check is
    selected: ``--checks`` and ``--skip`` run exactly the checks they name.
    """
    from skillevaluator.validators.policy import default_policy

    if not schema_enabled:
        return [], []
    from skillevaluator.validators.schema import (
        declared_metadata_id,
        duplicate_metadata_ids,
        metadata_id_duplicate_severity,
    )

    policy = policy or default_policy()
    declared: dict[str, list[Path]] = {}
    for skill_dir in skill_dirs:
        if skill_dir in discovery_problems:
            continue
        metadata_id = declared_metadata_id(skill_dir)
        if metadata_id is not None:
            declared.setdefault(metadata_id, []).append(skill_dir)
    duplicates = duplicate_metadata_ids(declared, catalog_root)
    if not duplicates:
        return [], []
    severity = metadata_id_duplicate_severity(policy)
    blocking = severity.is_error()
    conflicts: list[dict[str, object]] = [
        {"metadata_id": value, "skills": skills, "severity": severity.value, "blocking": blocking}
        for value, skills in duplicates.items()
    ]
    failures: list[tuple[str, str]] = []
    if blocking:
        for value, skills in duplicates.items():
            for skill in skills:
                others = ", ".join(other for other in skills if other != skill)
                failures.append((skill, f"metadata.id '{value}' is also declared by {others}"))
    return conflicts, failures


def _print_metadata_id_conflicts(conflicts: list[dict[str, object]]) -> None:
    """Show advisory (non-blocking) catalog ID conflicts under the scoreboard."""
    from rich.text import Text

    from skillevaluator.reporting.console_ui import MUTED, make_view_console

    console_ = make_view_console()
    for conflict in conflicts:
        skills = conflict.get("skills")
        if conflict.get("blocking") or not isinstance(skills, list):
            continue
        line = f"metadata.id '{conflict['metadata_id']}' is declared by {', '.join(map(str, skills))} (advisory)"
        console_.print(Text.assemble(("      warning     ", MUTED), (strip_terminal_controls(line), MUTED)))


def _record_metadata_id_failures(
    failures: list[tuple[str, str]], id_failures: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Add blocking ID conflicts to *failures*, keeping a skill's own failure reason first."""
    failed = {name for name, _reason in failures}
    return [*failures, *((name, reason) for name, reason in id_failures if name not in failed)]


def _print_catalog_github_annotations(
    ctx: click.Context,
    *,
    catalog_root: Path,
    workspace_root: Path | None = None,
    skill_dirs: list[Path],
    skill_annotations: dict[str, list[dict]],
    failures: list[tuple[str, str]],
    execution_failures: set[str],
    id_conflicts: list[dict[str, object]],
    id_failures: list[tuple[str, str]],
    discovery_problems: dict[Path, str],
) -> None:
    """Print the catalog's one GitHub annotation stream from its final outcomes.

    Skills render before the catalog checks ``metadata.id`` uniqueness, so the
    per-skill counts would miss those failures. The summary is counted from the
    catalog's failures instead, and catalog-level findings join the same capped
    stream with a file on the affected skill's manifest. A discovery failure
    points at the directory itself, without probing it: a linked directory is
    tracked as the link, and Git has no files beneath it.
    """
    report_formats = ctx.params.get("report_formats") or ()
    if "github" not in report_formats:
        return
    from skillevaluator.constants import SKILL_MANIFEST_VARIANTS

    resolved_workspace_root = workspace_root or _report_roots(catalog_root)["repository_root"]
    names = {skill_dir.relative_to(catalog_root).as_posix(): skill_dir for skill_dir in skill_dirs}

    def manifest(name: str) -> Path | None:
        skill_dir = names.get(name)
        if skill_dir is None:
            return None
        for variant in SKILL_MANIFEST_VARIANTS:
            if (skill_dir / variant).is_file():
                return skill_dir / variant
        return skill_dir

    def annotation(
        name: str,
        *,
        check: str,
        message: str,
        severity: str,
        blocking: bool,
        file_path: Path | None = None,
        follow_links: bool = True,
    ) -> dict:
        return catalog_annotation(
            check=check,
            message=message,
            severity=severity,
            blocking=blocking,
            file_path=file_path or manifest(name),
            workspace_root=resolved_workspace_root,
            scan_root=catalog_root,
            follow_links=follow_links,
        )

    extra: list[dict] = []
    for skill_dir, reason in discovery_problems.items():
        name = skill_dir.relative_to(catalog_root).as_posix()
        # The link itself, never its target, even when the target is inside the repository.
        extra.append(
            annotation(
                name,
                check="discovery",
                message=f"{name}: {reason}",
                severity="high",
                blocking=True,
                file_path=Path(name),
                follow_links=False,
            )
        )
    for conflict in id_conflicts:
        members = conflict.get("skills")
        if not isinstance(members, list):
            continue
        for member in map(str, members):
            others = ", ".join(str(other) for other in members if str(other) != member)
            extra.append(
                annotation(
                    member,
                    check="metadata_id_duplicate",
                    message=f"{member}: metadata.id '{conflict.get('metadata_id')}' is also declared by {others}",
                    severity=str(conflict.get("severity") or ""),
                    blocking=bool(conflict.get("blocking")),
                )
            )
    catalog_level = {name for name, _reason in id_failures} | {
        path.relative_to(catalog_root).as_posix() for path in discovery_problems
    }
    for name, reason in failures:
        if name not in execution_failures:
            if name in catalog_level:
                continue
            entries = skill_annotations.get(name, [])
            if any(item["level"] == "error" for entry in entries for item in entry["annotations"]):
                continue
            # A member that only had incomplete checks keeps its warnings.
            failed_count = sum(entry["counts"][2] for entry in entries)
            if not failed_count and sum(entry["counts"][3] for entry in entries):
                continue
        extra.append(
            annotation(
                name,
                check="catalog_failure",
                message=f"{name}: {reason or 'validation failed'}",
                severity="high",
                blocking=True,
            )
        )
    print_collected_annotations(
        {name: skill_annotations.get(name, []) for name in names},
        failed={name for name, _reason in failures},
        catalog_failed=catalog_level | execution_failures,
        catalog_annotations=extra,
        report_formats=report_formats,
    )


def _validate_catalog(
    ctx: click.Context,
    *,
    resolved_target: Path,
    skill_dirs: list[Path],
    output_dir: Path,
    workers: int = 1,
    discovery_problems: dict[Path, str] | None = None,
    policy: ValidationPolicy | None = None,
) -> None:
    """Run the full validate pipeline once per skill in the catalog.

    Each skill is an independent job with its own pipeline view, reports
    (under ``<output_dir>/<skill>/``), and verdict; the catalog exits nonzero
    when any skill failed. With ``workers`` above 1, skills validate in
    parallel child processes and the per-skill pipeline view is skipped.
    """
    if ctx.params.get("previous_version"):
        raise click.ClickException(
            "--previous-version applies to one skill and cannot be reused for a catalog; "
            "validate each skill separately with its own previous version"
        )

    discovery_problems = discovery_problems or {}
    catalog_workspace_root = _report_roots(resolved_target)["repository_root"]
    if workers > 1:
        _validate_catalog_parallel(
            ctx,
            skill_dirs=skill_dirs,
            catalog_root=resolved_target,
            workspace_root=catalog_workspace_root,
            output_dir=output_dir,
            workers=workers,
            discovery_problems=discovery_problems,
            policy=policy,
        )
        return

    failures = [(path.relative_to(resolved_target).as_posix(), reason) for path, reason in discovery_problems.items()]
    execution_failures: set[str] = set()
    meta_key = "skillevaluator_catalog_report_root"
    previous_catalog_root = ctx.meta.get(meta_key)
    ctx.meta[meta_key] = output_dir
    skill_reports: dict[str, str | None] = {}
    github_annotations: dict[str, list[dict]] = {}
    try:
        for index, skill_dir in enumerate(skill_dirs, start=1):
            skill_name = skill_dir.relative_to(resolved_target).as_posix()
            _print_catalog_divider(index, len(skill_dirs), skill_name)
            if skill_dir in discovery_problems:
                continue
            skill_output = output_dir / skill_name
            overrides = {
                **ctx.params,
                "target_path": skill_dir,
                "content_type": "skill",
                "output_dir": skill_output,
                "results_dir": _catalog_results_dir(ctx, skill_dir, resolved_target),
                "catalog_root": resolved_target,
            }
            try:
                with collect_annotations(workspace_root=catalog_workspace_root) as skill_annotations:
                    try:
                        ctx.invoke(validate, **overrides)
                    finally:
                        github_annotations[skill_name] = skill_annotations
            except click.ClickException as exc:
                failures.append((skill_name, exc.format_message()))
                if not isinstance(exc, _ValidationGateFailure):
                    execution_failures.add(skill_name)
            except Exception as exc:  # unexpected: keep the catalog running, report it on the scoreboard
                failures.append((skill_name, f"unexpected error: {exc}"))
                execution_failures.add(skill_name)
            skill_reports[skill_name] = _consume_validate_json_report()
    finally:
        if previous_catalog_root is None:
            ctx.meta.pop(meta_key, None)
        else:
            ctx.meta[meta_key] = previous_catalog_root
    id_conflicts, id_failures = _catalog_metadata_id_conflicts(
        policy,
        skill_dirs,
        resolved_target,
        discovery_problems,
        schema_enabled=runs_schema_check(ctx.params.get("checks"), ctx.params.get("skip")),
    )
    failures = _record_metadata_id_failures(failures, id_failures)
    failure_map = dict(failures)
    skill_entries = [
        _catalog_skill_entry(
            skill_name,
            output_dir / skill_name,
            passed=skill_name not in failure_map,
            reason=failure_map.get(skill_name, ""),
            json_report_name=skill_reports.get(skill_name),
        )
        for skill_name in (skill_dir.relative_to(resolved_target).as_posix() for skill_dir in skill_dirs)
    ]
    _write_catalog_summary(output_dir, skill_entries, metadata_id_conflicts=id_conflicts)
    _print_catalog_github_annotations(
        ctx,
        catalog_root=resolved_target,
        workspace_root=catalog_workspace_root,
        skill_dirs=skill_dirs,
        skill_annotations=github_annotations,
        failures=failures,
        execution_failures=execution_failures,
        id_conflicts=id_conflicts,
        id_failures=id_failures,
        discovery_problems=discovery_problems,
    )
    _print_catalog_summary(len(skill_dirs), failures, output_dir)
    _print_metadata_id_conflicts(id_conflicts)
    if failures:
        raise click.ClickException(
            f"{len(failures)}/{len(skill_dirs)} skills failed validation: "
            + ", ".join(strip_terminal_controls(name) for name, _reason in failures)
        )


def _validate_catalog_parallel(
    ctx: click.Context,
    *,
    skill_dirs: list[Path],
    catalog_root: Path,
    workspace_root: Path | None = None,
    output_dir: Path,
    workers: int,
    discovery_problems: dict[Path, str] | None = None,
    policy: ValidationPolicy | None = None,
) -> None:
    """Validate catalog skills concurrently in isolated child processes."""
    from skillevaluator.reporting.console_ui import make_view_console

    discovery_problems = discovery_problems or {}
    if not skill_dirs:
        _write_catalog_summary(output_dir, [])
        _print_catalog_summary(0, [], output_dir)
        return

    catalog_workspace_root = workspace_root or _report_roots(catalog_root)["repository_root"]
    workdir = str(Path.cwd())
    make_view_console().print(
        f"[dim]Validating {len(skill_dirs)} skills with {workers} worker"
        f"{'s' if workers != 1 else ''} (parallel catalog mode; per-skill pipeline view disabled)[/dim]"
    )

    jobs = [
        {
            "skill_name": skill_name,
            "argv": _catalog_child_argv_from_ctx(ctx, skill_dir, output_dir / skill_name, catalog_root=catalog_root),
            "cwd": workdir,
            "output_dir": str(output_dir / skill_name),
            "workspace_root": str(catalog_workspace_root),
        }
        for skill_dir in skill_dirs
        if skill_dir not in discovery_problems
        for skill_name in [skill_dir.relative_to(catalog_root).as_posix()]
    ]
    failures = [(path.relative_to(catalog_root).as_posix(), reason) for path, reason in discovery_problems.items()]
    execution_failures: set[str] = set()
    worker_reports: dict[str, str | None] = {}
    worker_annotations: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for job in jobs:
            try:
                futures[executor.submit(_run_catalog_skill_worker, job)] = job["skill_name"]
            except Exception as exc:
                detail = redact_printable_text(str(exc), max_len=1024, max_input_chars=16_384)
                failures.append((job["skill_name"], f"worker could not start ({type(exc).__name__}: {detail})"))
                execution_failures.add(job["skill_name"])
        for future in as_completed(futures):
            try:
                skill_name, reason, execution_failed, json_report_name, annotations = future.result()
            except Exception as exc:
                skill_name = futures[future]
                detail = redact_printable_text(str(exc), max_len=1024, max_input_chars=16_384)
                failures.append((skill_name, f"worker returned no result ({type(exc).__name__}: {detail})"))
                execution_failures.add(skill_name)
                continue
            worker_reports[skill_name] = json_report_name
            worker_annotations[skill_name] = annotations
            if reason is not None:
                failures.append((skill_name, reason))
            if execution_failed:
                execution_failures.add(skill_name)

    id_conflicts, id_failures = _catalog_metadata_id_conflicts(
        policy,
        skill_dirs,
        catalog_root,
        discovery_problems,
        schema_enabled=runs_schema_check(ctx.params.get("checks"), ctx.params.get("skip")),
    )
    failures = _record_metadata_id_failures(failures, id_failures)
    failures.sort(key=lambda item: item[0])
    failure_map = dict(failures)
    skill_entries = [
        _catalog_skill_entry(
            skill_name,
            output_dir / skill_name,
            passed=skill_name not in failure_map,
            reason=failure_map.get(skill_name, ""),
            json_report_name=worker_reports.get(skill_name),
        )
        for skill_name in (skill_dir.relative_to(catalog_root).as_posix() for skill_dir in skill_dirs)
    ]
    _write_catalog_summary(output_dir, skill_entries, metadata_id_conflicts=id_conflicts)
    _print_catalog_github_annotations(
        ctx,
        catalog_root=catalog_root,
        workspace_root=catalog_workspace_root,
        skill_dirs=skill_dirs,
        skill_annotations=worker_annotations,
        failures=failures,
        execution_failures=execution_failures,
        id_conflicts=id_conflicts,
        id_failures=id_failures,
        discovery_problems=discovery_problems,
    )
    _print_catalog_summary(len(skill_dirs), failures, output_dir)
    _print_metadata_id_conflicts(id_conflicts)
    if failures:
        raise click.ClickException(
            f"{len(failures)}/{len(skill_dirs)} skills failed validation: "
            + ", ".join(strip_terminal_controls(name) for name, _reason in failures)
        )


def _rerun_hint(target_path: Path, agent_eval: bool) -> str:
    """Reconstruct the user's actual command for the FAIL panel's rerun line.

    A bare ``skillevaluator validate <path>`` would drop the flags that shaped
    the failing run (--min-score, --profile, --checks, ...), so following it
    could silently "pass" the failure away. Falls back to the bare form when
    the process was not launched as the CLI (tests, API embedding).
    """
    import shlex
    import sys

    executable = Path(sys.argv[0] or "").name
    if executable.startswith("skillevaluator") and len(sys.argv) > 1:
        return shlex.join([executable, *sys.argv[1:]])
    return f"skillevaluator validate {target_path}" + (" --tier3" if agent_eval else "")


def _finish_pipeline_view(
    view: ValidateView,
    *,
    tier_gate_results: list[ValidationResult],
    tier3_result: ValidationResult | None,
    gate_failed: bool,
    output_dir: Path,
    basename: str,
    report_formats: tuple[str, ...],
    target_path: Path,
    agent_eval: bool,
    presentation_context: FinalRenderContext | None = None,
) -> None:
    """Render the quiet-mode verdict panel and report footer."""
    from skillevaluator.reporting.base import passes_required_gate
    from skillevaluator.reporting.console_ui import MUTED, Verdict, _is_skipped, first_fix
    from skillevaluator.reporting.harbor_viewer import harbor_job_links
    from skillevaluator.reporting.presentation import build_final_render_context
    from skillevaluator.reporting.run_status import Status

    context = presentation_context or build_final_render_context(
        [
            *tier_gate_results,
            *([tier3_result] if tier3_result is not None and tier3_result not in tier_gate_results else []),
        ]
    )
    details = tuple(f"Tier {number}: {tier.summary}" for number, tier in context.tiers.items() if tier.displayed)
    if context.tiers[3].status != Status.NOT_RUN:
        details += (context.coverage.text, *context.coverage.details)
    details += (f"Publication eligibility: {context.publication_label}",)

    ext = _FILE_REPORT_EXTENSIONS
    links: list[tuple[str, str]] = [
        ("report" if fmt == "html" else fmt, str(output_dir / f"{basename}{ext[fmt]}"))
        for fmt in report_formats
        if fmt in ext
    ]
    payload = ((tier3_result.metadata or {}).get("agent_eval") or {}) if tier3_result is not None else {}
    summary = payload.get("summary") or payload
    for job in harbor_job_links(payload):
        for key, label in (("url", "Results"), ("analysis_url", "Analysis")):
            if job.get(key):
                links.append((f"{job['name']} {label}", job[key]))

    if not gate_failed:
        advisory_failed = any(block.status == "fail" and block.number in {2, 3} for block in view.blocks)
        if advisory_failed:
            details += ("advisory tier reported findings (see report)",)
        if any(block.status == "incomplete" and block.number in {2, 3} for block in view.blocks):
            details += ("advisory tier did not complete (see report)",)
        lift = summary.get("overall_lift")
        if agent_eval and isinstance(lift, int | float) and not isinstance(lift, bool) and math.isfinite(lift):
            details += (reword(f"skill lift {lift:+.2f}"),)
        view.finish(Verdict(passed=True, headline=context.command_label, details=details), links)
        return

    # The same rule as the gate: a Tier 3 run stored as passed fails it on a FAIL,
    # NEUTRAL or inconclusive verdict, or when its budget stopped it, and so does one
    # recorded as skipped.
    failed = [result for result in tier_gate_results if not passes_required_gate(result)]
    if len(failed) == 1:
        only = failed[0]
        tier_no = (only.metadata.get("gating") or {}).get("tier")
        from skillevaluator.reporting.console_ui import _scanner_setup_issue

        state = "failed"
        if _is_skipped(only):
            state = "didn't run"
        elif context.result_statuses[id(only)] == "incomplete":
            state = "didn't run" if _scanner_setup_issue(only) else "was incomplete"
        headline = f"{only.validator_name or 'validation'} {state}" + (
            f" in Tier {tier_no}" if tier_no is not None else ""
        )
    else:
        by_tier: dict[object, list] = {}
        for result in failed:
            by_tier.setdefault((result.metadata.get("gating") or {}).get("tier"), []).append(result)
        parts = []
        for tier_no, results in by_tier.items():
            broken = sum(1 for r in results if context.result_statuses[id(r)] != "incomplete")
            counts = [
                f"{broken} failed" if broken else "",
                f"{len(results) - broken} incomplete" if broken < len(results) else "",
            ]
            parts.append((f"Tier {tier_no}: " if tier_no is not None else "") + ", ".join(c for c in counts if c))
        headline = " · ".join(parts) or "validation failed"
    rerun = _rerun_hint(target_path, agent_eval)
    fix = [("see what to fix above, then rerun", MUTED)] if failed else first_fix(tier_gate_results)
    view.finish(
        Verdict(
            passed=False,
            headline=f"{context.command_label}: {headline}",
            fix=fix,
            rerun=rerun,
            incomplete=context.command_status == Status.INCOMPLETE,
            details=details,
        ),
        links,
    )


def _print_tier_banner(title: str) -> None:
    """Print a labeled per-tier section banner (parity with SkillEvaluator)."""
    click.echo(f"\n{title}")
    click.echo("-" * 50)


def _print_run_banner(target_path: Path, content_type: str, profile: str | None) -> None:
    """Print the pre-run header (target + detected type + active profile).

    Restores parity with SkillEvaluator's ``_print_validation_banner``: before any
    tier runs, surface what is being validated, the resolved content type, and
    the active validation profile so CI logs and terminal sessions identify the
    run up front instead of opening straight on the Tier 1 section.
    """
    console.print(f"\n[bold]SkillEvaluator {content_type.title()} Validation[/bold]")
    console.print(f"Target: {escape_markup(str(target_path))}")
    console.print(f"Type: {content_type}")
    if profile:
        profile_color = "cyan"
        console.print(f"Profile: [{profile_color}]{escape_markup(str(profile))}[/{profile_color}]")


@cli.command(epilog=_VALIDATE_EPILOG)
@_validate_target_argument
@click.option(
    "--type",
    "content_type",
    default="auto",
    show_default=True,
    type=click.Choice(["skill", "rules", "workflows", "plugin", "auto"]),
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Force the content type instead of auto-detecting it from the target path.",
)
@click.option(
    "--tiers",
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Explicit tier selection, e.g. --tiers 1,3. Tier 1 always runs.",
)
@click.option(
    "--full",
    is_flag=True,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Compatibility alias for all three tiers with autopilot (already the default for skills). "
    "Explicit tier selection and disable flags take precedence. A bundle runs its bundle workflow, "
    "without autopilot.",
)
@click.option(
    "--verbose",
    "verbose",
    is_flag=True,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Print the full per-check detail stream instead of the compact pipeline view.",
)
@click.option(
    "--checks",
    "--tier1-checks",
    "checks",
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Comma-separated subset of Tier 1 checks to run (default: all applicable). "
    "Choices: schema, version, security, pii, license, code-integrity, unicode, quality, lint, harness; "
    "opt-in (not run by default): dependency. "
    "quality/lint/version are skill-only and skipped for rules/workflows.",
)
@click.option(
    "--harness",
    "harness",
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Harnesses for the advisory harness check (default: all), e.g. --harness codex,claude-code.",
)
@click.option(
    "--harness-profiles",
    "harness_profiles",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Directory of harness profile YAMLs to use instead of the packaged ones.",
)
@click.option(
    "--skip",
    default=None,
    metavar="CHECKS",
    callback=_validate_skip,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Comma-separated Tier 1 checks to leave out, e.g. secrets (the Gitleaks scan). "
    "Skipped checks are shown and recorded as skipped in the report, and nothing is installed for them.",
)
@click.option(
    "--previous-version",
    default=None,
    metavar="VERSION",
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Previous released version for strictly increasing SemVer validation. "
    "Can also be supplied via SKILLEVALUATOR_PREVIOUS_VERSION.",
)
@click.option(
    "--fail-fast",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Stop on the first failing check instead of collecting all issues.",
)
@click.option(
    "-c",
    "--continue-on-failure",
    "continue_on_failure",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Run the full pipeline without stopping early; record all issues in the reports. "
    "Overrides --fail-fast, and for folder validation keeps scanning every skill past a "
    "CRITICAL finding.",
)
@click.option(
    "--llm/--no-llm",
    "--tier1-llm/--no-tier1-llm",
    "llm",
    default=False,
    show_default=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Enable LLM-backed security analysis (requires a configured public provider).",
)
@click.option(
    "--llm-verify",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Run a second LLM pass to suppress false-positive findings.",
)
@click.option(
    "--skillspector-baseline",
    type=SKILLSPECTOR_BASELINE_PATH,
    default=None,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help=_SKILLSPECTOR_BASELINE_HELP,
)
@click.option(
    "--skillspector-baseline-for",
    type=(str, click.Path(exists=True, dir_okay=False, readable=True, path_type=Path)),
    metavar="UNIT FILE",
    multiple=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Apply a reviewed SkillSpector baseline to one bundle unit. Repeat for '.' or exact member paths.",
)
@click.option(
    "--hook-waivers",
    type=HOOK_WAIVERS_PATH,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help=_HOOK_WAIVERS_HELP,
)
@click.option(
    "--min-score",
    type=click.IntRange(0, 100),
    default=QUALITY_DEFAULT_MIN_SCORE,
    show_default=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Minimum quality score (0-100) required to pass when the 'quality' check runs.",
)
@click.option(
    "--quality-config",
    type=QUALITY_CONFIG_PATH,
    default=None,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Override the packaged quality-default.yaml with a custom YAML file.",
)
@click.option(
    "--plugin-quality-config",
    type=PLUGIN_QUALITY_CONFIG_PATH,
    default=None,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Override the packaged plugin-quality-default.yaml (a plugin's own report-only score); plugin targets only.",
)
@click.option(
    "--pii-waivers",
    type=PII_WAIVERS_PATH,
    default=None,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help=_PII_WAIVERS_HELP,
)
@click.option(
    "--profile",
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help=(
        "Validation policy: default or registry (external is a compatibility alias for default). "
        "Default: $SKILLEVALUATOR_PROFILE, then default."
    ),
)
@click.option(
    "--external",
    is_flag=True,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Compatibility alias for --profile default; does not change repository visibility.",
)
@click.option(
    "--policy",
    "policy_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Custom policy YAML overlaid on top of --profile.",
)
@click.option(
    "--workers",
    type=click.IntRange(1),
    default=1,
    show_default=True,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Concurrent catalog skill jobs when validating a folder of skills. "
    "Values above 1 run skills in parallel processes and disable the per-skill pipeline view.",
)
# Set by a catalog run on each per-skill job: the folder of skills that the job's
# skill belongs to, which the security check judges missing references against.
@click.option("--catalog-root", type=click.Path(file_okay=False, path_type=Path), default=None, hidden=True)
@click.option(
    "--dedup/--no-dedup",
    "--tier2/--no-tier2",
    "dedup",
    default=True,
    show_default=True,
    cls=GroupedOption,
    help_group=_TIER2_GROUP,
    help="Run Tier 2 intra-skill semantic-overlap checks. On by default; skipped "
    "gracefully without public embedding access. Use --no-tier2 (or --no-dedup) to disable.",
)
@click.option(
    "--block-on-dedup/--no-block-on-dedup",
    default=None,
    cls=GroupedOption,
    help_group=_TIER2_GROUP,
    help="Make Tier 2 findings gate the exit code. Default: blocking.",
)
@click.option(
    "--tier3/--no-tier3",
    "--agent-eval/--no-agent-eval",
    "agent_eval",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Run Tier 3 live agent evaluation. On by default for skills; --no-tier3 also disables dataset generation. "
    "A bundle runs the live bundle workflow of tier3 evaluate-plugin, only when requested.",
)
@click.option(
    "--block-on-agent-eval/--no-block-on-agent-eval",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Make Tier 3 findings gate the exit code. Default: advisory.",
)
@click.option(
    "--autopilot/--no-autopilot",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Reuse the evaluation dataset or generate one when missing. On by default for skills; "
    "--no-autopilot requires an existing dataset. Explicit --no-tier3 or --tiers can exclude Tier 3. "
    "Not for a bundle: asking for it with Tier 3 is a usage error.",
)
@click.option(
    "-a",
    "--agents",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help=(
        "Comma-separated Harbor agents (hermes is experimental, Docker/NVIDIA Build only; pi is experimental). Default follows the provider: "
        "NVIDIA Build=opencode, OpenAI=codex, Anthropic=claude-code."
    ),
)
@click.option(
    "--env-mode",
    default="docker",
    show_default=True,
    type=ENV_MODE_CHOICE,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Harbor environment backend.",
)
@click.option(
    "--environment-kwarg",
    "--ek",
    multiple=True,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Harbor environment constructor kwarg, KEY=VALUE. Repeat for multiple values; never pass secrets.",
)
@click.option(
    "--skip-baseline",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Skip the without-skill baseline in live eval (no lift analysis, faster).",
)
@click.option(
    "--n-concurrent",
    type=int,
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Concurrent eval cases per agent.",
)
@click.option(
    "--max-agents",
    type=int,
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Maximum agents to run in parallel.",
)
@click.option(
    "--max-cases",
    type=click.IntRange(min=1),
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Run only the first N eval cases (default: every case); a partial run is not publication evidence.",
)
@click.option(
    "--case",
    "case_ids",
    multiple=True,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help=(
        "Run only cases whose ids match this pattern (repeatable; shell-style globs such as 'api-*'). "
        "Unknown ids are listed and the run stops. Mutually exclusive with --max-cases and --rerun-failed. "
        "A partial run is not publication evidence."
    ),
)
@click.option(
    "--rerun-failed",
    metavar="RUN",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help=(
        "Rerun with-skill cases that failed, errored, or were unscored in RUN (a retained run id, a path, "
        "or latest, the newest completed run of any kind including a previous --case or --rerun-failed run). "
        "The baseline arm reruns too unless --skip-baseline is set. Fails with an 'Unknown failed case id' "
        "error if the dataset changed and dropped a prior failed case. Mutually exclusive with --case and "
        "--max-cases. A partial run is not publication evidence."
    ),
)
@click.option(
    "--n-attempts",
    type=int,
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Attempts per eval case (pass@k).",
)
@click.option("--max-agent-tokens", type=click.IntRange(min=0), default=None, help="Maximum observed agent tokens.")
@click.option(
    "--max-judge-calls",
    type=click.IntRange(min=0),
    default=None,
    help=(
        "Maximum recorded non-salvage judge attempts; transport retries and RAGAS-internal requests are not counted "
        "separately."
    ),
)
@click.option(
    "--max-attempts-total",
    type=click.IntRange(min=0),
    default=None,
    help="Maximum logical Harbor attempts across agents and arms, including private comparison arms.",
)
@click.option(
    "--max-cost-usd",
    type=click.FloatRange(min=0),
    default=None,
    help="Maximum agent model spend; requires --price-file and excludes judge spend, setup, and container time.",
)
@click.option(
    "--price-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Model price JSON with input_per_mtok/output_per_mtok rates and optional cached_input_per_mtok.",
)
@click.option(
    "--pass-threshold",
    type=float,
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Score threshold (0.0-1.0) for a case to count as passed.",
)
@click.option(
    "--stop-on-pass/--no-stop-on-pass",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Stop a case's remaining attempts once one passes.",
)
@click.option(
    "--model",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Global agent model override.",
)
@click.option(
    "--agent-model",
    multiple=True,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Per-agent model override, AGENT=MODEL (repeatable).",
)
@click.option(
    "--grading-mode",
    type=GRADING_MODE_CHOICE,
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Reward/grading mode for live eval.",
)
@click.option(
    "--results-dir",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Directory for Harbor live-eval results.",
)
@click.option(
    "--include-skills",
    multiple=True,
    type=click.Path(exists=True, path_type=Path),
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Additional skill(s) to mount into the eval environment (repeatable).",
)
@click.option(
    "--copy-repo",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Copy the surrounding repo into the eval environment.",
)
@click.option(
    "--timeout-multiplier",
    type=float,
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Scale Harbor step timeouts.",
)
@click.option(
    "--harbor-keep-jobs",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Retain Harbor job dirs/artifacts after the run for inspection.",
)
@click.option(
    "--agent-runtime-preflight/--no-agent-runtime-preflight",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help="Run an extra agent-only execution of the first staged task before measured Tier 3 [default: disabled].",
)
@click.option(
    "--tolerate-baseline-timeouts/--no-tolerate-baseline-timeouts",
    default=None,
    cls=GroupedOption,
    help_group=_TIER3_GROUP,
    help=(
        "Keep an agent scored on its clean with-skill arm when only baseline attempts hit the agent "
        "execution timeout; its baseline and uplift are not reported [default: disabled]."
    ),
)
@bundle_run_options(cls=GroupedOption, help_group=_TIER3_GROUP)
@click.option(
    "--evaluated-source-repository",
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Repository (owner/name) of the source tree being evaluated, recorded on BENCHMARK.md.",
)
@click.option(
    "--evaluated-source-revision",
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Immutable revision of the evaluated source: a full Git object id, or a sha256/sha384/sha512 digest.",
)
@click.option(
    "--evaluator-container-revision",
    default=None,
    cls=GroupedOption,
    help_group=_RUN_GROUP,
    help="Digest-pinned evaluator image reference recorded beside the evaluated source.",
)
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Repository root for same-repository component references.",
)
@click.option(
    "--resolve-endpoints",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Opt into bounded DNS and redirect checks on declared endpoints.",
)
@click.option(
    "--claude-validate",
    is_flag=True,
    cls=GroupedOption,
    help_group=_TIER1_GROUP,
    help="Also run the installed Claude Code manifest validator.",
)
@_plugin_context_options(grouped=True)
@_report_options
def validate(
    target_path: Path,
    content_type: str,
    tiers: str | None,
    full: bool,
    verbose: bool,
    checks: str | None,
    skip: str | None,
    previous_version: str | None,
    fail_fast: bool,
    continue_on_failure: bool,
    llm: bool,
    llm_verify: bool,
    skillspector_baseline: Path | None,
    skillspector_baseline_for: tuple[tuple[str, Path], ...],
    hook_waivers: Path | None,
    min_score: int,
    quality_config: Path | None,
    plugin_quality_config: Path | None,
    pii_waivers: Path | None,
    profile: str | None,
    external: bool,
    policy_path: Path | None,
    dedup: bool,
    block_on_dedup: bool | None,
    agent_eval: bool | None,
    block_on_agent_eval: bool | None,
    autopilot: bool | None,
    agents: str | None,
    env_mode: str,
    environment_kwarg: tuple[str, ...],
    skip_baseline: bool,
    n_concurrent: int | None,
    max_agents: int | None,
    max_cases: int | None,
    case_ids: tuple[str, ...],
    rerun_failed: str | None,
    n_attempts: int | None,
    max_agent_tokens: int | None,
    max_judge_calls: int | None,
    max_attempts_total: int | None,
    max_cost_usd: float | None,
    price_file: Path | None,
    pass_threshold: float | None,
    stop_on_pass: bool | None,
    model: str | None,
    agent_model: tuple[str, ...],
    grading_mode: str | None,
    results_dir: Path | None,
    include_skills: tuple[Path, ...],
    copy_repo: bool,
    timeout_multiplier: float | None,
    harbor_keep_jobs: bool,
    agent_runtime_preflight: bool | None,
    tolerate_baseline_timeouts: bool | None,
    workers: int,
    catalog_root: Path | None,
    evaluated_source_repository: str | None,
    evaluated_source_revision: str | None,
    evaluator_container_revision: str | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
    harness: str | None = None,
    harness_profiles: Path | None = None,
    repo_root: Path | None = None,
    resolve_endpoints: bool = False,
    claude_validate: bool = False,
    max_chunks: int | None = None,
    max_scalar_comparisons: int | None = None,
    **bundle_run: Any,
) -> None:
    """Validate a skill through all three tiers, with automatic dataset preparation.

    Runs Tier 1 static, security, and quality checks (which gate the exit code),
    blocking Tier 2 deduplication, and advisory Tier 3 live evaluation.
    For skills, reuse the existing dataset or generate one when missing.
    Use --tiers 1,2 to omit live evaluation, or --block-on-agent-eval to make
    Tier 3 gate the exit code. Reports follow --report and --output-dir.

    Rules and workflows run Tier 3 only when you ask (--tiers 1,3, --tier3,
    --autopilot, or --full) and use the skill engine. A bundle (a directory
    with a supported manifest) runs Tier 3 only when you ask (--tiers 1,3,
    --tier3, or --full), and then runs the live bundle workflow of 'tier3
    evaluate-plugin' on the unchanged tree: a paid run, advisory unless
    --block-on-agent-eval. Autopilot does not apply to a bundle.

    Supported plugin manifests select component and bundled-skill checks.
    """
    _reject_conflicting_case_selection(case_ids, rerun_failed, max_cases)
    _record_validate_json_report(None)
    require_probe_for_grants(click.get_current_context(), bundle_run)
    requested_path = target_path
    from skillevaluator.cli_validation_scope import (
        plan_validation_scope,
        select_validation_target,
        validate_harness_profiles,
    )

    validate_harness_profiles(harness, harness_profiles)
    if dedup:
        _reject_linked_tier2_root(target_path)
    selection = select_validation_target(requested_path, content_type)
    target_path, resolved_type = selection.path, selection.content_type
    if dedup:
        for root in selection.tier2_roots:
            _reject_linked_tier2_root(root)
    from skillevaluator.publication_identity import publication_target_name

    # A case- or normalization-insensitive filesystem lets an alias such as
    # ``SIMPLE`` open the entry recorded as ``simple``. Every tier stamps the
    # recorded spelling, so reports must expect it instead of the alias.
    publication_name = publication_target_name(target_path) or target_path.name
    evaluated_source = _evaluated_source_from_options(
        evaluated_source_repository,
        evaluated_source_revision,
        evaluator_container_revision,
    )

    from skillevaluator.constants import (
        CONTENT_TYPE_RULES,
        CONTENT_TYPE_SKILL,
        CONTENT_TYPE_WORKFLOWS,
    )
    from skillevaluator.reporting import CLIReporter
    from skillevaluator.reporting.naming import REPORT_PREFIX
    from skillevaluator.utils.helpers import make_timestamped_basename, resolve_git_remote_url
    from skillevaluator.validators.policy import apply_policy, fails_under_policy, resolve_policy

    if external and profile and profile not in {"default", "external"}:
        raise click.ClickException(f"--external conflicts with --profile {profile}; pass one or the other.")
    profile_name = "external" if external else profile
    try:
        policy = resolve_policy(profile=profile_name, policy_path=policy_path)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    block_on_dedup_effective = True if block_on_dedup is None else block_on_dedup
    block_on_agent_eval_effective = False if block_on_agent_eval is None else block_on_agent_eval

    plugin_scan = resolved_type == CONTENT_TYPE_PLUGIN
    if plugin_quality_config is not None and not plugin_scan:
        # No skill run reads the plugin's rules, so a skill or a catalog is refused before any job starts.
        raise click.UsageError(
            "--plugin-quality-config requires a plugin target (--type plugin); "
            "a skill, or each skill of a catalog, takes --quality-config."
        )
    scoped_baselines = dict(skillspector_baseline_for)
    if scoped_baselines:
        if not plugin_scan:
            raise click.UsageError("--skillspector-baseline-for requires a plugin target.")
        if len(scoped_baselines) != len(skillspector_baseline_for):
            raise click.UsageError("--skillspector-baseline-for names a scan unit more than once.")
        if skillspector_baseline is not None or hook_waivers is not None:
            raise click.UsageError(
                "--skillspector-baseline-for cannot be combined with --skillspector-baseline or --hook-waivers."
            )
    if hook_waivers is not None:
        review_target = requested_path
        if plugin_scan and not requested_path.is_dir():
            from skillevaluator.plugin_manifest import PluginManifestPathError, locate_plugin_manifest

            try:
                selected_manifest = locate_plugin_manifest(requested_path)
            except PluginManifestPathError as exc:
                raise click.UsageError(f"--hook-waivers requires a secure packaged plugin: {exc}") from exc
            if selected_manifest is not None:
                review_target = selected_manifest.root
        _require_hook_review_target(review_target)
    if not plugin_scan and (
        repo_root is not None
        or resolve_endpoints
        or claude_validate
        or max_chunks is not None
        or max_scalar_comparisons is not None
    ):
        raise click.UsageError("Component and bundle context controls require a plugin target (--type plugin).")
    # Only skills own an evals/ task source and the skill-directory preflight. Rules and
    # workflows still run Tier 3 through the skill engine; a bundle's Tier 3 is its own workflow.
    preflight_tier3_source = resolved_type == CONTENT_TYPE_SKILL
    scan_source, tier3_target = selection.scan_source, selection.tier3_target
    static_options = {}
    tier2_options = {}
    if plugin_scan:
        static_options = {
            "repo_root": repo_root,
            "resolve_endpoints": resolve_endpoints,
            "claude_validate": claude_validate,
        }
        if scoped_baselines:
            static_options["skillspector_baselines"] = scoped_baselines
        tier2_options = {
            "content_type": CONTENT_TYPE_PLUGIN,
            "max_chunks": max_chunks,
            "max_scalar_comparisons": max_scalar_comparisons,
        }
    elif content_type != "auto":
        tier2_options = {"content_type": content_type}

    # Skill validation is the complete workflow. Keep the old flags as aliases,
    # while explicit disable flags and the authoritative --tiers selector still
    # let callers narrow the work. Resolve per child for catalog validation.
    autopilot_requested = autopilot is True
    if agent_eval is None:
        agent_eval = preflight_tier3_source or full or autopilot is True
    if autopilot is None:
        autopilot = preflight_tier3_source or full
    if tiers:
        selected = {part.strip() for part in tiers.split(",") if part.strip()}
        unknown = sorted(selected - {"1", "2", "3"})
        if unknown:
            raise click.ClickException(f"--tiers accepts 1, 2, and 3; got: {', '.join(unknown)}")
        if "1" not in selected:
            raise click.ClickException("Tier 1 always runs and gates the exit code; include it (e.g. --tiers 1,3).")
        dedup = dedup and "2" in selected
        # --tiers is authoritative in both directions: an explicit selection
        # turns Tier 3 off even when --full/--autopilot/--tier3 turned it on.
        agent_eval = "3" in selected
    # A bundle never gets a generated dataset: its cases come from evals/ or its member skills.
    autopilot = autopilot and agent_eval and not plugin_scan
    tier3_path = tier3_target.parent if preflight_tier3_source and tier3_target.is_file() else tier3_target
    plugin_options = check_bundle_tier3_request(
        click.get_current_context(),
        plugin_scan=plugin_scan,
        agent_eval=agent_eval,
        autopilot_requested=autopilot_requested,
        include_skills=include_skills,
        copy_repo=copy_repo,
        skip_baseline=skip_baseline,
        bundle_run=bundle_run,
        repo_root=repo_root,
        policy=policy,
    )

    scope = plan_validation_scope(
        selection, checks=checks, skip=skip, dedup=dedup, agent_eval=agent_eval, previous_version=previous_version
    )
    catalog_skill_dirs, discovery_problems = scope.catalog_skills, scope.discovery_problems
    is_catalog = bool(catalog_skill_dirs)
    # Quiet (default) swaps the implicit CLI reporter for HTML+JSON, while an
    # explicit -r cli normally writes no report files. Skill, catalog, and
    # three-tier bundle validation also write a publication card.
    quiet = not verbose and not logging.getLogger().isEnabledFor(logging.DEBUG)
    file_report_required = any(report_format in _FILE_REPORT_EXTENSIONS for report_format in report_formats) or (
        quiet and not _report_formats_explicit()
    )
    write_card = resolved_type == CONTENT_TYPE_SKILL or (plugin_scan and agent_eval)
    report_output_required = write_card or is_catalog or file_report_required
    if report_output_required:
        output_dir = _resolve_report_output_location(target_path, output_dir)
        _reject_copy_repo_root_output(
            target_path,
            output_dir,
            copy_repo=copy_repo,
            agent_eval=agent_eval,
            include_skills=include_skills,
        )

    # A directory of skills (no root SKILL.md) is a catalog: run the pipeline
    # once per skill, each as its own job with its own reports.
    if is_catalog:
        _validate_catalog(
            click.get_current_context(),
            resolved_target=target_path,
            skill_dirs=catalog_skill_dirs,
            output_dir=output_dir,
            workers=workers,
            discovery_problems=discovery_problems,
            policy=policy,
        )
        return

    # Quiet (default) drives the compact pipeline view; --verbose keeps the
    # historical full-detail stream, as does DEBUG logging via the group -v.
    run_tier3 = agent_eval
    planned_tiers = [(1, "Static & Security", "static & security")]
    tier2_index = tier3_index = None
    if dedup:
        tier2_index = len(planned_tiers)
        planned_tiers.append((2, "Deduplication", "deduplication"))
    if run_tier3:
        tier3_index = len(planned_tiers)
        planned_tiers.append((3, "Live Agent Eval", "live agent eval"))
    view = ValidateView(
        skill=f"{resolved_type}: {target_path.name}",
        tiers=planned_tiers,
        command="validate",
        enabled=quiet,
    )
    if quiet:
        # Tool/scan narration is debug detail; the view narrates the run.
        logging.disable(logging.INFO)
        ctx = click.get_current_context()
        ctx.call_on_close(lambda: logging.disable(logging.NOTSET))
        ctx.call_on_close(view.stop)
    else:
        _print_run_banner(target_path, resolved_type, getattr(policy, "profile", None))
        _print_tier_banner(_TIER_BANNERS["tier1"])

    if run_tier3 and env_mode == "local":
        _offer_local_runtime_install(agents)

    # Autopilot source generation must precede every tier's publication-target
    # capture so one combined report cannot bind otherwise valid tier evidence
    # to different source trees. Generation remains advisory: retain any error
    # for the later Tier 3 skip result and continue through Tier 1/2.
    autopilot_error: str | None = None
    autopilot_dataset_note: str | None = None
    _offer_scanner_install(checks, skip)
    view.start()
    if autopilot:
        # Generation now precedes Tier 1, so surface it on the first live block
        # instead of leaving the pipeline view blank while the dataset is prepared.
        view.tier_start(0)
        view.tier_progress(0, [stage_hint_row("status", "preparing evaluation dataset…")])
        try:
            autopilot_dataset_note = _ensure_autopilot_dataset(
                tier3_path, quiet=quiet, evaluation_params=click.get_current_context().params
            )
        except (Exception, SystemExit) as exc:
            try:
                error_detail = sanitize_tier3_console_text(str(exc), limit=1024)
            except Exception:
                error_detail = type(exc).__name__
            autopilot_error = sanitize_tier3_console_text(
                f"autopilot dataset generation failed: {error_detail or type(exc).__name__}", limit=1200
            )
            if not quiet:
                click.echo(f"Warning: {autopilot_error}", err=True)

    view.tier_start(0)
    check_lineup = enabled_check_lineup(
        checks,
        content_type=resolved_type,
        resolve_endpoints=plugin_scan and (resolve_endpoints or bool(policy and policy.resolve_endpoints)),
        claude_validate=claude_validate,
    )
    checks_done: list[str] = []

    def _on_check(name: str) -> None:
        view.tier_progress(0, [check_ticker_row(check_lineup, checks_done, name)])
        checks_done.append(name)

    results = run_validation(
        scan_source,
        checks=checks,
        use_llm=llm,
        llm_verify=llm_verify,
        skillspector_baseline=skillspector_baseline,
        hook_waivers=hook_waivers,
        min_score=min_score,
        quality_config=quality_config,
        plugin_quality_config=plugin_quality_config,
        pii_waivers=pii_waivers,
        previous_version=previous_version,
        policy=policy,
        content_type=resolved_type,
        target_root=catalog_root.resolve() if catalog_root is not None else None,
        fail_fast=fail_fast,
        continue_on_failure=continue_on_failure,
        on_check=_on_check if quiet else None,
        harness=harness,
        harness_profiles=harness_profiles,
        harness_target=selection.harness_target,
        skill_member_scope=scope.member_scope,
        skip=skip,
        **static_options,
    )
    # --fail-fast skips Tier 2 only when a Tier 1 result still fails under the policy.
    # The DISPLAYED tier summary must also reflect policy-finalized severities or
    # the tier blocks can contradict the verdict panel (apply_policy is
    # idempotent, so emit_reports re-applying it later is a no-op).
    tier1_failed = fail_fast and not continue_on_failure and any(fails_under_policy(r, policy) for r in results)
    if quiet:
        apply_policy(results, policy)
    # The compact view carries coverage notes when it is the only terminal report.
    effective_formats = _effective_report_formats(report_formats, quiet=quiet)
    tier1_ok, tier1_rows = summarize_tier1(
        results, lineup=check_lineup, show_coverage_notes="cli" not in effective_formats
    )
    harness_rows = harness_block(results)
    if harness_rows:
        view.set_harness(harness_panel(harness_rows, width=view.width, verbose=verbose), harness_note(harness_rows))
    view.tier_done(0, failed=not tier1_ok, rows=tier1_rows)
    tier1_gate_results = list(results)
    tier2_gate_results: list[ValidationResult] = []

    if dedup and not tier1_failed:
        if not quiet:
            _print_tier_banner(_TIER_BANNERS["tier2"])
        view.tier_start(tier2_index)
        stages = "bundle dependencies · bundled skill context" if plugin_scan else "chunk · embed · cluster · llm-judge"
        view.tier_progress(tier2_index, [stage_hint_row("stages", stages)])
        tier2_results = _run_dedup_or_skip(scan_source, **tier2_options)
        results.extend(tier2_results)
        tier2_gate_results.extend(tier2_results)
        if quiet:
            apply_policy(tier2_results, policy)
        tier2_ran, tier2_ok, tier2_rows, tier2_skip = summarize_tier2(tier2_results, bundle=plugin_scan)
        if tier2_ran:
            incomplete = False
            if plugin_scan and not tier2_ok:
                from skillevaluator.reporting.run_status import Status, result_status

                statuses = {result_status(result) for result in tier2_results}
                incomplete = Status.INCOMPLETE in statuses and Status.FAILED not in statuses
            view.tier_done(tier2_index, failed=not tier2_ok, incomplete=incomplete, rows=tier2_rows)
        else:
            view.tier_skip(tier2_index, tier2_skip)
    elif dedup:
        view.tier_skip(tier2_index, "skipped after Tier 1 failure (fail-fast)")

    # Preserve the pre-Tier 3 results for progressive output. Final gate
    # membership is resolved from the explicit tri-state options below.
    tier_gate_results = [*tier1_gate_results, *tier2_gate_results]

    # Flush Tier 1 + Tier 2 results to the terminal BEFORE the long-running
    # Tier 3 agent evaluation so they stay visible in CI logs even when Tier 3
    # is slow, errors, or is interrupted before the combined report is emitted.
    # Severities are finalized first so this interim view matches the combined
    # report rendered at the end (apply_policy is idempotent, so emit_reports
    # re-applying it is a no-op).
    if not quiet and agent_eval and "cli" in report_formats:
        apply_policy(tier_gate_results, policy)
        CLIReporter(console=console).print_summary(tier_gate_results)

    # Tier 3 runs BEFORE report emission so its results are folded into the
    # single combined HTML/JSON/BENCHMARK.md report (parity with SkillEvaluator), and
    # runs regardless of Tier 1/Tier 2 outcome. It degrades to a non-blocking
    # advisory note when it cannot run.
    tier3_result: ValidationResult | None = None
    if agent_eval:
        if plugin_scan:
            # The bundle's wording covers its Tier 3 rows, summary and reports, and ends with the command.
            click.get_current_context().with_resource(bundle_run_wording(True))
        if not quiet:
            _print_tier_banner(_TIER_BANNERS["tier3"])
        view.tier_start(tier3_index)
        env_note = {
            "docker": "isolated containers per trial",
            "kata": "isolated Kata microVMs per trial",
            "local": "experimental host sandbox — trusted skills and workspaces only",
        }.get(env_mode, "")
        model_display = ", ".join(agent_model) if agent_model else (model or "agent defaults")
        tier3_config_rows = [
            detail_row("agent", agents or "provider-native default"),
            detail_row("env", env_mode, env_note),
            detail_row("model", model_display),
        ]

        if autopilot_dataset_note:
            tier3_config_rows.append(detail_row("dataset", autopilot_dataset_note))

        view.tier_progress(
            tier3_index,
            [
                *tier3_config_rows,
                stage_hint_row(
                    "status", "running bundle trials…" if plugin_scan else "running with-skill and baseline trials…"
                ),
            ],
        )

        from threading import Lock

        live_case_rows: list[TierRow] = []
        engine_tail: list[str] = []
        progress_lock = Lock()  # case rows refresh from a polling thread, engine lines from the runner

        def _show_tier3_progress() -> None:
            with progress_lock:
                view.tier_progress(tier3_index, [*tier3_config_rows, *live_case_rows, *engine_feed_rows(engine_tail)])

        def _on_engine_tail(lines: list[str]) -> None:
            engine_tail[:] = lines
            _show_tier3_progress()

        def _on_case_rows(rows: list[TierRow]) -> None:
            live_case_rows[:] = rows
            _show_tier3_progress()

        reporter = (
            ViewProgressReporter(
                _on_engine_tail,
                on_cases=_on_case_rows,
                pass_threshold=pass_threshold,
                progress_reporter=view.progress_reporter,
                bundle=plugin_scan,
            )
            if quiet
            else None
        )
        # A bundle's run facts and the lines its run announces go where the view writes, so they land above it.
        facts: dict[str, Any] = {}
        printer = console_printer(view.console if quiet else console)
        bundle = BundleTier3(plugin_options, publication_name, printer, facts.update) if plugin_scan else None
        repo_context_exclude_paths = [output_dir] if report_output_required else []
        catalog_report_root = click.get_current_context().meta.get("skillevaluator_catalog_report_root")
        if isinstance(catalog_report_root, Path) and not paths_refer_to_same_location(
            catalog_report_root,
            output_dir,
        ):
            repo_context_exclude_paths.append(catalog_report_root)
        tier3_result = _run_agent_eval_or_skip(
            # A bundle keeps the path as given, as Tier 1 and Tier 2 do: it may name a manifest file.
            scan_source if plugin_scan else tier3_path,
            agents=agents,
            env_mode=env_mode,
            environment_kwarg=environment_kwarg,
            skip_baseline=skip_baseline,
            n_concurrent=n_concurrent,
            max_agents=max_agents,
            max_cases=max_cases,
            case_ids=case_ids,
            rerun_failed=rerun_failed,
            n_attempts=n_attempts,
            max_agent_tokens=max_agent_tokens,
            max_judge_calls=max_judge_calls,
            max_attempts_total=max_attempts_total,
            max_cost_usd=max_cost_usd,
            price_file=price_file,
            pass_threshold=pass_threshold,
            stop_on_pass=stop_on_pass,
            model=model,
            agent_model=agent_model,
            grading_mode=grading_mode,
            results_dir=results_dir,
            include_skills=include_skills,
            copy_repo=copy_repo,
            timeout_multiplier=timeout_multiplier,
            harbor_keep_jobs=harbor_keep_jobs,
            agent_runtime_preflight=agent_runtime_preflight,
            tolerate_baseline_timeouts=tolerate_baseline_timeouts,
            block_on_agent_eval=block_on_agent_eval_effective,
            validate_source=preflight_tier3_source,
            evaluated_source=evaluated_source,
            progress_reporter=reporter,
            repo_context_exclude_paths=() if plugin_scan else tuple(repo_context_exclude_paths),
            **({"bundle": bundle} if plugin_scan else {}),
        )
        results.append(tier3_result)
        if plugin_scan and not quiet and facts:
            print_run_facts(printer, facts, source=target_path, probe_mcp=bundle_run.get("probe_mcp") is True)
            if print_incomplete_package(printer, facts.get("plugin_provenance")):
                printer(
                    "--block-on-agent-eval is set, so this run exits with status 1."
                    if block_on_agent_eval_effective
                    else "Pass --block-on-agent-eval to fail a run in this state."
                )
        if autopilot_error:
            # Invalid/missing sources may be reported as a failed Tier 3 check,
            # rather than a skip. Preserve the preparation diagnostic in both
            # cases so users can recover from the reason generation stopped.
            tier3_result.metadata["autopilot_error"] = autopilot_error
            tier3_result.add_warning(autopilot_error)
        # The panel follows the formats this run emits: with cli the full report
        # lists the source errors under the Tier 3 finding, so the panel keeps
        # the count; it shortens its own list only when an HTML or JSON report
        # keeps every error.
        tier3_ran, tier3_ok, tier3_rows, tier3_skip = summarize_tier3(
            tier3_result,
            report_formats=_effective_report_formats(report_formats, quiet=quiet),
        )
        if autopilot_error and not tier3_ran:
            from skillevaluator.reporting.base import get_skip_reason

            tier3_result.metadata["skip_reason"] = f"{autopilot_error}; {tier3_skip}"
            report_skip_reason = get_skip_reason(tier3_result)
            # Reports read the skip reason from metadata, so the generation
            # failure must land there too, not only in the view's skip row.
            tier3_result.metadata["skip_reason"] = report_skip_reason
            tier3_skip = sanitize_tier3_console_text(report_skip_reason)
        if tier3_ran:
            from skillevaluator.reporting.run_status import Status, result_status

            bundle_detail_rows = (
                [detail_row(label, text, fit="wrap") for label, text in bundle_rows(facts)] if plugin_scan else []
            )
            # A completed run is stored as passed whatever its verdict, so the block follows its status.
            tier3_status = result_status(tier3_result)
            view.tier_done(
                tier3_index,
                failed=not tier3_ok or tier3_status == Status.FAILED,
                incomplete=tier3_ok and tier3_status == Status.INCOMPLETE,
                rows=[*tier3_config_rows[3:], *tier3_rows, *bundle_detail_rows],
            )
        else:
            view.tier_skip(tier3_index, tier3_skip)

    for result in tier1_gate_results:
        result.metadata["gating"] = {"tier": 1, "blocking": True}
    for result in tier2_gate_results:
        result.metadata["gating"] = {
            "tier": 2,
            "blocking": block_on_dedup_effective and not bool(result.metadata.get("advisory_tier2")),
        }
    if tier3_result is not None:
        source_kind = "plugin"
        if preflight_tier3_source:
            from skillevaluator.tier3.evals_spec import validate_tier3_source

            source_kind, _source_checks = validate_tier3_source(tier3_path)
        tier3_result.metadata.setdefault(
            "tier3_applicability",
            {
                "applicability": "required",
                "reason_code": "tier3_source_present",
                "source_kind": source_kind,
            },
        )
        agent_eval_payload = tier3_result.metadata.get("agent_eval")
        if isinstance(agent_eval_payload, dict):
            agent_eval_payload.setdefault("applicability", "required")
            agent_eval_payload.setdefault("reason_code", "tier3_source_present")
            agent_eval_payload.setdefault("source_kind", source_kind)
            from skillevaluator.evaluation.tier3_report import fit_token_usage

            # Measured token usage makes room for these keys when the payload is at its limits.
            fit_token_usage(agent_eval_payload)
        tier3_result.metadata["gating"] = {"tier": 3, "blocking": block_on_agent_eval_effective}

    # Reporters and the exit gate consume the same finalized result objects.
    apply_policy(results, policy)
    _finalize_evaluated_source(results, evaluated_source)

    content_label = {
        CONTENT_TYPE_SKILL: "Skill",
        CONTENT_TYPE_RULES: "Rule",
        CONTENT_TYPE_WORKFLOWS: "Workflow",
        CONTENT_TYPE_PLUGIN: "Plugin",
    }.get(resolved_type, "Skill")
    target_display = resolve_git_remote_url(target_path) or str(target_path)

    report_basename_value = make_timestamped_basename(f"{REPORT_PREFIX}-output")
    from skillevaluator.reporting.presentation import build_final_render_context

    presentation_context = build_final_render_context(
        results,
        requested_tiers=tuple(number for number, enabled in ((1, True), (2, dedup), (3, agent_eval)) if enabled),
        displayed_tiers=(1, 2, 3),
        expected_skill_name=publication_name,
    )
    emit_reports(
        results,
        presentation_context=presentation_context,
        report_formats=effective_formats,
        output_dir=output_dir,
        basename=report_basename_value,
        policy=policy,
        target_path=target_display,
        expected_skill_name=publication_name,
        # A Git remote URL in ``target_display`` cannot be probed for SKILL.md,
        # and a clean run has no finding path to infer the skill from.
        explicit_skill_name=publication_name if resolved_type == CONTENT_TYPE_SKILL and target_path.is_dir() else None,
        content_label=content_label,
        announce_paths=not quiet,
        **_report_roots(target_path),
        catalog_root=catalog_root,
    )
    _record_validate_json_report(f"{report_basename_value}.json" if "json" in effective_formats else None)
    if harness_rows and "json" in effective_formats:
        write_json_block(output_dir / f"{report_basename_value}.json", harness_rows)

    # Write the card even on failure so it reflects this invocation.
    if write_card:
        from skillevaluator.reporting import BenchmarkReporter
        from skillevaluator.reporting.naming import BENCHMARK_FILENAME
        from skillevaluator.source_identity import EvaluatedSourceConflict

        output_dir.mkdir(parents=True, exist_ok=True)
        # ``_finalize_evaluated_source`` already attached and resolved the
        # identity, so a conflict aborts before any report file exists. This
        # stays as the last line of defence: the renderer re-validates the
        # carriers it is handed, and a producer can record one after the fact.
        try:
            BenchmarkReporter(skill_name=publication_name, evaluator_version=__version__).save(
                results, output_dir / BENCHMARK_FILENAME, **({"plugin_runtime": True} if plugin_scan else {})
            )
        except EvaluatedSourceConflict as exc:
            # Publication fails closed on a contradictory identity, so report which
            # values disagreed rather than letting the card write a guess.
            raise click.ClickException(
                f"{BENCHMARK_FILENAME} was not written because the run records more than one evaluated source ({exc})."
            ) from exc

    effective_gate_results = list(tier1_gate_results)
    if block_on_dedup_effective:
        effective_gate_results.extend(
            result for result in tier2_gate_results if not (result.metadata or {}).get("advisory_tier2")
        )
    if tier3_result is not None and block_on_agent_eval_effective:
        effective_gate_results.append(tier3_result)
    from skillevaluator.reporting.run_status import Status, resolve_run_status

    gate_failed = resolve_run_status(effective_gate_results).headline != Status.PASSED
    if quiet:
        _finish_pipeline_view(
            view,
            tier_gate_results=effective_gate_results,
            tier3_result=tier3_result,
            gate_failed=gate_failed,
            output_dir=output_dir,
            basename=report_basename_value,
            report_formats=effective_formats,
            target_path=target_path,
            agent_eval=agent_eval,
            presentation_context=presentation_context,
        )
    if harness_rows and not quiet:
        console.print(harness_panel(harness_rows, verbose=True))
    if gate_failed:
        raise _ValidationGateFailure("validation failed")


# Intro text shown under the grouped Tier 3 options in ``validate --help``.
validate.help_group_descriptions = {
    _RUN_GROUP: _RUN_GROUP_DESC,
    _TIER1_GROUP: _TIER1_GROUP_DESC,
    _TIER2_GROUP: _TIER2_GROUP_DESC,
    _TIER3_GROUP: _TIER3_GROUP_DESC,
}


@cli.command("harness-check")
@click.argument("target_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--harness",
    default="all",
    show_default=True,
    help="Comma-separated harnesses to check, e.g. codex,claude-code.",
)
@click.option(
    "--harness-profiles",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=None,
    help="Directory of harness profile YAMLs to use instead of the packaged ones.",
)
@click.option("-v", "--verbose", is_flag=True, help="List every harness with its verified version and date.")
@click.option(
    "--json",
    "json_path",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Also write the harness_compatibility block to this JSON file.",
)
@click.option(
    "--context-tokens",
    type=click.IntRange(min=0),
    default=0,
    help="Context window of your model in tokens; some loader limits depend on it (0 = unknown, assume the smallest).",
)
@click.option(
    "--custom-provider",
    is_flag=True,
    help="Your model is served through a custom or OpenAI-compatible provider, or is a model the harness ships no metadata for.",
)
@click.option(
    "--explicit-invocation",
    is_flag=True,
    help="Skills are activated by an explicit mention (e.g. Codex $skill), not opened by the model.",
)
@click.option(
    "--headless",
    is_flag=True,
    help="The harness runs non-interactively (e.g. claude -p in CI) with default permissions.",
)
@click.option(
    "--harness-version",
    "harness_versions",
    multiple=True,
    metavar="HARNESS=VERSION",
    help="The release you run, e.g. codex=0.170.0; a release other than the profile's verified one is flagged.",
)
def harness_check(
    target_path: Path,
    harness: str,
    harness_profiles: Path | None,
    verbose: bool,
    json_path: Path | None,
    context_tokens: int,
    custom_provider: bool,
    explicit_invocation: bool,
    headless: bool,
    harness_versions: tuple[str, ...],
) -> None:
    """Show static skill and plugin compatibility with each harness (advisory; exits 0)."""
    from skillevaluator.cli_validation_scope import harness_usage_error, standalone_harness_target
    from skillevaluator.harness.overlay import profile_names
    from skillevaluator.harness.report import run_harness_check, schema_hints
    from skillevaluator.reporting.console_ui import make_view_console

    try:
        config = {
            "context_tokens": context_tokens,
            "custom_provider": custom_provider,
            "explicit_invocation": explicit_invocation,
            "headless": headless,
            "harness_versions": dict(_split_harness_version(v) for v in harness_versions),
        }
        # A version may be given for any harness by its ``harness:`` name; a profile that won't parse can't fail this.
        known = set(profile_names(harness_profiles))
        if unknown := sorted(set(config["harness_versions"]) - known):
            raise click.BadParameter(
                f"unknown harness {', '.join(unknown)}; choose from {', '.join(sorted(known))}",
                param_hint="--harness-version",
            )
        target, skill_manifest = standalone_harness_target(target_path)
        block = run_harness_check(
            target,
            harness,
            harness_profiles,
            console=make_view_console(),
            verbose=verbose,
            config=config,
            skill_manifest=skill_manifest,
        )
    except ValueError as exc:
        raise harness_usage_error(exc, harness_profiles) from exc
    if not block:
        raise click.ClickException(f"No skills or plugins found in {target_path.resolve()}")
    for hint in schema_hints(block, target, skill_manifest):
        click.echo(hint)
    if json_path is not None:
        json_path.write_text(json.dumps({"harness_compatibility": block}, indent=2), encoding="utf-8")


def _split_harness_version(value: str) -> tuple[str, str]:
    name, sep, version = value.partition("=")
    if not sep or not name.strip() or not version.strip():
        raise click.BadParameter(f"expected HARNESS=VERSION, got {value!r}", param_hint="--harness-version")
    return name.strip(), version.strip()


@cli.command("quality-check")
@_target_argument
@click.option("--min-score", type=click.IntRange(0, 100), default=QUALITY_DEFAULT_MIN_SCORE, show_default=True)
@click.option(
    "--quality-config",
    type=QUALITY_CONFIG_PATH,
    default=None,
    help="Override the packaged quality-default.yaml with a custom YAML file.",
)
@_report_options
def quality_check(
    target_path: Path,
    min_score: int,
    quality_config: Path | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
) -> None:
    """Score skill quality across correctness, discoverability, reliability, and efficiency."""
    output_dir = _resolve_file_report_output_location(target_path.resolve(), output_dir, report_formats)
    if not emit_reports(
        run_quality_check(target_path, min_score=min_score, quality_config=quality_config),
        report_formats=report_formats,
        output_dir=output_dir,
        basename=report_basename("quality"),
        json_target_path=str(target_path),
        **_report_roots(target_path),
    ):
        raise click.ClickException("quality check failed")


@cli.command("rubric-eval")
@_target_argument
@click.option("--min-score", type=click.IntRange(0, 100), default=QUALITY_DEFAULT_MIN_SCORE, show_default=True)
@_report_options
def rubric_eval(target_path: Path, min_score: int, report_formats: tuple[str, ...], output_dir: Path) -> None:
    """Run LLM-as-judge rubric evaluation for a skill."""
    output_dir = _resolve_file_report_output_location(target_path.resolve(), output_dir, report_formats)
    if not emit_reports(
        run_rubric_eval(target_path, min_score=min_score),
        report_formats=report_formats,
        output_dir=output_dir,
        basename=report_basename("rubric"),
        json_target_path=str(target_path),
        **_report_roots(target_path),
    ):
        raise click.ClickException("rubric evaluation failed")


@cli.command("security-scan")
@_validate_target_argument
@click.option("--llm/--no-llm", default=False, show_default=True, help="Enable LLM security analysis.")
@click.option("--llm-verify", is_flag=True, help="Use LLM verification to reduce false positives.")
@click.option(
    "--skillspector-baseline", type=SKILLSPECTOR_BASELINE_PATH, default=None, help=_SKILLSPECTOR_BASELINE_HELP
)
@click.option("--hook-waivers", type=HOOK_WAIVERS_PATH, help=_HOOK_WAIVERS_HELP)
@_report_options
def security_scan(
    target_path: Path,
    llm: bool,
    llm_verify: bool,
    skillspector_baseline: Path | None,
    hook_waivers: Path | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
) -> None:
    """Scan for security vulnerabilities."""
    if hook_waivers is not None:
        _require_hook_review_target(target_path)
    target_path = target_path.resolve()
    output_dir = _resolve_file_report_output_location(target_path, output_dir, report_formats)
    results = run_security_scan(
        target_path,
        use_llm=llm,
        llm_verify=llm_verify,
        skillspector_baseline=skillspector_baseline,
        hook_waivers=hook_waivers,
    )
    if not emit_reports(
        results,
        report_formats=report_formats,
        output_dir=output_dir,
        basename=report_basename("security"),
        json_target_path=str(target_path),
        **_report_roots(target_path),
    ):
        has_finding_failure = any(
            (not result.passed and not result.is_incomplete)
            or bool(result.gate_failures)
            or any(finding.severity.is_error() for finding in result.findings)
            for result in results
        )
        if not has_finding_failure and any(result.is_incomplete for result in results):
            click.echo("Error: security scan incomplete", err=True)
            raise SystemExit(3)
        raise click.ClickException("security scan failed")


@cli.command("draft-hook-waivers")
@click.argument("report", type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path))
@click.option("--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Write a new YAML file.")
def draft_hook_waiver_file(report: Path, output: Path) -> None:
    """Draft hook review waivers from the JSON report of a packaged artifact."""
    from skillevaluator.utils.atomic_publish import write_new_text_file
    from skillevaluator.validators.hook_waivers import render_hook_waiver_draft

    try:
        draft = render_hook_waiver_draft(report)
        write_new_text_file(output, draft)
    except FileExistsError as exc:
        raise click.ClickException(f"The output already exists: {strip_terminal_controls(str(output))}") from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(strip_terminal_controls(str(exc))) from exc
    click.echo(
        f"Wrote {strip_terminal_controls(str(output))}. Review the packaged files and fill in owner, reason, and dates."
    )


@cli.command("pii-scan")
@_target_argument
@click.option("--llm-verify", is_flag=True, help="Use LLM verification to reduce false positives.")
@click.option("--pii-waivers", type=PII_WAIVERS_PATH, default=None, help=_PII_WAIVERS_HELP)
@_report_options
def pii_scan(
    target_path: Path,
    llm_verify: bool,
    pii_waivers: Path | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
) -> None:
    """Scan for PII and local identifiers."""
    output_dir = _resolve_file_report_output_location(target_path.resolve(), output_dir, report_formats)
    if not emit_reports(
        run_pii_scan(target_path, llm_verify=llm_verify, pii_waivers=pii_waivers),
        report_formats=report_formats,
        output_dir=output_dir,
        basename=report_basename("pii"),
        json_target_path=str(target_path),
        **_report_roots(target_path),
    ):
        raise click.ClickException("PII scan failed")


@cli.command("lint-scripts")
@_target_argument
@_report_options
def lint_scripts(target_path: Path, report_formats: tuple[str, ...], output_dir: Path) -> None:
    """Run advisory lint checks on skill scripts."""
    output_dir = _resolve_file_report_output_location(target_path.resolve(), output_dir, report_formats)
    if not emit_reports(
        run_lint_scripts(target_path),
        report_formats=report_formats,
        output_dir=output_dir,
        basename=report_basename("script-lint"),
        json_target_path=str(target_path),
        **_report_roots(target_path),
    ):
        raise click.ClickException("script lint failed")


@cli.command("watch", context_settings=CONTEXT_SETTINGS)
@click.argument("paths", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--min-score",
    type=click.IntRange(0, 100),
    default=QUALITY_DEFAULT_MIN_SCORE,
    show_default=True,
    help="Minimum quality score (0-100).",
)
@click.option(
    "--interval",
    type=_FiniteFloatRange(min=0, max=MAX_INTERVAL_SECONDS, min_open=True),
    default=DEFAULT_INTERVAL_SECONDS,
    show_default=True,
    help=f"Seconds between polls (up to {int(MAX_INTERVAL_SECONDS)}). Edits within one interval trigger one run.",
)
@click.option(
    "--quality-config",
    type=QUALITY_CONFIG_PATH,
    default=None,
    help="Override the packaged quality-default.yaml when the quality check runs.",
)
def watch(paths: tuple[Path, ...], min_score: int, interval: float, quality_config: Path | None) -> None:
    """Rerun offline Tier 1 checks when skill files change.

    Runs quality, schema, and script lint once, then polls file mtimes and
    sizes and reruns those checks for each skill folder that changed.
    Ctrl-C exits 0.
    """
    from skillevaluator.watch import resolve_watch_paths, watch_loop

    # A file outside every skill is a bad PATHS argument like a missing path:
    # report it on stderr with exit 2 before any check runs.
    watch_paths, error = resolve_watch_paths(paths)
    if error is not None:
        raise click.BadParameter(error, param_hint="'[PATHS]...'")
    raise SystemExit(
        watch_loop(watch_paths, interval=interval, min_score=min_score, quality_config=quality_config, console=console)
    )


@cli.command("precommit-run", hidden=True)
@click.option(
    "--min-score",
    type=click.IntRange(0, 100),
    default=QUALITY_DEFAULT_MIN_SCORE,
    show_default=True,
    help="Minimum quality score (0-100) when the quality check runs.",
)
@click.option(
    "--quality-config",
    type=QUALITY_CONFIG_PATH,
    default=None,
    help="Override the packaged quality-default.yaml when the quality check runs.",
)
@click.argument("check", type=click.Choice(list(CHECKS)))
@click.argument("paths", nargs=-1, type=str)
def precommit_run(min_score: int, quality_config: Path | None, check: str, paths: tuple[str, ...]) -> None:
    """Map changed files to skill roots and run one offline Tier 1 check per skill."""
    from skillevaluator.precommit import run_precommit

    code, lines = run_precommit(check, paths, min_score=min_score, quality_config=quality_config)
    for line in lines:
        click.echo(line)
    raise SystemExit(code)


@cli.command("similarity-check")
@click.argument("content_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--type", "content_type", default="auto", type=click.Choice(["skill", "rules", "workflows", "plugin", "auto"])
)
@click.option("--threshold", type=float, default=0.75, show_default=True, callback=_validate_similarity_threshold)
@click.option("--full-body", is_flag=True, help="Embed full file bodies instead of descriptions.")
@click.option("--model", default=None, help="Embedding model override.")
@click.option(
    "--max-entries",
    type=click.IntRange(1, SIMILARITY_MAX_ENTRIES),
    default=SIMILARITY_DEFAULT_MAX_ENTRIES,
    show_default=True,
    help="Maximum selected manifests for a fresh collection scan.",
)
@click.option(
    "--max-scalar-comparisons",
    type=click.IntRange(min=1),
    default=SIMILARITY_DEFAULT_MAX_SCALAR_COMPARISONS,
    show_default=True,
    help="Maximum comparisons multiplied by embedding dimensions.",
)
@click.option(
    "--catalog",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    default=None,
    help="Compare one target against a local catalog.",
)
@click.option(
    "--save-catalog",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    default=None,
    help="Build and save a versioned local catalog from this collection.",
)
@click.option("--cache", type=click.Path(path_type=Path), default=None, hidden=True)
@click.option("--save-cache", type=click.Path(path_type=Path), default=None, hidden=True)
@click.option("--llm", "llm_verdict", is_flag=True, help="Request advisory LLM verdicts for plugin catalog matches.")
@click.option("--llm-model", default=None, help="Model override for advisory catalog verdicts.")
@_report_options
def similarity_check(
    content_path: Path,
    content_type: str,
    threshold: float,
    full_body: bool,
    model: str | None,
    max_entries: int,
    max_scalar_comparisons: int,
    catalog: Path | None,
    save_catalog: Path | None,
    cache: Path | None,
    save_cache: Path | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
    llm_verdict: bool = False,
    llm_model: str | None = None,
) -> None:
    """Detect duplicate content with embedding similarity."""
    from skillevaluator.tier2.commands import run_similarity_check

    if catalog and cache:
        raise click.UsageError("--catalog and deprecated --cache cannot be used together")
    if save_catalog and save_cache:
        raise click.UsageError("--save-catalog and deprecated --save-cache cannot be used together")
    resolved_catalog = catalog or cache
    resolved_save_catalog = save_catalog or save_cache
    if resolved_catalog and resolved_save_catalog:
        raise click.UsageError("--catalog and --save-catalog cannot be used together")

    report_target, plugin_scan = _tier2_report_target(content_path, content_type)
    if (llm_verdict or llm_model is not None) and not plugin_scan:
        raise click.UsageError("Catalog verdict controls require a plugin target (--type plugin).")
    output_dir = _resolve_file_report_output_location(report_target.resolve(), output_dir, report_formats)
    similarity_basename = report_basename("similarity")
    _reject_catalog_report_collisions(
        resolved_catalog,
        report_formats=report_formats,
        output_dir=output_dir,
        basename=similarity_basename,
    )
    _reject_catalog_report_collisions(
        resolved_save_catalog,
        report_formats=report_formats,
        output_dir=output_dir,
        basename=similarity_basename,
    )

    results = run_similarity_check(
        content_path,
        content_type=content_type,
        threshold=threshold,
        full_body=full_body,
        model=model,
        max_entries=max_entries,
        max_scalar_comparisons=max_scalar_comparisons,
        catalog=resolved_catalog,
        save_catalog=resolved_save_catalog,
        **({"llm_verdict": llm_verdict, "llm_model": llm_model} if plugin_scan else {}),
    )
    sanitize_tier2_results(results, report_target, content_path, resolved_catalog, resolved_save_catalog)

    if not emit_reports(
        results,
        report_formats=report_formats,
        output_dir=output_dir,
        basename=similarity_basename,
        **({"content_label": "Plugin", "html_target_label": report_target.name} if plugin_scan else {}),
        **_report_roots(report_target),
    ):
        raise click.ClickException("similarity check failed")


@cli.command("context-optimization-check")
@_tier2_skill_argument
@click.option("--type", "content_type", default="auto", type=click.Choice(["skill", "plugin", "auto"]))
@click.option("--threshold", type=float, default=0.80, show_default=True, callback=_validate_similarity_threshold)
@click.option("--model", default=None, help="Embedding model override.")
@click.option("--llm-model", default=None, help="LLM model override.")
@_plugin_context_options()
@_report_options
def context_optimization_check(
    skill_path: Path,
    threshold: float,
    model: str | None,
    llm_model: str | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
    content_type: str = "auto",
    max_chunks: int | None = None,
    max_scalar_comparisons: int | None = None,
) -> None:
    """Detect redundant content within a skill or bundled skills."""
    from skillevaluator.tier2.commands import run_context_optimization_check

    report_target, plugin_scan = _tier2_report_target(skill_path, content_type)
    if not plugin_scan and (max_chunks is not None or max_scalar_comparisons is not None):
        raise click.UsageError("Bundle context controls require a plugin target (--type plugin).")
    output_dir = _resolve_file_report_output_location(report_target.resolve(), output_dir, report_formats)
    results = run_context_optimization_check(
        skill_path,
        threshold=threshold,
        model=model,
        llm_model=llm_model,
        **({"content_type": content_type} if content_type != "auto" else {}),
        **({"max_chunks": max_chunks, "max_scalar_comparisons": max_scalar_comparisons} if plugin_scan else {}),
    )
    sanitize_tier2_results(results, report_target, skill_path)
    if not emit_reports(
        results,
        report_formats=report_formats,
        output_dir=output_dir,
        basename=report_basename("context"),
        explicit_skill_name=None if plugin_scan else skill_path.resolve().name,
        **({"content_label": "Plugin", "html_target_label": report_target.name} if plugin_scan else {}),
        **_report_roots(report_target),
    ):
        raise click.ClickException("context optimization check failed")


@cli.command("dedup-scan")
@_tier2_skill_argument
@click.option("--type", "content_type", default="auto", type=click.Choice(["skill", "plugin", "auto"]))
@click.option("--threshold", type=float, default=0.80, show_default=True, callback=_validate_similarity_threshold)
@click.option("--llm-model", default=None, help="LLM model override.")
@click.option("--model", default=None, help="Embedding model override.")
@click.option(
    "--catalog",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    default=None,
    help="Compare bundled components against a local catalog.",
)
@click.option("--llm", "llm_verdict", is_flag=True, help="Request advisory LLM verdicts for plugin catalog matches.")
@_plugin_context_options()
@_report_options
def dedup_scan(
    skill_path: Path,
    threshold: float,
    llm_model: str | None,
    model: str | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
    content_type: str = "auto",
    catalog: Path | None = None,
    llm_verdict: bool = False,
    max_chunks: int | None = None,
    max_scalar_comparisons: int | None = None,
) -> None:
    """Detect semantically redundant content within a skill or bundle."""
    from skillevaluator.tier2.commands import run_dedup_scan

    report_target, plugin_scan = _tier2_report_target(skill_path, content_type)
    if not plugin_scan and (
        catalog is not None or llm_verdict or max_chunks is not None or max_scalar_comparisons is not None
    ):
        raise click.UsageError("Bundle context and catalog controls require a plugin target (--type plugin).")
    output_dir = _resolve_file_report_output_location(report_target.resolve(), output_dir, report_formats)
    dedup_basename = report_basename("dedup")
    _reject_catalog_report_collisions(
        catalog, report_formats=report_formats, output_dir=output_dir, basename=dedup_basename
    )
    results = run_dedup_scan(
        skill_path,
        threshold=threshold,
        llm_model=llm_model,
        model=model,
        **({"content_type": content_type} if content_type != "auto" else {}),
        **(
            {
                "catalog": catalog,
                "llm_verdict": llm_verdict,
                "max_chunks": max_chunks,
                "max_scalar_comparisons": max_scalar_comparisons,
            }
            if plugin_scan
            else {}
        ),
    )
    sanitize_tier2_results(results, report_target, skill_path, catalog)
    if not emit_reports(
        results,
        report_formats=report_formats,
        output_dir=output_dir,
        basename=dedup_basename,
        explicit_skill_name=None if plugin_scan else skill_path.resolve().name,
        **({"content_label": "Plugin", "html_target_label": report_target.name} if plugin_scan else {}),
        **_report_roots(report_target),
    ):
        raise click.ClickException("dedup scan failed")


def _parse_environment_kwargs_cli(
    raw_kwargs: tuple[str, ...],
    *,
    env_mode: str | None = None,
) -> dict[str, Any]:
    """Parse and validate environment kwargs for CLI commands, raising Click BadParameter on errors."""
    from skillevaluator.tier3.evals_config import parse_environment_kwarg_overrides

    try:
        return parse_environment_kwarg_overrides(raw_kwargs, env_mode=env_mode)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint=["--ek"]) from exc


def _workflow_report_options(func):
    func = _report_options(func)
    for param in func.__click_params__:
        if param.name == "report_formats":
            param.default = ("cli", "json", "html")
            param.help = "Report formats; repeat -r or separate values with commas."
    return func


@click.command(cls=cli.command_class, context_settings=CONTEXT_SETTINGS)
@click.argument("skill_path", metavar="PATH", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--checks", default=None, help="Select static checks; by default all checks include dependency auditing.")
@click.option(
    "--skip",
    default=None,
    metavar="CHECKS",
    callback=_validate_skip,
    help="Leave out these checks, e.g. secrets; they are reported as skipped.",
)
@click.option(
    "--llm/--no-llm", default=None, help="Include rubric, LLM security, and verification [default: when configured]."
)
@click.option("--min-score", type=click.IntRange(0, 100), default=QUALITY_DEFAULT_MIN_SCORE, show_default=True)
@click.option(
    "--quality-config",
    type=QUALITY_CONFIG_PATH,
    default=None,
    help="Override the packaged quality-default.yaml with a custom YAML file.",
)
@click.option("--pii-waivers", type=PII_WAIVERS_PATH, default=None, help=_PII_WAIVERS_HELP)
@click.option(
    "--profile",
    default=None,
    help="Validation policy: default or registry [default: default; external is a compatibility alias].",
)
@click.option(
    "--policy",
    "policy_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Custom policy YAML overlaid on top of --profile.",
)
@click.option("--previous-version", default=None, help="Previous version for version checks.")
@click.option(
    "--skillspector-baseline", type=SKILLSPECTOR_BASELINE_PATH, default=None, help=_SKILLSPECTOR_BASELINE_HELP
)
@click.option("--hook-waivers", type=HOOK_WAIVERS_PATH, help=_HOOK_WAIVERS_HELP)
@_workflow_report_options
def _tier1_workflow(
    skill_path: Path,
    checks: str | None,
    skip: str | None,
    llm: bool | None,
    min_score: int,
    quality_config: Path | None,
    pii_waivers: Path | None,
    profile: str | None,
    policy_path: Path | None,
    previous_version: str | None,
    skillspector_baseline: Path | None,
    hook_waivers: Path | None,
    report_formats: tuple[str, ...],
    output_dir: Path,
) -> None:
    """Run Tier 1 static checks and configured LLM checks for one skill."""
    from skillevaluator.tier_workflows import run_tier1_workflow
    from skillevaluator.validators.policy import resolve_policy

    try:
        policy = resolve_policy(profile=profile, policy_path=policy_path)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    # Validators build finding paths from this root, so it is made absolute, as
    # validate does: a relative root leaves finding paths relative to the working
    # directory, and the report roots would then prefix the skill folder twice.
    target_label = str(skill_path)
    if hook_waivers is not None:
        _require_hook_review_target(skill_path)
    skill_path = skill_path.resolve()
    results = run_tier1_workflow(
        skill_path,
        checks=checks,
        skip=skip,
        llm=llm,
        min_score=min_score,
        quality_config=quality_config,
        pii_waivers=pii_waivers,
        profile=policy,
        previous_version=previous_version,
        skillspector_baseline=skillspector_baseline,
        hook_waivers=hook_waivers,
        prepare_scanners=lambda: _offer_scanner_install(checks, skip),
    )
    # Resolved after the run so configuration errors still leave no output.
    output_dir = _resolve_file_report_output_location(skill_path, output_dir, report_formats)
    if not emit_reports(
        results,
        report_formats=report_formats,
        output_dir=output_dir,
        basename=report_basename("tier1"),
        policy=policy,
        target_path=target_label,
        **_report_roots(skill_path),
    ):
        raise click.ClickException("Tier 1 checks failed or were incomplete")


@click.command(cls=cli.command_class, context_settings=CONTEXT_SETTINGS)
@click.argument("skill_path", metavar="PATH", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--catalog",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Saved JSON catalog for inter-skill comparison.",
)
@click.option(
    "--threshold",
    type=float,
    default=0.80,
    show_default=True,
    callback=_validate_similarity_threshold,
    help="Intra-skill similarity threshold.",
)
@click.option(
    "--similarity-threshold",
    type=float,
    default=0.75,
    show_default=True,
    callback=_validate_similarity_threshold,
    help="Inter-skill similarity threshold.",
)
@click.option("--full-body", is_flag=True, help="Compare full SKILL.md content against a full-body catalog.")
@_workflow_report_options
def _tier2_workflow(
    skill_path: Path,
    catalog: Path | None,
    threshold: float,
    similarity_threshold: float,
    full_body: bool,
    report_formats: tuple[str, ...],
    output_dir: Path,
) -> None:
    """Run intra-skill deduplication and optional inter-skill catalog comparison."""
    from skillevaluator.tier_workflows import run_tier2_workflow

    _reject_linked_tier2_root(skill_path)
    basename = report_basename("tier2")
    _reject_catalog_report_collisions(catalog, report_formats=report_formats, output_dir=output_dir, basename=basename)
    results = run_tier2_workflow(
        skill_path,
        catalog=catalog,
        threshold=threshold,
        similarity_threshold=similarity_threshold,
        full_body=full_body,
    )
    sanitize_tier2_results(results, skill_path, catalog)
    # Resolved after the run so configuration errors still leave no output; a
    # relocated directory gets the same catalog-collision check before writing.
    resolved_output_dir = _resolve_file_report_output_location(skill_path.resolve(), output_dir, report_formats)
    if resolved_output_dir != output_dir:
        _reject_catalog_report_collisions(
            catalog,
            report_formats=report_formats,
            output_dir=resolved_output_dir,
            basename=basename,
        )
    if not emit_reports(
        results,
        report_formats=report_formats,
        output_dir=resolved_output_dir,
        basename=basename,
        target_path=str(skill_path),
        **_report_roots(skill_path),
    ):
        raise click.ClickException("Tier 2 checks failed or were incomplete")


# Hidden top-level spelling of ``tier3 evaluate`` — kept working for scripts,
# but the tier namespace is the advertised name to avoid a duplicate surface.
@cli.command(hidden=True)
@_skill_argument
@click.option(
    "-a",
    "--agents",
    default=None,
    help=(
        "Comma-separated Tier 3 agents (claude aliases claude-code; hermes is experimental; pi is experimental). "
        f"Harbor Hermes requires Docker and NVIDIA Build. {NEMO_GYM_AGENTS_HELP}"
        "Default follows the provider: NVIDIA Build=opencode, OpenAI=codex, Anthropic=claude-code."
    ),
)
@click.option("--env-mode", default="docker", show_default=True, type=ENV_MODE_CHOICE)
@click.option(
    "--backend",
    default="harbor",
    show_default=True,
    type=click.Choice(["harbor", "nemo-gym"]),
    help="Tier 3 execution backend: Harbor, or NeMo Gym's orchestrator, agent harness and sandbox.",
)
@click.option(
    "--environment-kwarg",
    "--ek",
    multiple=True,
    help="Harbor environment constructor kwarg, KEY=VALUE. Repeat for multiple values; never pass secrets.",
)
@click.option(
    "--autopilot",
    is_flag=True,
    help="Create one eval case when no dataset/task source exists, then evaluate.",
)
@click.option("--skip-baseline", is_flag=True, help="Skip without-skill baseline.")
@click.option(
    "--reuse-baseline", metavar="RUN", default=None, help="Reuse a compatible retained baseline run id or latest."
)
@click.option(
    "--compare-to",
    metavar="RUN",
    default=None,
    help="Compare with-skill scores to a retained skill version or latest.",
)
@click.option(
    "--skip-with-skill",
    is_flag=True,
    help="Skip the with-skill arm and run only the without-skill baseline (no lift analysis).",
)
@click.option("--n-attempts", type=int, default=None)
@click.option(
    "--max-agent-tokens",
    type=click.IntRange(min=0),
    default=None,
    help="Maximum measured agent-model tokens.",
)
@click.option(
    "--max-judge-calls",
    type=click.IntRange(min=0),
    default=None,
    help=(
        "Maximum recorded non-salvage judge attempts; transport retries and RAGAS-internal requests are not counted "
        "separately."
    ),
)
@click.option(
    "--max-attempts-total",
    type=click.IntRange(min=0),
    default=None,
    help="Maximum logical Harbor attempts across agents and arms, including private comparison arms.",
)
@click.option(
    "--max-cost-usd",
    type=click.FloatRange(min=0),
    default=None,
    help="Maximum agent model spend; requires --price-file and excludes judge spend, setup, and container time.",
)
@click.option(
    "--price-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Model price JSON with input_per_mtok/output_per_mtok rates and optional cached_input_per_mtok.",
)
@click.option("--pass-threshold", type=float, default=None)
@click.option(
    "--stop-on-pass/--no-stop-on-pass",
    default=None,
    help="Stop a case's remaining attempts once one passes.",
)
@click.option("--n-concurrent", type=int, default=None)
@click.option("--max-agents", type=int, default=None)
@click.option(
    "--max-cases",
    type=click.IntRange(min=1),
    default=None,
    help="Run only the first N eval cases (default: every case); a partial run is not publication evidence.",
)
@click.option(
    "--case",
    "case_ids",
    multiple=True,
    help=(
        "Run only cases whose ids match this pattern (repeatable; shell-style globs such as 'api-*'). "
        "Unknown ids are listed and the run stops. Mutually exclusive with --max-cases and --rerun-failed. "
        "A partial run is not publication evidence."
    ),
)
@click.option(
    "--rerun-failed",
    metavar="RUN",
    default=None,
    help=(
        "Rerun with-skill cases that failed, errored, or were unscored in RUN (a retained run id, a path, "
        "or latest, the newest completed run of any kind including a previous --case or --rerun-failed run). "
        "The baseline arm reruns too unless --skip-baseline is set. Fails with an 'Unknown failed case id' "
        "error if the dataset changed and dropped a prior failed case. Mutually exclusive with --case and "
        "--max-cases. A partial run is not publication evidence."
    ),
)
@click.option("--model", default=None, help="Global agent model override.")
@click.option("--agent-model", multiple=True, help="Per-agent model override, AGENT=MODEL.")
@click.option("--custom-dockerfile-mode", type=click.Choice(["preserve", "rebase"]), default=None)
@click.option("--skill-workspace-mode", type=click.Choice(["isolated", "group"]), default=None)
@click.option("--include-skills", multiple=True, type=click.Path(exists=True, path_type=Path))
@click.option("--copy-repo", is_flag=True)
@click.option("--grading-mode", type=GRADING_MODE_CHOICE, default=None)
@click.option("--results-dir", type=click.Path(file_okay=False, dir_okay=True, path_type=Path), default=None)
@click.option("--harbor-keep-jobs", is_flag=True)
@click.option(
    "--agent-runtime-preflight/--no-agent-runtime-preflight",
    default=None,
    help="Run an extra agent-only execution of the first staged task before the full matrix [default: disabled].",
)
@click.option(
    "--tolerate-baseline-timeouts/--no-tolerate-baseline-timeouts",
    default=None,
    help=(
        "Keep an agent scored on its clean with-skill arm when only baseline attempts hit the agent "
        "execution timeout; its baseline and uplift are not reported [default: disabled]."
    ),
)
@click.option("--timeout-multiplier", type=float, default=None)
@click.option("--override-cpus", type=int, default=None)
@click.option("--override-memory-mb", type=int, default=None)
@click.option("--override-storage-mb", type=int, default=None)
@click.option(
    "--evaluated-source-repository",
    default=None,
    # This command renders no card, so it names where it does record the value:
    # the run directory, which a later card is rendered from.
    help="Repository (owner/name) of the source tree being evaluated, persisted into the run's run_config.json.",
)
@click.option(
    "--evaluated-source-revision",
    default=None,
    help="Immutable revision of the evaluated source: a full Git object id, or a sha256/sha384/sha512 digest.",
)
@click.option(
    "--evaluator-container-revision",
    default=None,
    help="Digest-pinned evaluator image reference recorded beside the evaluated source.",
)
@click.option(
    "--progress",
    type=click.Choice(["auto", "rich", "plain", "off"]),
    default="auto",
    show_default=True,
    help="Tier 3 progress presentation (auto uses Rich on a TTY and plain lines otherwise).",
)
@click.option(
    "--progress-interval",
    type=float,
    default=None,
    metavar="SECONDS",
    callback=_validate_progress_interval,
    help="Seconds between Tier 3 progress heartbeats (defaults to 1 for Rich and 60 for plain/CI output).",
)
@click.option(
    "--verbose",
    is_flag=True,
    help="Also print per-evaluator and per-dimension tables and the metric findings report.",
)
def evaluate(
    skill_path: Path,
    agents: str | None,
    env_mode: str,
    backend: str,
    environment_kwarg: tuple[str, ...],
    autopilot: bool,
    skip_baseline: bool,
    skip_with_skill: bool,
    reuse_baseline: str | None,
    compare_to: str | None,
    n_attempts: int | None,
    max_agent_tokens: int | None,
    max_judge_calls: int | None,
    max_attempts_total: int | None,
    max_cost_usd: float | None,
    price_file: Path | None,
    pass_threshold: float | None,
    stop_on_pass: bool | None,
    n_concurrent: int | None,
    max_agents: int | None,
    max_cases: int | None,
    case_ids: tuple[str, ...],
    rerun_failed: str | None,
    model: str | None,
    agent_model: tuple[str, ...],
    custom_dockerfile_mode: str | None,
    skill_workspace_mode: str | None,
    include_skills: tuple[Path, ...],
    copy_repo: bool,
    grading_mode: str | None,
    results_dir: Path | None,
    harbor_keep_jobs: bool,
    agent_runtime_preflight: bool | None,
    tolerate_baseline_timeouts: bool | None,
    timeout_multiplier: float | None,
    override_cpus: int | None,
    override_memory_mb: int | None,
    override_storage_mb: int | None,
    evaluated_source_repository: str | None,
    evaluated_source_revision: str | None,
    evaluator_container_revision: str | None,
    progress: str,
    progress_interval: float | None,
    verbose: bool,
    *,
    plugin_options: PluginOptions | None = None,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Run Tier 3 live agent evaluation."""
    # ``plugin_options`` and ``on_result`` are not command-line options: only the Tier 3 command for a
    # prepared runtime package passes them, and both default to off, which leaves this command unchanged.
    from skillevaluator.evaluation import EvaluationOptions, EvaluationService
    from skillevaluator.tier3.harbor.progress import create_progress_reporter

    _reject_conflicting_case_selection(case_ids, rerun_failed, max_cases)
    if skip_baseline and skip_with_skill:
        # Reject before --autopilot can spend a generation call on a run that cannot start.
        raise click.UsageError("--skip-baseline and --skip-with-skill are mutually exclusive (no arm would run)")
    if reuse_baseline and (skip_baseline or skip_with_skill):
        raise click.UsageError("--reuse-baseline is mutually exclusive with --skip-baseline and --skip-with-skill")
    if compare_to and skip_with_skill:
        raise click.UsageError("--compare-to is mutually exclusive with --skip-with-skill")
    from skillevaluator.tier3.evals_config import EvalsConfigError, load_evals_config

    evaluation_root = skill_path
    if plugin_options is not None:
        from skillevaluator.cli_core import resolve_plugin_path

        evaluation_root = resolve_plugin_path(skill_path)
    try:
        merged_config, _ = load_evals_config(evaluation_root)
    except EvalsConfigError as exc:
        raise click.UsageError(str(exc)) from exc
    harbor_config = merged_config.get("harbor", {})
    effective_max_cost = max_cost_usd if max_cost_usd is not None else harbor_config.get("max_cost_usd")
    effective_price_file = price_file or harbor_config.get("price_file")
    if effective_max_cost is not None and effective_price_file is None:
        raise click.UsageError("--max-cost-usd requires --price-file")
    service = EvaluationService()
    # Resolved before the service is built so a non-canonical value is refused
    # at the boundary rather than after a long live run has already started.
    evaluated_source = _evaluated_source_from_options(
        evaluated_source_repository,
        evaluated_source_revision,
        evaluator_container_revision,
    )
    local_runtime_offered = False

    def prepare_local_runtime() -> None:
        nonlocal local_runtime_offered
        _offer_local_runtime_install(agents)
        local_runtime_offered = True

    if autopilot:
        _ensure_autopilot_dataset(
            skill_path,
            progress=progress,
            evaluation_params=click.get_current_context().params,
            prepare_environment=prepare_local_runtime if backend == "harbor" and env_mode == "local" else None,
        )

    options = EvaluationOptions(
        skill_path=skill_path,
        agents=agents,
        env_mode=env_mode,
        backend=backend,
        environment_kwarg=environment_kwarg,
        skip_baseline=skip_baseline,
        skip_with_skill=skip_with_skill,
        reuse_baseline=reuse_baseline,
        compare_to=compare_to,
        n_attempts=n_attempts,
        max_agent_tokens=max_agent_tokens,
        max_judge_calls=max_judge_calls,
        max_attempts_total=max_attempts_total,
        max_cost_usd=max_cost_usd,
        price_file=price_file,
        pass_threshold=pass_threshold,
        stop_on_pass=stop_on_pass,
        n_concurrent=n_concurrent,
        max_agents=max_agents,
        max_cases=max_cases,
        case_ids=list(case_ids) if case_ids else None,
        rerun_failed=rerun_failed,
        model=model,
        agent_model=agent_model,
        custom_dockerfile_mode=custom_dockerfile_mode,
        skill_workspace_mode=skill_workspace_mode,
        include_skills=include_skills,
        copy_repo=copy_repo,
        grading_mode=grading_mode,
        results_dir=results_dir,
        harbor_keep_jobs=harbor_keep_jobs,
        agent_runtime_preflight=agent_runtime_preflight,
        tolerate_baseline_timeouts=tolerate_baseline_timeouts,
        timeout_multiplier=timeout_multiplier,
        override_cpus=override_cpus,
        override_memory_mb=override_memory_mb,
        override_storage_mb=override_storage_mb,
        evaluated_source=evaluated_source,
        environment_kwargs=_parse_environment_kwargs_cli(environment_kwarg, env_mode=env_mode),
    )
    try:
        if plugin_options is None:  # a prepared runtime package builds its own cases
            require_valid_tier3_source(skill_path)
        if backend == "harbor" and env_mode == "local":
            if not local_runtime_offered:
                prepare_local_runtime()
            from rich.panel import Panel
            from rich.text import Text

            console.print(
                Panel(
                    Text(
                        "Intended for trusted skills and workspaces. Local execution uses host OS safeguards; "
                        "use Docker when you need stronger isolation for untrusted code.",
                        style="yellow",
                    ),
                    title=Text("Local mode · Experimental", style="bold cyan"),
                    border_style="yellow",
                    padding=(0, 1),
                )
            )
        elif backend == "harbor" and env_mode == "gke":
            from skillevaluator.tier3.commands import parse_agents
            from skillevaluator.tier3.harbor.runner import (
                is_gke_vertex_workload_identity_active,
                is_gke_workload_identity_allowed,
            )

            if is_gke_vertex_workload_identity_active(
                env_mode, parse_agents(agents)
            ) and is_gke_workload_identity_allowed(options.environment_kwargs):
                from rich.panel import Panel
                from rich.text import Text

                console.print(
                    Panel(
                        Text(
                            "Intended for trusted skills and least-privilege service accounts. Harbor 0.27.0 single-pod "
                            "GKE execution shares the pod service account and metadata server with evaluated skill commands.",
                            style="yellow",
                        ),
                        title=Text("GKE Workload Identity · Trusted Skills Only", style="bold cyan"),
                        border_style="yellow",
                        padding=(0, 1),
                    )
                )
        progress_reporter = create_progress_reporter(
            progress,
            stream=click.get_text_stream("stderr"),
            refresh_interval=progress_interval,
        )
        engine_result = (
            service.evaluate_plugin(options, plugin_options=plugin_options, progress_reporter=progress_reporter)
            if plugin_options is not None
            else evaluate_with_snapshot_check(service.evaluate, options, progress_reporter=progress_reporter)
        )
        failure = service.failure_reason(engine_result)
        display_result = engine_result
        if failure and (
            not isinstance(engine_result, dict)
            or not (engine_result.get("error") or engine_result.get("execution_errors"))
        ):
            display_result = {
                **(engine_result if isinstance(engine_result, dict) else {}),
                "execution_status": "failed",
                "execution_errors": [failure],
            }
        if isinstance(display_result, dict):
            from skillevaluator.tier3.result_display import render_evaluation_result

            render_evaluation_result(display_result, console=console, verbose=verbose, skill_path=evaluation_root)
        if on_result is not None and isinstance(engine_result, dict):
            on_result(engine_result)
        if failure:
            raise click.exceptions.Exit(1)
    except (click.ClickException, click.exceptions.Exit):
        raise
    except ImportError as exc:
        from skillevaluator.tier3.extras import is_missing_tier3_extra

        if not is_missing_tier3_extra(exc):
            raise click.ClickException(str(exc)) from exc
        raise click.ClickException(
            "Tier 3 dependencies are not installed. Install skillevaluator[tier3] and try again."
        ) from exc
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command("create-eval-dataset")
@_skill_argument
@click.option(
    "--full",
    is_flag=True,
    help="Generate the full bucket set (up to four cases; template mode omits negative without eval guidance).",
)
@click.option("--no-llm", is_flag=True, help="Use local templates only.")
@click.option(
    "--require-llm",
    is_flag=True,
    help="Exit 1 without writing a dataset when LLM generation or refinement would fall back to templates.",
)
@click.option("--dry-run", is_flag=True, help="Preview without writing.")
@click.option("--force", is_flag=True, help="Overwrite existing evals/evals.json.")
@click.option(
    "--prompt",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Author guidance with content beyond headings (default: evals/EVAL.md).",
)
@click.option(
    "--grounding",
    type=click.Choice(["auto", "skill", "intent", "trace"]),
    default="auto",
    show_default=True,
    help="Auto requires substantive author guidance or usable matching retained traces; "
    "existing datasets need --force or --refine. Explicit trace opts into refinement; "
    "use skill for skill-only starters.",
)
@click.option(
    "--refine",
    is_flag=True,
    help="Opt into refinement using retained or collected trajectories after grounding selection.",
)
@click.option("--from-results", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--results-dir", type=click.Path(file_okay=False, dir_okay=True, path_type=Path), default=None)
def create_dataset(
    skill_path: Path,
    full: bool,
    no_llm: bool,
    require_llm: bool,
    dry_run: bool,
    force: bool,
    prompt: Path | None,
    grounding: str,
    refine: bool,
    from_results: Path | None,
    results_dir: Path | None,
) -> None:
    """Create eval datasets from author guidance, retained traces, or explicit skill grounding."""
    from skillevaluator.evaluation import DatasetGenerationError, DatasetOptions, EvaluationService

    if require_llm and no_llm:
        raise click.UsageError("--require-llm and --no-llm are mutually exclusive")
    try:
        EvaluationService().create_dataset(
            DatasetOptions(
                skill_path=skill_path,
                full=full,
                no_llm=no_llm,
                dry_run=dry_run,
                force=force,
                prompt=prompt,
                grounding=grounding,
                refine=refine,
                from_results=from_results,
                results_dir=results_dir,
                require_llm=require_llm,
            )
        )
    except DatasetGenerationError as exc:
        raise click.ClickException(str(exc)) from exc


def _one_line_error(exc: Exception) -> str:
    """Error text for one terminal line: controls stripped, and line breaks from user input escaped."""
    breaks = {"\r": "\\r", "\n": "\\n", "\u2028": "\\u2028", "\u2029": "\\u2029"}
    return strip_terminal_controls(str(exc)).translate(str.maketrans(breaks))


@cli.command("init-custom-grader")
@_skill_argument
@click.option("--mode", type=CUSTOM_GRADING_MODE_CHOICE, default="default_plus_custom", show_default=True)
@click.option("--language", type=click.Choice(["python", "shell"]), default="python", show_default=True)
@click.option("--force", is_flag=True, help="Overwrite an existing top-level custom grader.")
@click.option(
    "--no-config", is_flag=True, help="Only create the grader file; do not create or update evals/config.yml."
)
def init_custom_grader(skill_path: Path, mode: str, language: str, force: bool, no_config: bool) -> None:
    """Create a BYOG custom grader starter under evals/."""
    from skillevaluator.tier3.commands import init_custom_grader as tier3_init_custom_grader

    try:
        exit_code = tier3_init_custom_grader(skill_path, mode=mode, language=language, force=force, no_config=no_config)
    except (ValueError, OSError) as exc:
        raise click.ClickException(_one_line_error(exc)) from exc
    raise SystemExit(exit_code)


@cli.command("init-harbor-task")
@_skill_argument
@click.option("--force", is_flag=True, help="Overwrite an existing starter case.")
@click.option("--case-id", default="case-001", show_default=True, help="Harbor case directory and eval entry id.")
@click.option(
    "--mode",
    type=GRADING_MODE_CHOICE,
    default="custom_only",
    show_default=True,
)
@click.option("--language", type=click.Choice(["python", "shell"]), default="python", show_default=True)
@click.option("--with-config", is_flag=True, help="Create or update evals/config.yml for native Harbor mode.")
def init_harbor_task(
    skill_path: Path,
    force: bool,
    case_id: str,
    mode: str,
    language: str,
    with_config: bool,
) -> None:
    """Create a BYOT Harbor starter template under evals/harbor/."""
    from skillevaluator.tier3.commands import init_harbor_task as tier3_init_harbor_task

    try:
        exit_code = tier3_init_harbor_task(
            skill_path, force=force, case_id=case_id, mode=mode, language=language, with_config=with_config
        )
    except (ValueError, OSError) as exc:
        raise click.ClickException(_one_line_error(exc)) from exc
    raise SystemExit(exit_code)


@cli.command()
@_skill_argument
@click.option("--results-dir", type=click.Path(file_okay=False, dir_okay=True, path_type=Path), default=None)
def compare(skill_path: Path, results_dir: Path | None) -> None:
    """Compare live evaluation results across agents."""
    from skillevaluator.tier3.commands import compare_results

    raise SystemExit(compare_results(skill_path, results_dir=results_dir))


@cli.command()
@_skill_argument
@click.option("--results-dir", type=click.Path(file_okay=False, dir_okay=True, path_type=Path), default=None)
def view(skill_path: Path, results_dir: Path | None) -> None:
    """Open the latest HTML live-evaluation report."""
    from skillevaluator.tier3.commands import view_results

    try:
        view_results(skill_path, results_dir=results_dir)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command("models")
@click.option("--limit", type=click.IntRange(min=1, max=100), default=10, show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
def models_command(limit: int, as_json: bool) -> None:
    """Check catalog reachability and list visible provider models."""
    from skillevaluator.model_commands import run_models_command

    raise SystemExit(run_models_command(limit=limit, as_json=as_json))


@cli.command("ui")
@click.option("--port", type=click.IntRange(1024, 65535), default=7865, show_default=True, help="Local browser port.")
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Directory for uploaded skills and saved runs.",
)
@click.option("--no-browser", is_flag=True, help="Print the local URL without opening a browser.")
def ui_command(port: int, data_dir: Path | None, no_browser: bool) -> None:
    """Open the guided local skill authoring and evaluation workbench.

    Install skillevaluator[ui] first. Add the tier3 extra for live agent runs.
    The UI binds only to 127.0.0.1 and needs no Node build or database.
    """
    from skillevaluator.studio.command import launch

    launch(port, data_dir, no_browser)


@cli.command("dashboard")
@click.argument("paths", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=None,
    help="Local port on 127.0.0.1 (default 8501, or the next free port).",
)
@click.option("--no-browser", is_flag=True, help="Start the server without opening a browser.")
def dashboard_command(paths: tuple[Path, ...], port: int | None, no_browser: bool) -> None:
    """Compare saved JSON reports or retained Tier 3 run directories in tables.

    Install skillevaluator[dashboard] first. With no PATHS, upload JSON reports
    in the browser. The server listens on 127.0.0.1; Ctrl+C stops it.
    """
    from skillevaluator.reporting.dashboard import launch_dashboard

    raise SystemExit(launch_dashboard(paths, port=port, no_browser=no_browser))


_DOCTOR_TIERS = ("1", "2", "3", "all")
# Options that apply only to some tiers. An explicit value for a tier that was
# not selected is rejected instead of being silently ignored.
_DOCTOR_OPTION_TIERS = {
    "checks": frozenset({"1"}),
    "timeout": frozenset({"1", "2"}),
    "verify_models": frozenset({"2", "3"}),
    "agents": frozenset({"3"}),
    "env_mode": frozenset({"3"}),
    "environment_kwarg": frozenset({"3"}),
    "agent_model": frozenset({"3"}),
    "backend": frozenset({"3"}),
}


def _doctor_tier_options(*, timeout_help: str):
    """Add the tier selection and Tier 1/2 options shared by doctor and health-check."""

    def decorate(func):
        func = click.option(
            "--timeout",
            default=DEFAULT_PROBE_TIMEOUT_SEC,
            show_default=True,
            type=_FiniteFloatRange(min=0, min_open=True, max=MAX_PROBE_TIMEOUT_SEC),
            help=timeout_help,
        )(func)
        func = click.option(
            "--checks",
            default=None,
            help="Tier 1 checks whose scanners to probe, named as in validate --checks (default: validate's checks).",
        )(func)
        return click.option(
            "--tier",
            type=click.Choice(_DOCTOR_TIERS),
            default="3",
            show_default=True,
            help="Readiness to check: 1 scanners, 2 embedding and LLM providers, 3 live evaluation, or all.",
        )(func)

    return decorate


def _json_option(func):
    """Add ``--json`` shared by doctor, health-check, and tier3 doctor."""
    return click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")(func)


def _tier3_doctor_options(func):
    """Add the Tier 3 options shared by doctor and tier3 doctor."""
    func = click.option(
        "--skill",
        type=click.Path(exists=True, file_okay=False, resolve_path=True, path_type=Path),
        help="Trusted skill directory for --verify-setup.",
    )(func)
    func = click.option(
        "--verify-setup",
        is_flag=True,
        help="Run the first selected task's setup in Harbor Docker without a model or grading. Requires --skill.",
    )(func)
    func = click.option(
        "--backend",
        default="harbor",
        show_default=True,
        type=click.Choice(["harbor", "nemo-gym"]),
        help="Tier 3 execution backend to check: Harbor, or NeMo Gym.",
    )(func)
    func = click.option("--agent-model", multiple=True, help="Per-agent model override, AGENT=MODEL.")(func)
    func = click.option(
        "--environment-kwarg",
        "--ek",
        multiple=True,
        help="Harbor environment constructor kwarg, KEY=VALUE. Repeat for multiple values; never pass secrets.",
    )(func)
    func = click.option("--env-mode", default="docker", show_default=True, type=ENV_MODE_CHOICE, metavar="MODE")(func)
    return click.option(
        "-a",
        "--agents",
        default=None,
        help=(
            "Comma-separated Tier 3 agents (claude aliases claude-code; hermes is experimental; pi is experimental). "
            f"Harbor Hermes requires Docker and NVIDIA Build. {NEMO_GYM_AGENTS_HELP}"
            "Default follows the provider: NVIDIA Build=opencode, OpenAI=codex, Anthropic=claude-code."
        ),
    )(func)


def _run_doctor(
    ctx: click.Context,
    *,
    tier: str,
    agents: str | None,
    env_mode: str,
    environment_kwarg: tuple[str, ...],
    checks: str | None = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SEC,
    agent_model: tuple[str, ...] = (),
    verify_models: bool = False,
    backend: str = "harbor",
    skill: Path | None = None,
    verify_setup: bool = False,
    as_json: bool = False,
) -> int:
    """Validate every option before any probe, then check each selected tier in order."""
    selected_tiers = ("1", "2", "3") if tier == "all" else (tier,)

    def explicit(name: str) -> bool:
        return ctx.get_parameter_source(name) not in (None, click.core.ParameterSource.DEFAULT)

    if verify_setup != (skill is not None):
        raise click.UsageError("Use --skill PATH and --verify-setup together.")
    if verify_setup:
        if tier != "3" or env_mode != "docker" or backend != "harbor":
            raise click.UsageError("--verify-setup requires --tier 3, --backend harbor and --env-mode docker.")
        for name in ("agents", "agent_model", "verify_models", "environment_kwarg"):
            if explicit(name):
                raise click.UsageError(f"--{name.replace('_', '-')} cannot be used with --verify-setup.")

    for name, tiers in _DOCTOR_OPTION_TIERS.items():
        if explicit(name) and tiers.isdisjoint(selected_tiers):
            raise click.UsageError(f"--{name.replace('_', '-')} does not apply to --tier {tier}.")
    if explicit("timeout") and selected_tiers == ("2",) and not verify_models:
        # Tier 2 stays offline unless --verify-models sends live requests, so
        # there is nothing for --timeout to bound.
        condition = " without --verify-models" if "verify_models" in ctx.params else ""
        raise click.UsageError(f"--timeout does not apply to --tier 2{condition}.")
    if "1" in selected_tiers:
        unknown = sorted(set(enabled_check_lineup(checks)) - RECOGNIZED_CHECKS)
        if unknown:
            raise click.BadParameter(f"unknown Tier 1 check(s): {', '.join(unknown)}", param_hint="'--checks'")
    parsed_environment_kwargs = (
        _parse_environment_kwargs_cli(environment_kwarg, env_mode=env_mode) if "3" in selected_tiers else {}
    )

    # Tiers are independent: a failed tier never hides the readiness of the next.
    if as_json:
        from rich.console import Console as _LogConsole

        route_logs_to(_LogConsole(stderr=True, emoji=False))
    collected: list[tuple[str, list[tuple[str, str, str]]]] = []
    exit_codes = []
    try:
        for selected in selected_tiers:
            if selected == "3":
                try:
                    if verify_setup:
                        from skillevaluator.tier3.harbor.setup_check import setup_readiness_rows
                    elif as_json:
                        from skillevaluator.tier3.commands import readiness_rows as collect_tier3
                    else:
                        from skillevaluator.tier3.commands import doctor as collect_tier3
                except ImportError as exc:
                    from skillevaluator.tier3.extras import is_missing_tier3_extra

                    if not is_missing_tier3_extra(exc):
                        raise
                    if as_json:
                        collected.append(("3", list(TIER3_EXTRA_MISSING_ROWS)))
                    else:
                        click.echo(TIER3_EXTRA_MISSING, err=True)
                    exit_codes.append(1)
                    continue

                if verify_setup and skill is not None:
                    rows = setup_readiness_rows(skill)
                    if as_json:
                        collected.append(("3", rows))
                    else:
                        print_readiness_table(rows, title="SkillEvaluator Doctor (skill setup)")
                    exit_codes.append(1 if failed_readiness(rows) else 0)
                    continue

                tier3_options = {
                    "agents": agents,
                    "env_mode": env_mode,
                    "environment_kwarg": environment_kwarg,
                    "verify_models": verify_models,
                    "agent_model": agent_model,
                    "environment_kwargs": parsed_environment_kwargs,
                    "backend": backend,
                }
                if as_json:
                    rows = collect_tier3(**tier3_options)
                    collected.append(("3", rows))
                    exit_codes.append(1 if failed_readiness(rows) else 0)
                else:
                    exit_codes.append(collect_tier3(**tier3_options))
            else:
                if as_json:
                    from skillevaluator.doctor import readiness_rows as collect_lower
                else:
                    from skillevaluator.doctor import doctor as collect_lower

                lower_options = {
                    "tier": selected,
                    "checks": checks,
                    "verify_models": verify_models,
                    "timeout": timeout,
                }
                if as_json:
                    rows = collect_lower(**lower_options)
                    collected.append((selected, rows))
                    exit_codes.append(1 if failed_readiness(rows) else 0)
                else:
                    exit_codes.append(collect_lower(**lower_options))
        if as_json:
            payload = readiness_payload(command=ctx.command.name, tiers=collected)
            click.echo(
                json.dumps(payload, ensure_ascii=json_needs_ascii(payload, getattr(sys.stdout, "encoding", None)))
            )
        return 1 if any(exit_codes) else 0
    finally:
        if as_json:
            route_logs_to(None)


@cli.command()
@_doctor_tier_options(
    timeout_help="Seconds allowed for each Tier 1 scanner probe and, with --verify-models, each Tier 2 live request."
)
@_tier3_doctor_options
@click.option(
    "--verify-models",
    is_flag=True,
    help=(
        "Make live credential-bearing requests: Tier 3 checks resolved agent-model catalog reachability; "
        "Tier 2 sends one embedding and one chat request."
    ),
)
@_json_option
@click.pass_context
def doctor(ctx: click.Context, **options: Any) -> None:
    """Check live-evaluation readiness, or select another tier with --tier."""
    raise SystemExit(_run_doctor(ctx, **options))


@click.command("doctor", cls=cli.command_class, context_settings=CONTEXT_SETTINGS)
@_tier3_doctor_options
@click.option(
    "--verify-models",
    is_flag=True,
    help="Check resolved agent-model catalog reachability with a live credential-bearing request.",
)
@_json_option
@click.pass_context
def tier3_doctor_command(ctx: click.Context, **options: Any) -> None:
    """Check live-evaluation runtime readiness."""
    raise SystemExit(_run_doctor(ctx, tier="3", **options))


@cli.command("health-check")
@_doctor_tier_options(timeout_help="Seconds allowed for each Tier 1 scanner probe.")
@click.option(
    "-a",
    "--agents",
    default=None,
    help="Agent list; default follows the configured provider.",
)
@click.option("--env-mode", default="docker", show_default=True, type=ENV_MODE_CHOICE, metavar="MODE")
@click.option(
    "--environment-kwarg",
    "--ek",
    multiple=True,
    help="Harbor environment constructor kwarg, KEY=VALUE. Repeat for multiple values; never pass secrets.",
)
@_json_option
@click.pass_context
def health_check(ctx: click.Context, **options: Any) -> None:
    """Quick readiness check for the CLI and selected live-eval backend, or another tier with --tier."""
    raise SystemExit(_run_doctor(ctx, **options))


@tier3.command("import-metrics")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    required=True,
    help="New directory for external-only JSON and Markdown reports; must not exist.",
)
def tier3_import_metrics(source: Path, output_dir: Path) -> None:
    """Report precomputed custom scores without executing tests or assigning standard scores."""
    from skillevaluator.reporting.external_metrics import import_external_metrics

    try:
        import_external_metrics(source, output_dir)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("Imported external observations; SkillEvaluator did not execute these tests.")
    click.echo(f"Reports: {output_dir / 'external_metrics.json'}, {output_dir / 'external_metrics.md'}")


@tier3.command("migrate-dataset")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--skill-name", default=None, help="Target skill identity; required when it cannot be inferred unambiguously."
)
@click.option(
    "--output",
    "destination",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write to a new JSON/YAML path. Omit to preview without writing.",
)
def tier3_migrate_dataset(source: Path, skill_name: str | None, destination: Path | None) -> None:
    """Preview a lossless dataset conversion, or write an explicit new destination."""
    from skillevaluator.tier3.dataset_migration import migrate_dataset

    try:
        result = migrate_dataset(source, skill_name=skill_name, destination=destination)
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    if destination is None:
        ensure_ascii = json_needs_ascii(result.dataset, getattr(sys.stdout, "encoding", None))
        click.echo(json.dumps(result.dataset, indent=2, ensure_ascii=ensure_ascii))
    else:
        click.echo(f"Wrote {len(result.dataset['evals'])} cases to {destination}; source preserved.")


@tier3.command("validate")
@_skill_argument
@click.option("--json", "as_json", is_flag=True, help="Emit JSON output.")
@click.option("--strict", is_flag=True, help="Treat warnings as failures.")
@click.option("--harbor-contract", is_flag=True, help="Validate Harbor task and reward contract.")
def tier3_validate(skill_path: Path, as_json: bool, strict: bool, harbor_contract: bool) -> None:
    """Validate Tier 3 evals/ and optional Harbor BYOT contract."""
    from skillevaluator.tier3.commands import validate_evals as tier3_validate_evals

    raise SystemExit(tier3_validate_evals(skill_path, as_json=as_json, strict=strict, harbor_contract=harbor_contract))


@tier3.command("compare-versions")
@_skill_argument
@click.option("--current", required=True, metavar="RUN", help="Current retained run id or latest.")
@click.option("--prior", required=True, metavar="RUN", help="Prior retained run id or latest different revision.")
@click.option("--results-dir", type=click.Path(file_okay=False, path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True, help="Print the comparison as JSON.")
def compare_versions_command(
    skill_path: Path, current: str, prior: str, results_dir: Path | None, as_json: bool
) -> None:
    """Compare two retained skill versions without execution or writes."""
    from skillevaluator.tier3.results_location import resolve_results_root
    from skillevaluator.tier3.version_comparison import compare_retained_runs, version_comparison_lines

    comparison = compare_retained_runs(resolve_results_root(skill_path, results_dir), current, prior)
    if as_json:
        click.echo(json.dumps(comparison, indent=2))
    else:
        from rich.table import Table
        from rich.text import Text

        for line in version_comparison_lines(comparison):
            console.print(Text(line))
        if comparison.get("status") == "available":
            table = Table("Agent", "Prior", "Current", "Delta", "Regression")
            for agent, values in comparison["agents"].items():
                table.add_row(
                    Text(agent),
                    f"{values['prior_overall']:.4f}",
                    f"{values['current_overall']:.4f}",
                    f"{values['delta']:+.4f}",
                    str(values["regression"]),
                )
            console.print(table)
    if comparison.get("status") != "available":
        raise click.exceptions.Exit(1)


@tier3.command("history")
@_skill_argument
@click.option("--results-dir", type=click.Path(file_okay=False, path_type=Path), default=None)
@click.option("--agent", default=None, help="Include only this agent's history.")
@click.option("--json", "as_json", is_flag=True, help="Print history as JSON.")
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Export to .json, .csv or .md outside the results root.",
)
def tier3_history(
    skill_path: Path, results_dir: Path | None, agent: str | None, as_json: bool, output: Path | None
) -> None:
    """List retained Skill Lift runs chronologically without execution."""
    from skillevaluator.tier3.history import collect_history, export_history, print_history
    from skillevaluator.tier3.results_location import iter_candidate_results_roots

    try:
        if output is not None:
            if output.suffix.lower() not in {".json", ".csv", ".md"}:
                raise click.UsageError("--output must end in .json, .csv or .md")
            if any(
                output.resolve().is_relative_to(root.resolve())
                for root in iter_candidate_results_roots(skill_path, results_dir, bundle_aware=True)
            ):
                raise click.UsageError("--output must be outside the results roots (history is read-only)")
        history = collect_history(skill_path, results_dir, agent)
        if output is not None:
            output.write_text(export_history(history, output.suffix.lower()), encoding="utf-8", newline="")
        if as_json:
            click.echo(export_history(history, ".json"), nl=False)
        else:
            print_history(history, console)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@tier3.command("feedback")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path))
@click.option(
    "--skill",
    "skill_path",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Evaluated skill directory; inferred from the run when omitted.",
)
def tier3_feedback(run_dir: Path, skill_path: Path | None) -> None:
    """Chat about one completed run's results and possible skill improvements."""
    from skillevaluator.tier3.commands import run_feedback_chat

    raise SystemExit(run_feedback_chat(run_dir, skill_path=skill_path))


@tier3.command("harbor-view")
@click.argument("jobs_dir", type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path))
def harbor_view(jobs_dir: Path) -> None:
    """Open retained Harbor job artifacts with Harbor's trajectory browser."""
    from skillevaluator.tier3.commands import harbor_view as tier3_harbor_view

    raise SystemExit(tier3_harbor_view(jobs_dir))


@tier3.command("improve")
@click.argument("skill_path", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--result",
    "result_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Explicit discovery run or result.json from an evaluation made with --harbor-keep-jobs.",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(path_type=Path),
    help="New directory for evidence, edits and candidate.",
)
@click.option(
    "--mode",
    type=click.Choice(["export", "llm", "deterministic", "agent-command"]),
    default="export",
    show_default=True,
)
@click.option("--edits", "edits_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model", help="Model used to propose edits in LLM mode.")
@click.option(
    "--include-agent-observations", is_flag=True,
    help="Include unverified final agent reports for source checks; these are not measured failures or improvement claims.",
)
@click.option(
    "--agent-command",
    help="Trusted local command with host filesystem and inherited environment access; not sandboxed. Invoked without a shell.",
)
@click.option(
    "--compass-patterns", "compass_patterns_path", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="patterns.json from tier3 compass on the same run; adds citable cross-case hypotheses.",
)
@click.option(
    "--activation-rca", is_flag=True,
    help="Classify why with-skill attempts skipped the skill (harness listing, first-turn reasoning) as citable evidence.",
)
def improve_skill(
    skill_path, result_path, output_dir, mode, edits_path, model, agent_command, include_agent_observations,
    compass_patterns_path, activation_rca,
):
    """Propose evidence-backed skill edits; evaluate candidates before accepting."""
    import shlex
    import subprocess

    from skillevaluator.inference.types import LLMClientError
    from skillevaluator.tier3.improve import prepare_improvement

    try:
        receipt = prepare_improvement(
            skill_path,
            result_path,
            output_dir,
            mode=mode,
            edits_path=edits_path,
            model=model,
            agent_command=shlex.split(agent_command) if agent_command else None,
            include_agent_observations=include_agent_observations,
            compass_patterns_path=compass_patterns_path,
            activation_rca=activation_rca,
        )
    except (ValueError, OSError, LLMClientError, subprocess.SubprocessError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(receipt, indent=2))


@tier3.command("compass")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--output-dir", required=True, type=click.Path(path_type=Path), help="Directory for traces, insights and patterns.json.")
@click.option("--model", help="Compass analysis model (LiteLLM name); defaults to COMPASS_MODEL.")
@click.option("--api-base", help="OpenAI-compatible endpoint; defaults to COMPASS_API_BASE.")
@click.option("--max-tokens", default=None, type=int, help="Compass output budget; defaults to COMPASS_MAX_TOKENS or 32768.")
def compass_run(run_dir, output_dir, model, api_base, max_tokens):
    """Find recurring cross-case behavior in a retained run with NeMo Compass (diagnostic only).

    Trace content is sent to the configured model. Results feed tier3 improve --compass-patterns.
    """
    import subprocess

    from skillevaluator.tier3.compass import run_compass

    try:
        result = run_compass(run_dir, output_dir, model=model, api_base=api_base, max_tokens=max_tokens)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps({key: value for key, value in result.items() if key != "patterns"}, indent=2))
    for pattern in result["patterns"]:
        cases = sorted({a["entry_id"] for a in pattern["attempts"]})
        click.echo(f"{pattern['id']}  {pattern['name']}  cases={','.join(cases)}")


@tier3.command("compare-improvement")
@click.argument("before", type=click.Path(exists=True, path_type=Path))
@click.argument("after", type=click.Path(exists=True, path_type=Path))
@click.option("--outcome-metric", multiple=True, help="Independent outcome check; repeat for multiple checks.")
@click.option("--output-dir", type=click.Path(path_type=Path), help="Write comparison.json and comparison.md.")
@click.option(
    "--proposal",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="tier3 improve output; also reports whether each edit's cited errors recurred.",
)
def compare_improvement(before, after, outcome_metric, output_dir, proposal):
    """Show case, lift, finding and cost changes between two retained runs."""
    from skillevaluator.tier3.improvement_signals import compare_runs, comparison_markdown

    try:
        if proposal:
            from skillevaluator.reporting.dashboard_improvements import load_skill_change

            change = load_skill_change(proposal, before, after, outcome_metrics=outcome_metric)
            comparison = {**change["comparison"], "proposal_issues": change["issues"]}
        else:
            comparison = compare_runs(before, after, outcome_metrics=outcome_metric)
        rendered = comparison_markdown(comparison)
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
            (output_dir / "comparison.md").write_text(rendered)
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(rendered)


@tier3.command("resume")
@click.argument("run", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--retry-error-type",
    "retry_error_types",
    multiple=True,
    help="Also rerun trials that failed with this Harbor exception type, e.g. NetworkConnectionError; repeatable.",
)
def resume_run(run, retry_error_types):
    """Rerun unfinished or infrastructure-failed trials of a retained run and re-collect its result."""
    from skillevaluator.tier3.resume import resume_run as resume_retained_run

    try:
        result = resume_retained_run(run, retry_error_types=retry_error_types)
    except (ValueError, OSError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(
        f"{result.get('execution_status')}: {result.get('scored_attempts')}/{result.get('expected_attempts')} attempts scored"
    )


# Expert aliases that intentionally share the same command implementations.
tier1.workflow = _tier1_workflow
tier1.add_command(copy.copy(_tier1_workflow), "validate")
tier1.add_command(quality_check, "quality-check")
tier1.add_command(rubric_eval, "rubric-eval")
tier1.add_command(security_scan, "security-scan")
tier1.add_command(pii_scan, "pii-scan")
tier1.add_command(lint_scripts, "lint-scripts")

tier2.add_command(similarity_check, "similarity-check")
tier2.add_command(context_optimization_check, "context-optimization-check")
tier2.add_command(dedup_scan, "dedup-scan")
tier2.workflow = _tier2_workflow

# The namespace registration stays visible; only the top-level duplicate is
# hidden (same underlying command, shared params and behavior).
_tier3_evaluate_visible = copy.copy(evaluate)
# The shallow copy shares the mutable params list; give the visible twin its
# own list so in-place registration on one can never leak into the other.
_tier3_evaluate_visible.params = list(evaluate.params)
_tier3_evaluate_visible.hidden = False
tier3.add_command(_tier3_evaluate_visible, "evaluate")
tier3.add_command(create_dataset, "create-eval-dataset")
tier3.add_command(init_custom_grader, "init-custom-grader")
tier3.add_command(init_harbor_task, "init-harbor-task")
tier3.add_command(compare, "compare")
tier3.add_command(view, "view")
tier3.add_command(tier3_doctor_command, "doctor")
tier3.add_command(
    build_evaluate_plugin_command(
        evaluate,
        console=console,
        command_class=tier3.command_class,
        context_settings=CONTEXT_SETTINGS,
    )
)
tier3.add_command(
    build_report_plugin_command(
        report_options=_report_options,
        console=console,
        resolve_output_dir=_resolve_report_output_location,
        command_class=tier3.command_class,
        context_settings=CONTEXT_SETTINGS,
    )
)

from skillevaluator.cli_report_diff import build_report_diff_command

cli.add_command(build_report_diff_command(cli.command_class, CONTEXT_SETTINGS))

from skillevaluator.tier3.decoy_commands import select_decoys_command
from skillevaluator.tier3.grader_validation import validate_grader

tier3.add_command(select_decoys_command, "select-decoys")
tier3.add_command(validate_grader, "validate-grader")

from skillevaluator.tier3.interaction_commands import interact_command

tier3.add_command(interact_command, "interact")

from skillevaluator.tier3.workflow import build_tier3_workflow, evaluate_with_snapshot_check, require_valid_tier3_source

tier3.workflow = build_tier3_workflow(evaluate)
cli.add_command(harbor_view, "harbor-view")

from skillevaluator.ci_onboarding import ci as ci_onboarding_group

cli.add_command(ci_onboarding_group)


if __name__ == "__main__":
    cli()
