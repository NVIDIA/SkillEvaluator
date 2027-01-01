# SPDX-License-Identifier: Apache-2.0
"""The bundle's Tier 3 workflow on the command line.

Holds the new Tier 3 command, the run options it shares with ``validate``, and the runner ``validate`` uses.
"""

from __future__ import annotations

import contextlib
import copy
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from rich.console import Console

    from skillevaluator.evaluation.options import EvaluationOptions, PluginOptions
    from skillevaluator.models.result import ValidationResult
    from skillevaluator.validators.policy import ValidationPolicy

# Options of ``tier3 evaluate`` this command does not offer. The first three cannot work for a
# bundle (the workflow needs the Harbor backend and the with-bundle arm, and an autopilot dataset
# would be written into the authored tree). The rest would change the baseline or workspace
# identity the workflow fixes, or need a workspace mode the command cannot set.
_NOT_OFFERED = frozenset(
    {
        "backend",
        "skip_with_skill",
        "autopilot",
        "skill_workspace_mode",
        "reuse_baseline",
        "compare_to",
        "copy_repo",
        "include_skills",
    }
)

# What the ``--agents`` help of ``tier3 evaluate`` says about ``--backend nemo-gym``. This command does not
# offer ``--backend``, so its copy of the option leaves the sentence out.
NEMO_GYM_AGENTS_HELP = "NeMo Gym uses its configured model endpoint. "

# Same values and order as ``skillevaluator.tier3.plugin_native.PLUGIN_LOAD_CHOICES`` and the lift modes
# ``PluginOptions`` accepts, which this module does not import so the command stays cheap to load; a test keeps
# them in step.
PLUGIN_LOAD_CHOICES = ("wrapper", "native", "auto")
LIFT_MODE_CHOICES = ("effectiveness", "integration", "both", "ladder")

NO_DATASET_GUIDANCE = (
    "No evaluation cases were found for this bundle. Add evals/evals.json at the bundle root "
    "(it replaces the member skills' datasets), or add an evals/evals.json to one or more member "
    "skills (their datasets are combined)."
)


# Why no verdict was measured, for a run that did not ask for the ladder and one that did.
_NO_VERDICT = {
    False: (
        "a verdict needs --lift-mode ladder with native Claude Code loading. The report's Paired comparisons "
        "section has the lift of the bundle over its member skills."
    ),
    True: "the loose-parts arm did not run, so integration could not be separated from the parts.",
}


def check_probe_mcp_env(ctx: click.Context, param: click.Parameter, values: tuple[str, ...]) -> tuple[str, ...]:
    """Refuse malformed, unbounded or provider-credential grants when the command line is parsed, before any request."""
    from skillevaluator.evaluation.options import MAX_PROBE_MCP_ENV_GRANT_CHARS, MAX_PROBE_MCP_ENV_GRANTS
    from skillevaluator.tier3.mcp_proof import parse_env_grant

    if len(values) > MAX_PROBE_MCP_ENV_GRANTS:
        raise click.BadParameter(f"at most {MAX_PROBE_MCP_ENV_GRANTS} grants are accepted; got {len(values)}.")
    for value in values:
        if len(value) > MAX_PROBE_MCP_ENV_GRANT_CHARS:
            raise click.BadParameter(
                f"each grant is at most {MAX_PROBE_MCP_ENV_GRANT_CHARS} characters; got one of {len(value)}."
            )
        try:
            parse_env_grant(value)
        except ValueError as exc:
            # The message names the grant's variable and host, never a value: none is read here.
            raise click.BadParameter(str(exc)) from exc
    return values


_PLUGIN_LOAD_HELP = (
    "How each agent receives the bundle: wrapper (the generated wrapper skill), native (the agent "
    "harness's own loader; refused before any trial for an agent or environment that cannot load "
    "natively) or auto (native where supported, otherwise the wrapper with the reason recorded; "
    "hermes stays on the wrapper). The baseline arm is not changed. Overrides plugin.load in "
    "evals/config.yml. Default: that setting, else wrapper."
)
_LIFT_MODE_HELP = (
    "What to measure: effectiveness (the full bundle against a baseline), integration (the full bundle "
    "against its member skills), both, or ladder (both plus the bundle's loose parts, measured only for "
    "native Claude Code). Every extra arm repeats every case and attempt. Integration needs cross-component "
    "cases: without one it is refused, and both and ladder fall back to effectiveness. Overrides "
    "plugin.lift_mode in evals/config.yml. Default: that setting, else effectiveness."
)
_PROBE_MCP_HELP = (
    "Before the run, probe each URL MCP server the bundle declares from this host: initialize and "
    "tools/list only, no redirects or proxies, addresses pinned, and a private host only when --policy "
    "allows it (mcp.allowed_private_hosts). The probe gives the arguments signal each tool's input schema "
    "to check calls against and puts per-server proof in the report. Off by default; evals/config.yml "
    "cannot turn it on."
)
_PROBE_MCP_ENV_HELP = (
    "Let the probe send a host environment variable in a header a URL server declares as ${NAME}. GRANT is "
    "NAME@SERVER (only that server), NAME=HOST (only URL servers at HOST) or a bare NAME (any URL server "
    "with a fully granted header that references it). Repeatable, at most 64 grants of at most "
    "512 characters; requires --probe-mcp. The run prints which names would go to which host before any "
    "request, never the values."
)
_TRIAL_RETRIES_HELP = (
    "Run the evaluation again, up to this many times (0 to 5), when every trial of every arm failed only "
    "because an agent's setup could not reach the network; any other failure is never retried. Overrides "
    "harbor.trial_retries in evals/config.yml. Default: that setting, else 0."
)

# The run options a bundle takes, declared once for ``tier3 evaluate-plugin`` and ``validate``: (the
# ``PluginOptions`` field, the click declaration, the click settings). The order is the order of both
# commands' help. A new option needs a row here and a ``PluginOptions`` field, and nothing else, as long as its
# default is ``None`` or ``()``: an option counts as given when it is not, so use a tri-state ``--x/--no-x`` and
# not a plain flag.
_BUNDLE_RUN_OPTIONS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "plugin_load",
        "--plugin-load",
        {"type": click.Choice(PLUGIN_LOAD_CHOICES), "default": None, "help": _PLUGIN_LOAD_HELP},
    ),
    (
        "lift_mode",
        "--lift-mode",
        {"type": click.Choice(LIFT_MODE_CHOICES), "default": None, "help": _LIFT_MODE_HELP},
    ),
    (
        "skip_skill_deps",
        "--skip-skill-deps/--install-skill-deps",
        {
            "default": None,
            "help": (
                "Skip automatic pip and apt installs from staged skills in every bundle arm. "
                "Verifier dependencies and custom Dockerfile instructions still run. "
                "Overrides plugin.skip_skill_deps in evals/config.yml. Default is to install."
            ),
        },
    ),
    ("probe_mcp", "--probe-mcp/--no-probe-mcp", {"default": None, "help": _PROBE_MCP_HELP}),
    (
        "probe_mcp_env",
        "--probe-mcp-env",
        {"multiple": True, "callback": check_probe_mcp_env, "metavar": "GRANT", "help": _PROBE_MCP_ENV_HELP},
    ),
    ("trial_retries", "--trial-retries", {"type": click.IntRange(0, 5), "default": None, "help": _TRIAL_RETRIES_HELP}),
)
BUNDLE_RUN_OPTION_NAMES = tuple(name for name, _, _ in _BUNDLE_RUN_OPTIONS)


def bundle_run_options(**attributes: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that adds the bundle run options to a command, in the table's order.

    ``attributes`` go to every option, so ``validate`` can pass its grouped option class and help section while
    ``tier3 evaluate-plugin`` passes none. The command's function takes them as keyword arguments.
    """

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        # click lists a command's options in the reverse of the order the decorators are applied.
        for name, declaration, settings in reversed(_BUNDLE_RUN_OPTIONS):
            func = click.option(declaration, name, **settings, **attributes)(func)
        return func

    return decorate


def bundle_run_given(bundle_run: Mapping[str, Any]) -> bool:
    """Whether any bundle run option was given: an explicit off value such as ``--no-probe-mcp`` counts."""
    return any(value not in (None, ()) for value in bundle_run.values())


def require_probe_for_grants(ctx: click.Context, bundle_run: Mapping[str, Any]) -> None:
    """Only the flag turns the probe on, so a grant given without it would never be used."""
    if bundle_run.get("probe_mcp_env") and not bundle_run.get("probe_mcp"):
        raise click.UsageError("--probe-mcp-env requires --probe-mcp", ctx=ctx)


def build_plugin_options(
    bundle_run: Mapping[str, Any], *, repo_root: Path | None, policy: ValidationPolicy
) -> PluginOptions:
    """The run controls of a bundle: the bundle run options, the repository root and what the policy allows."""
    from skillevaluator.evaluation.options import PluginOptions

    return PluginOptions(
        **bundle_run,
        repo_root=repo_root,
        allowed_private_hosts=policy.mcp_allowed_private_hosts,
        hook_allowed_urls=policy.hook_allowed_urls,
        policy=policy,
    )


def quote_argument(value: object) -> str:
    """Quote one literal argument for PowerShell on Windows or a POSIX shell elsewhere."""
    text = str(value)
    if os.name != "nt":
        return shlex.quote(text)
    # PowerShell also treats typographic single quotes as string delimiters.
    escaped = text.translate(str.maketrans({mark: mark * 2 for mark in "'\u2018\u2019\u201a\u201b"}))
    return f"'{escaped}'"


def console_printer(console: Console) -> Callable[[str], None]:
    """A line printer for text that comes from the bundle or the run: terminal controls are stripped."""
    from skillevaluator.utils.rich_markup import strip_terminal_controls

    def say(text: str) -> None:
        console.print(strip_terminal_controls(text), markup=False, highlight=False, soft_wrap=True)

    return say


def print_load_decisions(say: Callable[[str], None], provenance: dict[str, Any]) -> None:
    """Say how each agent received the bundle, and why an agent that was asked for native loading did not."""
    from skillevaluator.utils.redaction import redact_printable_text

    decisions = provenance.get("load_decisions")
    if not isinstance(decisions, dict) or not decisions:
        return
    requested = provenance.get("load")
    say(f"Bundle loading (requested: {requested}):" if isinstance(requested, str) else "Bundle loading:")
    for agent, decision in decisions.items():
        if not isinstance(decision, dict) or not isinstance(decision.get("mode"), str):
            continue
        mode = decision["mode"]
        if mode == "native":
            adapter = decision.get("adapter")
            label = f" ({adapter})" if isinstance(adapter, str) and adapter else ""
            components = decision.get("components")
            if isinstance(components, dict) and components and "native" not in components.values():
                # An adapter that only adds a load census to the wrapper task (hermes) loads nothing natively.
                say(f"  {agent}: wrapper components{label}; nothing loaded natively")
            else:
                say(f"  {agent}: native{label}")
        elif requested == "auto":
            # Auto asked for the agent's own loader and used the wrapper instead: the reason says why.
            reason = redact_printable_text(str(decision.get("reason") or ""), max_len=400)
            say(f"  {agent}: wrapper (fell back): {reason}")
        else:
            say(f"  {agent}: wrapper")


def print_lift_results(say: Callable[[str], None], engine_result: dict[str, Any]) -> None:
    """Say what the run found about integration, read from the retained eligibility rows.

    Only a run that asked for more than effectiveness has anything to say. The retained rows hold ``yes``, ``no``
    or nothing for a flag. A verdict exists only when the loose-parts arm ran (native Claude Code), so any other
    run says that none was measured and why.
    """
    from skillevaluator.utils.redaction import redact_printable_text

    provenance = engine_result.get("plugin_provenance")
    report = engine_result.get("plugin_runtime_report")
    mode = provenance.get("lift_mode") if isinstance(provenance, dict) else None
    if mode in (None, "effectiveness"):
        return
    sections = report.get("sections") if isinstance(report, dict) else None
    for section in sections if isinstance(sections, list) else ():
        if not isinstance(section, dict) or section.get("key") != "eligibility":
            continue
        for row in section.get("rows") or ():
            if not isinstance(row, list) or len(row) < 5 or not isinstance(row[1], str):
                continue
            agent, measure, eligible, verdict, reason = row[:5]
            detail = redact_printable_text(str(reason), max_len=400) if reason else ""
            if measure.startswith(("Integration lift", "Wrapper effect")):
                if eligible is None and verdict is None:
                    say(f"Integration verdict ({agent}): not measured; " + _NO_VERDICT[mode == "ladder"])
                elif eligible == "yes":
                    say(f"Integration verdict ({agent}): {verdict}")
                else:
                    say(f"Integration verdict ({agent}): {verdict or 'not measured'}; not eligible: {detail}")
            elif measure == "Loose-parts control" and mode == "ladder":
                say(f"Loose parts ({agent}): {verdict}: {detail}")


def print_mcp_proof(say: Callable[[str], None], engine_result: dict[str, Any]) -> None:
    """One line per URL MCP server with the proof status the report holds, then the report's headline.

    Read from the retained MCP proof section, so the console says what the report says: the host probe's result,
    updated with what the agent's calls showed.
    """
    from skillevaluator.utils.redaction import redact_printable_text

    report = engine_result.get("plugin_runtime_report")
    sections = report.get("sections") if isinstance(report, dict) else None
    for section in sections if isinstance(sections, list) else ():
        if not isinstance(section, dict) or section.get("key") != "mcp":
            continue
        rows = [
            row
            for row in section.get("rows") or ()
            if isinstance(row, list) and len(row) >= 4 and isinstance(row[0], str)
        ]
        for row in rows:
            server, status, _tools, detail = row[:4]
            reason = f" ({redact_printable_text(str(detail), max_len=400)})" if detail else ""
            say(f"MCP proof {redact_printable_text(server, max_len=120)}: {status}{reason}")
        notes = section.get("notes") or ()
        headline = next((note for note in notes if isinstance(note, str) and note.endswith("proven reachable")), None)
        if rows and headline:
            say(f"MCP proof: {headline}")


def print_run_facts(
    say: Callable[[str], None],
    engine_result: dict[str, Any],
    *,
    source: Path,
    probe_mcp: bool = False,
) -> None:
    """Say how the bundle was loaded, what the run found, where it was kept and how to read it again."""
    provenance = engine_result.get("plugin_provenance")
    if isinstance(provenance, dict):
        print_load_decisions(say, provenance)
    print_lift_results(say, engine_result)
    if probe_mcp:
        # Without the probe every server is only declared, and the report already says so.
        print_mcp_proof(say, engine_result)
    # A run that failed before it wrote a run directory has nothing to read later.
    if run_dir_value := engine_result.get("run_dir"):
        run_dir = Path(str(run_dir_value))
        say(f"Run directory: {run_dir}")
        for label, key in (("HTML report", "report_path"), ("Benchmark card", "benchmark_path")):
            if value := engine_result.get(key):
                say(f"{label}: {value}")
        # Runs sit at <results>/<bundle folder>/<timestamp>; the read commands take the results folder.
        folder = quote_argument(run_dir.parent.parent)
        say(f"Read this run later with the results folder: --results-dir {folder}")
        if os.name == "nt":
            say("PowerShell commands:")
        for command in ("view", "compare", "history"):
            say(f"  skillevaluator tier3 {command} {quote_argument(source)} --results-dir {folder}")
        say(f"  skillevaluator tier3 report-plugin {quote_argument(run_dir)} -r cli")


def print_incomplete_package(say: Callable[[str], None], provenance: object) -> bool:
    """Say that the package was incomplete and why, and return whether it was."""
    from skillevaluator.utils.redaction import redact_printable_text

    if not isinstance(provenance, dict) or provenance.get("complete") is not False:
        return False
    say("Package status: INCOMPLETE. Scores cover only the components that were staged:")
    for reason in provenance.get("incomplete_reasons") or ():
        say("  - " + redact_printable_text(str(reason), max_len=400))
    return True


def print_run_summary(
    console: Console,
    engine_result: dict[str, Any],
    *,
    source: Path,
    block_on_incomplete: bool,
    probe_mcp: bool = False,
) -> None:
    """Say where the run was kept, why an incomplete package is incomplete, and how to read it again."""
    # Paths and reasons come from the bundle's own names and manifest: never print terminal controls.
    say = console_printer(console)
    print_run_facts(say, engine_result, source=source, probe_mcp=probe_mcp)
    if not print_incomplete_package(say, engine_result.get("plugin_provenance")):
        return
    if block_on_incomplete:
        say("--block-on-incomplete is set, so this run exits with status 1.")
        raise click.exceptions.Exit(1)
    say("Pass --block-on-incomplete to fail a run in this state.")


@dataclass(frozen=True)
class BundleTier3:
    """What ``validate`` hands its Tier 3 step to run a bundle through the live bundle workflow.

    ``announce`` receives the lines the run says before its first trial (the arms it will launch, and what
    the MCP host probe will send), and ``on_result`` the engine's result as soon as the run returns, so the
    caller can say how the run went even when the result cannot be scored.
    """

    plugin_options: PluginOptions
    name: str
    announce: Callable[[str], None] | None = None
    on_result: Callable[[dict[str, Any]], None] | None = None


def run_bundle_tier3(
    options: EvaluationOptions,
    bundle: BundleTier3,
    *,
    block_on_agent_eval: bool,
    progress_reporter: Any = None,
) -> ValidationResult:
    """Run the live bundle workflow for ``validate`` and return its Tier 3 result.

    A refusal, a failed run and an unreadable result each become a Tier 3 result rather than an exception, so
    Tier 1 and Tier 2 and the combined report are never lost. The result is read from the run directory the
    engine returned, never from the newest run in the results folder.
    """
    from skillevaluator.cli_core import resolve_plugin_path
    from skillevaluator.evaluation import EvaluationService
    from skillevaluator.evaluation.tier3_report import (
        advisory_skip_result,
        agent_eval_result_from_engine_run,
        dataset_required_result,
    )
    from skillevaluator.reporting.plugin_reports import attach_saved_plugin_evidence
    from skillevaluator.tier3.evals_spec import CheckResult
    from skillevaluator.tier3.plugin_preflight import announcer
    from skillevaluator.tier3.plugin_prepare import MissingDatasetError
    from skillevaluator.utils.redaction import redact_printable_text

    root = resolve_plugin_path(options.skill_path)
    announcing = announcer.set(bundle.announce) if bundle.announce is not None else None
    try:
        service = EvaluationService()
        engine_result = service.evaluate_plugin(
            options, plugin_options=bundle.plugin_options, progress_reporter=progress_reporter
        )
    except MissingDatasetError:
        return dataset_required_result(
            root / "evals" / "evals.json",
            [CheckResult("evals/evals.json", "missing", NO_DATASET_GUIDANCE)],
            blocking=block_on_agent_eval,
            skill_name=bundle.name,
            source_kind="plugin",
        )
    except Exception as exc:
        # Any other refusal (a blocked package, an option the engine cannot honor, an unset provider) is a skip.
        return advisory_skip_result(f"Tier 3 live evaluation skipped: {exc}", skill_name=bundle.name)
    finally:
        if announcing is not None:
            announcer.reset(announcing)

    engine = engine_result if isinstance(engine_result, dict) else None
    if engine is not None and bundle.on_result is not None:
        bundle.on_result(engine)

    result: ValidationResult | None = None
    if failure := service.failure_reason(engine_result):
        if engine is not None and engine.get("agents"):
            # One agent crashed and another scored: that is still a run, and its scores are kept.
            with contextlib.suppress(Exception):
                result = agent_eval_result_from_engine_run(root, engine, env_mode=options.env_mode)
        if result is None:
            result = advisory_skip_result(f"Tier 3 live evaluation did not complete: {failure}", skill_name=bundle.name)
            attach_saved_plugin_evidence(result, None, engine)
        else:
            errors = engine.get("execution_errors") or engine.get("error") or []
            if isinstance(errors, str):
                errors = [errors]
            messages = [str(error) for error in errors if str(error).strip()] if isinstance(errors, list) else []
            for message in dict.fromkeys(messages or [failure]):
                # The normalizer already carries the engine's errors: add each only once.
                if message not in result.errors:
                    result.add_error(message)
    else:
        try:
            result = agent_eval_result_from_engine_run(root, engine, env_mode=options.env_mode)
        except Exception as exc:
            result = advisory_skip_result(f"Tier 3 result normalization failed: {exc}", skill_name=bundle.name)
            attach_saved_plugin_evidence(result, None, engine)
            return result
        if result is None:
            result = advisory_skip_result(
                "Tier 3 live evaluation produced no parseable results.", skill_name=bundle.name
            )
            # A run that scored nothing still ran: keep its runtime evidence, as a failed run does.
            attach_saved_plugin_evidence(result, None, engine)
            return result

    provenance = (engine or {}).get("plugin_provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    warnings = (engine or {}).get("warnings") or ()
    notes = [
        *(provenance.get("incomplete_reasons") or ()),
        *([warnings] if isinstance(warnings, str) else warnings),
        *(
            provenance[key]
            for key in ("publication_error", "cleanup_error", "runtime_report_render_error")
            if key in provenance
        ),
    ]
    for note in notes:
        # Reasons and errors come from the bundle's manifest and the run: bounded, and never a credential.
        text = redact_printable_text(str(note), max_len=400)
        if text and text not in result.warnings:
            result.add_warning(text)
    return result


def bundle_rows(facts: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The (label, text) rows the compact Tier 3 block adds for a bundle run: how it was loaded, and where it is."""
    from skillevaluator.reporting.console_ui import sanitize_tier3_console_text

    rows: list[tuple[str, str]] = []
    provenance = facts.get("plugin_provenance")
    if isinstance(provenance, dict):
        text = f"loading {provenance.get('load')} · lift {provenance.get('lift_mode')}"
        if provenance.get("complete") is False:
            count = len(provenance.get("incomplete_reasons") or ())
            text += f" · INCOMPLETE: {count} reason{'' if count == 1 else 's'}, see report"
        rows.append(("bundle", text))
    for label, key in (("run", "run_dir"), ("card", "benchmark_path")):
        if value := facts.get(key):
            rows.append((label, str(value)))
    return [(label, sanitize_tier3_console_text(text, limit=400)) for label, text in rows]


def check_bundle_tier3_request(
    ctx: click.Context,
    *,
    plugin_scan: bool,
    agent_eval: bool,
    autopilot_requested: bool,
    include_skills: tuple[Path, ...],
    copy_repo: bool,
    skip_baseline: bool,
    bundle_run: Mapping[str, Any],
    repo_root: Path | None,
    policy: ValidationPolicy,
) -> PluginOptions | None:
    """Refuse a request ``validate`` cannot honor for a bundle's Tier 3 before any work starts.

    Returns the run controls for the live bundle workflow when the target is a bundle and Tier 3 is on, and
    ``None`` otherwise. Bundle run options given for any other target are a usage error. Given for a bundle
    that does not run Tier 3, they are ignored, as every other Tier 3 option is.
    """
    if not plugin_scan:
        if given := _given_flags(bundle_run):
            verb = "requires" if len(given) == 1 else "require"
            raise click.UsageError(f"{', '.join(given)} {verb} a bundle target (--type plugin).", ctx=ctx)
        return None
    if not agent_eval:
        return None
    # The command offers none of these: autopilot would write a dataset into the authored tree, and the
    # others change the workspace the workflow fixes.
    if autopilot_requested:
        raise click.UsageError(
            "--autopilot does not apply to a bundle: tier3 evaluate-plugin generates no dataset. "
            "A bundle's cases come from evals/ at its root or from its member skills.",
            ctx=ctx,
        )
    for flag, given in (("--include-skills", bool(include_skills)), ("--copy-repo", copy_repo)):
        if given:
            raise click.UsageError(
                f"{flag} is not offered for a bundle's Tier 3 run: tier3 evaluate-plugin does not take it.", ctx=ctx
            )
    if bundle_run.get("lift_mode") in {"both", "ladder"} and skip_baseline:
        from skillevaluator.tier3.plugin_preflight import LiftModeUsageError, require_baseline_for_lift

        try:
            require_baseline_for_lift(bundle_run["lift_mode"], skip_baseline)
        except LiftModeUsageError as exc:
            raise click.UsageError(str(exc), ctx=ctx) from exc
    try:
        return build_plugin_options(bundle_run, repo_root=repo_root, policy=policy)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def _given_flags(bundle_run: Mapping[str, Any]) -> list[str]:
    """The flags a user wrote for the bundle run options that have a value, the off form for a flag set to False."""
    flags = []
    for name, declaration, _ in _BUNDLE_RUN_OPTIONS:
        value = bundle_run.get(name)
        if bundle_run_given({name: value}):
            on, _, off = declaration.partition("/")
            flags.append(off if off and value is False else on)
    return flags


def build_evaluate_plugin_command(
    evaluate: click.Command,
    *,
    console: Console,
    command_class: type[click.Command] = click.Command,
    context_settings: dict[str, Any] | None = None,
) -> click.Command:
    """Build the command from copies of the skill command's run options, minus those a bundle cannot honor."""
    bundle_names = tuple(name for name, _, _ in _BUNDLE_RUN_OPTIONS)

    @click.command("evaluate-plugin", context_settings=context_settings, cls=command_class)
    @click.option(
        "--policy",
        "policy_path",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        default=None,
        help="Custom policy YAML overlaid on top of --profile. Decides which static findings stop the run.",
    )
    @click.option(
        "--profile",
        default=None,
        help=(
            "Validation policy: default or registry (external is a compatibility alias for default). "
            "Default: $SKILLEVALUATOR_PROFILE, then default."
        ),
    )
    @click.option(
        "--repo-root",
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        default=None,
        help="Repository root for same-repository component references.",
    )
    @click.option(
        "--block-on-incomplete",
        is_flag=True,
        help="Exit with status 1 when referenced skills or rules were not staged (default: print the reasons, exit 0).",
    )
    @bundle_run_options()
    @click.pass_context
    def evaluate_plugin(
        ctx: click.Context,
        policy_path: Path | None,
        profile: str | None,
        repo_root: Path | None,
        block_on_incomplete: bool,
        **run_options: Any,
    ) -> None:
        """Run Tier 3 live agent evaluation on a prepared runtime package.

        PATH is the bundle root, any supported manifest file, or '.'. The command prepares a
        private wrapper from the unchanged authored tree and compares the with-bundle arm
        against a baseline arm; --plugin-load has each agent's own loader stage the bundle
        instead, --lift-mode adds arms that compare the bundle with its member skills, and
        --probe-mcp checks from this host that the bundle's URL MCP servers answer.
        Results go to the results/ folder of the bundle root unless --results-dir (or
        SKILLEVALUATOR_RESULTS_DIR) names another folder; use one outside the bundle in CI.
        """
        from skillevaluator.cli_core import resolve_plugin_path
        from skillevaluator.tier3.plugin_preflight import LiftModeUsageError, announcer
        from skillevaluator.tier3.plugin_prepare import MissingDatasetError
        from skillevaluator.validators.policy import resolve_policy

        # The bundle run options are the workflow's; ``tier3 evaluate`` has none of them.
        bundle_run = {name: run_options.pop(name) for name in bundle_names}
        require_probe_for_grants(ctx, bundle_run)
        try:
            policy = resolve_policy(profile=profile, policy_path=policy_path)
            plugin_options = build_plugin_options(bundle_run, repo_root=repo_root, policy=policy)
        except (OSError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        # Keep an explicitly selected manifest for discovery. Saved-run commands take its bundle root.
        target = run_options["skill_path"].absolute()
        source = resolve_plugin_path(target)
        run_options["skill_path"] = target

        def report_run(engine_result: dict[str, Any]) -> None:
            print_run_summary(
                console,
                engine_result,
                source=source,
                block_on_incomplete=block_on_incomplete,
                probe_mcp=bundle_run["probe_mcp"] is True,
            )

        announcing = announcer.set(console_printer(console))
        try:
            # Options this command does not offer take the defaults ``tier3 evaluate`` gives them.
            ctx.invoke(evaluate, **run_options, plugin_options=plugin_options, on_result=report_run)
        except click.ClickException as exc:
            if isinstance(exc.__cause__, MissingDatasetError):
                raise click.ClickException(NO_DATASET_GUIDANCE) from exc.__cause__
            if isinstance(exc.__cause__, LiftModeUsageError):
                raise click.UsageError(str(exc.__cause__), ctx=ctx) from exc.__cause__
            raise
        finally:
            announcer.reset(announcing)

    shared = [copy.copy(param) for param in evaluate.params if param.name not in _NOT_OFFERED]
    for param in shared:
        if param.name == "skill_path":
            # Keep the path lexical: resolving it would follow a link or turn a manifest file into its target.
            param.type = click.Path(exists=True, path_type=Path)
            param.metavar = "PATH"
        elif param.name == "agents":
            param.help = param.help.replace(NEMO_GYM_AGENTS_HELP, "")
    evaluate_plugin.params = shared + evaluate_plugin.params
    return evaluate_plugin
