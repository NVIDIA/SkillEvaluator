# SPDX-License-Identifier: Apache-2.0
"""Command that runs live agent evaluation on a prepared runtime package."""

from __future__ import annotations

import copy
import os
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.console import Console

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
            grant = parse_env_grant(value)
        except ValueError as exc:
            # The message names the grant's variable and host, never a value: none is read here.
            raise click.BadParameter(str(exc)) from exc
        # The run's own staging refuses these names in a server's headers; the probe must not send them either.
        # Imported here, with a grant to check, because the runner is slow to import.
        from skillevaluator.tier3.harbor.runner import is_operator_owned_or_provider_secret

        if is_operator_owned_or_provider_secret(grant.name):
            raise click.BadParameter(
                f"{grant.name} names a model-provider, agent or cloud credential, which cannot be granted."
            )
    return values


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


def print_run_summary(
    console: Console,
    engine_result: dict[str, Any],
    *,
    source: Path,
    block_on_incomplete: bool,
    probe_mcp: bool = False,
) -> None:
    """Say where the run was kept, why an incomplete package is incomplete, and how to read it again."""
    from skillevaluator.utils.redaction import redact_printable_text

    # Paths and reasons come from the bundle's own names and manifest: never print terminal controls.
    say = console_printer(console)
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

    if not isinstance(provenance, dict) or provenance.get("complete") is not False:
        return
    say("Package status: INCOMPLETE. Scores cover only the components that were staged:")
    for reason in provenance.get("incomplete_reasons") or ():
        say("  - " + redact_printable_text(str(reason), max_len=400))
    if block_on_incomplete:
        say("--block-on-incomplete is set, so this run exits with status 1.")
        raise click.exceptions.Exit(1)
    say("Pass --block-on-incomplete to fail a run in this state.")


def build_evaluate_plugin_command(
    evaluate: click.Command,
    *,
    console: Console,
    command_class: type[click.Command] = click.Command,
    context_settings: dict[str, Any] | None = None,
) -> click.Command:
    """Build the command from copies of the skill command's run options, minus those a bundle cannot honor."""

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
    @click.option(
        "--plugin-load",
        "plugin_load",
        type=click.Choice(PLUGIN_LOAD_CHOICES),
        default=None,
        help=(
            "How each agent receives the bundle: wrapper (the generated wrapper skill), native (the agent "
            "harness's own loader; refused before any trial for an agent or environment that cannot load "
            "natively) or auto (native where supported, otherwise the wrapper with the reason recorded; "
            "hermes stays on the wrapper). The baseline arm is not changed. Overrides plugin.load in "
            "evals/config.yml. Default: that setting, else wrapper."
        ),
    )
    @click.option(
        "--lift-mode",
        "lift_mode",
        type=click.Choice(LIFT_MODE_CHOICES),
        default=None,
        help=(
            "What to measure: effectiveness (the full bundle against a baseline), integration (the full bundle "
            "against its member skills), both, or ladder (both plus the bundle's loose parts, measured only for "
            "native Claude Code). Every extra arm repeats every case and attempt. Integration needs cross-component "
            "cases: without one it is refused, and both and ladder fall back to effectiveness. Overrides "
            "plugin.lift_mode in evals/config.yml. Default: that setting, else effectiveness."
        ),
    )
    @click.option(
        "--probe-mcp/--no-probe-mcp",
        "probe_mcp",
        default=None,
        help=(
            "Before the run, probe each URL MCP server the bundle declares from this host: initialize and "
            "tools/list only, no redirects or proxies, addresses pinned, and a private host only when --policy "
            "allows it (mcp.allowed_private_hosts). The probe gives the arguments signal each tool's input schema "
            "to check calls against and puts per-server proof in the report. Off by default; evals/config.yml "
            "cannot turn it on."
        ),
    )
    @click.option(
        "--probe-mcp-env",
        "probe_mcp_env",
        multiple=True,
        callback=check_probe_mcp_env,
        metavar="GRANT",
        help=(
            "Let the probe send a host environment variable in a header a URL server declares as ${NAME}. GRANT is "
            "NAME@SERVER (only that server), NAME=HOST (only URL servers at HOST) or a bare NAME (every URL server "
            "whose declared headers reference it, so prefer the other two). Repeatable, at most 64 grants of at most "
            "512 characters; requires --probe-mcp. The run prints which names would go to which host before any "
            "request, never the values."
        ),
    )
    @click.pass_context
    def evaluate_plugin(
        ctx: click.Context,
        policy_path: Path | None,
        profile: str | None,
        repo_root: Path | None,
        block_on_incomplete: bool,
        plugin_load: str | None,
        lift_mode: str | None,
        probe_mcp: bool | None,
        probe_mcp_env: tuple[str, ...],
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
        from skillevaluator.evaluation.options import PluginOptions
        from skillevaluator.tier3.plugin_preflight import LiftModeUsageError, announcer
        from skillevaluator.tier3.plugin_prepare import MissingDatasetError
        from skillevaluator.validators.policy import resolve_policy

        # Only the flag turns the probe on, so a grant given without it would never be used.
        if probe_mcp_env and not probe_mcp:
            raise click.UsageError("--probe-mcp-env requires --probe-mcp", ctx=ctx)
        try:
            policy = resolve_policy(profile=profile, policy_path=policy_path)
            plugin_options = PluginOptions(
                plugin_load=plugin_load,
                lift_mode=lift_mode,
                probe_mcp=probe_mcp,
                probe_mcp_env=probe_mcp_env,
                repo_root=repo_root,
                allowed_private_hosts=policy.mcp_allowed_private_hosts,
                hook_allowed_urls=policy.hook_allowed_urls,
                policy=policy,
            )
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
                probe_mcp=probe_mcp is True,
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
    evaluate_plugin.params = shared + evaluate_plugin.params
    return evaluate_plugin
