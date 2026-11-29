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

# Same values and order as ``skillevaluator.tier3.plugin_native.PLUGIN_LOAD_CHOICES``, which this module does not
# import so the command stays cheap to load; a test keeps the two in step.
PLUGIN_LOAD_CHOICES = ("wrapper", "native", "auto")

NO_DATASET_GUIDANCE = (
    "No evaluation cases were found for this bundle. Add evals/evals.json at the bundle root "
    "(it replaces the member skills' datasets), or add an evals/evals.json to one or more member "
    "skills (their datasets are combined)."
)


def quote_argument(value: object) -> str:
    """Quote one literal argument for PowerShell on Windows or a POSIX shell elsewhere."""
    text = str(value)
    if os.name != "nt":
        return shlex.quote(text)
    # PowerShell also treats typographic single quotes as string delimiters.
    escaped = text.translate(str.maketrans({mark: mark * 2 for mark in "'\u2018\u2019\u201a\u201b"}))
    return f"'{escaped}'"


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


def print_run_summary(
    console: Console,
    engine_result: dict[str, Any],
    *,
    source: Path,
    block_on_incomplete: bool,
) -> None:
    """Say where the run was kept, why an incomplete package is incomplete, and how to read it again."""
    from skillevaluator.utils.redaction import redact_printable_text
    from skillevaluator.utils.rich_markup import strip_terminal_controls

    def say(text: str) -> None:
        # Paths and reasons come from the bundle's own names and manifest: never print terminal controls.
        console.print(strip_terminal_controls(text), markup=False, highlight=False, soft_wrap=True)

    provenance = engine_result.get("plugin_provenance")
    if isinstance(provenance, dict):
        print_load_decisions(say, provenance)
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
    @click.pass_context
    def evaluate_plugin(
        ctx: click.Context,
        policy_path: Path | None,
        profile: str | None,
        repo_root: Path | None,
        block_on_incomplete: bool,
        plugin_load: str | None,
        **run_options: Any,
    ) -> None:
        """Run Tier 3 live agent evaluation on a prepared runtime package.

        PATH is the bundle root, any supported manifest file, or '.'. The command prepares a
        private wrapper from the unchanged authored tree and compares the with-bundle arm
        against a baseline arm; --plugin-load has each agent's own loader stage the bundle
        instead. Results go to the results/ folder of the bundle root unless --results-dir (or
        SKILLEVALUATOR_RESULTS_DIR) names another folder; use one outside the bundle in CI.
        """
        from skillevaluator.cli_core import resolve_plugin_path
        from skillevaluator.evaluation.options import PluginOptions
        from skillevaluator.tier3.plugin_prepare import MissingDatasetError
        from skillevaluator.validators.policy import resolve_policy

        try:
            policy = resolve_policy(profile=profile, policy_path=policy_path)
            plugin_options = PluginOptions(
                plugin_load=plugin_load,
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
            )

        try:
            # Options this command does not offer take the defaults ``tier3 evaluate`` gives them.
            ctx.invoke(evaluate, **run_options, plugin_options=plugin_options, on_result=report_run)
        except click.ClickException as exc:
            if isinstance(exc.__cause__, MissingDatasetError):
                raise click.ClickException(NO_DATASET_GUIDANCE) from exc.__cause__
            raise

    shared = [copy.copy(param) for param in evaluate.params if param.name not in _NOT_OFFERED]
    for param in shared:
        if param.name == "skill_path":
            # Keep the path lexical: resolving it would follow a link or turn a manifest file into its target.
            param.type = click.Path(exists=True, path_type=Path)
            param.metavar = "PATH"
    evaluate_plugin.params = shared + evaluate_plugin.params
    return evaluate_plugin
