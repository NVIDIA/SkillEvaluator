# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparation for the direct Tier 3 workflow, sharing the expert evaluator."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from pathlib import Path
from typing import Any, TypedDict

import click

from skillevaluator.tier3.extras import require_harbor


def _require_regular_file(path: Path, *, optional: bool = False) -> None:
    """Reject linked or special authored files before a parser can open them."""
    from skillevaluator.utils.secure_fs import stat_is_link_or_reparse

    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if optional:
            return
        raise ValueError(f"Required skill file is missing: {path}") from None
    if stat_is_link_or_reparse(metadata) or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise ValueError(f"Skill input must be a regular non-linked file: {path}")


def _validate_skill_root(skill_path: Path) -> None:
    from skillevaluator.utils.secure_fs import stat_is_link_or_reparse

    metadata = skill_path.lstat()
    if stat_is_link_or_reparse(metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"Skill root must be a real directory: {skill_path}")
    _require_regular_file(skill_path / "SKILL.md")


def _reject_legacy_datasets(skill_path: Path) -> None:
    """Refuse legacy discovery before it can escape the evaluator snapshot."""
    from skillevaluator.tier3.dataset_utils import DATASET_EXTENSIONS
    from skillevaluator.utils.secure_fs import stat_is_link_or_reparse

    legacy = skill_path / "eval"
    try:
        metadata = legacy.lstat()
    except FileNotFoundError:
        return
    migrate = (
        "Direct Tier 3 requires evals/evals.*; migrate legacy eval/dataset.* "
        "to evals/evals.* before running this workflow."
    )
    if stat_is_link_or_reparse(metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(migrate)
    for extension in DATASET_EXTENSIONS:
        try:
            (legacy / f"dataset{extension}").lstat()
        except FileNotFoundError:
            continue
        raise ValueError(migrate)


@contextmanager
def _report_source_paths(source_path: Path, snapshot: Path) -> Iterator[None]:
    """Name the authored files in validation errors from a private evaluator snapshot."""
    from skillevaluator.tier3.evals_config import EvalsConfigError
    from skillevaluator.utils.rich_markup import single_line_text

    try:
        yield
    except (ValueError, click.UsageError) as exc:
        message = str(exc).replace(str(snapshot), single_line_text(str(source_path)))
        if message == str(exc):
            raise
        if isinstance(exc, click.UsageError):
            raise click.UsageError(message, ctx=exc.ctx) from None
        if isinstance(exc, EvalsConfigError):
            raise EvalsConfigError(message) from None
        raise ValueError(message) from None


@contextmanager
def _source_snapshot(skill_path: Path) -> Iterator[Path]:
    """Read authored evaluator inputs only through the engine's secure snapshot."""
    from skillevaluator.tier3.dataset_utils import DATASET_EXTENSIONS
    from skillevaluator.tier3.evals_config import CONFIG_FILENAMES
    from skillevaluator.tier3.harbor.adapter import private_evaluator_skill_snapshot

    _reject_legacy_datasets(skill_path)
    evals_dir = skill_path / "evals"
    if evals_dir.is_symlink() or (evals_dir.exists() and not evals_dir.is_dir()):
        raise ValueError(f"evals directory must be a real directory inside the skill: {evals_dir}")
    if not evals_dir.exists():
        yield skill_path
        return
    # The engine snapshot selects one dataset/config; refuse ambiguous authored
    # inputs before that selection. Inspect names only, never their contents.
    for label, names in (
        ("datasets", tuple(f"evals{extension}" for extension in DATASET_EXTENSIONS)),
        ("config files", CONFIG_FILENAMES),
    ):
        present = [path for name in names if (path := evals_dir / name).exists() or path.is_symlink()]
        if len(present) > 1:
            raise ValueError(f"multiple eval {label} found: " + ", ".join(str(path) for path in present))
    with private_evaluator_skill_snapshot(skill_path) as snapshot:
        yield snapshot


def _resolve_workflow_environment_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    """Parse CLI environment kwargs and resolve effective backend kwargs."""
    from skillevaluator.tier3.evals_config import parse_environment_kwarg_overrides
    from skillevaluator.tier3.harbor.runner import _resolve_environment_kwargs

    raw_cli_kwargs = params.get("environment_kwarg") or params.get("environment_kwargs") or ()
    parsed_environment_kwargs = parse_environment_kwarg_overrides(raw_cli_kwargs, env_mode=params["env_mode"])
    return _resolve_environment_kwargs(
        params["env_mode"],
        cli_kwargs=parsed_environment_kwargs,
    )


def arm_conflict(
    skip_baseline: bool, skip_with_skill: bool, reuse_baseline: str | None, compare_to: str | None
) -> str | None:
    """Check the requested evaluation arms before either CLI path can generate a dataset."""
    if skip_baseline and skip_with_skill:
        return "--skip-baseline and --skip-with-skill are mutually exclusive (no arm would run)"
    if reuse_baseline and (skip_baseline or skip_with_skill):
        return "--reuse-baseline is mutually exclusive with --skip-baseline and --skip-with-skill"
    if compare_to and skip_with_skill:
        return "--compare-to is mutually exclusive with --skip-with-skill"
    return None


class _HarborPrerequisites(TypedDict):
    environment_kwargs: dict[str, Any]
    agent_models: dict[str, list[str]]


def _preflight_options(
    skill_path: Path, params: dict[str, Any], *, harbor_runtime: bool = True
) -> _HarborPrerequisites:
    """Reject known configuration errors before generating a paid dataset.

    ``harbor_runtime=False`` keeps the backend-neutral checks but skips the Harbor agent
    runtime and credential plan, for backends that run their own agent harness.
    """
    from skillevaluator.cli import _evaluated_source_from_options
    from skillevaluator.provider_config import resolve_llm_provider
    from skillevaluator.tier3.commands import parse_agent_model_overrides, resolve_agents, validate_agents
    from skillevaluator.tier3.evals_config import (
        _validate_config,
        load_evals_config,
    )
    from skillevaluator.tier3.harbor.runner import (
        _decoy_workspace_skills,
        _model_for_agent,
        _resolve_agent_runtime_plan,
        _resolve_runtime_env,
        _workspace_skills,
    )

    if conflict := arm_conflict(
        params.get("skip_baseline", False),
        params.get("skip_with_skill", False),
        params.get("reuse_baseline"),
        params.get("compare_to"),
    ):
        raise ValueError(conflict)
    from skillevaluator.tier3.case_selection import active_case_selection

    # Reject conflicting selectors before any paid dataset generation.
    _patterns, _rerun, _limit, conflict = active_case_selection(
        case_ids=params.get("case_ids"),
        rerun_failed=params.get("rerun_failed"),
        max_cases=params.get("max_cases"),
    )
    if conflict:
        raise ValueError(conflict)
    provider = resolve_llm_provider()
    config, config_path = load_evals_config(skill_path)
    effective = deepcopy(config)
    effective.setdefault("schema_version", 1)
    harbor = effective.setdefault("harbor", {})
    if params.get("case_ids") or params.get("rerun_failed") or params.get("max_cases") is not None:
        # A CLI case selector overrides both config selectors, as the runner does.
        harbor.pop("cases", None)
        harbor.pop("max_cases", None)
    for name in (
        "n_attempts",
        "pass_threshold",
        "stop_on_pass",
        "n_concurrent",
        "max_agents",
        "max_cases",
        "max_agent_tokens",
        "max_judge_calls",
        "max_attempts_total",
        "max_cost_usd",
        "price_file",
        "timeout_multiplier",
        "agent_runtime_preflight",
        "tolerate_baseline_timeouts",
        "custom_dockerfile_mode",
    ):
        if params.get(name) is not None:
            harbor[name] = str(params[name]) if name == "price_file" else params[name]
    for resource in ("cpus", "memory_mb", "storage_mb"):
        if params.get(f"override_{resource}") is not None:
            harbor.setdefault("resources", {})[resource] = params[f"override_{resource}"]
    for cli_name, group in (("grading_mode", "grading"), ("skill_workspace_mode", "skill_workspace")):
        if params.get(cli_name) is not None:
            effective.setdefault(group, {})["mode"] = params[cli_name]
    _validate_config(effective, config_path or skill_path / "evals" / "config.yml")
    resolved_environment_kwargs = _resolve_workflow_environment_kwargs(params)
    if harbor.get("stop_on_pass", False) and harbor.get("n_attempts", 1) == 1:
        raise ValueError("stop_on_pass requires n_attempts > 1")
    if harbor.get("pre_agent_setup") and not params.get("skip_baseline"):
        if params.get("skip_with_skill"):
            raise ValueError(
                "harbor.pre_agent_setup/setup_commands cannot run in a baseline-only run (--skip-with-skill); "
                "the baseline arm must stay isolated from skill-owned setup commands"
            )
        raise ValueError(
            "harbor.pre_agent_setup/setup_commands cannot run in a paired evaluation; "
            "use --skip-baseline for a with-skill-only run"
        )

    workspace = effective.get("skill_workspace", {})
    # Match the expert callback: CLI paths are relative to the caller, while
    # authored config paths remain relative to the target skill's parent.
    cli_includes = [path.resolve() for path in params["include_skills"]]
    include_values = [*workspace.get("include", []), *cli_includes]
    if include_values and workspace.get("mode", "isolated") != "group":
        raise ValueError("include_skills requires skill_workspace.mode=group")
    if "decoy_manifest" in workspace:
        _decoy_workspace_skills(
            params["skill_path"],
            workspace,
            workspace.get("mode", "isolated"),
            cli_includes,
        )
    else:
        _workspace_skills(params["skill_path"].resolve(), include_values)

    agents = resolve_agents(params["agents"], provider=provider.provider, harbor_runtime=harbor_runtime)
    if not agents:
        raise ValueError("Select at least one agent with --agents.")
    if not harbor_runtime and params["agents"] is None:
        from skillevaluator.tier3.nemo_gym.backend import task_mcp_config_errors

        # The early Gym preflight cannot check transport compatibility before the default agent is resolved.
        errors = task_mcp_config_errors(
            skill_path,
            agents,
            harbor.get("task_source", "auto"),
            harbor.get("max_cases"),
            grading_mode=(effective.get("grading") or {}).get("mode", "default"),
            pre_agent_setup=harbor.get("pre_agent_setup"),
        )
        if errors:
            raise ValueError("; ".join(errors))
    # The cloned expert callback receives an explicit, canonical selection so
    # preparation, prerequisite checks, progress, and execution cannot diverge.
    params["agents"] = ",".join(agents)
    unknown = validate_agents(agents)
    if unknown:
        raise ValueError("Unknown agent(s): " + ", ".join(unknown))
    overrides = parse_agent_model_overrides(params["agent_model"])
    unselected = sorted(set(overrides) - set(agents))
    if unselected:
        raise ValueError("--agent-model provided for agent(s) not selected by --agents: " + ", ".join(unselected))
    resolution = {
        agent: _model_for_agent(
            agent,
            cli_model=(overrides.get(agent) or [params["model"]])[0],
            config_agents=harbor.get("agents", {}),
            provider=provider,
        )
        for agent in agents
    }
    runtime_env, errors = _resolve_runtime_env(harbor.get("runtime_env"), env_mode=params["env_mode"])
    if errors:
        raise ValueError("; ".join(errors))
    if harbor_runtime:
        _resolve_agent_runtime_plan(
            provider=provider,
            agents=agents,
            models={agent: value[0] for agent, value in resolution.items()},
            configured_runtime_env=runtime_env,
            env_mode=params["env_mode"],
            model_sources={agent: value[1] for agent, value in resolution.items()},
            environment_kwargs=resolved_environment_kwargs,
        )
    _evaluated_source_from_options(
        params["evaluated_source_repository"],
        params["evaluated_source_revision"],
        params["evaluator_container_revision"],
    )
    return {
        "environment_kwargs": resolved_environment_kwargs,
        "agent_models": {agent: [model] for agent, (model, _source) in resolution.items()},
    }


def _preflight_environment(
    params: dict[str, Any],
    *,
    environment_kwargs: dict[str, Any] | None = None,
    agent_models: dict[str, list[str]] | None = None,
) -> None:
    """Check installed runtimes and backend configuration without an agent run."""
    from skillevaluator.tier3.commands import parse_agents
    from skillevaluator.tier3.harbor.runner import _check_prerequisites

    # These preflights contact a remote control plane or cluster. Leave those
    # probes in the execution engine instead of running them before generation.
    if params["env_mode"] in {"ack", "cwsandbox", "langsmith", "openshift", "wandb"}:
        return
    resolved_environment_kwargs = (
        _resolve_workflow_environment_kwargs(params) if environment_kwargs is None else environment_kwargs
    )
    errors = _check_prerequisites(
        env_mode=params["env_mode"],
        agents=parse_agents(params["agents"]),
        environment_kwargs=resolved_environment_kwargs,
        agent_models=agent_models,
    )
    if errors:
        raise ValueError("; ".join(errors))


def nemo_gym_preflight_errors(skill_path: Path, params: dict[str, Any]) -> list[str]:
    """Return every option, config and setting error the NeMo Gym backend would reject, before any dataset work."""
    from skillevaluator.tier3.commands import parse_agents
    from skillevaluator.tier3.nemo_gym.backend import (
        MODEL_URL_ENV,
        model_url_credential_error,
        nemo_gym_bin,
        nemo_gym_capability_errors,
        nemo_gym_cli_error,
        nemo_gym_config_errors,
        nemo_gym_settings_errors,
    )

    agents = parse_agents(params.get("agents"))
    errors = nemo_gym_capability_errors(
        agents=agents,
        env_mode=params["env_mode"],
        grading_mode=params.get("grading_mode"),
        harbor_keep_jobs=bool(params.get("harbor_keep_jobs")),
        stop_on_pass=bool(params.get("stop_on_pass")),
        custom_dockerfile_mode=params.get("custom_dockerfile_mode"),
        copy_repo=bool(params.get("copy_repo")),
        environment_kwargs=dict.fromkeys(params.get("environment_kwarg") or (), ""),
        override_storage_mb=params.get("override_storage_mb"),
        agent_runtime_preflight=bool(params.get("agent_runtime_preflight")),
        timeout_multiplier=params.get("timeout_multiplier"),
        run_options=params,
    ) + nemo_gym_config_errors(
        skill_path,
        agents=agents,
        stop_on_pass=params.get("stop_on_pass"),
        timeout_multiplier=params.get("timeout_multiplier"),
        agent_runtime_preflight=params.get("agent_runtime_preflight"),
        custom_dockerfile_mode=params.get("custom_dockerfile_mode"),
        run_options=params,
    )
    errors += nemo_gym_settings_errors()
    for url in (os.environ.get(MODEL_URL_ENV, "").strip(), str(params.get("model") or "")):
        if url and (url_error := model_url_credential_error(url)) and url_error not in errors:
            errors.append(url_error)
    if os.environ.get(MODEL_URL_ENV, "").strip() and not params.get("model") and params.get("agents"):
        from skillevaluator.tier3.commands import parse_agent_model_overrides
        from skillevaluator.tier3.evals_config import EvalsConfigError, load_evals_config

        try:
            overrides = parse_agent_model_overrides(tuple(params.get("agent_model") or ()))
            config_agents = (load_evals_config(skill_path)[0].get("harbor") or {}).get("agents") or {}
        except (ValueError, EvalsConfigError):
            config_agents = None  # Reported by the option and config checks.
        if config_agents is not None and (
            missing := [
                agent
                for agent in agents
                if not overrides.get(agent) and not (config_agents.get(agent) or {}).get("model")
            ]
        ):
            errors.append(
                f"{MODEL_URL_ENV} is set, so also choose a model it serves "
                f"(--model, --agent-model, or harbor.agents.<agent>.model) for: {', '.join(missing)}"
            )
    for name in ("override_cpus", "override_memory_mb"):
        value = params.get(name)
        if value is not None and value <= 0:
            errors.append(f"--{name.replace('_', '-')} must be greater than 0")
    gym = nemo_gym_bin()
    if gym is None:
        errors.append("--backend nemo-gym needs the NeMo Gym CLI: set SKILL_EVAL_NEMO_GYM_BIN to its `gym` executable")
    elif not errors and (cli_error := nemo_gym_cli_error(gym, agents=agents)):
        errors.append(cli_error)
    return errors


def _preflight_nemo_gym(skill_path: Path, params: dict[str, Any]) -> None:
    """Reject options and config the NeMo Gym backend cannot honor, before the dataset step."""
    errors = nemo_gym_preflight_errors(skill_path, params)
    if errors:
        raise click.UsageError("; ".join(errors))
    # The same backend-neutral checks Harbor runs, without Harbor's own agent runtime plan.
    try:
        _preflight_options(skill_path, params, harbor_runtime=False)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def _preflight_source(source_path: Path, params: dict[str, Any]) -> _HarborPrerequisites | None:
    """Validate snapshot options and return the Harbor prerequisite inputs, if applicable."""
    with _report_source_paths(params["skill_path"], source_path):
        if params.get("backend") == "nemo-gym":
            # Gym agents use the NeMo Gym model endpoint, not Harbor's runtime credentials.
            _preflight_nemo_gym(source_path, params)
            return None
        return _preflight_options(source_path, params)


def _prepare_dataset(skill_path: Path, *, source_path: Path, progress: str = "auto") -> None:
    """Reuse valid authored sources; create one starter case only when absent."""
    from skillevaluator.cli import _ensure_autopilot_dataset
    from skillevaluator.tier3.commands import _validate_existing_scaffold_state
    from skillevaluator.tier3.dataset_utils import find_eval_file
    from skillevaluator.tier3.evals_spec import validate_tier3_source

    def validate(snapshot: Path, *, allow_missing: bool = False) -> bool:
        with _report_source_paths(skill_path, snapshot):
            evals_dir = snapshot / "evals"
            _validate_existing_scaffold_state(snapshot, evals_dir)
            source, checks = validate_tier3_source(snapshot)
            if allow_missing:
                missing = source == "missing" or (source == "evals_json" and find_eval_file(snapshot) is None)
                if missing and not (evals_dir / "harbor").exists():
                    return False
            _raise_on_source_errors(checks)
            return True

    if validate(source_path, allow_missing=True):
        click.echo("Tier 3: reusing the existing evaluation source unchanged.", err=True)
        return
    _require_regular_file(skill_path / "SKILL.md")
    _require_regular_file(skill_path / "evals" / "EVAL.md", optional=True)
    _ensure_autopilot_dataset(skill_path, progress=progress)
    with _source_snapshot(skill_path) as generated_source:
        validate(generated_source)


def _raise_on_source_errors(checks: list[Any]) -> None:
    errors = [f"{check.path}: {check.message}" for check in checks if check.status in {"error", "missing"}]
    if errors:
        raise ValueError("Invalid Tier 3 evaluation source: " + "; ".join(errors))


_SNAPSHOT_CHECK: ContextVar[Path | None] = ContextVar("tier3_snapshot_check", default=None)


def require_valid_tier3_source(source_path: Path) -> None:
    """Apply the dataset checks of this workflow, before any prompt or task, to a private snapshot like the runner's.

    The snapshot holds only the source the runner selects, so a dataset beside a native task is not checked and an
    unused ``evals/harbor/`` is never read. Messages name the user's files, not the snapshot's.
    """
    from skillevaluator.tier3.harbor.adapter import private_evaluator_skill_snapshot

    if not (source_path / "evals").is_dir():
        return  # no source: the engine reports it
    with private_evaluator_skill_snapshot(source_path) as snapshot, _report_source_paths(source_path, snapshot):
        _require_valid_snapshot(snapshot)


def evaluate_with_snapshot_check(evaluate: Callable[..., Any], options: Any, **kwargs: Any) -> Any:
    """Call ``evaluate`` so that the runner applies the same checks to the snapshot it builds tasks from."""
    token = _SNAPSHOT_CHECK.set(Path(options.skill_path).resolve())
    try:
        return evaluate(options, **kwargs)
    finally:
        _SNAPSHOT_CHECK.reset(token)


@contextmanager
def checked_run_snapshot(skill_path: Path) -> Iterator[Path]:
    """Open the runner's private snapshot; inside ``evaluate_with_snapshot_check`` for this skill, check it first."""
    from skillevaluator.tier3.harbor.adapter import private_evaluator_skill_snapshot

    with private_evaluator_skill_snapshot(skill_path) as snapshot:
        if _SNAPSHOT_CHECK.get() == Path(skill_path).resolve():
            with _report_source_paths(skill_path, snapshot):
                _require_valid_snapshot(snapshot)
        yield snapshot


def _require_valid_snapshot(snapshot: Path) -> None:
    from skillevaluator.tier3.commands import _validate_existing_scaffold_state
    from skillevaluator.tier3.dataset_utils import find_eval_file
    from skillevaluator.tier3.evals_spec import _validate_dataset_contents, validate_tier3_source
    from skillevaluator.tier3.harbor.adapter import find_evals_file

    source, checks = validate_tier3_source(snapshot)
    dataset = find_evals_file(snapshot)
    if source in {"missing", "evals_json"} and dataset is not None and dataset != find_eval_file(snapshot):
        checks = []  # evals/dataset.json(l): the checks below find datasets as evals.*, so give them a copy
        _validate_dataset_contents(dataset, checks, skill_path=snapshot)
        _raise_on_source_errors(checks)
        with tempfile.TemporaryDirectory() as copy_root:
            shutil.copyfile(dataset, Path(copy_root) / f"evals{dataset.suffix}")
            _validate_existing_scaffold_state(Path(copy_root), Path(copy_root), blank_ok=True)
        return
    if source == "missing" or (source == "evals_json" and dataset is None):
        return  # the engine reports a missing source
    checks = [check for check in checks if check.message != "Harbor dataset manifest is required."]  # runner writes it
    _raise_on_source_errors(checks)  # first, so a dataset that does not parse is named
    if source == "evals_json":
        _validate_existing_scaffold_state(snapshot, snapshot / "evals", blank_ok=True)


def build_tier3_workflow(evaluate_command: click.Command) -> click.Command:
    """Clone the expert command with automatic dataset preparation enabled.

    Keeping its parameters and callback preserves evaluation options, result
    rendering, and failure exit semantics without another evaluation engine.
    """
    command = copy(evaluate_command)
    command.params = [copy(param) for param in evaluate_command.params]
    command.hidden = False
    command.help = (
        "Run Tier 3 live agent evaluation. Reuse an existing valid dataset or "
        "create one starter case when the dataset is missing, then compare "
        "execution with and without the skill. Review generated cases before "
        "using them as a benchmark."
    )
    for param in command.params:
        if param.name == "autopilot":
            param.hidden = True
        elif param.name == "skill_path" and isinstance(param.type, click.Path):
            param.type = copy(param.type)
            param.type.resolve_path = False
    original_callback = evaluate_command.callback
    if original_callback is None:
        raise ValueError("The Tier 3 evaluation command must have a callback.")

    def workflow(**params: Any) -> Any:
        require_harbor()
        try:
            _validate_skill_root(params["skill_path"])
            params["skill_path"] = params["skill_path"].resolve()
            with _source_snapshot(params["skill_path"]) as source_path:
                prerequisites = _preflight_source(source_path, params)
                if prerequisites is not None:
                    _preflight_environment(params, **prerequisites)
                _prepare_dataset(params["skill_path"], source_path=source_path, progress=params["progress"])
        except ImportError as exc:
            raise click.ClickException(
                "Tier 3 dependencies are not installed. Install skillevaluator[tier3] and try again."
            ) from exc
        except (OSError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        params["autopilot"] = False
        return original_callback(**params)

    command.callback = workflow
    return command
