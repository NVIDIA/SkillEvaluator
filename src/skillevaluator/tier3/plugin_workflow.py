# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public plugin workflow over shared preparation and execution."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skillevaluator.utils.redaction import redact_printable_text
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot
from skillevaluator.utils.structured_data import StructuredDataError

if TYPE_CHECKING:
    from skillevaluator.evaluation.options import EvaluationOptions, PluginOptions

MAX_CONFIG_BYTES = 256 * 1024


def _load_config(root: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    from skillevaluator.tier3.evals_config import (
        CONFIG_FILENAMES,
        EvalsConfigError,
        _parse_config_text,
        _validate_config,
    )

    config: dict[str, Any] = {}
    controls: dict[str, bytes] = {}
    relative = Path("evals")
    try:
        with SecureRoot(root) as reader:
            for name in CONFIG_FILENAMES:
                relative = Path("evals") / name
                if os.path.lexists(root / relative):
                    raw, _ = reader.read_bytes(relative, MAX_CONFIG_BYTES)
                    # The engine's parser: a YAML error names the file, line, column and problem.
                    parsed = _parse_config_text(raw.decode("utf-8-sig"), root / relative)
                    if not isinstance(parsed, dict):
                        raise EvalsConfigError(f"{root / relative}: plugin eval config must be a nonempty mapping")
                    config = _validate_config(parsed, root / relative)
                    break
            for name in ("grader.py", "grader.sh", "tests/grader.py", "tests/grader.sh"):
                relative = Path("evals") / name
                if os.path.lexists(root / relative):
                    controls[name], _ = reader.read_bytes(relative, MAX_CONFIG_BYTES)
    except (SecurePathError, OSError, UnicodeError, StructuredDataError) as exc:
        raise EvalsConfigError(
            f"Cannot read bounded plugin eval configuration or grader {relative.as_posix()}: {exc}"
        ) from exc
    return config, controls


def _check_results_location(source: Path, results: Path) -> None:
    """Refuse run output inside the source where its publication digest would count it.

    The digest skips only ``results/`` and, when ``evals/`` already exists,
    ``evals/results/``. Output anywhere else in the source would change the
    digest between run start and run end.
    """
    from skillevaluator.tier3.harbor.adapter import _path_is_canonically_contained, _path_is_excluded
    from skillevaluator.utils.path_security import canonicalize_trusted_root_alias

    # Match the digest and output-directory validation for trusted platform
    # aliases such as macOS /var. Keep other symlinks visible to those checks.
    source = canonicalize_trusted_root_alias(source.absolute())
    results = canonicalize_trusted_root_alias(results.expanduser().absolute())
    if not _path_is_excluded(results, (source,)):
        return
    allowed = [source / "results"]
    if (source / "evals").is_dir() and not (source / "evals").is_symlink():
        allowed.append(source / "evals" / "results")
    if not any(_path_is_canonically_contained(results, root) for root in allowed):
        raise ValueError(
            "A results root inside the plugin source must be under its results/ directory, or under "
            f"evals/results/ when evals/ exists; use an external --results-dir otherwise: {results}"
        )


def _cases_the_run_will_use(
    entries: list[Any],
    *,
    options: EvaluationOptions,
    harbor: Mapping[str, Any],
    results_dir: Path,
    agents: Sequence[str],
    expected_skill_name: str | None = None,
) -> list[Any]:
    """Keep the dataset rows the Harbor run will stage.

    ``--case`` and ``harbor.cases`` match the ids the wrapper stages
    (``DatasetCase.case_id``: ``{member}-{id}`` for a member dataset,
    ``case-NNN`` for an id-less row), the ids the runner and the reports use,
    as shell globs in dataset order. ``--rerun-failed`` keeps the cases
    ``agents`` failed, errored, or left unscored in the prior run's with-skill
    arm. Otherwise ``--max-cases`` (else ``harbor.max_cases``) samples the same
    skills and controls as the wrapper.
    """
    from skillevaluator.tier3.case_selection import (
        active_case_selection,
        failed_case_ids,
        match_case_ids,
        resolve_retained_run,
    )

    patterns, rerun, limit, conflict = active_case_selection(
        case_ids=options.case_ids,
        rerun_failed=options.rerun_failed,
        max_cases=options.max_cases,
        harbor_cases=harbor.get("cases"),
        harbor_max_cases=harbor.get("max_cases"),
    )
    if conflict:
        raise ValueError(conflict)
    if rerun is None and patterns is None:
        from skillevaluator.tier3.plugin_prepare import sample_plugin_cases

        return sample_plugin_cases(entries, limit)
    known = [case.case_id for case in entries if case.case_id is not None]
    if rerun is not None:
        source = resolve_retained_run(results_dir, rerun)
        matched = match_case_ids(
            failed_case_ids(source, agents, expected_skill_name=expected_skill_name),
            known,
            unknown_label="failed case id",
            literal=True,
            unknown_hint="the dataset changed since that run",
        )
    else:
        matched = match_case_ids(patterns or [], known)
    chosen = set(matched)
    return [case for case in entries if case.case_id in chosen]


def _pin_rerun_source(options: EvaluationOptions, results_dir: Path, plugin_root: Path) -> EvaluationOptions:
    """Resolve ``--rerun-failed`` once to a concrete retained run.

    A setup-only failure retries the engine with the same options. Left as
    ``latest``, that retry would resolve to the run that just failed setup
    instead of the run the readiness check read. Runs live under the
    per-plugin root the engine writes to, not the shared ``results_dir``.
    """
    if options.rerun_failed is None:
        return options
    from skillevaluator.tier3.case_selection import resolve_retained_run
    from skillevaluator.tier3.results_location import resolve_results_root

    source = resolve_retained_run(resolve_results_root(plugin_root, results_dir), options.rerun_failed)
    return replace(options, rerun_failed=str(source.resolve()))


def evaluate_plugin(
    options: EvaluationOptions,
    *,
    plugin_options: PluginOptions,
    evaluate: Callable[[EvaluationOptions], dict[str, Any]],
) -> dict[str, Any]:
    """Prepare, run and retain one plugin using the existing engine boundary."""
    import yaml

    from skillevaluator.models.result import Severity
    from skillevaluator.plugin_inventory import plugin_inventory_for_root
    from skillevaluator.provider_config import resolve_llm_provider
    from skillevaluator.tier3.commands import parse_agents, resolve_agents, validate_agents
    from skillevaluator.tier3.dataset_utils import DATASET_EXTENSIONS
    from skillevaluator.tier3.evals_config import workspace_include_path
    from skillevaluator.tier3.nemo_gym.backend import HARBOR_BACKEND, normalize_backend
    from skillevaluator.tier3.plugin_comparisons import ComparisonOptions
    from skillevaluator.tier3.plugin_evidence import EvidenceOptions, RuntimeEvidenceObserver, probe_targets
    from skillevaluator.tier3.plugin_execution import evaluate_prepared_plugin
    from skillevaluator.tier3.plugin_native import apply_native_refusals, resolve_plugin_load
    from skillevaluator.tier3.plugin_preflight import (
        announcer,
        check_dataset,
        choose_lift_mode,
        plan_arms,
        probe_plan_lines,
        require_baseline_for_lift,
        setting_lines,
    )
    from skillevaluator.tier3.plugin_prepare import SourceIdentity, prepare_runtime_package, read_dataset_entries
    from skillevaluator.tier3.results_location import plugin_results_directory
    from skillevaluator.validators.private_plugin_schema import validate_inventory_schema

    if normalize_backend(options.backend) != HARBOR_BACKEND:
        raise ValueError("Plugin evaluation requires --backend harbor; other backends cannot load plugin components")
    if options.skip_with_skill:
        raise ValueError("Plugin runs require the with-plugin arm; omit --skip-with-skill")
    inventory = plugin_inventory_for_root(
        options.skill_path,
        allowed_private_hosts=plugin_options.allowed_private_hosts,
        hook_allowed_urls=plugin_options.hook_allowed_urls,
    )
    if inventory is None:
        raise ValueError("No supported plugin manifest was found")
    expected = SourceIdentity.of(inventory)
    config, controls = _load_config(inventory.root)
    if plugin_options.skip_skill_deps is not None:
        # Only the temporary wrapper sees command-line overrides.
        config.setdefault("schema_version", 1)
        config.setdefault("plugin", {})["skip_skill_deps"] = plugin_options.skip_skill_deps
    authored = config.get("plugin", {})
    load = plugin_options.plugin_load or authored.get("load", "wrapper")
    requested_mode = plugin_options.lift_mode or authored.get("lift_mode", "effectiveness")
    require_baseline_for_lift(requested_mode, options.skip_baseline)
    retries = plugin_options.trial_retries
    if retries is None:
        retries = config.get("harbor", {}).get("trial_retries", 0)
    if config.get("harbor", {}).get("task_source") == "native_harbor":
        raise ValueError("Plugin runs require an evals dataset or member datasets; native_harbor is unsupported")
    if plugin_options.probe_mcp_env and not plugin_options.probe_mcp:
        raise ValueError("--probe-mcp-env requires --probe-mcp")
    results_dir = plugin_results_directory(inventory.root, options.results_dir)
    _check_results_location(inventory.root, results_dir)
    validation = validate_inventory_schema(inventory, repo_root=plugin_options.repo_root)
    policy = plugin_options.policy
    # Block on the severities Tier 1 reports: the operator's policy overrides each check's default.
    blocking = [
        finding
        for finding in validation.findings
        if (policy.severity_for(finding.category, finding.check_name, finding.severity) if policy else finding.severity)
        in {Severity.CRITICAL, Severity.HIGH}
    ]
    package = prepare_runtime_package(inventory, expected=expected, blocking_findings=blocking)
    agents = parse_agents(options.agents)
    if options.agents is None:
        agents = resolve_agents(None, provider=resolve_llm_provider().provider)
    if not agents or validate_agents(agents):
        raise ValueError("Select supported agents with --agents")
    options = _pin_rerun_source(
        replace(options, agents=",".join(agents), results_dir=results_dir), results_dir, inventory.root
    )
    dataset = next(
        (
            inventory.root / "evals" / f"evals{extension}"
            for extension in DATASET_EXTENSIONS
            if os.path.lexists(inventory.root / "evals" / f"evals{extension}")
        ),
        None,
    )
    # Check the cases the run will use before any arm is planned, so a run that cannot show what was asked
    # for, or whose signal fields cannot be scored, stops here instead of after the agents have run. The
    # wrapper needs the configured limit before task setup. Any CLI selector overrides that limit. Non-boolean
    # ``should_trigger`` is refused in every row, as staging keeps all of them.
    from skillevaluator.publication_identity import publication_target_name

    member_names = [Path(str(member.path)).name for member in package.skills]
    if not options.case_ids and not options.rerun_failed and options.max_cases is None:
        options = replace(options, max_cases=config.get("harbor", {}).get("max_cases"))
    all_entries = read_dataset_entries(package, dataset)
    check_dataset(all_entries, member_names, signal_fields=False).require_valid_fields()
    entries = _cases_the_run_will_use(
        all_entries,
        options=options,
        harbor=config.get("harbor", {}),
        results_dir=results_dir,
        agents=agents,
        expected_skill_name=publication_target_name(inventory.root) or inventory.root.name,
    )
    readiness = check_dataset(entries, member_names)
    readiness.require_valid_fields()
    mode, lift_note = choose_lift_mode(requested_mode, readiness)
    comparison = (
        None if mode == "effectiveness" else ComparisonOptions(member_skills=True, loose_parts=mode == "ladder")
    )
    if mode == "integration":
        options = replace(options, skip_baseline=True)
    announce = announcer.get()
    plan_lines: list[str] = []
    if announce is not None and readiness.n_cases:
        decisions = (
            apply_native_refusals(
                load, resolve_plugin_load(load, agents, env_mode=options.env_mode), package.native_source
            )
            if mode == "ladder"
            else None
        )
        arm_plan = plan_arms(
            mode,
            agents,
            baseline=not options.skip_baseline,
            has_member_skills=bool(package.native_source.member_skills),
            decisions=decisions,
            source=package.native_source,
        )
        plan_lines = [
            *([lift_note] if lift_note else []),
            *arm_plan.lines(n_cases=readiness.n_cases, n_attempts=options.n_attempts),
            *setting_lines(
                load=load,
                load_given=bool(plugin_options.plugin_load),
                retries=retries,
                retries_given=plugin_options.trial_retries is not None,
            ),
        ]
        if authored.get("skip_skill_deps"):
            plan_lines.append("Skipping automatic pip and apt installs from staged skills in every arm.")
    evidence = EvidenceOptions(
        probe_mcp=bool(plugin_options.probe_mcp),
        env_grants=plugin_options.probe_mcp_env,
        allowed_private_hosts=plugin_options.allowed_private_hosts,
    )
    observer_factory = None
    if announce is not None and evidence.probe_mcp:

        def observer_factory(prepared_package, wrapper, hooks, evidence_options):
            # The observer's constructor runs the host probe: say what it will send before its first request.
            for line in probe_plan_lines(probe_targets(prepared_package.mcp_servers), evidence_options.env_grants):
                announce(line)
            return RuntimeEvidenceObserver(prepared_package, wrapper, hooks, evidence_options)

    # The engine resolves relative paths against the skill it runs, which is the temporary wrapper.
    # Apply the same path rules as a skill using the authored source.
    source_root = inventory.root.resolve()
    workspace_config = config.get("skill_workspace", {})
    if include := workspace_config.get("include"):
        workspace_config["include"] = [str(workspace_include_path(source_root, path)) for path in include]
    if manifest := workspace_config.get("decoy_manifest"):
        workspace_config["decoy_manifest"] = str(source_root.parent / Path(manifest).expanduser())
    harbor_config = config.get("harbor", {})
    if price_file := harbor_config.get("price_file"):
        harbor_config["price_file"] = str(source_root / Path(price_file).expanduser())
    staged_config = yaml.safe_dump(config).encode("utf-8") if config else None

    def run_prepared(prepared: EvaluationOptions) -> dict[str, Any]:
        # Said once, just before the first agent starts: a setup-only retry calls this again.
        while plan_lines:
            announce(plan_lines.pop(0))
        if staged_config is not None:
            (prepared.skill_path / "evals" / "config.yml").write_bytes(staged_config)
        for name, raw in controls.items():
            target = prepared.skill_path / "evals" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            if name.endswith(".sh"):
                target.chmod(0o700)
        environment = inventory.root / "evals" / "environment"
        if os.path.lexists(environment):
            from skillevaluator.tier3.harbor.secure_copy import copytree_secure
            from skillevaluator.tier3.plugin_prepare import verify_source_identity

            verify_source_identity(package)
            copytree_secure(
                environment,
                prepared.skill_path / "evals" / "environment",
                replace_existing=True,
                allowed_root=inventory.root,
            )
            verify_source_identity(package)
        return evaluate(prepared)

    with tempfile.TemporaryDirectory(prefix="skilleval-public-plugin-") as temporary:
        outcome = evaluate_prepared_plugin(
            package,
            options,
            work_dir=Path(temporary),
            load=load,
            evals_source=dataset,
            evaluate=run_prepared,
            comparison_options=comparison,
            evidence_options=evidence,
            observer_factory=observer_factory,
            max_setup_retries=retries,
            canary_check=True,
        )
    result = outcome.result
    result["plugin_inventory"] = validation.metadata.get("plugin", {})
    result["plugin_provenance"] = {
        **{key: value for key, value in outcome.provenance.items() if key != "runtime_report"},
        "attempts": outcome.attempts,
        "retry_reasons": outcome.retry_reasons,
        "load": load,
        "lift_mode": mode,
        "skip_skill_deps": authored.get("skip_skill_deps", False),
    }
    if runtime_payload := outcome.provenance.get("runtime_report"):
        result["plugin_runtime_report"] = runtime_payload
    for key in ("publication_error", "cleanup_error"):
        if error := getattr(outcome, key):
            result["plugin_provenance"][key] = error
    if run_dir := result.get("run_dir"):
        from skillevaluator.reporting.plugin_static import project_plugin_static
        from skillevaluator.reporting.plugin_static_io import save_plugin_static_report
        from skillevaluator.validators.policy import apply_policy

        try:
            if static := project_plugin_static(apply_policy([validation], policy)):
                result["plugin_static_report"] = static.payload()
                if runtime_payload:
                    save_plugin_static_report(static, Path(run_dir), runtime_payload)
        except (OSError, ValueError) as exc:
            warning = redact_printable_text(
                f"Plugin static evidence could not be retained: {type(exc).__name__}: {exc}", max_len=600
            )
            result.setdefault("warnings", []).append(warning)
    if result.get("run_dir") and isinstance(result.get("agents"), dict) and result["agents"]:
        from skillevaluator.evaluation.tier3_feedback_chat import saved_feedback_for_run
        from skillevaluator.evaluation.tier3_report import render_agent_eval_html_report

        try:
            run_dir = Path(result["run_dir"])
            refreshed = render_agent_eval_html_report(
                inventory.root,
                run_dir,
                output_path=run_dir / "report.html",
                env_mode=options.env_mode,
                engine_result=result,
                use_llm_judge=False,
                include_benchmark=True,
                # Reuse the feedback the run's own report pass saved (Insights output and
                # what_to_fix.json) instead of replacing it with rule-based text.
                saved_feedback=saved_feedback_for_run(result, run_dir),
            )
            result["report_path"] = str(refreshed)
            result["benchmark_path"] = str(refreshed.with_name("tier3-benchmark.md"))
            result["report_status"] = "complete"
        except Exception as exc:
            warning = redact_printable_text(
                f"Runtime report refresh unavailable: {type(exc).__name__}: {exc}", max_len=600
            )
            result["plugin_provenance"]["runtime_report_render_error"] = warning
            result.setdefault("warnings", []).append(warning)
            result["report_status"] = "degraded"
            for key in ("report_path", "benchmark_path"):
                if (path := result.get(key)) and not Path(path).is_file():
                    result.pop(key, None)
    return result
