# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final operator-facing Tier 3 score and failure summaries."""

from __future__ import annotations

import io
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from rich.box import SIMPLE
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from skillevaluator.reporting.declarative_coverage import render_declarative_coverage
from skillevaluator.reporting.harbor_viewer import harbor_job_links, normalize_harbor_viewer_for_display
from skillevaluator.reporting.summary_copy import SKILL_LIFT_DEFINITION
from skillevaluator.reporting.terminal_styles import AMBER, FAINT, GREEN, RED, TEXT, lift_style
from skillevaluator.reporting.tier3_coverage import partial_comparison_message
from skillevaluator.subject_wording import bundle_run_wording, is_bundle_result, reword
from skillevaluator.tier3.attempt_verdict import required_check_failure_reason
from skillevaluator.tier3.dataset_provenance import dataset_provenance_display
from skillevaluator.tier3.evidence_volume import evidence_volume_for_conditions, format_evidence_volume
from skillevaluator.tier3.harbor.baseline_timeouts import kept_with_failed_baseline
from skillevaluator.tier3.harbor.metrics import (
    CUSTOM_ONLY_METRIC_SET,
    DEFAULT_METRIC_SET,
    DEFAULT_METRICS,
    DEFAULT_SCORE_POLICY,
    DIMENSION_DISPLAY,
    LEGACY_SCORE_POLICY,
    METRIC_DISPLAY,
    dimension_is_not_applicable,
    not_applicable_list,
    overall_score_from_metrics,
)
from skillevaluator.tier3.harbor.metrics import finite_number as _finite_number
from skillevaluator.tier3.harbor.progress import redact_progress_detail, secret_values_from_environment
from skillevaluator.tier3.harbor.runner import format_harbor_view_command
from skillevaluator.tier3.version_comparison import version_comparison_lines


def _number(value: object, *, signed: bool = False) -> str:
    numeric = _finite_number(value)
    if numeric is None:
        return "-"
    return f"{numeric:+.3f}" if signed else f"{numeric:.3f}"


def _score_style(score: float) -> str:
    if score >= 0.8:
        return GREEN
    if score >= 0.6:
        return AMBER
    return RED


def _score_bar(score: float) -> str:
    clamped = max(0.0, min(1.0, score))
    filled = round(clamped * 10)
    return "█" * filled + "░" * (10 - filled)


def _score_cell(value: object, *, unavailable: str = "NO SCORE") -> tuple[Text, Text]:
    numeric = _finite_number(value)
    if numeric is None:
        return Text(unavailable, style="dim"), Text("")
    style = _score_style(numeric)
    return Text(f"{numeric:.2f}", style=f"bold {style}"), Text(_score_bar(numeric), style=style)


_NOT_APPLICABLE_LABEL = "N/A"


def _condition_label_width() -> int:
    """Width of the with-arm label column: 10 for a skill run, wide enough for the bundle's label otherwise."""
    return max(10, len(reword("With Skill")))


def _not_applicable_cell() -> tuple[Text, Text]:
    return Text(_NOT_APPLICABLE_LABEL, style="dim italic"), Text("")


def _not_applicable_metrics(data: Mapping[str, Any], variant: str) -> frozenset[str]:
    if not _condition_usable(data, variant):
        return frozenset()
    by_variant = data.get("not_applicable_metrics")
    raw = by_variant.get(variant) if isinstance(by_variant, Mapping) else None
    return frozenset(not_applicable_list(raw))


def _delta_cell(value: object, *, not_applicable: bool = False, skipped: bool = False) -> Text:
    """Lift cell. With no delta it reads N/A for a row that is N/A in either arm, then
    ``skipped`` when the with-skill arm never ran, then NO SCORE, like the other reporters."""
    numeric = _finite_number(value)
    if numeric is None:
        if not_applicable:
            return Text(_NOT_APPLICABLE_LABEL, style="dim italic")
        if skipped:
            return Text("skipped", style="dim")
        return Text("NO SCORE", style="dim")
    style = lift_style(numeric)
    return Text(f"{numeric:+.2f}", style=f"bold {style}")


def _rate(data: object) -> str:
    return _number(data.get("rate") if isinstance(data, Mapping) else None)


def _condition_status(data: Mapping[str, Any], variant: str) -> str:
    conditions = data.get("conditions")
    condition = conditions.get(variant) if isinstance(conditions, Mapping) else None
    if not isinstance(condition, Mapping):
        return ""
    return str(condition.get("execution_status") or condition.get("status") or "")


def _never_activated(data: Mapping[str, Any]) -> bool:
    activation = data.get("skill_activation")
    return isinstance(activation, Mapping) and activation.get("status") == "never_activated"


def _run_verdict_agents(agents: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the agents a multi-agent run verdict reads, as the canonical report picks them.

    An agent kept by --tolerate-baseline-timeouts is set aside whenever an
    agent with a complete baseline ranks, so it never decides the verdict.
    An agent that did not run its with-skill arm to completion is never read:
    the canonical report sets execution-failed agents aside, and the per-agent
    headline withholds its quality verdict, so the run verdict must not read it.
    """
    raw_agents = [raw for raw in agents.values() if isinstance(raw, Mapping)]
    complete = [raw for raw in raw_agents if not kept_with_failed_baseline(raw)]
    readable = raw_agents
    if len(complete) != len(raw_agents) and any(_ranks_like_the_canonical_report(raw) for raw in complete):
        readable = complete
    return [raw for raw in readable if _counts_toward_run_verdict(raw)]


def _counts_toward_run_verdict(raw: Mapping[str, Any]) -> bool:
    """Return whether the run verdict may read this agent's with-skill quality."""
    return raw.get("execution_status") == "succeeded" and _condition_usable(raw, "with_skill")


def _run_verdict_from_agents(agents: Mapping[str, Any]) -> tuple[str, str]:
    """Return the multi-agent run verdict and, when it is incomplete, why.

    The verdict is read from the agents that ran their with-skill arm and is
    ``pass``, ``fail`` or ``inconclusive`` as in the canonical report. It is
    ``incomplete`` when no agent can be read, with a reason naming the arm that
    failed, and empty for a baseline-only run (``--skip-with-skill``), which
    gives no skill verdict.
    """
    verdict_agents = _run_verdict_agents(agents)
    if not verdict_agents:
        arm_failures = _arm_failures(agents)
        return ("", "") if arm_failures is None else ("incomplete", _incomplete_run_reason(arm_failures))
    agent_verdicts = []
    for raw in verdict_agents:
        explicit = str(raw.get("verdict") or "").casefold()
        if explicit in {"pass", "fail", "neutral", "inconclusive"}:
            agent_verdicts.append(explicit)
            continue
        raw_pass = raw.get("pass_at_k")
        raw_with = raw_pass.get("with_skill") if isinstance(raw_pass, Mapping) else None
        raw_checks = raw_with.get("required_checks") if isinstance(raw_with, Mapping) else None
        agent_verdicts.append(
            "inconclusive" if _never_activated(raw) else "fail" if required_check_failure_reason(raw_checks) else "pass"
        )
    if "pass" in agent_verdicts:
        return "pass", ""
    if all(item == "inconclusive" for item in agent_verdicts):
        return "inconclusive", ""
    return "fail", ""


def _arm_failures(agents: Mapping[str, Any]) -> set[str] | None:
    """Name how each agent missed the run verdict, or None for a baseline-only run.

    ``both`` is an agent that completed neither arm, ``with_skill`` one whose
    with-skill arm did not complete, and ``baseline`` one whose with-skill arm
    completed but whose baseline did not (and was not tolerated), so the agent
    still failed.
    """
    raw_agents = [raw for raw in agents.values() if isinstance(raw, Mapping)]
    if all(_condition_status(raw, "with_skill") == "skipped" for raw in raw_agents):
        return None
    failures = set()
    for raw in raw_agents:
        if _condition_usable(raw, "with_skill"):
            failures.add("baseline")
        elif _condition_usable(raw, "without_skill") or _condition_status(raw, "without_skill") == "skipped":
            failures.add("with_skill")
        else:
            failures.add("both")
    return failures


def _incomplete_run_reason(arm_failures: set[str]) -> str:
    """Say which arm kept every agent out of the run verdict, in the budget reason's plain style."""
    if arm_failures == {"both"}:
        return "no agent completed either arm; there is no quality verdict to report"
    if arm_failures <= {"both", "with_skill"}:
        return "no agent completed its with-skill arm; there is no quality verdict to report"
    if arm_failures == {"baseline"}:
        return (
            "no agent completed its baseline arm, so the run has no complete agent result; "
            "per-agent verdicts cover the with-skill arm only"
        )
    return (
        "no agent completed both arms (with-skill arm failed for some, baseline arm for the rest); "
        "there is no quality verdict to report"
    )


def _ranks_like_the_canonical_report(raw: Mapping[str, Any]) -> bool:
    """Return whether the canonical report ranks the raw agent data ``raw``.

    Data the canonical report cannot read, such as a string in place of a
    score map, does not rank, so the printed summary stays readable.
    """
    from skillevaluator.evaluation.tier3_report import _canonical_agent_rank_from_info

    try:
        return _canonical_agent_rank_from_info(dict(raw)) is not None
    except (AttributeError, TypeError, ValueError):
        return False


def _condition_usable(data: Mapping[str, Any], variant: str) -> bool:
    status = _condition_status(data, variant)
    if status:
        return status in {"succeeded", "complete"}
    return data.get("execution_status") == "succeeded"


def _default_with_skill_overall(data: Mapping[str, Any]) -> float | None:
    scores = data.get("with_skill")
    if not isinstance(scores, Mapping):
        return None
    score = overall_score_from_metrics(
        scores, DEFAULT_METRICS, not_applicable=_not_applicable_metrics(data, "with_skill")
    )
    return round(score, 4) if score is not None else None


def _custom_only_with_skill_overall(data: Mapping[str, Any]) -> float | None:
    pass_at_k = data.get("pass_at_k")
    with_skill = pass_at_k.get("with_skill") if isinstance(pass_at_k, Mapping) else None
    cases = with_skill.get("cases") if isinstance(with_skill, Mapping) else None
    if not isinstance(cases, Mapping) or not cases:
        return None

    scores: list[float] = []
    for case in cases.values():
        attempts = case.get("attempts") if isinstance(case, Mapping) else None
        if not isinstance(attempts, list) or not attempts:
            return None
        for attempt in attempts:
            score = _finite_number(attempt.get("score")) if isinstance(attempt, Mapping) else None
            if score is None:
                return None
            scores.append(score)

    attempts_used = with_skill.get("attempts_used")
    if not isinstance(attempts_used, int) or isinstance(attempts_used, bool) or attempts_used != len(scores):
        return None
    return round(sum(scores) / len(scores), 4)


def _with_skill_overall(
    data: Mapping[str, Any], metric_set: object, *, score_policy: object = DEFAULT_SCORE_POLICY
) -> float | None:
    if data.get("execution_status") != "succeeded":
        return None

    if _condition_status(data, "without_skill") == "skipped":
        if metric_set == DEFAULT_METRIC_SET:
            if score_policy == DEFAULT_SCORE_POLICY:
                return _default_with_skill_overall(data)
            persisted = _finite_number(data.get("overall_with_skill"))
            if persisted is not None:
                return persisted
            if score_policy == LEGACY_SCORE_POLICY or score_policy is None:
                scores = data.get("with_skill")
                if isinstance(scores, Mapping):
                    values = [_finite_number(scores.get(metric)) for metric in DEFAULT_METRICS]
                    if all(value is not None for value in values):
                        return round(sum(value for value in values if value is not None) / len(values), 4)
            return None
        if metric_set == CUSTOM_ONLY_METRIC_SET:
            return _custom_only_with_skill_overall(data)
        return None

    lift = data.get("lift")
    overall = lift.get("overall") if isinstance(lift, Mapping) else None
    if not isinstance(overall, Mapping) and metric_set == CUSTOM_ONLY_METRIC_SET:
        custom_lift = data.get("custom_lift")
        overall = custom_lift.get("overall") if isinstance(custom_lift, Mapping) else None
    persisted = overall.get("with_skill") if isinstance(overall, Mapping) else None
    return _finite_number(persisted)


def _unavailable_or_skipped(value: object, *, baseline_skipped: bool) -> str:
    return "skipped" if baseline_skipped else _number(value)


def _condition_failures(agent: str, data: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    conditions = data.get("conditions")
    if not isinstance(conditions, Mapping):
        return failures
    for variant, raw in conditions.items():
        if not isinstance(raw, Mapping):
            continue
        status = str(raw.get("execution_status") or raw.get("status") or "unknown")
        if status in {"succeeded", "skipped", "complete"}:
            continue
        details = raw.get("execution_errors") or raw.get("detail") or "condition did not complete"
        if isinstance(details, list):
            details = "; ".join(str(item) for item in details if str(item).strip())
        label = str(variant).replace("_", "-")
        failures.append(f"{agent} {label} ({status}): {details}")
    return failures


def _trial_failures(agent: str, data: Mapping[str, Any]) -> list[str]:
    rendered: list[str] = []
    conditions = data.get("trial_failures")
    if not isinstance(conditions, Mapping):
        return rendered
    for variant, failures in conditions.items():
        if not isinstance(failures, list):
            continue
        label = str(variant).replace("_", "-")
        for failure in failures:
            if not isinstance(failure, Mapping):
                continue
            trial = str(failure.get("trial") or "unknown trial")
            reason = str(failure.get("reason") or "trial did not complete")
            rendered.append(f"{agent} {label} {trial}: {reason}")
    return rendered


def _error_messages(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [str(item) for item in value if str(item).strip()] if isinstance(value, list) else []


def _attempt_coverage(data: Mapping[str, Any]) -> str:
    scored, expected = data.get("scored_attempts"), data.get("expected_attempts")
    if all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in (scored, expected)):
        return f"{scored}/{expected}"
    return ""


def _recovered_attempt_lines(agents: Mapping[str, Any]) -> list[str]:
    """One line per agent whose failed attempts a later scored attempt recovered.

    An agent timeout is the usual case. An attempt that Harbor typed as a
    transient provider or network failure says so, so the line neither calls it
    a timeout nor states its cause as fact.
    """

    def positive(value: object) -> int:
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

    lines = []
    for agent, raw in agents.items():
        conditions = raw.get("conditions") if isinstance(raw, Mapping) else None
        if not isinstance(conditions, Mapping):
            continue
        counts: dict[str, int] = {}
        transient = 0
        for variant, label in (("with_skill", reword("with skill")), ("without_skill", "baseline")):
            condition = conditions.get(variant)
            count = positive(condition.get("recovered_attempts_total")) if isinstance(condition, Mapping) else 0
            if count:
                counts[label] = count
                transient += min(count, positive(condition.get("recovered_transient_total")))
        total = sum(counts.values())
        if total:
            arms = ", ".join(f"{count} {label}" for label, count in counts.items())
            if transient:
                kinds = " and ".join(
                    f"{count} {noun.format('s' if count != 1 else '')}"
                    for count, noun in (
                        (total - transient, "agent timeout{}"),
                        (transient, "attempt{} typed by Harbor as a transient provider or network failure"),
                    )
                    if count
                )
                lines.append(
                    f"{agent}: {total} failed attempt{'s' if total != 1 else ''} recovered by a later scored "
                    f"attempt ({arms}; {kinds}); the failed attempt{'s are' if total != 1 else ' is'} not scored "
                    f"and stay{'s' if total == 1 else ''} in the run history."
                )
                continue
            subject = "the timed-out attempt is" if total == 1 else "timed-out attempts are"
            lines.append(
                f"{agent}: {total} agent timeout{'s' if total != 1 else ''} recovered by a later scored "
                f"attempt ({arms}); {subject} not scored and stay{'s' if total == 1 else ''} in the run history."
            )
    return lines


def _concise_trial_reason(reason: str) -> str:
    """Collapse identical judge errors while retaining the affected metrics."""
    prefix = "Required judge evaluation failed: "
    if reason.startswith(prefix):
        parts = [part.partition(": LLM judge error: ") for part in reason.removeprefix(prefix).split("; ")]
        if parts and all(separator and detail == parts[0][2] for _, separator, detail in parts):
            metrics = ", ".join(metric for metric, _, _ in parts)
            return f"Judge evaluation failed ({metrics}): {parts[0][2]}"
    return reason


def _render_incomplete_execution(
    *, result: Mapping[str, Any], console: Console, safe: Any, has_partial: bool
) -> set[str]:
    """Show execution evidence once, without implying an unscored skill failed."""
    agents = result.get("agents")
    body = Text(
        "Evaluation did not complete.\n"
        if has_partial
        else reword("Evaluation did not complete; skill lift was not measured.") + "\n"
    )
    coverage = _attempt_coverage(result)
    if coverage:
        body.append(f"Scored attempts: {coverage}\n", style="bold")
    covered: set[str] = set()
    rendered: set[tuple[str, str]] = set()
    reasons: list[str] = []

    def add(scope: str, message: str) -> None:
        covered.add(message)
        key = (scope, message)
        if key not in rendered:
            rendered.add(key)
            body.append(f"\n{safe(scope)}: " if scope else "\n", style="bold")
            body.append(safe(message) + "\n")

    for agent, raw in agents.items() if isinstance(agents, Mapping) else []:
        if not isinstance(raw, Mapping):
            continue
        conditions = raw.get("conditions")
        conditions = conditions if isinstance(conditions, Mapping) else {}
        trial_failures = raw.get("trial_failures")
        trial_failures = trial_failures if isinstance(trial_failures, Mapping) else {}
        agent_covered: set[str] = set()
        for variant in dict.fromkeys([*conditions, *trial_failures]):
            arm_rendered_count = len(rendered)
            condition = conditions.get(variant)
            condition = condition if isinstance(condition, Mapping) else {}
            failures = trial_failures.get(variant)
            failures = failures if isinstance(failures, list) else []
            label = str(variant).replace("_", "-")
            scope = f"{agent} {label}"
            arm_coverage = _attempt_coverage(condition)
            if arm_coverage:
                scope += f" ({arm_coverage} scored)"
            redundant: set[str] = set()
            trial_names: list[str] = []
            for failure in failures:
                if not isinstance(failure, Mapping):
                    continue
                trial = str(failure.get("trial") or "unknown trial")
                reason = str(failure.get("reason") or "trial did not complete")
                reasons.append(reason)
                trial_names.append(trial)
                add(f"{scope} / {trial}", _concise_trial_reason(reason))
                redundant.update(
                    [reason, f"Agent runtime failed in {trial}: {reason}", f"Unscoreable reward in {trial}: {reason}"]
                )
                covered.add(f"{label.replace('-', ' ').capitalize()} trial {trial}: {reason}")
            errors = _error_messages(condition.get("execution_errors") or condition.get("detail"))
            for error in errors:
                coverage_error = bool(arm_coverage and error == f"Scored attempt coverage is {arm_coverage}")
                missing_prefix = "Missing scored attempts for cases: "
                missing_cases = error.removeprefix(missing_prefix).split(", ")
                missing_explained = error.startswith(missing_prefix) and all(
                    any(trial.startswith(case + "__") for trial in trial_names) for case in missing_cases
                )
                aggregate = re.fullmatch(r"Harbor job did not complete successfully: (\d+) errored", error)
                aggregate_error = bool(aggregate and int(aggregate[1]) == len(set(trial_names)))
                if error not in redundant and not (coverage_error or missing_explained or aggregate_error):
                    add(scope, error)
                redundant.add(error)
                if aggregate_error:
                    redundant.add(f"{agent} {label} Harbor run failed: {error}")
                    redundant.add(f"{label.replace('-', ' ').capitalize()} aggregate job: {error}")
            if len(rendered) == arm_rendered_count and _condition_status(raw, str(variant)) not in {
                "succeeded",
                "complete",
                "skipped",
            }:
                add(scope, "condition did not complete")
            agent_covered.update(redundant)
        for error in _error_messages(raw.get("execution_errors")):
            if error not in agent_covered:
                add(str(agent), error)
            agent_covered.add(error)
        if not conditions and not trial_failures and not agent_covered:
            add(str(agent), "evaluation failed without diagnostic details")
        covered.update(agent_covered)
    for error in _error_messages(result.get("execution_errors") or result.get("error")):
        if error not in covered:
            add("", error)
    for warning in _error_messages(result.get("warnings")):
        add("Warning", warning)

    body.append("\nNext steps\n", style="bold")
    if any("AgentTimeoutError" in reason for reason in reasons):
        body.append(
            "  • Inspect the timed-out agent's trial.log and transcript; reduce the task or adjust --timeout-multiplier.\n"
        )
    if any("judge" in reason.casefold() and "timed out" in reason.casefold() for reason in reasons):
        body.append("  • Check the judge provider's availability and retry after resolving the request timeout.\n")
    from skillevaluator.tier3.next_steps import judge_budget_steps

    for step in judge_budget_steps(covered):
        body.append(f"  • {step}\n")
    if result.get("result_path") or result.get("run_dir") or result.get("output_dir"):
        body.append("  • Inspect result.json and the trial artifacts for the full execution diagnostics.\n")
    else:
        body.append("  • Resolve the execution error before retrying evaluation.\n")
    console.print(Panel(body, title=Text("Tier 3 Evaluation: INCOMPLETE", style="bold yellow"), border_style="yellow"))

    # Feedback sometimes re-emits a semicolon-joined copy of these same errors.
    # Suppress only messages composed entirely of evidence already displayed;
    # preserve any additional recommendation or unknown diagnostic.
    known_parts = {part for message in covered for part in message.split("; ")}
    feedback = result.get("tier3_feedback") or result.get("agent_eval")
    if isinstance(feedback, Mapping):
        for key in ("conclusions", "recommendations", "suggestions", "suggestions_v2"):
            for item in feedback.get(key, []) if isinstance(feedback.get(key), list) else []:
                message = (
                    str(item.get("message") or item.get("suggestion") or "") if isinstance(item, Mapping) else str(item)
                )
                if message and all(part in known_parts for part in message.split("; ")):
                    covered.add(message)
    return covered


def _display_metrics(result: Mapping[str, Any], agents: Mapping[str, Any]) -> list[str]:
    configured = result.get("metrics")
    metrics: list[str] = []
    if isinstance(configured, list | tuple):
        metrics.extend(str(metric) for metric in configured if str(metric).strip())
    if not metrics:
        present: set[str] = set()
        for raw in agents.values():
            if not isinstance(raw, Mapping):
                continue
            for key in ("with_skill", "without_skill"):
                values = raw.get(key)
                if isinstance(values, Mapping):
                    present.update(str(metric) for metric in values)
        metrics.extend(metric for metric in DEFAULT_METRICS if metric in present)
        metrics.extend(sorted(present - set(metrics)))
    return list(dict.fromkeys(metrics))


def _resolved_agent_model(result: Mapping[str, Any], agent: str, data: Mapping[str, Any]) -> str:
    run_config = result.get("run_config")
    configured_agents = run_config.get("agents") if isinstance(run_config, Mapping) else None
    configured = configured_agents.get(agent) if isinstance(configured_agents, Mapping) else None
    configured_model = configured.get("model") if isinstance(configured, Mapping) else None
    model = configured_model or data.get("model")
    return str(model).strip() if model else ""


def _resolved_skill_name(result: Mapping[str, Any]) -> str:
    explicit = str(result.get("skill_name") or "").strip()
    if explicit:
        return explicit
    run_dir_value = result.get("run_dir") or result.get("output_dir")
    if run_dir_value:
        run_dir = Path(str(run_dir_value))
        if run_dir.name and run_dir.parent.name:
            return run_dir.parent.name
    return "Skill Evaluation"


def _responsive_conditions(table: Table, console: Console) -> Table:
    """Stack complete labeled score/bar groups when paired columns do not fit."""
    if getattr(console, "width", 98) >= 98:
        return table
    compact = Table(show_header=True, header_style="bold dim", box=SIMPLE, padding=(0, 1), show_edge=False, expand=True)
    compact.add_column(str(table.columns[0].header), ratio=1, overflow="fold")
    compact.add_column("Conditions", no_wrap=True, min_width=26)
    columns = [list(column.cells) for column in table.columns]
    width = _condition_label_width()
    arms = ((1, reword("With Skill")), (3, reword("No Skill")))
    for index, row in enumerate(table.rows):
        cells = [column[index] for column in columns]
        conditions = Text()
        if not any(str(cell).strip() for cell in cells[1:]):
            # Agent header rows carry no scores; keep them as a single heading line.
            compact.add_row(cells[0], conditions, end_section=row.end_section)
            continue
        for offset, label in arms:
            if offset >= len(cells):
                continue
            if conditions:
                conditions.append("\n")
            conditions.append(f"{label:<{width}} ", style="dim")
            conditions.append(cells[offset])
            if offset + 1 < len(cells):
                conditions.append(" ")
                conditions.append(cells[offset + 1])
        if len(cells) > 5:
            conditions.append(f"\n{'Lift':<{width}} ", style="dim")
            conditions.append(cells[5])
        compact.add_row(cells[0], conditions, end_section=row.end_section)
    compact.caption = table.caption
    return compact


def _agent_score_headlines(
    *,
    result: Mapping[str, Any],
    agent: str,
    data: Mapping[str, Any],
    with_usable: bool,
    baseline_usable: bool,
    overall: Mapping[str, Any],
    safe: Any,
    explain_lift: bool = False,
    verbose: bool = False,
) -> list[Text]:
    """Build the compact verdict, lift, and per-arm check-count summary."""
    pass_at_k = data.get("pass_at_k")
    with_pass = pass_at_k.get("with_skill") if with_usable and isinstance(pass_at_k, Mapping) else None
    without_pass = pass_at_k.get("without_skill") if baseline_usable and isinstance(pass_at_k, Mapping) else None
    required_checks = with_pass.get("required_checks") if isinstance(with_pass, Mapping) else None
    verdict_reason = required_check_failure_reason(required_checks)
    headlines = []
    agents = result.get("agents")
    multiple_agents = isinstance(agents, Mapping) and len(agents) > 1
    agent_verdict = "inconclusive" if _never_activated(data) else "fail" if verdict_reason else "pass"
    from skillevaluator.tier3.harbor.run_budget import budget_incomplete_reason

    budget_partial = budget_incomplete_reason(result.get("budget")) is not None
    if budget_partial:
        agent_verdict = "incomplete"
    if with_usable and (multiple_agents or verdict_reason):
        verdict_label = f"QUALITY VERDICT ({safe(agent)}):" if multiple_agents else "QUALITY VERDICT:"
        reason = f" — {safe(verdict_reason)}" if verdict_reason else ""
        color = "yellow" if agent_verdict == "inconclusive" else RED if agent_verdict == "fail" else GREEN
        headlines.append(Text(f"{verdict_label} {agent_verdict.upper()}{reason}", style=f"bold {color}"))
    if (
        with_usable
        and baseline_usable
        and all(
            _finite_number(value) is not None
            for value in (overall.get("with_skill"), overall.get("without_skill"), overall.get("delta"))
        )
    ):
        lift_label = reword("OVERALL SKILL LIFT")
        if budget_partial:
            lift_label += " (admitted attempts only)"
        if verdict_reason and _finite_number(overall.get("delta")) is not None and overall["delta"] > 0:
            lift_label += " (for reference)"
        headline = Text(f"{lift_label}   ", style="bold")
        headline.append_text(_delta_cell(overall["delta"]))
        if multiple_agents:
            headline.append(f" · {safe(agent)}", style="dim")
        headlines.append(headline)
        if explain_lift:
            headlines.append(Text(reword(SKILL_LIFT_DEFINITION), style="dim"))

    lift = data.get("lift")
    if with_usable and baseline_usable and not _never_activated(data) and isinstance(lift, Mapping):
        for metric, label in METRIC_DISPLAY.items():
            row = lift.get(metric)
            weighting = row.get("weighting") if isinstance(row, Mapping) else None
            if not isinstance(weighting, Mapping):
                continue
            attempt = _finite_number(row.get("delta"))
            case = _finite_number(weighting.get("per_case_delta"))
            if attempt is None or case is None or attempt == case:
                continue
            reversal = attempt * case < 0
            if not (verbose or reversal):
                continue
            title = f"{label} lift" + (" reverses" if reversal else "")
            suffix = f" ({safe(agent)})" if multiple_agents else ""
            message = f"{title}{suffix} · {attempt:+.4f} per attempt, {case:+.4f} per case"
            headlines.append(Text(message, style="bold yellow" if reversal else "dim"))

    for label, field, numerator in (
        ("REQUIRED CHECKS PASSED", "required_checks", "passed"),
        ("GOALS MET", "correct_answers", "correct"),
        ("SECURITY CLEAN", "security_clean", "clean"),
    ):
        with_counts = with_pass.get(field) if isinstance(with_pass, Mapping) else None
        without_counts = without_pass.get(field) if isinstance(without_pass, Mapping) else None
        counts = (
            (
                with_counts.get(numerator),
                with_counts.get("scored"),
            )
            if isinstance(with_counts, Mapping)
            else ()
        )
        baseline_counts = (
            (
                without_counts.get(numerator),
                without_counts.get("scored"),
            )
            if isinstance(without_counts, Mapping)
            else ()
        )
        line_label = f"{label} ({safe(agent)})" if multiple_agents else label
        line = Text(f"{line_label}   ", style="bold")
        valid_with = (
            len(counts) == 2
            and all(isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in counts)
            and counts[1] > 0
        )
        valid_without = (
            len(baseline_counts) == 2
            and all(isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in baseline_counts)
            and baseline_counts[1] > 0
        )
        if valid_with:
            line.append(f"{counts[0]}/{counts[1]}")
            if valid_without:
                line.append(f" | {baseline_counts[0]}/{baseline_counts[1]}")
                if counts[1] == baseline_counts[1]:
                    delta = f"{counts[0] - baseline_counts[0]:+d}"
                else:
                    rate_delta = 100 * (counts[0] / counts[1] - baseline_counts[0] / baseline_counts[1])
                    delta = f"{rate_delta:+.1f} pp"
                line.append(f" | {delta}")
            else:
                line.append(" | N/A | N/A")
        else:
            line.append("N/A")
        headlines.append(line)
    return headlines


def _render_agent_scores(
    *,
    console: Console,
    result: Mapping[str, Any],
    agent: str,
    data: Mapping[str, Any],
    metrics: list[str],
    safe: Any,
    verbose: bool = False,
) -> None:
    with_usable = _condition_usable(data, "with_skill")
    # A baseline-only run (--skip-with-skill) deliberately leaves the with-skill arm unscored.
    with_skipped = _condition_status(data, "with_skill") == "skipped"
    with_unavailable = "skipped" if with_skipped else "NO SCORE"
    baseline_status = _condition_status(data, "without_skill")
    baseline_skipped = baseline_status == "skipped"
    baseline_usable = _condition_usable(data, "without_skill") and not baseline_skipped
    with_scores = data.get("with_skill") if isinstance(data.get("with_skill"), Mapping) else {}
    baseline_scores = data.get("without_skill") if isinstance(data.get("without_skill"), Mapping) else {}
    lift = data.get("lift") if isinstance(data.get("lift"), Mapping) else {}
    custom_with = data.get("custom_with_skill") if isinstance(data.get("custom_with_skill"), Mapping) else {}
    custom_without = data.get("custom_without_skill") if isinstance(data.get("custom_without_skill"), Mapping) else {}
    custom_lift = data.get("custom_lift") if isinstance(data.get("custom_lift"), Mapping) else {}
    never_activated = _never_activated(data)
    if never_activated:
        lift = {}
        custom_lift = {}
    show_baseline = not baseline_skipped and bool(baseline_status or baseline_scores or lift)

    table = Table(
        show_header=True,
        header_style="bold dim",
        box=SIMPLE,
        padding=(0, 1),
        show_edge=False,
        expand=True,
    )
    table.add_column("Evaluator", style=TEXT, min_width=14, ratio=2)
    table.add_column(reword("With Skill"), justify="right", no_wrap=True, width=_condition_label_width())
    table.add_column("", no_wrap=True, width=10)
    if show_baseline:
        table.add_column(reword("No Skill"), justify="right", no_wrap=True, width=9)
        table.add_column("", no_wrap=True, width=10)
        table.add_column("Lift", justify="right", no_wrap=True, width=8)

    for metric in metrics:
        with_value = with_scores.get(metric) if with_usable else None
        baseline_value = baseline_scores.get(metric) if baseline_usable else None
        label = Text(METRIC_DISPLAY.get(metric, metric.replace("_", " ").title()), style="bold")
        with_na = metric in _not_applicable_metrics(data, "with_skill") and _finite_number(with_value) is None
        baseline_na = (
            metric in _not_applicable_metrics(data, "without_skill") and _finite_number(baseline_value) is None
        )
        with_score, with_bar = (
            _not_applicable_cell() if with_na else _score_cell(with_value, unavailable=with_unavailable)
        )
        row: list[Text] = [label, with_score, with_bar]
        if show_baseline:
            persisted = lift.get(metric) if isinstance(lift.get(metric), Mapping) else {}
            delta = (
                persisted.get("delta")
                if _finite_number(with_value) is not None and _finite_number(baseline_value) is not None
                else None
            )
            baseline_score, baseline_bar = _not_applicable_cell() if baseline_na else _score_cell(baseline_value)
            lift_cell = _delta_cell(delta, not_applicable=with_na or baseline_na, skipped=with_skipped)
            row.extend([baseline_score, baseline_bar, lift_cell])
        table.add_row(*row)

    basis = lift.get("basis")
    if isinstance(basis, Mapping) and basis.get("pairing") == "same_cases_per_metric":
        table.caption = "Lift compares the cases scored by both arms for each evaluator."
    if show_baseline and any(isinstance(item, Mapping) and "paired_cases" in item for item in custom_lift.values()):
        table.caption = (
            str(table.caption or "")
            + " Named custom lift compares shared cases only. Arm scores include all scored trials."
        ).strip()
    if _not_applicable_metrics(data, "with_skill") or _not_applicable_metrics(data, "without_skill"):
        table.caption = (
            str(table.caption or "")
            + " N/A: no applicable reference or skill in this arm, so it is left out of scores and lift."
        ).strip()
    if custom_with or custom_without:
        if metrics:
            table.add_section()
        custom_metrics = sorted({str(name) for name in custom_with} | {str(name) for name in custom_without})
        for metric in custom_metrics:
            with_value = custom_with.get(metric) if with_usable else None
            baseline_value = custom_without.get(metric) if baseline_usable else None
            with_score, with_bar = _score_cell(with_value, unavailable=with_unavailable)
            row = [Text(f"custom: {safe(metric)}", style=TEXT), with_score, with_bar]
            if show_baseline:
                persisted = custom_lift.get(metric) if isinstance(custom_lift.get(metric), Mapping) else {}
                delta = (
                    persisted.get("delta")
                    if _finite_number(with_value) is not None and _finite_number(baseline_value) is not None
                    else None
                )
                baseline_score, baseline_bar = _score_cell(baseline_value)
                paired = persisted.get("paired_cases")
                if type(paired) is int and paired >= 0:
                    basis = f"{paired} shared" if paired else "no shared cases"
                    row[0].append(f" ({basis})")
                row.extend([baseline_score, baseline_bar, _delta_cell(delta, skipped=with_skipped)])
            table.add_row(*row)

    if not metrics and not custom_with and not custom_without and not show_baseline:
        with_overall = _with_skill_overall(
            data,
            result.get("metric_set"),
            score_policy=data.get("score_policy_with_skill", result.get("score_policy")),
        )
        score, bar = _score_cell(with_overall)
        table.add_row(Text("Overall", style="bold"), score, bar)

    overall = lift.get("overall") if isinstance(lift.get("overall"), Mapping) else {}
    if not overall and result.get("metric_set") == CUSTOM_ONLY_METRIC_SET:
        overall = custom_lift.get("overall") if isinstance(custom_lift.get("overall"), Mapping) else {}
    with_overall = overall.get("with_skill") if with_usable else None
    baseline_overall = overall.get("without_skill") if baseline_usable else None
    if show_baseline and (_finite_number(with_overall) is not None or _finite_number(baseline_overall) is not None):
        table.add_section()
        with_score, with_bar = _score_cell(with_overall)
        baseline_score, baseline_bar = _score_cell(baseline_overall)
        delta = (
            overall.get("delta")
            if _finite_number(with_overall) is not None and _finite_number(baseline_overall) is not None
            else None
        )
        table.add_row(
            Text(
                "Overall" if result.get("metric_set") == CUSTOM_ONLY_METRIC_SET else reword("Skill Lift"), style="bold"
            ),
            with_score,
            with_bar,
            baseline_score,
            baseline_bar,
            _delta_cell(delta),
        )

    if not table.rows:
        with_score, with_bar = _score_cell(None)
        row = [Text("Overall", style="bold"), with_score, with_bar]
        if show_baseline:
            baseline_score, baseline_bar = _score_cell(None)
            row.extend([baseline_score, baseline_bar, _delta_cell(None)])
        table.add_row(*row)

    model = _resolved_agent_model(result, agent, data)
    skill = _resolved_skill_name(result)
    table = _responsive_conditions(table, console)
    title = Text("Results by Evaluator", style=f"bold {TEXT}")
    subtitle = Text()
    subtitle.append(" / ".join(part for part in (safe(skill), safe(agent)) if part), style="dim")
    trials = data.get("num_trials_with")
    if isinstance(trials, int) and not isinstance(trials, bool):
        subtitle.append("\n")
        subtitle.append(f"{trials} trial(s)", style="dim")
    run_config = result.get("run_config")
    configured_agents = run_config.get("agents") if isinstance(run_config, Mapping) else None
    configured = configured_agents.get(agent) if isinstance(configured_agents, Mapping) else None
    model_source = configured.get("source") if isinstance(configured, Mapping) else data.get("model_source")
    if model:
        if subtitle.plain:
            subtitle.append("\n")
        subtitle.append(f"Model: {safe(model)}", style="dim")
        if model_source:
            subtitle.append(f" ({safe(model_source)})", style="dim")
    agent_output = data.get("output_dir")
    if not agent_output and result.get("run_dir"):
        agent_output = Path(str(result["run_dir"])) / agent
    if agent_output:
        if subtitle.plain:
            subtitle.append("\n")
        subtitle.append(safe(agent_output), style="dim")
    # Repeat the stored evaluator lift prominently without changing either
    # table or deriving a headline from dimensions or incomplete comparisons.
    content: Table | Group = table
    if never_activated:
        content = Group(
            Text(reword("INCONCLUSIVE: skill never activated"), style="bold yellow"),
            Text("Scores are diagnostic only; no lift verdict was computed.", style="dim"),
            Text(""),
            table,
        )
    else:
        headlines = _agent_score_headlines(
            result=result,
            agent=agent,
            data=data,
            with_usable=with_usable,
            baseline_usable=baseline_usable,
            overall=overall,
            safe=safe,
            explain_lift=True,
            verbose=verbose,
        )
        if headlines:
            content = Group(*headlines, Text(""), table)
    console.print(
        Panel(
            content,
            title=title,
            subtitle=subtitle if subtitle.plain else None,
            border_style=FAINT,
            padding=(1, 1),
        )
    )


def _render_dimensions(
    *,
    console: Console,
    agents: Mapping[str, Any],
    safe: Any,
) -> None:
    table = Table(
        show_header=True,
        header_style="bold dim",
        box=SIMPLE,
        padding=(0, 0),
        show_edge=False,
        expand=True,
    )
    table.add_column("Dimension", style=TEXT, min_width=15, ratio=2, no_wrap=True)
    table.add_column(reword("With Skill"), justify="right", no_wrap=True, width=_condition_label_width())
    table.add_column("", no_wrap=True, width=10)
    table.add_column(reword("No Skill"), justify="right", no_wrap=True, width=9)
    table.add_column("", no_wrap=True, width=10)
    table.add_column("Lift", justify="right", no_wrap=True, width=8)

    for agent_index, (agent, raw) in enumerate(agents.items()):
        if agent_index:
            table.add_section()
        if len(agents) > 1:
            table.add_row(Text(f"Agent: {safe(agent)}", style=f"bold {TEXT}"), "", "", "", "", "")
        data = raw if isinstance(raw, Mapping) else {}
        for dimension in DIMENSION_DISPLAY:
            with_dimensions = data.get("dimensions_with_skill")
            baseline_dimensions = data.get("dimensions_without_skill")
            with_dimension = with_dimensions.get(dimension) if isinstance(with_dimensions, Mapping) else None
            baseline_dimension = (
                baseline_dimensions.get(dimension) if isinstance(baseline_dimensions, Mapping) else None
            )
            with_score = (
                with_dimension.get("score")
                if _condition_usable(data, "with_skill") and isinstance(with_dimension, Mapping)
                else None
            )
            baseline_score = (
                baseline_dimension.get("score")
                if _condition_usable(data, "without_skill") and isinstance(baseline_dimension, Mapping)
                else None
            )
            with_numeric = _finite_number(with_score)
            baseline_numeric = _finite_number(baseline_score)
            with_na = with_numeric is None and dimension_is_not_applicable(
                dimension, _not_applicable_metrics(data, "with_skill")
            )
            baseline_na = baseline_numeric is None and dimension_is_not_applicable(
                dimension, _not_applicable_metrics(data, "without_skill")
            )
            with_skipped = _condition_status(data, "with_skill") == "skipped"
            with_cell, with_bar = (
                _not_applicable_cell()
                if with_na
                else _score_cell(with_numeric, unavailable="skipped" if with_skipped else "NO SCORE")
            )
            baseline_skipped = _condition_status(data, "without_skill") == "skipped"
            if baseline_skipped:
                baseline_cell, baseline_bar = Text("skipped", style="dim"), Text("")
            else:
                baseline_cell, baseline_bar = _not_applicable_cell() if baseline_na else _score_cell(baseline_numeric)
            delta = (
                with_numeric - baseline_numeric
                if not _never_activated(data) and with_numeric is not None and baseline_numeric is not None
                else None
            )
            row = [
                Text(DIMENSION_DISPLAY.get(dimension, dimension.title()), style="bold"),
                with_cell,
                with_bar,
                baseline_cell,
                baseline_bar,
                _delta_cell(delta, not_applicable=with_na or baseline_na, skipped=with_skipped),
            ]
            table.add_row(*row)

    caption = (
        f"Each row shows {reword('with-skill')}, {reword('no-skill')}, and dimension lift. "
        "Dimensions are report-only rollups; custom metrics do not change them."
    )
    table.caption = caption
    table = _responsive_conditions(table, console)
    console.print(
        Panel(
            table,
            title="[bold]Results by Dimension[/bold]",
            border_style=FAINT,
            padding=(1, 0),
        )
    )


def _insight_message(item: object) -> str:
    if isinstance(item, Mapping):
        title = str(item.get("title") or "").strip()
        message = str(item.get("message") or item.get("suggestion") or "").strip()
        if title and message and title.casefold() not in message.casefold():
            return f"{title}: {message}"
        return message or title
    return str(item).strip()


def _insight_key(value: object) -> str:
    return " ".join(str(value).casefold().split())


def _insight_rows(items: object, *, excluded_messages: set[str] | None = None) -> list[tuple[str, str]]:
    if not isinstance(items, list):
        return []
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    excluded = {_insight_key(message) for message in excluded_messages or set()}
    excluded.discard("")
    for item in items:
        message = _insight_message(item)
        message_key = _insight_key(message)
        candidates = {message_key}
        if isinstance(item, Mapping):
            raw_message = str(item.get("message") or item.get("suggestion") or "").strip()
            if raw_message:
                candidates.add(_insight_key(raw_message))
        if not message_key or message_key in seen or candidates.intersection(excluded):
            continue
        severity = str(item.get("severity") or "") if isinstance(item, Mapping) else ""
        rows.append((severity, message))
        seen.add(message_key)
    return rows


def _render_feedback_and_suggestions(
    *,
    console: Console,
    result: Mapping[str, Any],
    safe: Any,
    excluded_messages: set[str] | None = None,
) -> None:
    agent_eval = result.get("tier3_feedback")
    if not isinstance(agent_eval, Mapping):
        # Backward compatibility for results produced by the first unified
        # reporting implementation.
        agent_eval = result.get("agent_eval")
    if not isinstance(agent_eval, Mapping):
        return

    feedback = _insight_rows(agent_eval.get("conclusions"), excluded_messages=excluded_messages)
    suggestions = _insight_rows(agent_eval.get("recommendations"), excluded_messages=excluded_messages)
    if not suggestions:
        suggestions = _insight_rows(agent_eval.get("suggestions_v2"), excluded_messages=excluded_messages)
    if not suggestions:
        suggestions = _insight_rows(agent_eval.get("suggestions"), excluded_messages=excluded_messages)
    if not feedback and not suggestions:
        return

    body = Text()
    has_html_report = bool(result.get("report_path"))
    if feedback:
        body.append("Feedback\n", style="bold")
        for severity, message in feedback[:3]:
            icon, style = {
                "fail": ("✗", "red"),
                "warn": ("⚠", "yellow"),
                "pass": ("✓", "green"),
            }.get(severity, ("•", "dim"))
            body.append(f"  {icon} ", style=style)
            body.append(f"{safe(message)}\n")
        if len(feedback) > 3:
            location = "in the HTML report" if has_html_report else "not shown"
            body.append(f"  … {len(feedback) - 3} more feedback item(s) {location}.\n", style="dim")

    if suggestions:
        if feedback:
            body.append("\n")
        body.append("Suggestions\n", style="bold")
        for index, (_severity, message) in enumerate(suggestions[:5], start=1):
            body.append(f"  {index}. ", style=AMBER)
            body.append(f"{safe(message)}\n")
        if len(suggestions) > 5:
            location = "in the HTML report" if has_html_report else "not shown"
            body.append(f"  … {len(suggestions) - 5} more suggestion(s) {location}.\n", style="dim")

    console.print(
        Panel(
            body,
            title=Text("Feedback & Suggestions", style=f"bold {TEXT}"),
            border_style=FAINT,
            padding=(1, 1),
        )
    )


def _case_first_summary(result: Mapping[str, Any], *, console: Console, skill_path: Path | None) -> bool:
    from skillevaluator.tier3.case_summary import (
        load_case_findings,
        render_case_summary,
        save_case_findings,
        what_to_fix,
    )

    run_dir = result.get("run_dir") or result.get("output_dir")
    fixes = None
    if run_dir and Path(str(run_dir)).is_dir():
        try:
            # The HTML report render writes this first; reuse it so CLI and report show the same fixes.
            fixes = load_case_findings(Path(str(run_dir)))
            if not isinstance(fixes, list):
                fixes = what_to_fix(result, run_dir=Path(str(run_dir)), skill_path=skill_path)
                save_case_findings(Path(str(run_dir)), fixes)
        except Exception:  # advisory panel: never break the run summary
            logging.getLogger(__name__).debug("What-to-fix skipped", exc_info=True)
    shown = render_case_summary(result, console=console, fixes=fixes)
    if shown and run_dir and Path(str(run_dir)).is_dir():
        from skillevaluator.tier3.next_steps import next_steps, render_next_steps

        secrets = secret_values_from_environment(os.environ)
        try:
            steps = next_steps(result, run_dir=Path(str(run_dir)), fixes=fixes)
        except Exception:  # advisory panel: never break the run summary
            logging.getLogger(__name__).debug("Next steps skipped", exc_info=True)
            steps = []
        render_next_steps(
            steps, console=console, safe=lambda value: redact_progress_detail(value, secret_values=secrets)
        )
    return shown


def _render_token_usage(console: Console, result: Mapping[str, Any], safe: Any) -> None:
    """Print the per-agent token sums that the report step recorded: measured, not scored.

    The pointer to the case rows names only the reports the run recorded
    writing: a Harbor run records ``tier3-benchmark.md`` in ``benchmark_path``
    only when the file exists, a NeMo Gym run writes ``report.html`` alone, and
    a run whose report step failed records neither.
    """
    from skillevaluator.reporting.tier3_token_usage import (
        EVALUATE_CASE_POINTER,
        EVALUATE_REPORT_CASE_POINTER,
        render_token_usage_table,
    )

    pointer = (
        EVALUATE_CASE_POINTER
        if result.get("benchmark_path")
        else EVALUATE_REPORT_CASE_POINTER
        if result.get("report_path")
        else ""
    )
    render_token_usage_table(console, result.get("token_usage"), case_pointer=pointer, text=safe)


def render_evaluation_result(
    result: Mapping[str, Any],
    *,
    console: Console,
    verbose: bool = True,
    skill_path: Path | None = None,
) -> None:
    """Render persisted engine truth, aggregating only canonical score components.

    The case-first summary always leads; ``verbose`` adds the per-evaluator and
    per-dimension tables and the metric findings report, which are also shown
    when the result has no per-case rows. The result of a run on a prepared
    runtime package names its arms and lift after the bundle.
    """
    with bundle_run_wording(is_bundle_result(result)):
        _render_evaluation_result(result, console=console, verbose=verbose, skill_path=skill_path)


def _render_evaluation_result(
    result: Mapping[str, Any],
    *,
    console: Console,
    verbose: bool,
    skill_path: Path | None,
) -> None:
    secret_values = secret_values_from_environment(os.environ)

    def safe(value: object) -> str:
        return redact_progress_detail(value, secret_values=secret_values)

    rendered_feedback_messages: set[str] = set()
    status = str(result.get("execution_status") or "unknown")
    warnings = result.get("warnings") if isinstance(result.get("warnings"), list) else []
    display_status = "degraded" if status == "succeeded" and warnings else status
    duration = result.get("duration_seconds")
    if _finite_number(duration) is not None:
        console.print(f"Time: {float(duration):.1f}s")
    baseline = result.get("baseline")
    if isinstance(baseline, Mapping) and (baseline.get("mode") == "reused" or baseline.get("reuse_reason")):
        from skillevaluator.tier3.baseline_store import baseline_description

        console.print(safe(baseline_description(dict(baseline))))
    selection = result.get("case_selection")
    if not isinstance(selection, Mapping):
        recorded_config = result.get("run_config")
        selection = recorded_config.get("case_selection") if isinstance(recorded_config, Mapping) else None
    if selection is not None:
        from skillevaluator.tier3.case_selection import partial_case_selection_line

        if selection_line := partial_case_selection_line(selection):
            console.print(Text(safe(selection_line), style="yellow"), soft_wrap=True)
    budget = result.get("budget")
    if isinstance(budget, Mapping) and (
        budget.get("status") == "exhausted"
        or budget.get("partial")
        or budget.get("not_run")
        or budget.get("observed_overruns")
        or any(value is not None for value in (budget.get("limits") or {}).values())
    ):
        from skillevaluator.tier3.harbor.run_budget import budget_line

        console.print(budget_line(dict(budget), agents=result.get("agents")))
    from skillevaluator.tier3.harbor.run_budget import budget_incomplete_reason

    budget_reason = budget_incomplete_reason(dict(budget)) if isinstance(budget, Mapping) else None
    if budget_reason:
        console.print(Text("RUN QUALITY VERDICT: INCOMPLETE", style="bold yellow"))
        console.print(Text(budget_reason, style="yellow"))
    provenance_line, provenance_is_template = dataset_provenance_display(result.get("dataset_provenance"))
    if provenance_line:
        console.print(Text(provenance_line, style="yellow" if provenance_is_template else "dim"))
    if comparison := result.get("prior_version_comparison"):
        for line in version_comparison_lines(comparison):
            console.print(Text(safe(line)))

    agents = result.get("agents")
    incomplete = status in {"failed", "incomplete"} and not any(
        _condition_usable(raw, variant)
        for raw in (agents.values() if isinstance(agents, Mapping) else [])
        if isinstance(raw, Mapping)
        for variant in ("with_skill", "without_skill")
    )
    has_partial = False
    for name, data in agents.items() if isinstance(agents, Mapping) else []:
        if isinstance(data, Mapping) and (comparison := partial_comparison_message(data)):
            console.print(Text(f"{safe(name)} — {comparison}", style="bold yellow"))
            has_partial = True
    if incomplete:
        rendered_feedback_messages = _render_incomplete_execution(
            result=result, console=console, safe=safe, has_partial=has_partial
        )
    has_cases = False
    if isinstance(agents, Mapping) and agents and not incomplete:
        if len(agents) > 1 and not budget_reason:
            run_verdict = str(result.get("verdict") or "").casefold()
            run_verdict_reason = ""
            if run_verdict not in {"pass", "fail", "neutral", "inconclusive"}:
                run_verdict, run_verdict_reason = _run_verdict_from_agents(agents)
            if run_verdict:
                style = GREEN if run_verdict == "pass" else RED if run_verdict == "fail" else "yellow"
                console.print(Text(f"RUN QUALITY VERDICT: {run_verdict.upper()}", style=f"bold {style}"))
                if run_verdict_reason:
                    console.print(Text(run_verdict_reason, style="yellow"))
        if not verbose:
            for agent, raw in agents.items():
                if not isinstance(raw, Mapping):
                    continue
                pass_at_k = raw.get("pass_at_k")
                conditions = (
                    (
                        pass_at_k.get("with_skill"),
                        pass_at_k.get("without_skill"),
                    )
                    if isinstance(pass_at_k, Mapping)
                    else ()
                )
                if not any(
                    isinstance(condition, Mapping)
                    and isinstance(condition.get("cases"), Mapping)
                    and condition["cases"]
                    for condition in conditions
                ):
                    continue
                lift = raw.get("lift") if isinstance(raw.get("lift"), Mapping) else {}
                overall = lift.get("overall") if isinstance(lift.get("overall"), Mapping) else {}
                if not overall and result.get("metric_set") == CUSTOM_ONLY_METRIC_SET:
                    custom_lift = raw.get("custom_lift")
                    overall = (
                        custom_lift.get("overall")
                        if isinstance(custom_lift, Mapping) and isinstance(custom_lift.get("overall"), Mapping)
                        else {}
                    )
                with_usable = _condition_usable(raw, "with_skill")
                baseline_usable = (
                    _condition_usable(raw, "without_skill") and _condition_status(raw, "without_skill") != "skipped"
                )
                headlines = _agent_score_headlines(
                    result=result,
                    agent=str(agent),
                    data=raw,
                    with_usable=with_usable,
                    baseline_usable=baseline_usable,
                    overall=overall,
                    safe=safe,
                )
                for headline in headlines:
                    console.print(headline)
                if headlines:
                    console.print()
        has_cases = _case_first_summary(result, console=console, skill_path=skill_path)
    sufficiency = result.get("dataset_sufficiency")
    if isinstance(sufficiency, Mapping) and isinstance(sufficiency.get("coverage_summary"), str):
        style = "yellow" if sufficiency.get("status") == "provisional" else "dim"
        console.print(Text(safe(sufficiency["coverage_summary"]), style=style))
    if isinstance(agents, Mapping) and agents:
        agent_entries = [(str(name), value) for name, value in agents.items() if isinstance(value, Mapping)]
        attempt_policy = result.get("attempt_policy") if isinstance(result.get("attempt_policy"), Mapping) else {}
        for agent_name, best_data in agent_entries:
            volume = evidence_volume_for_conditions(
                best_data.get("conditions"),
                trial_failures=best_data.get("trial_failures"),
                baseline_only=result.get("mode") == "baseline_only",
                dataset_summary=result.get("dataset_summary"),
                rewards_by_arm={
                    "with_skill": best_data.get("rewards"),
                    "without_skill": best_data.get("rewards_baseline"),
                },
                uniform_attempts=not bool(attempt_policy.get("stop_on_pass")),
                attempts_per_case=attempt_policy.get("max_attempts"),
            )
            evidence_line = format_evidence_volume(volume)
            if evidence_line:
                style = "yellow" if evidence_line.startswith("Limited evidence:") else "dim"
                label = f"{agent_name}: " if len(agent_entries) > 1 else ""
                console.print(Text(safe(label + evidence_line), style=style))
    detailed = verbose or not has_cases
    if isinstance(agents, Mapping) and agents and not incomplete and detailed:
        metrics = _display_metrics(result, agents)
        for agent, raw in agents.items():
            data = raw if isinstance(raw, Mapping) else {}
            _render_agent_scores(
                console=console,
                result=result,
                agent=str(agent),
                data=data,
                metrics=metrics,
                safe=safe,
                verbose=verbose,
            )

        _render_dimensions(console=console, agents=agents, safe=safe)

        from skillevaluator.reporting.tier3_statistics import render_statistics_tables

        render_statistics_tables(console, agents, text=safe)

        _render_token_usage(console, result, safe)

        # The per-evaluator findings report — evaluator reasonings, evidence
        # pointers, and next-step suggestions — is the feedback surface that
        # follows the score tables.
        run_dir = result.get("run_dir") or result.get("output_dir")
        try:
            from skillevaluator.tier3.harbor.report import display_findings_report

            rendered_feedback_messages = (
                display_findings_report(
                    dict(result),
                    str(result.get("skill_name") or ""),
                    [
                        str(agent)
                        for agent, data in agents.items()
                        if not isinstance(data, Mapping) or not _never_activated(data)
                    ],
                    Path(str(run_dir)) if run_dir else Path(),
                )
                or set()
            )
        except Exception:  # advisory panel: never break the run summary
            logging.getLogger(__name__).debug("Findings report skipped", exc_info=True)
    elif incomplete and detailed:
        # A run whose arms all failed has no scores to show, but its attempts still used tokens.
        _render_token_usage(console, result, safe)

    render_declarative_coverage(console, agents, text=safe)

    # A recovered timeout or transient failure is neither a failure nor a score; say so instead of staying silent.
    for line in _recovered_attempt_lines(agents) if isinstance(agents, Mapping) else []:
        console.print(Text(safe(line), style="yellow"))

    errors = result.get("execution_errors") or result.get("error") or []
    if isinstance(errors, str):
        errors = [errors]
    rendered_errors = [str(error) for error in errors if str(error).strip()] if isinstance(errors, list) else []
    if isinstance(agents, Mapping):
        for agent, raw in agents.items():
            if isinstance(raw, Mapping):
                agent_errors = [*_condition_failures(str(agent), raw), *_trial_failures(str(agent), raw)]
                rendered_errors.extend(agent_errors)
                if raw.get("execution_status") not in {None, "succeeded", "complete", "skipped"} and not agent_errors:
                    rendered_errors.append(f"{agent} evaluation failed without diagnostic details")
    if not incomplete and (rendered_errors or warnings):
        status_style = "bold red" if rendered_errors else "bold yellow"
        console.print(Text(f"Tier 3 Evaluation: {display_status.upper()}", style=status_style))
        if not detailed:
            for warning in warnings:
                console.print(Text(f"  warning: {safe(warning)}", style="yellow"))
            if rendered_errors:
                console.print(f"  {len(dict.fromkeys(rendered_errors))} failure detail(s): --verbose or report.html")
        else:
            findings = Text()
            if rendered_errors:
                findings.append("Failures\n", style="bold red")
                for error in dict.fromkeys(rendered_errors):
                    findings.append(f"  - {safe(error)}\n")
            if warnings:
                findings.append("Warnings\n", style="bold yellow")
                for warning in warnings:
                    findings.append(f"  - {safe(warning)}\n")
            console.print(
                Panel(
                    findings,
                    title="[bold]Findings[/bold]",
                    border_style="red" if rendered_errors else "yellow",
                    padding=(1, 1),
                )
            )
        from skillevaluator.tier3.next_steps import render_judge_budget_steps

        render_judge_budget_steps(rendered_errors, console=console)

    # Keep payload-only insights while filtering exact items already printed by
    # the detailed per-evaluator report.
    if detailed or incomplete:
        _render_feedback_and_suggestions(
            console=console,
            result=result,
            safe=safe,
            excluded_messages=rendered_feedback_messages,
        )

    artifact_rows: list[tuple[str, str]] = []
    viewer_source = dict(result)
    raw_viewer = viewer_source.get("harbor_viewer")
    uploads = raw_viewer.get("uploads") if isinstance(raw_viewer, dict) else None
    if isinstance(raw_viewer, dict) and isinstance(uploads, list) and uploads:
        # Project raw uploads without replacing canonical jobs or run metadata.
        from skillevaluator.evaluation.tier3_report import _harbor_viewer_from_engine_result

        uploaded = _harbor_viewer_from_engine_result({"harbor_viewer": {"uploads": uploads}})
        jobs = normalize_harbor_viewer_for_display(viewer_source).get("jobs", [])
        by_url = {job["url"]: job for job in jobs}
        for job in uploaded.get("jobs", []):
            retained = by_url.get(job["url"])
            if retained is None:
                jobs.append(job)
                by_url[job["url"]] = job
            elif not retained.get("analysis_url") and job.get("analysis_url"):
                # Enrich only the same validated job; canonical metadata wins.
                retained["analysis_url"] = job["analysis_url"]
        viewer_source["harbor_viewer"] = {**raw_viewer, "jobs": jobs}
    for job in harbor_job_links(viewer_source):
        artifact_rows.append(("Harbor job", safe(job["name"])))
        for key, label in (("url", "Results"), ("analysis_url", "Analysis")):
            if job.get(key):
                artifact_rows.append((label, safe(job[key])))
    report_path = result.get("report_path")
    if report_path:
        raw_report_path = str(report_path)
        windows_path = PureWindowsPath(raw_report_path)
        report_name = (
            windows_path.name
            if "\\" in raw_report_path or windows_path.drive or windows_path.root
            else PurePosixPath(raw_report_path).name
        )
        safe_name = safe(report_name)
        safe_path = safe(report_path)
        normalized_relative = PurePosixPath(raw_report_path.replace("\\", "/"))
        basename_only = not normalized_relative.is_absolute() and normalized_relative.parts == (report_name,)
        report_display = safe_name if basename_only else f"{safe_name} · {safe_path}"
        artifact_rows.append(("📊 HTML report", report_display))
    output_dir = result.get("run_dir") or result.get("output_dir")
    if output_dir:
        artifact_rows.append(("📁 Output", safe(output_dir)))
    jobs_dir = result.get("harbor_jobs_dir")
    if jobs_dir and result.get("harbor_jobs_retained") and Path(str(jobs_dir)).is_dir():
        artifact_rows.append(("🔍 Inspect jobs", safe(format_harbor_view_command(str(jobs_dir)))))
    if artifact_rows:
        artifacts = Table.grid(padding=(0, 1), expand=True)
        artifacts.add_column(style="bold", no_wrap=True)
        artifacts.add_column(ratio=1, overflow="fold", no_wrap=False)
        for label, value in artifact_rows:
            artifacts.add_row(Text(label), Text(value, overflow="fold", no_wrap=False))
        console.print(
            Panel(
                artifacts,
                title="[bold]Artifacts[/bold]",
                border_style=FAINT,
                padding=(0, 1),
            )
        )


def render_result(result: Mapping[str, Any]) -> str:
    """Return the stable non-color rendering used by tests and API callers."""
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=False, color_system=None, width=1000)
    render_evaluation_result(result, console=console)
    return stream.getvalue()
