# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publication-ready BENCHMARK.md reporter for skill evaluation cards."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

from skillevaluator.constants import (
    DIMENSION_HINTS,
    DIMENSION_MAPPING,
    DIMENSION_VERDICT_NEUTRAL_THRESHOLD,
    DIMENSION_VERDICT_PASS_THRESHOLD,
    SIGNAL_EVIDENCE_SOURCES,
    TIER3_LIFT_FAIL_THRESHOLD,
    TIER3_LIFT_PASS_THRESHOLD,
)
from skillevaluator.publication_evidence import result_has_publication_evidence, result_publication_evidence
from skillevaluator.publication_text import publication_confusable_skeleton
from skillevaluator.reporting.base import (
    AgentDimensionGate,
    PublicationTargetIdentity,
    ReporterBase,
    _optional_tier2_catalog_skip,
    agent_eval_baseline_not_applicable,
    agent_eval_dimension_breakdown,
    agent_eval_dimension_verdict,
    agent_eval_publication_dataset_provenance,
    agent_eval_publication_evaluated_at,
    agent_eval_publication_evidence_complete,
    agent_eval_publication_run_id,
    assess_tier3_evidence,
    get_skip_reason,
    is_advisory_agent_eval_skip,
    is_cleanly_skipped,
    is_tier2_result,
    is_tier3_result,
    missing_tier1_publication_checks,
    publication_identity_present,
    publication_semantic_text,
    publication_target_for_results,
    resolve_benchmark_policy,
    result_has_execution_evidence,
    result_matches_publication_target,
    select_agent_eval_payload,
    tier1_unscanned_publication_paths,
    unrecognized_tier2_results,
)
from skillevaluator.reporting.declarative_coverage import (
    DENOMINATOR_NOTE,
    attempt_denominators,
    check_status,
    coverage_summary,
    declarative_coverage_groups,
)
from skillevaluator.reporting.run_status import resolve_run_status
from skillevaluator.reporting.summary_copy import SKILL_LIFT_DEFINITION, format_pass_threshold, pass_at_k_summary
from skillevaluator.reporting.tier3_coverage import IncompleteArm, incomplete_arms
from skillevaluator.reporting.tier3_scope import (
    completed_agent_result,
    tolerated_baseline_agents,
    validate_report_scope,
)
from skillevaluator.reporting.tier3_token_usage import token_usage_markdown_lines
from skillevaluator.source_identity import evaluated_source_revision, recorded_evaluated_source
from skillevaluator.subject_wording import reword, subject_word
from skillevaluator.tier3.baseline_store import baseline_description
from skillevaluator.tier3.case_selection import partial_case_selection_line
from skillevaluator.tier3.dataset_provenance import dataset_provenance_display
from skillevaluator.tier3.evidence_volume import format_evidence_volume
from skillevaluator.tier3.version_comparison import version_comparison_lines
from skillevaluator.tier3_environments import HARBOR_ENV_MODES

if TYPE_CHECKING:
    from skillevaluator.models import Finding, ValidationResult
    from skillevaluator.reporting.base import PublicationAssessment


# These fields are empty because the orchestration input did not supply them,
# which is a different cause from the legacy/non-live wording used elsewhere.
_SOURCE_UNRECORDED = "not recorded (not supplied by the orchestration input)"
# Case rows of the token usage table. The card has a size limit; the JSON payload keeps every case.
_MAX_TOKEN_USAGE_CASE_ROWS = 50
# The card's uppercase vocabulary for one shared publication assessment status.
_ASSESSMENT_STATUSES = {"pass": "PASS", "neutral": "NEUTRAL", "fail": "FAIL", "incomplete": "INCOMPLETE"}

_SIGNAL_DESCRIPTIONS = {
    "security": "unsafe operations, secret leakage, and unauthorized access",
    "skill_execution": "whether the expected skill was found and executed",
    "skill_efficiency": "routing quality, workspace-aware skill reads, and productive tool use",
    "accuracy": "final-answer correctness against the reference answer",
    "goal_accuracy": "whether the user's goal was achieved",
    "behavior_check": "whether the expected workflow behavior was followed",
    "token_efficiency": "token usage with and without the skill (reported separately; not scored as a dimension)",
}

_RETIRED_PRODUCT_NAME = re.compile(r"\b[a-z]*[\s_-]*skills[\s_-]*eval\b", flags=re.IGNORECASE)
_RETIRED_PRODUCT_TOKEN = re.compile(r"\bskills[\s_-]*eval\b", flags=re.IGNORECASE)
_RETIRED_SANDBOX_REFERENCE = re.compile(
    rf"\b{re.escape(chr(97) + 'stra')}[\s_\-\u2010-\u2015\u2043\u2212]+sandbox\b",
    flags=re.IGNORECASE,
)
_POSIX_PATH_SEPARATORS = "/\u2044\u2215\u29f8"
_WINDOWS_PATH_SEPARATORS = "\\\u2216\u29f5"
_PATH_SEPARATOR_CLASS = re.escape(_POSIX_PATH_SEPARATORS + _WINDOWS_PATH_SEPARATORS)
_PATH_SEPARATOR_TRANSLATION = str.maketrans(
    {**dict.fromkeys(_POSIX_PATH_SEPARATORS[1:], "/"), **dict.fromkeys(_WINDOWS_PATH_SEPARATORS[1:], "\\")}
)
_PATH_START = re.compile(rf"(?<![A-Za-z0-9:/])(?:[A-Za-z]:[{_PATH_SEPARATOR_CLASS}]|[{_PATH_SEPARATOR_CLASS}])")
_QUOTED_ABSOLUTE_PATH = re.compile(
    rf"(?P<quote>['\"])(?P<path>(?:[A-Za-z]:[{_PATH_SEPARATOR_CLASS}]|[{_PATH_SEPARATOR_CLASS}])[^'\"\r\n]+)(?P=quote)"
)
_QUOTED_FILE_URI_PATH = re.compile(
    rf"(?P<quote>['\"])(?:file:)(?://[^/'\"\r\n]*)?"
    rf"(?P<path>(?:[A-Za-z]:[{_PATH_SEPARATOR_CLASS}]|[{_PATH_SEPARATOR_CLASS}])[^'\"\r\n]+)(?P=quote)",
    flags=re.IGNORECASE,
)
_FILE_URI_PATH = re.compile(
    rf"\bfile:(?://[^/\s'\"<>]*)?"
    rf"(?P<path>(?:[A-Za-z]:[{_PATH_SEPARATOR_CLASS}]|[{_PATH_SEPARATOR_CLASS}])[^\s'\"<>]+)",
    flags=re.IGNORECASE,
)
_PUBLIC_USER_PATH = re.compile(
    rf"(?P<path>(?:"
    rf"[{re.escape(_POSIX_PATH_SEPARATORS)}](?:Users|home)[{re.escape(_POSIX_PATH_SEPARATORS)}]"
    rf"|[A-Za-z]:[{_PATH_SEPARATOR_CLASS}]Users[{_PATH_SEPARATOR_CLASS}]"
    rf"|[{re.escape(_WINDOWS_PATH_SEPARATORS)}]Users[{re.escape(_WINDOWS_PATH_SEPARATORS)}]"
    rf")[^\s'\"<>]+)",
    flags=re.IGNORECASE,
)
_SHA256_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_MARKDOWN_INLINE_SPECIAL = re.compile(r"([\\*_\[\]~])")
_MARKDOWN_BLOCK_PREFIX = re.compile(r"^(?:#{1,6}|>|[+*-]|\d+[.)])(?=\s|$)")
# The public benchmark gate rejects a non-PASS card whose visible text contains
# this decision phrase, matching confusable aliases by treating each non-ASCII
# character as a wildcard for one letter. Untrusted text is screened the same way.
_DECISION_ALIAS_SENTINEL = "\x00"
_PUBLICATION_DECISION_PHRASE = "recommended for publication"
_PLAIN_DECISION_PHRASE = re.compile(r"recommended\s+for\s+publication", flags=re.IGNORECASE)
_MARKDOWN_THEMATIC_BREAK = re.compile(r"^(?:\s*[-*_]){3,}\s*$")
_PUBLICATION_URL_SCHEME = re.compile(r"(?P<scheme>https?|ftp)://", flags=re.IGNORECASE)
_PUBLICATION_WWW_PREFIX = re.compile(r"\bwww\.", flags=re.IGNORECASE)
_TRAILING_PATH_PUNCTUATION = ".,;!?)]}>`'\""
_LEGACY_AMBIGUOUS_UPLIFT = re.compile(r"\b(?P<score>\d+%)\s+\((?P<change>[+-]\d+%)\)")
_LEGACY_NUM_HEADER = re.compile(r"\|\s*Dimension\s*\|\s*Num\s*\|", flags=re.IGNORECASE)
# Score cells round half-up in this isolated context, so a caller's ambient
# decimal precision or rounding mode cannot change the published numbers.
_DISPLAY_DECIMAL_CONTEXT = Context(prec=28, rounding=ROUND_HALF_UP)


class BenchmarkReporter(ReporterBase):
    """Render a stable, publication-oriented ``BENCHMARK.md`` card."""

    def __init__(
        self,
        *,
        include_timestamp: bool = True,
        max_findings_shown: int = 5,
        skill_name: str | None = None,
        report_scope: str = "publication",
        evaluator_version: str | None = None,
    ) -> None:
        self.include_timestamp = include_timestamp
        self.max_findings_shown = max_findings_shown
        validate_report_scope(report_scope, [])
        self.report_scope = report_scope
        self.skill_name = skill_name
        # The version of the evaluator writing this card. A version recorded in
        # the Tier 3 payload still wins, because that is the build that ran the
        # live evaluation; this fills in a run without one, such as Tier 1 only.
        self.evaluator_version = evaluator_version

    @property
    def name(self) -> str:
        return "benchmark"

    @property
    def description(self) -> str:
        return "Publication-ready BENCHMARK.md skill evaluation card"

    def render(self, result: ValidationResult) -> str:
        return self.render_all([result])

    def render_all(self, results: list[ValidationResult]) -> str:
        validate_report_scope(self.report_scope, results)
        ae = _agent_eval_payload(results)
        completed = completed_agent_result(ae)
        publication_target = publication_target_for_results(
            results,
            ae,
            expected_skill_name=self.skill_name,
        )
        expected_skill_name = self.skill_name or (
            publication_target.skill_name if publication_target is not None else None
        )
        display_skill_name = self.skill_name or _skill_name(results, ae) or expected_skill_name or "skill"
        skill_name = _publication_safe_skill_name(display_skill_name)
        private_labels = _private_environment_labels(ae)
        policy = _benchmark_policy(results, ae, expected_skill_name=expected_skill_name)
        # One assessment decides the verdict and explains it, so the rendered
        # evidence cannot drift from the status printed above it.
        assessment = _publication_assessment(results, ae, expected_skill_name=expected_skill_name)
        status = _assessment_status(assessment)

        budget = ae.get("budget") if isinstance(ae, dict) else None
        budget_reason = None
        if isinstance(budget, dict):
            from skillevaluator.tier3.harbor.run_budget import budget_incomplete_reason, budget_line

            budget_reason = budget_incomplete_reason(budget)
        if budget_reason:
            tier3_callout = f"> **Tier 3: INCOMPLETE** — {budget_reason}"
        else:
            tier3_callout = (
                f"> **Tier 3 completed-agent result: {completed['verdict'].upper()}**"
                + (
                    f" — {_publication_safe_inline(completed['reason'], private_labels)}"
                    if completed and completed.get("reason")
                    else ""
                )
                if completed
                else "> **Tier 3: No complete agent result**"
            )
        # A partial run (max_cases, by_id, rerun_failed) repeats its case count
        # under the first line, so the top of the file never reads as a full-suite result.
        selection = (ae or {}).get("case_selection") or _mapping((ae or {}).get("summary")).get("case_selection")
        selection_line = partial_case_selection_line(selection)
        tier3_header = [tier3_callout]
        if selection_line:
            tier3_header += [">", f"> {_publication_safe_inline(selection_line)}"]
        lines: list[str] = (
            [*tier3_header, "", f"# Skill Benchmark: {skill_name}", ""]
            if self.report_scope == "tier3"
            else [
                f"# Skill Benchmark: {skill_name}",
                "",
                _verdict_callout(status),
                "",
                *_verdict_evidence_lines(status, assessment, ae, private_labels),
            ]
        )
        if self.report_scope == "tier3":
            lines.extend(
                [
                    "Publication: **NOT ASSESSED**. This report covers Tier 3 only; Tiers 1 and 2 are not covered by this report.",
                    reword("The verdict describes with-skill quality; lift is a separate baseline comparison."),
                    "",
                ]
            )
        elif status == "PASS":
            self._render_publication_recommendation(lines, results)
        elif status == "FAIL":
            lines.extend(
                [
                    (
                        "The skill should be reviewed before publication. Address the blocking findings below, "
                        "then rerun SkillEvaluator."
                    ),
                    "",
                ]
            )
        elif status == "INCOMPLETE":
            lines.extend(
                [
                    (
                        "One or more required evaluation tiers did not complete, so this benchmark is not "
                        "publication-complete."
                    ),
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    (
                        "Live evaluation did not show a material gain or regression. Collect more evidence or "
                        "improve the skill before making a publication decision."
                    ),
                    "",
                ]
            )

        if budget_reason and self.report_scope != "tier3":
            lines.extend([tier3_callout, ""])
        if isinstance(budget, dict):
            lines.extend([f"> {budget_line(budget, agents=ae.get('agents'))}", ""])

        tolerated_lines = []
        for tolerated in tolerated_baseline_agents(ae):
            scored, expected = tolerated["scored_attempts"], tolerated["expected_attempts"]
            counts = f" ({scored} of {expected} attempts scored)" if scored is not None and expected is not None else ""
            tolerated_lines.append(
                f"Baseline incomplete for **{_publication_safe_inline(tolerated['name'], private_labels)}**"
                f"{counts}: kept by `--tolerate-baseline-timeouts`, so its baseline and uplift are not reported."
            )
        if completed and (self.report_scope == "tier3" or completed["needs_attention"]):
            lines.append(
                f"{'Admitted-attempt agent' if budget_reason else 'Completed agent'}: "
                f"**{_publication_safe_inline(completed['name'], private_labels)}**; "
                f"score **{completed['score']:.4f}** ({completed['score'] * 100:.2f}%)."
            )
            if completed["lift"] is not None:
                lines.append(
                    reword(f"Skill Lift{' (admitted attempts only)' if budget_reason else ''}: ")
                    + f"**{completed['lift']:+.4f}** ({completed['lift'] * 100:+.2f} percentage points)."
                )
                lines.append(reword(SKILL_LIFT_DEFINITION))
            if pass_summary := pass_at_k_summary((ae or {}).get("pass_at_k"), (ae or {}).get("attempt_policy")):
                lines.extend([pass_summary, ""])
            if completed["needs_attention"]:
                lines.append(
                    "**Needs attention:** other execution failures remain. This completed-agent result does not certify the whole run."
                )
            lines.extend(tolerated_lines)
            if completed["recovered_attempts"]:
                lines.append(
                    f"Recovered {'failed' if completed['recovered_transient_attempts'] else 'timeout'} attempts: {completed['recovered_attempts']}; failed history is retained and excluded from scoring."
                )
            lines.append("")
        elif tolerated_lines:
            # No completed-agent result (for example, a cost limit left the
            # best agent's coverage short), but the tolerated baselines remain.
            lines.extend(["**Needs attention:** baseline timeouts were tolerated.", *tolerated_lines, ""])
        self._render_metadata(
            lines,
            results,
            ae,
            skill_name,
            policy,
            private_labels=private_labels,
            expected_skill_name=expected_skill_name,
        )
        self._render_report_purpose(lines)
        self._render_results_at_a_glance(lines, ae, private_labels)
        lines.extend(_agent_coverage_lines(ae, private_labels))
        lines.extend(_token_usage_lines(ae, private_labels))
        groups = declarative_coverage_groups((ae or {}).get("agents"))
        if groups:
            lines.extend(["## Declarative-check coverage", "", DENOMINATOR_NOTE, ""])
            for group in groups:
                lines.extend(
                    [
                        f"### {_md_cell(group['agent'], private_labels)} / {group['arm']}",
                        "",
                        coverage_summary(group),
                        "",
                        "Per-reward denominators: " + _md_cell(attempt_denominators(group), private_labels),
                        "",
                        "| Case / trial | Check | Expected | Status | Reason |",
                        "| --- | --- | --- | --- | --- |",
                    ]
                )
                for item in group["results"]:
                    values = (
                        item["case_id"],
                        item["trial_id"],
                        item["type"],
                        item["expected"],
                        check_status(item),
                        item["reason"],
                    )
                    case, trial, *evidence = (_md_cell(value, private_labels) for value in values)
                    lines.append("| " + " | ".join([f"{case} / {trial}", *evidence]) + " |")
                lines.append("")
        self._render_tier_status(
            lines,
            results,
            ae,
            policy,
            private_labels,
            expected_skill_name=expected_skill_name,
        )
        self._render_findings(lines, results, private_labels)
        self._render_methodology(lines, ae, private_labels)
        self._render_freshness(lines)

        return "\n".join(lines).rstrip() + "\n"

    def _render_publication_recommendation(
        self,
        lines: list[str],
        results: list[ValidationResult],
    ) -> None:
        lines.extend(["## Publication Recommendation", ""])
        if _advisory_agent_eval_skip_message(results):
            lines.append(
                "Tier 3 live evaluation was skipped and does not block required validation. "
                "Publication suitability in this report is based on the completed required-tier "
                "results; rerun Tier 3 when the live evaluation runtime is available."
            )
        else:
            lines.append("Recommended for publication based on the completed evaluation evidence in this report.")
        lines.append("")

    def _render_metadata(
        self,
        lines: list[str],
        results: list[ValidationResult],
        ae: dict[str, Any] | None,
        skill_name: str,
        benchmark_policy: dict[str, bool],
        *,
        private_labels: tuple[str, ...],
        expected_skill_name: str | None,
    ) -> None:
        lines.extend(["## Evaluation Metadata", "", f"- {subject_word().capitalize()}: `{skill_name}`"])

        publication_target = publication_target_for_results(
            results,
            ae,
            expected_skill_name=expected_skill_name,
        )
        if publication_target is not None:
            lines.append(
                f"- Source digest: `{publication_target.skill_digest}` ({publication_target.skill_digest_algorithm})"
            )
        else:
            lines.append("- Source digest: not recorded (legacy or unbound result)")

        quality_config = _quality_config_label(results, private_labels)
        if quality_config:
            lines.append(f"- Quality config: {quality_config}")
        quality_min_score = _quality_min_score(results)
        if quality_min_score is not None:
            lines.append(f"- Quality min score: {quality_min_score}")

        evaluated_at = _evaluated_at(ae)
        lines.append(
            f"- Evaluation date: {_publication_safe_inline(_evaluation_date(evaluated_at))}"
            if evaluated_at
            else "- Evaluation date: not recorded (legacy or non-live result)"
        )

        summary = _mapping((ae or {}).get("summary"))
        version = _first_publication_safe_label(
            ((ae or {}).get("evaluator_version"), summary.get("evaluator_version"), self.evaluator_version),
        )
        lines.append(
            f"- Evaluator version: `{version}`"
            if version
            else "- Evaluator version: not recorded (legacy or non-live result)"
        )

        # Validated by ``normalized_evaluated_source``, so the identity is
        # published verbatim: escaping would rewrite `_` and `@` and corrupt the
        # very value the card exists to record.
        source = _evaluated_source(results)
        repository = source.get("repository", "")
        lines.append(
            f"- Evaluated source: `{repository}`" if repository else "- Evaluated source: " + _SOURCE_UNRECORDED
        )

        revision = evaluated_source_revision(source)
        lines.append(
            f"- Evaluated source revision: `{revision}`"
            if revision
            else "- Evaluated source revision: " + _SOURCE_UNRECORDED
        )

        container_revision = source.get("evaluator_container_revision", "")
        lines.append(
            f"- Evaluator container revision: `{container_revision}`"
            if container_revision
            else "- Evaluator container revision: " + _SOURCE_UNRECORDED
        )

        agents = _agents(ae)
        if agents:
            lines.append(
                "- Agents: " + ", ".join(_agent_label(name, agent, private_labels) for name, agent in agents.items())
            )
        else:
            requested = (ae or {}).get("requested_agents") or []
            if isinstance(requested, list) and requested:
                labels = ", ".join(
                    f"{_human_agent_name(_first_publication_safe_label((agent,)) or 'Agent')} (model not recorded)"
                    for agent in requested
                )
                lines.append("- Agents: requested but not run — " + labels)
            else:
                lines.append("- Agents: not recorded (legacy or non-live result)")

        dataset_summary = _dataset_summary(ae)
        has_dataset_tasks = dataset_summary["total_tasks"] > 0 and dataset_summary["source"] != "unavailable"
        if has_dataset_tasks:
            composition = _dataset_composition_label(dataset_summary)
            lines.append(f"- Tasks: {dataset_summary['total_tasks']} evaluation tasks{composition}")
            sufficiency = ae.get("dataset_sufficiency") if isinstance(ae, dict) else None
            if isinstance(sufficiency, dict):
                coverage_summary = _safe_scalar_text(sufficiency.get("coverage_summary"))
                lines.append(
                    f"- {coverage_summary}"
                    if coverage_summary
                    else f"- Dataset sufficiency: {sufficiency.get('status', 'provisional')} — "
                    f"{_safe_scalar_text(sufficiency.get('reason')) or 'Dataset sufficiency is provisional'}"
                )
        else:
            lines.append("- Tasks: not recorded (legacy or non-live result)")
        evidence_line = format_evidence_volume((ae or {}).get("evidence_volume"))
        if evidence_line:
            lines.append(f"- Evidence volume: {evidence_line}.")

        dataset_line, _ = dataset_provenance_display(ae.get("dataset_provenance") if ae else None)
        if dataset_line:
            lines.append(f"- {_publication_safe_inline(dataset_line)}")

        dataset_provenance = agent_eval_publication_dataset_provenance(ae)
        if dataset_provenance is not None:
            digest, digest_algorithm = dataset_provenance
            safe_digest = _publication_safe_inline(digest)
            algorithm_label = f" ({_publication_safe_inline(digest_algorithm)})"
            lines.append(f"- Dataset digest: `{safe_digest}`{algorithm_label}")
        else:
            lines.append("- Dataset digest: not recorded (legacy or non-live result)")

        tier3_run_id = agent_eval_publication_run_id(ae)
        # The accessor admits only `[A-Za-z0-9][A-Za-z0-9._-]*`, which is inert in a
        # code span. Markdown escaping would put literal backslashes into runner IDs
        # such as `20261016_081505_4821_3f9c2a1b7d4e`.
        lines.append(
            f"- Tier 3 run ID: `{tier3_run_id}`"
            if tier3_run_id
            else "- Tier 3 run ID: not recorded (Tier 3 did not complete)"
        )
        if baseline := _mapping((ae or {}).get("baseline")):
            lines.append(f"- {_publication_safe_inline(baseline_description(baseline))}")
        selection = (ae or {}).get("case_selection") or _mapping((ae or {}).get("summary")).get("case_selection")
        if selection_line := partial_case_selection_line(selection):
            lines.append(f"- {_publication_safe_inline(selection_line)}")
        if comparison := _mapping((ae or {}).get("prior_version_comparison")):
            lines.extend(f"- {_publication_safe_inline(line)}" for line in version_comparison_lines(comparison))

        policy = _mapping((ae or {}).get("attempt_policy"))
        attempts = _nonnegative_int(policy.get("max_attempts"))
        if attempts > 0:
            lines.append(f"- Attempts per task: {attempts}")
        else:
            lines.append("- Attempts per task: not recorded (legacy or non-live result)")

        environment = _environment(ae)
        if environment:
            lines.append(f"- Environment: `{_publication_safe_environment(environment)}`")
        else:
            lines.append("- Environment: not recorded (legacy or non-live result)")

        tier2_requirement = "required for publication" if benchmark_policy["tier2_required"] else "optional by policy"
        lines.append(f"- Tier 2 evidence: {tier2_requirement}")
        tier3_requirement = "required for publication" if benchmark_policy["tier3_required"] else "optional by policy"
        lines.append(f"- Tier 3 evidence: {tier3_requirement}")
        if skip_message := _advisory_agent_eval_skip_message(results):
            lines.append(
                f"- Tier 3 live evaluation: SKIPPED — {_publication_safe_inline(skip_message, private_labels)}"
            )

        lines.append("")
        environment_note = _environment_note(environment)
        if environment_note:
            lines.extend([environment_note, ""])

    @staticmethod
    def _render_report_purpose(lines: list[str]) -> None:
        lines.extend(
            [
                "## What This Report Answers",
                "",
                f"The three-tier evaluation checks whether the {subject_word()}:",
                "",
                "- is safe to use;",
                "- produces correct answers;",
                "- is discovered and activated when needed;",
                "- helps the agent complete the user's goal and expected workflow; and",
                "- avoids wasted skill and tool usage.",
                "",
            ]
        )

    @staticmethod
    def _render_results_at_a_glance(
        lines: list[str],
        ae: dict[str, Any] | None,
        private_labels: tuple[str, ...],
    ) -> None:
        lines.extend(["## Results at a Glance", ""])
        agents = {name: _with_incomplete_baseline(agent) for name, agent in _agents(ae).items()}
        if not agents:
            lines.extend(
                [
                    "Tier 3 live-agent scores were not available. See the tier status table for what ran.",
                    "",
                ]
            )
            return

        headers = [
            "Measure",
            *[_agent_table_label(name, agent, private_labels) for name, agent in agents.items()],
        ]
        lines.append("| " + " | ".join(_md_cell(header, private_labels) for header in headers) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(agents)) + "|")

        baseline_only = (ae or {}).get("mode") == "baseline_only"
        overall_row = ["Overall"]
        shared_basis_agents: dict[tuple[str, ...], list[str]] = {}
        for name, agent in agents.items():
            with_skill = agent.get("with_skill", agent.get("overall_score"))
            baseline = agent.get("baseline")
            lift_overall = _mapping(agent.get("lift_overall"))
            if (
                not baseline_only
                and _number(lift_overall.get("with_skill")) is not None
                and _number(lift_overall.get("baseline")) is not None
            ):
                # Show the scores the published lift subtracts so the row matches it.
                if _number(lift_overall["with_skill"]) != _number(with_skill) or _number(
                    lift_overall["baseline"]
                ) != _number(baseline):
                    basis = _mapping(agent.get("lift_basis"))
                    excluded_metrics = basis.get("excluded_metrics")
                    excluded_cases = basis.get("excluded_cases")
                    causes = []
                    if isinstance(excluded_metrics, list) and any(
                        _mapping(item).get("reason") == "not_applicable" for item in excluded_metrics
                    ):
                        causes.append("dimensions only one arm scored")
                    if isinstance(excluded_cases, list) and any(
                        _mapping(item).get("reason") == "judge_mixed" for item in excluded_cases
                    ):
                        causes.append("cases judged by different models")
                    shared_basis_agents.setdefault(tuple(causes), []).append(name)
                with_skill, baseline = lift_overall["with_skill"], lift_overall["baseline"]
            overall_row.append(
                _score_transition_values(
                    baseline,
                    with_skill,
                    skill_never_activated=_mapping(agent.get("skill_activation")).get("status") == "never_activated",
                    baseline_only=baseline_only,
                )
            )
        lines.append("| " + " | ".join(_md_cell(value, private_labels) for value in overall_row) + " |")

        for label, field, numerator in (
            ("Required checks passed", "required_checks", "passed"),
            ("Goals met", "correct_answers", "correct"),
            ("Security clean", "security_clean", "clean"),
        ):
            row = [label]
            for agent in agents.values():
                comparison = agent.get(field)
                with_skill = comparison.get("with_skill") if isinstance(comparison, dict) else None
                without_skill = comparison.get("without_skill") if isinstance(comparison, dict) else None
                difference = comparison.get("difference") if isinstance(comparison, dict) else None
                with_counts = (
                    (with_skill.get(numerator), with_skill.get("scored")) if isinstance(with_skill, dict) else ()
                )
                without_counts = (
                    (without_skill.get(numerator), without_skill.get("scored"))
                    if isinstance(without_skill, dict)
                    else ()
                )
                valid_with = (
                    len(with_counts) == 2
                    and all(
                        isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in with_counts
                    )
                    and with_counts[1] > 0
                )
                valid_without = (
                    len(without_counts) == 2
                    and all(
                        isinstance(count, int) and not isinstance(count, bool) and count >= 0
                        for count in without_counts
                    )
                    and without_counts[1] > 0
                )
                if valid_with and valid_without:
                    if comparison.get("difference_unit") == "percentage_points":
                        delta = (
                            re.sub(r"^[+-]0\.0 ", "±0.0 ", f"{difference:+.1f} pp")  # a zero has no direction
                            if isinstance(difference, int | float) and not isinstance(difference, bool)
                            else "N/A"
                        )
                    else:
                        delta = (
                            f"{difference:+d}".replace("+0", "±0")
                            if isinstance(difference, int) and not isinstance(difference, bool)
                            else "N/A"
                        )
                    row.append(f"{without_counts[0]}/{without_counts[1]} → {with_counts[0]}/{with_counts[1]} ({delta})")
                elif valid_with:
                    row.append(f"{with_counts[0]}/{with_counts[1]} — baseline count unavailable")
                else:
                    row.append("N/A")
            lines.append("| " + " | ".join(_md_cell(value, private_labels) for value in row) + " |")

        has_partial = False
        for dim_id in DIMENSION_MAPPING:
            row = [dim_id.title()]
            for agent in agents.values():
                dimension = _agent_dimension(agent, dim_id)
                if dimension and dimension.get("partial"):
                    has_partial = True
                row.append(
                    _dimension_cell(
                        agent,
                        dim_id,
                        skill_never_activated=(
                            _mapping(agent.get("skill_activation")).get("status") == "never_activated"
                        ),
                        baseline_only=baseline_only,
                    )
                )
            lines.append("| " + " | ".join(_md_cell(value, private_labels) for value in row) + " |")

        failed_cases: list[tuple[str, object, str]] = []
        warning_cases: list[tuple[str, str]] = []
        for agent_name, agent in agents.items():
            pass_at_k = _mapping(agent.get("pass_at_k"))
            with_skill = _mapping(pass_at_k.get("with_skill"))
            cases = _mapping(with_skill.get("cases"))
            for case_id, case in cases.items():
                if not isinstance(case, dict):
                    continue
                label = f"{agent_name}: {case_id}" if len(agents) > 1 else str(case_id)
                attempts = case.get("attempts") if isinstance(case.get("attempts"), list) else []
                if case.get("passed") is False and case.get("attempts_used", 0) > 0:
                    reason = case.get("reason") or next(
                        (
                            attempt.get("reason")
                            for attempt in attempts
                            if isinstance(attempt, dict) and not attempt.get("passed") and attempt.get("reason")
                        ),
                        "required check failed",
                    )
                    failed_cases.append((label, case.get("best_score"), str(reason)))
                warning_cases.extend(
                    (label, str(warning))
                    for warning in case.get("warnings", [])
                    if isinstance(warning, str) and warning.strip()
                )
        if failed_cases:
            lines.extend(["", "### Failed cases", "", "| Case | Score | Reason |", "|---|---:|---|"])
            for case_id, score, reason in failed_cases:
                score_text = f"{score:.2f}" if isinstance(score, int | float) and not isinstance(score, bool) else "N/A"
                lines.append(
                    "| "
                    + " | ".join(
                        (
                            _md_cell(case_id, private_labels),
                            _md_cell(score_text, private_labels),
                            _md_cell(_publication_safe_inline(reason, private_labels), private_labels),
                        )
                    )
                    + " |"
                )
        if warning_cases:
            lines.extend(["", "### Warnings", ""])
            lines.extend(
                f"- **{_publication_safe_inline(case_id, private_labels)}**: "
                f"{_publication_safe_inline(warning, private_labels)}"
                for case_id, warning in warning_cases
            )

        lines.extend(
            [
                "",
                reword(
                    "**How to read this table:** baseline is the same task attempted without the target skill. "
                    "Scores are rounded to one decimal; threshold-adjacent values use additional precision so "
                    "their displayed band matches the verdict. Uplift is `skill score - baseline score`, "
                    "computed from those displayed scores and shown in percentage points."
                ),
                "",
                reword(
                    "Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, "
                    "45.0 percentage points above its 47.0% no-skill baseline."
                ),
                "",
                (
                    "**Not scored** means a signal the dimension needs produced no score, and **Not applicable** "
                    "means no eval case gave its signals anything to judge; neither is a score of zero. "
                    "Scoring Methodology below explains each dimension and where its evidence comes from."
                ),
                "",
            ]
        )
        if shared_basis_agents:
            for causes, names in shared_basis_agents.items():
                if causes == ("dimensions only one arm scored",):
                    explanation = (
                        "compares only the dimensions both arms scored, matching the published Skill Lift; "
                        "the detailed report's Overall scores can also include dimensions only one arm scored"
                    )
                elif causes == ("cases judged by different models",):
                    explanation = (
                        "compares cases judged by the same model in both arms, matching the published Skill Lift; "
                        "the detailed report's Overall scores can include cases judged by different models"
                    )
                elif causes:
                    explanation = (
                        "uses the dimensions both arms scored and cases judged by the same model, matching the "
                        "published Skill Lift; the detailed report's Overall scores can include other dimensions "
                        "or cases"
                    )
                else:
                    explanation = (
                        "uses the shared comparison basis for the published Skill Lift; the detailed report's "
                        "arm Overall scores can differ"
                    )
                lines.extend(
                    [
                        _md_cell("Overall for " + ", ".join(names) + " " + reword(explanation) + ".", private_labels),
                        "",
                    ]
                )
        if has_partial:
            lines.extend(
                [
                    (
                        "A partial dimension was calculated from only the available configured signals; "
                        "review the detailed report before relying on it."
                    ),
                    "",
                ]
            )

    def _render_tier_status(
        self,
        lines: list[str],
        results: list[ValidationResult],
        ae: dict[str, Any] | None,
        benchmark_policy: dict[str, bool],
        private_labels: tuple[str, ...],
        *,
        expected_skill_name: str | None,
    ) -> None:
        publication_target = publication_target_for_results(
            results,
            ae,
            expected_skill_name=expected_skill_name,
        )
        tier_groups = [
            ("Tier 1", "Static validation", _tier1_results(results)),
            ("Tier 2", "Semantic deduplication", _tier2_results(results)),
            ("Tier 3", "Live agent evaluation", _tier3_results(results)),
        ]

        lines.extend(
            [
                "## Tier Status",
                "",
                "| Tier | Purpose | Status | Evidence |",
                "|---|---|---|---|",
            ]
        )
        for tier, purpose, tier_results in tier_groups:
            status, evidence = _tier_status(
                tier,
                tier_results,
                ae,
                benchmark_policy,
                expected_skill_name=expected_skill_name,
                expected_publication_target=publication_target,
            )
            if self.report_scope == "tier3":
                if tier != "Tier 3":
                    status, evidence = "NOT COVERED", "Outside this report's Tier 3 scope"
                elif completed := completed_agent_result(ae):
                    status = completed["verdict"].upper()
                    evidence = "Completed-agent quality result; publication not assessed"
                    if completed["needs_attention"]:
                        evidence += "; other execution failures need attention"
            if tier == "Tier 3" and tier_results and (incomplete := _incomplete_arm_evidence(ae, private_labels)):
                evidence = f"{evidence}; {incomplete}"
            lines.append(f"| {tier} | {purpose} | **{status}** | {_md_cell(evidence, private_labels)} |")
        lines.append("")

        for tier, _purpose, tier_results in tier_groups:
            if tier_results and all(is_cleanly_skipped(result) for result in tier_results):
                lines.append(f"{tier} validation was skipped and executed 0 checks.")
                for reason in _skip_reasons(tier_results):
                    lines.append(f"- {_publication_safe_inline(reason, private_labels)}")
                lines.append("")

    def _render_findings(
        self,
        lines: list[str],
        results: list[ValidationResult],
        private_labels: tuple[str, ...],
    ) -> None:
        findings_with_result = [(finding, result) for result in results for finding in result.findings]
        blocking = [
            finding
            for finding, result in findings_with_result
            if not result.passed or finding.severity.value in {"critical", "high"}
        ]
        gate_failures = [
            (result.validator_name, message)
            for result in results
            if not result.passed
            for message in result.gate_failures
        ]

        if gate_failures or blocking:
            limit = max(0, self.max_findings_shown)
            entries = [
                f"- **GATE** {_publication_safe_inline(validator, private_labels)}: "
                f"{_publication_safe_inline(message, private_labels)}"
                for validator, message in gate_failures[:limit]
            ] + [_finding_line(finding, private_labels) for finding in _top_findings(blocking, limit=limit)]
            lines.extend(["## Blocking Findings", "", *entries[:limit]])
            if hidden := len(gate_failures) + len(blocking) - len(entries[:limit]):
                gates = max(0, len(gate_failures) - limit)
                lines.append(f"- {hidden} more not listed: {gates} gate failure(s), {hidden - gates} finding(s).")
            lines.append("")

        static_test_limitations = list(
            dict.fromkeys(
                message for result in results if (message := self._static_test_evidence_message(result)) is not None
            )
        )
        if static_test_limitations:
            lines.extend(["Test execution limitations:", ""])
            lines.extend(
                f"- {_publication_safe_inline(message, private_labels)}" for message in static_test_limitations
            )
            lines.append("")

        lines.extend(["## Findings and Observations", ""])
        lines.extend(["<details>", "<summary>Show detailed findings and successful checks</summary>", ""])

        findings = [finding for finding, _result in findings_with_result]
        if findings:
            for finding in _top_findings(findings, limit=self.max_findings_shown):
                lines.append(_finding_line(finding, private_labels))
            remaining = len(findings) - min(len(findings), self.max_findings_shown)
            if remaining > 0:
                lines.append(f"- {remaining} additional finding(s) are available in the full evaluation artifacts.")
        else:
            observations = [
                f"- {_publication_safe_inline(result.validator_name, private_labels)}: "
                f"{_publication_safe_inline(detail.message, private_labels)}"
                for result in results
                for detail in result.success_details[:1]
            ]
            lines.extend(observations or ["- No findings or successful-check details were recorded."])

        lines.extend(["", "</details>", ""])

    @staticmethod
    def _static_test_evidence_message(result: ValidationResult) -> str | None:
        """Return the static-test limitation from direct or aggregated results."""
        for detail in result.success_details:
            if detail.check_name == "test_discovery":
                return detail.message
        for detail in result.success_details:
            checks = detail.metadata.get("checks") if isinstance(detail.metadata, dict) else None
            if not isinstance(checks, list):
                continue
            for check in checks:
                if isinstance(check, dict) and check.get("name") == "test_discovery":
                    return "Target tests were not executed and coverage was not measured for any discovered skill"
        return None

    @staticmethod
    def _render_methodology(
        lines: list[str],
        ae: dict[str, Any] | None,
        private_labels: tuple[str, ...],
    ) -> None:
        policy = _mapping((ae or {}).get("verdict_policy"))
        attempt_policy = _mapping((ae or {}).get("attempt_policy"))
        attempt_threshold = _number(policy.get("attempt_pass_threshold", attempt_policy.get("pass_threshold")))
        dimension_pass = _number(policy.get("dimension_pass_threshold")) or DIMENSION_VERDICT_PASS_THRESHOLD
        dimension_neutral = (
            _number(policy.get("dimension_neutral_threshold"))
            if policy.get("dimension_neutral_threshold") is not None
            else DIMENSION_VERDICT_NEUTRAL_THRESHOLD
        )
        lift_pass = _number(policy.get("lift_pass_threshold"))
        lift_fail = _number(policy.get("lift_fail_threshold"))
        if lift_pass is None:
            lift_pass = TIER3_LIFT_PASS_THRESHOLD
        if lift_fail is None:
            lift_fail = TIER3_LIFT_FAIL_THRESHOLD

        lines.extend(
            [
                "## Scoring Methodology",
                "",
                "<details>",
                "<summary>Show dimension definitions, source signals, and thresholds</summary>",
                "",
                "| Dimension | What it measures | Scored signals | Evidence source | Baseline in this run |",
                "|---|---|---|---|---|",
            ]
        )
        agents = _agents(ae)
        baseline_only = (ae or {}).get("mode") == "baseline_only"
        for dim_id, config in DIMENSION_MAPPING.items():
            signals = _weighted_signals(config)
            meaning = " ".join(
                part for part in (config.get("question"), DIMENSION_HINTS.get(dim_id)) if isinstance(part, str) and part
            )
            evidence = "; ".join(
                dict.fromkeys(
                    SIGNAL_EVIDENCE_SOURCES[signal]
                    for signal in config.get("evaluators", [])
                    if signal in SIGNAL_EVIDENCE_SOURCES
                )
            )
            baseline = _baseline_coverage(agents, dim_id, baseline_only=baseline_only)
            lines.append(
                f"| {dim_id.title()} | {_trusted_md_cell(meaning)} | {_trusted_md_cell(signals)} | "
                f"{_trusted_md_cell(evidence[:1].upper() + evidence[1:])} | {_trusted_md_cell(baseline)} |"
            )

        lines.extend(
            [
                "",
                (
                    f"- Dimension bands: PASS at {dimension_pass:.0%} or above; NEUTRAL from "
                    f"{dimension_neutral:.0%} to below {dimension_pass:.0%}; FAIL below {dimension_neutral:.0%}."
                ),
                (
                    f"- Overall Tier 3 lift: PASS at +{lift_pass * 100:.0f} points or more; "
                    f"FAIL at {lift_fail * 100:.0f} points or less; values between those bands are NEUTRAL."
                ),
                reword(
                    "- Overall verdict: PASS only when every configured dimension passes for at least one "
                    "supported agent, with no with-skill case failing a required goal-accuracy or security check. "
                    "A scored unmet goal or security issue in any attempt fails its case and that agent's quality "
                    "verdict, even if all dimensions pass. "
                    "Baseline-arm required-check failures do not change this quality verdict. "
                    "Lift is reported as diagnostic evidence and does not override this gate."
                ),
            ]
        )
        if attempt_threshold is not None:
            lines.append(
                f"- The {format_pass_threshold(attempt_threshold, percent=True)} attempt pass threshold "
                "is a separate per-task gate; it is not the dimension pass threshold."
            )

        lines.extend(
            [
                (
                    "- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and "
                    "expected workflow adherence (`behavior_check`)."
                ),
                (
                    "- Token efficiency is a separate report-only signal. It does not change a dimension "
                    "score or the overall verdict."
                ),
                reword(
                    "- The baseline is the same eval cases run by the same agent without the skill. Every "
                    "dimension is compared with it when the baseline arm ran and scored that dimension."
                ),
                "",
                "Which number answers which question:",
                "",
                (
                    "- **Overall verdict** (top of this card): whether the evidence supports publishing the "
                    f"{subject_word()}. It needs every required tier, not only Tier 3 scores."
                ),
                (
                    "- **Dimension score**: how well the agent did on one question above when it had the "
                    f"{subject_word()}, from 0% to 100%."
                ),
                reword(
                    "- **Overall** row: when comparable baseline scores are available, the two scores used for "
                    "published Skill Lift, on the metrics and cases both arms scored comparably. Otherwise, "
                    "the available arm Overall score(s). These can differ from the headline with-skill score."
                ),
                reword(
                    "- **Uplift**: the displayed skill score minus the displayed no-skill baseline score. "
                    "Published Skill Lift compares Overall only on the metrics and cases both arms scored, "
                    "so it can differ. Uplift does not set the verdict."
                ),
                (
                    "- **pass@k** (HTML report and `pass_at_k_lift.json`): the share of eval cases with at least "
                    "one passing attempt out of k. It measures how repeatable success is, separately from the "
                    "dimension scores."
                ),
                (
                    "- **Quality Score** (Tier 1, out of 100): a static review of the skill's files. It is not an "
                    "input to any Tier 3 score or uplift."
                ),
                "",
            ]
        )

        signals = _metric_signals(ae)
        if signals:
            labels = _metric_labels(ae)
            lines.append("Signals present in this run:")
            lines.append("")
            for signal in signals:
                safe_signal = _publication_safe_inline(signal, private_labels)
                label = _publication_safe_label(
                    labels.get(signal, signal.replace("_", " ").title()),
                    private_labels,
                )
                description = _SIGNAL_DESCRIPTIONS.get(signal, "additional evaluator signal")
                lines.append(f"- `{safe_signal}` ({label}): {description}.")
            lines.append("")

        lines.extend(["</details>", ""])

    @staticmethod
    def _render_freshness(lines: list[str]) -> None:
        lines.extend(
            [
                "## Freshness",
                "",
                (
                    f"Regenerate this benchmark when the {subject_word()}, evaluation dataset, target agent/model, "
                    "evaluator version, environment, or scoring policy changes."
                ),
                "",
            ]
        )

    def get_file_extension(self) -> str:
        return ".md"


def _agent_eval_payload(results: list[ValidationResult]) -> dict[str, Any] | None:
    """Return the payload the score and run-detail lines describe.

    A card reports one live evaluation, so one payload is rendered: the
    strongest Tier 3 payload, selected independently of result order. That
    choice is safe for scores, which belong to a single run, but not for the
    evaluated-source identity: see ``_evaluated_source``, which folds every
    carrier instead so a second payload cannot be silently dropped.
    """
    return select_agent_eval_payload(results)


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _benchmark_policy(
    results: list[ValidationResult],
    ae: dict[str, Any] | None,
    *,
    expected_skill_name: str | None = None,
) -> dict[str, bool]:
    """Resolve the persisted publication policy for all configurable tiers."""
    return resolve_benchmark_policy(results, ae, expected_skill_name=expected_skill_name)


def _tier3_evidence_complete(ae: dict[str, Any] | None) -> bool:
    """Require a succeeded run with the minimum publication provenance."""
    return agent_eval_publication_evidence_complete(ae)


def _tier3_dimension_verdict(ae: dict[str, Any] | None) -> str | None:
    """Recompute the canonical verdict from every supported agent's dimensions."""
    return agent_eval_dimension_verdict(ae)


def _advisory_agent_eval_skip_message(results: list[ValidationResult]) -> str | None:
    if assess_tier3_evidence(results).status != "skipped":
        return None
    for result in results:
        if not is_advisory_agent_eval_skip(result):
            continue
        payload = result.metadata.get("agent_eval", {}) if result.metadata else {}
        provenance = payload.get("provenance", {}) if isinstance(payload, dict) else {}
        message = provenance.get("message") if isinstance(provenance, dict) else None
        return _safe_scalar_text(message).strip() or "Live evaluation did not run."
    return None


def _publication_assessment(
    results: list[ValidationResult],
    ae: dict[str, Any] | None,
    *,
    expected_skill_name: str | None = None,
) -> PublicationAssessment:
    """Return the one assessment the card's verdict and its explanation share."""
    return resolve_run_status(
        results,
        agent_eval=ae,
        expected_skill_name=expected_skill_name,
    ).publication_assessment


def _overall_status(
    results: list[ValidationResult],
    ae: dict[str, Any] | None,
    benchmark_policy: dict[str, bool],
    *,
    expected_skill_name: str | None = None,
) -> str:
    # Keep this compatibility wrapper so existing callers continue to use the
    # benchmark's uppercase vocabulary while every reporter shares one
    # publication assessment implementation.
    del benchmark_policy
    return _assessment_status(_publication_assessment(results, ae, expected_skill_name=expected_skill_name))


def _assessment_status(assessment: PublicationAssessment) -> str:
    """Project one assessment onto the card's uppercase verdict vocabulary."""
    return _ASSESSMENT_STATUSES.get(assessment.status, assessment.status.upper())


def _is_blocking_publication_skip(
    result: ValidationResult,
    benchmark_policy: dict[str, bool],
    *,
    results: list[ValidationResult],
) -> bool:
    """Return whether a clean skip blocks this publication policy."""
    return bool(
        is_cleanly_skipped(result)
        and not is_advisory_agent_eval_skip(result)
        and not _optional_tier2_catalog_skip(result, results)
        and not (_is_tier2(result) and not benchmark_policy["tier2_required"])
        and not (_is_tier3(result) and not benchmark_policy["tier3_required"])
    )


def _verdict_callout(status: str) -> str:
    labels = {
        "PASS": "✅ **Overall verdict: PASS — Recommended for publication**",
        "FAIL": "❌ **Overall verdict: FAIL — Publication blocked**",
        "INCOMPLETE": "⚠️ **Overall verdict: INCOMPLETE — Required evidence is missing**",
        "NEUTRAL": "**Overall verdict: NEUTRAL — Publication decision deferred**",
    }
    return f"> {labels.get(status, f'**Overall verdict: {status}**')}"


# The decision each status records, in the words of the assessment that
# produced it. A status without a rule here falls back to its recorded reasons.
_VERDICT_RULES = {
    "PASS": "every publication-required tier passed and the Tier 3 dimension gate passed.",
    "NEUTRAL": (
        "every publication-required tier completed, but no supported agent scored at or above the "
        "dimension PASS boundary on every dimension."
    ),
    "FAIL": "the evidence below blocks publication.",
    "INCOMPLETE": "required evidence is missing or unproven, as recorded below.",
}

_GATE_LABELS = {
    "pass": "pass",
    "neutral": "neutral",
    "fail": "fail",
    "inconclusive": "inconclusive",
}

_DIMENSION_GATE_STATE_TEXT = {
    "never_activated": "the skill never activated, so its scores are diagnostic only",
    "incomplete_evidence": "no complete dimension set was recorded, so the gate read nothing from this agent",
    "not_supported": "execution did not succeed, so the gate did not consider this agent",
}


def _dimension_boundaries() -> str:
    return (
        f"an agent passes when every dimension is at or above {DIMENSION_VERDICT_PASS_THRESHOLD:.0%} "
        f"and fails when any dimension is below {DIMENSION_VERDICT_NEUTRAL_THRESHOLD:.0%}"
    )


def _dimension_gate_evidence(
    entry: AgentDimensionGate,
    agent: dict[str, Any],
    private_labels: tuple[str, ...],
) -> str:
    """Describe, in one cell, what the gate read from one agent."""
    if entry.state == "scored":
        failing = [item for item in entry.scores if item[1] < DIMENSION_VERDICT_NEUTRAL_THRESHOLD]
        below_pass = [
            item
            for item in entry.scores
            if DIMENSION_VERDICT_NEUTRAL_THRESHOLD <= item[1] < DIMENSION_VERDICT_PASS_THRESHOLD
        ]
        if failing:
            listed = "; ".join(f"{name.title()} {_single_score_label(score)}" for name, score in failing)
            return f"{listed} below the {DIMENSION_VERDICT_NEUTRAL_THRESHOLD:.0%} FAIL boundary"
        if below_pass:
            listed = "; ".join(f"{name.title()} {_single_score_label(score)}" for name, score in below_pass)
            return f"{listed} below the {DIMENSION_VERDICT_PASS_THRESHOLD:.0%} PASS boundary"
        lowest = min(entry.scores, key=lambda item: item[1])
        return (
            f"every dimension at or above the {DIMENSION_VERDICT_PASS_THRESHOLD:.0%} PASS boundary "
            f"(lowest: {lowest[0].title()} {_single_score_label(lowest[1])})"
        )
    text = _DIMENSION_GATE_STATE_TEXT[entry.state]
    # Name why the agent was held out when the run recorded a reason, so an
    # excluded agent is visible here rather than silently absent.
    if excluded := "; ".join(str(arm) for arm in incomplete_arms(agent)):
        return f"{text} ({_publication_safe_inline(excluded, private_labels)})"
    return text


def _verdict_evidence_lines(
    status: str,
    assessment: PublicationAssessment,
    ae: dict[str, Any] | None,
    private_labels: tuple[str, ...],
) -> list[str]:
    """Render the rule and the evidence that produced *status*.

    Every statement here is read from ``assessment`` — the same object
    ``_overall_status`` projects the printed verdict from — and from the
    per-agent breakdown ``agent_eval_dimension_verdict`` folds into the Tier 3
    verdict that assessment carries. The explanation therefore cannot describe
    a decision other than the one in the callout above it.
    """
    tier3 = assessment.tier3
    breakdown = agent_eval_dimension_breakdown(tier3.payload if isinstance(tier3.payload, dict) else ae)
    gate_passed = tier3.status in {"pass", "neutral"} and any(entry.verdict == "pass" for entry in breakdown)
    rule = _VERDICT_RULES.get(status, "recorded below.")
    if status == "PASS" and not gate_passed:
        rule = "every publication-required tier passed; " + (
            "the recorded Tier 3 verdict is pass."
            if assessment.benchmark_policy.get("tier3_required")
            else "Tier 3 was optional by policy."
        )
    elif status == "NEUTRAL" and gate_passed:
        rule = (
            "every publication-required tier completed and the Tier 3 dimension gate passed, "
            "but the recorded Tier 3 verdict is neutral."
        )
    lines = [
        "### Why This Verdict",
        "",
        f"- Decision: **{status}** — {rule}",
    ]

    policy_note = (
        "required for publication" if assessment.benchmark_policy.get("tier3_required") else "optional by policy"
    )
    if tier3.status == "skipped":
        evidence_note = (
            "recorded agent scores do not certify a skipped evaluation."
            if breakdown
            else "no dimension evidence was recorded."
        )
        lines.append(f"- Tier 3 live evaluation: skipped ({policy_note}); {evidence_note}")
    else:
        completeness = "publication-complete" if tier3.evidence_complete else "not publication-complete"
        lines.append(
            f"- Tier 3 evidence: **{tier3.status.upper()}** ({completeness}; {policy_note}). "
            f"Dimension gate: {_dimension_boundaries()}."
        )

    for reason in assessment.reasons or (() if status == "PASS" else (tier3.reason,) if tier3.reason else ()):
        lines.append(f"- Blocking: {_publication_safe_inline(reason, private_labels)}")

    agents = _agents(ae)
    if breakdown:
        lines.extend(
            [
                "",
                "| Agent | Dimension gate | Evidence the gate read |",
                "|---|---|---|",
            ]
        )
        for entry in breakdown:
            agent = agents.get(entry.name, {})
            gate = _GATE_LABELS.get(entry.verdict or "", "not counted")
            lines.append(
                "| "
                + " | ".join(
                    (
                        _md_cell(_agent_display_label(entry.name, agent, private_labels), private_labels),
                        _trusted_md_cell(gate),
                        _md_cell(_dimension_gate_evidence(entry, agent, private_labels), private_labels),
                    )
                )
                + " |"
            )
        # Say why a row that looks worse than the verdict does not contradict
        # it, but only about rows this table actually shows.
        if status == "PASS" and gate_passed and any(entry.verdict == "fail" for entry in breakdown):
            lines.extend(
                [
                    "",
                    (
                        "A failing agent does not overturn this gate: it asks whether any one supported agent "
                        "passed every dimension, and one did."
                    ),
                ]
            )
        elif status == "PASS" and gate_passed and any(entry.verdict is None for entry in breakdown):
            lines.extend(
                [
                    "",
                    (
                        "An agent the gate did not count contributed no evidence either way: the gate asks "
                        "whether any one supported agent passed every dimension, and one did."
                    ),
                ]
            )
    lines.append("")
    return lines


def _skill_name(results: list[ValidationResult], ae: dict[str, Any] | None) -> str | None:
    if ae:
        summary = _mapping(ae.get("summary"))
        candidate = ae.get("skill_name") or summary.get("skill_name")
        if candidate_text := _safe_scalar_text(candidate).strip():
            return candidate_text
    for result in results:
        quality = result.metadata.get("quality_scores") if isinstance(result.metadata, dict) else None
        if isinstance(quality, dict) and (candidate := _safe_scalar_text(quality.get("skill_name")).strip()):
            return candidate
    return None


def _safe_scalar_text(value: object) -> str:
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value) if value.bit_length() <= 256 else ""
    if isinstance(value, float) and math.isfinite(value):
        return str(value)
    return ""


def _agents(ae: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    agents = (ae or {}).get("agents")
    if not isinstance(agents, dict):
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    normalized_names: set[str] = set()
    for raw_name, agent in agents.items():
        if not publication_identity_present(raw_name):
            return {}
        safe_name = publication_semantic_text(raw_name).strip()
        identity_key = safe_name.casefold()
        if not publication_identity_present(safe_name) or not isinstance(agent, dict):
            return {}
        if identity_key in normalized_names:
            return {}
        normalized_names.add(identity_key)
        normalized[safe_name] = agent
    return normalized


def _agent_label(
    name: str,
    agent: dict[str, Any],
    private_labels: tuple[str, ...] = (),
) -> str:
    display = _agent_display_label(name, agent, private_labels).replace(",", "&#44;")
    safe_model = _first_publication_safe_label(
        (agent.get("model"), agent.get("model_name"), agent.get("llm_model")),
    )
    if safe_model:
        return f"{display} (`{safe_model}`)"
    return f"{display} (model not recorded)"


def _agent_table_label(
    name: str,
    agent: dict[str, Any],
    private_labels: tuple[str, ...] = (),
) -> str:
    display = _agent_display_label(name, agent, private_labels)
    return f"{display} ({reword('Baseline → Skill Uplift')})"


def _agent_display_label(
    name: str,
    agent: dict[str, Any],
    private_labels: tuple[str, ...] = (),
) -> str:
    label = ""
    for value in (agent.get("display_name"), agent.get("label")):
        if not publication_identity_present(value):
            continue
        candidate = _normalized_publication_text(value)
        contains_private_label = any(
            re.search(
                rf"(?<![^\W_]){re.escape(private_label)}(?![^\W_])",
                candidate,
                flags=re.IGNORECASE,
            )
            for private_label in private_labels
        )
        if contains_private_label:
            continue
        label = _publication_safe_label(candidate)
        if publication_identity_present(label):
            break
        label = ""
    # A display label containing private environment identity is presentation
    # data, not proof. Fall back to the canonical executed-agent key instead
    # of substituting text that would falsify provenance.
    if not label:
        label = _first_publication_safe_label((name,))
    return _human_agent_name(label or "Agent")


def _first_publication_safe_label(
    values: tuple[object, ...],
    private_labels: tuple[str, ...] = (),
) -> str:
    for value in values:
        if not publication_identity_present(value):
            continue
        label = _publication_safe_label(value, private_labels)
        if publication_identity_present(label):
            return label
    return ""


def _human_agent_name(name: str) -> str:
    if name == "claude-code":
        return "Claude Code"
    if re.fullmatch(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", name):
        humanized = name.replace("_", " ").replace("-", " ").title()
    else:
        humanized = name.title()
    return humanized.replace("Skill" + "evaluator", "SkillEvaluator")


def _with_incomplete_baseline(agent: dict[str, Any]) -> dict[str, Any]:
    """Return ``agent`` for the score table, with a failed baseline arm in place of its baseline scores.

    A baseline arm that ran but failed has no baseline score, which the table
    would otherwise print as ``baseline not run``. With the arm in its place,
    each cell says how many baseline attempts scored instead.
    """
    arm = next((arm for arm in incomplete_arms(agent) if arm.condition == "without_skill"), None)
    if arm is None:
        return agent
    dimensions = agent.get("dimensions")
    if isinstance(dimensions, list):
        dimensions = [{**item, "baseline": arm} if isinstance(item, dict) else item for item in dimensions]
    return {**agent, "baseline": arm, "dimensions": dimensions}


def _agent_coverage_lines(ae: dict[str, Any] | None, private_labels: tuple[str, ...]) -> list[str]:
    """List each agent arm that ran but failed, with its scored attempts and first recorded failure."""
    notes = [
        f"{_agent_display_label(name, agent, private_labels)}: {arm.describe()}"
        for name, agent in _agents(ae).items()
        for arm in incomplete_arms(agent)
    ]
    if not notes:
        return []
    return ["### Agent coverage", "", *(f"- {_publication_safe_inline(note, private_labels)}" for note in notes), ""]


def _token_usage_lines(ae: dict[str, Any] | None, private_labels: tuple[str, ...]) -> list[str]:
    """Show measured token usage per agent and per case; it is not scored."""
    agents = _mapping(ae.get("agents")) if ae else {}

    def agent_label(name: str | None) -> str:
        if name is None:
            return "All agents"
        return _md_cell(_agent_display_label(name, _mapping(agents.get(name)), private_labels), private_labels)

    return token_usage_markdown_lines(
        (ae or {}).get("token_usage"),
        heading="## Token Usage",
        agent_label=agent_label,
        cell=lambda value: _md_cell(value, private_labels),
        max_case_rows=_MAX_TOKEN_USAGE_CASE_ROWS,
    )


def _incomplete_arm_evidence(ae: dict[str, Any] | None, private_labels: tuple[str, ...]) -> str:
    """Name each agent arm that ran but failed, for the Tier 3 evidence cell."""
    return ", ".join(
        f"{_agent_display_label(name, agent, private_labels)} {arm}"
        for name, agent in _agents(ae).items()
        for arm in incomplete_arms(agent)
    )


def _evaluated_at(ae: dict[str, Any] | None) -> str | None:
    return agent_eval_publication_evaluated_at(ae)


def _evaluation_date(value: str) -> str:
    candidate = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(candidate)
        if parsed.tzinfo is not None and parsed.utcoffset() is not None:
            parsed = parsed.astimezone(UTC)
        return parsed.date().isoformat()
    except ValueError:
        return value[:10] if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", value) else value


def _quality_config_label(results: list[ValidationResult], private_labels: tuple[str, ...]) -> str | None:
    """Return the Tier 1 quality config line, or ``None`` when no QUALITY result recorded one."""
    for result in results:
        config = result.metadata.get("quality_config") if isinstance(result.metadata, dict) else None
        if not isinstance(config, dict):
            continue
        source = config.get("source")
        digest = config.get("digest")
        if source not in {"packaged", "custom"} or not isinstance(digest, str) or not _SHA256_DIGEST.fullmatch(digest):
            continue
        file_name = config.get("file")
        file_label = (
            f" ({_publication_safe_inline(file_name, private_labels)})"
            if source == "custom" and isinstance(file_name, str) and file_name
            else ""
        )
        return f"{source}{file_label}, `{digest}`"
    return None


def _quality_min_score(results: list[ValidationResult]) -> int | float | None:
    """Return the Tier 1 quality pass threshold, or ``None`` when no QUALITY result recorded one."""
    for result in results:
        config = result.metadata.get("quality_config") if isinstance(result.metadata, dict) else None
        min_score = config.get("min_score") if isinstance(config, dict) else None
        if isinstance(min_score, (int, float)) and not isinstance(min_score, bool) and math.isfinite(min_score):
            return min_score
    return None


def _evaluated_source(results: list[ValidationResult]) -> dict[str, str]:
    """Return the validated evaluated-source identity recorded for this run.

    Every card shape needs a carrier for the identity, not just a completed
    Tier 3 run: a Tier 1-only card and an advisory Tier 3 skip can both publish
    a PASS. The identity is therefore read from every result's metadata and from
    every nested agent-eval payload alike, mirroring how the persisted
    publication policy is resolved.

    The results are handed to ``recorded_evaluated_source`` whole rather than
    alongside the single payload the score lines use, because that payload is
    the first one found: a run carrying two agent-eval results would otherwise
    publish the identity of whichever came first and would name the other after
    the list was reversed. Folding every carrier makes that disagreement raise
    ``EvaluatedSourceConflict`` in either order.

    The value is re-validated by the fold rather than trusted, because a card can
    be rendered from a hand-built or legacy metadata dict that never passed the
    producer. Kept separate from the evaluator/container provenance so a reader
    can tell which source tree was evaluated from the build that evaluated it.
    """
    return recorded_evaluated_source(result.metadata for result in results) or {}


def _environment(ae: dict[str, Any] | None) -> str | None:
    summary = _mapping((ae or {}).get("summary"))
    for value in (summary.get("environment"), (ae or {}).get("environment")):
        if publication_identity_present(value):
            return _safe_scalar_text(value).strip()
    return None


def _environment_note(environment: str | None) -> str | None:
    if not environment:
        return None
    public_environment = _publication_safe_environment(environment)
    lowered = public_environment.lower().replace("_", "-")
    if public_environment == "Isolated sandbox":
        return "Each task attempt ran in its own isolated sandbox."
    if "k8s" in lowered or "sandbox" in lowered:
        return "Each task attempt ran in its own isolated sandbox pod."
    if lowered == "kata":
        return "Each task attempt ran in its own Kata Containers microVM."
    if "docker" in lowered:
        return "Each task attempt ran in its own isolated Docker container."
    if "local" in lowered:
        return "Tasks ran on the trusted local host; local mode is not sandboxed."
    return None


def _dataset(ae: dict[str, Any] | None) -> list[dict[str, Any]]:
    dataset = (ae or {}).get("dataset")
    return [item for item in dataset if isinstance(item, dict)] if isinstance(dataset, list) else []


def _dataset_summary(ae: dict[str, Any] | None) -> dict[str, int | str]:
    summary = (ae or {}).get("dataset_summary")
    if isinstance(summary, dict):
        return {
            "total_tasks": _nonnegative_int(summary.get("total_tasks")),
            "positive_tasks": _nonnegative_int(summary.get("positive_tasks")),
            "negative_tasks": _nonnegative_int(summary.get("negative_tasks")),
            "unclassified_tasks": _nonnegative_int(summary.get("unclassified_tasks")),
            "source": _safe_scalar_text(summary.get("source")) or "payload",
        }

    dataset = _dataset(ae)
    if dataset:
        composition = _dataset_composition(dataset)
        return {
            "total_tasks": len(dataset),
            "positive_tasks": composition["positive"],
            "negative_tasks": composition["negative"],
            "unclassified_tasks": composition["unlabeled"],
            "source": "dataset",
        }

    task_ids: set[str] = set()
    raw_trials = (ae or {}).get("trials")
    trials = raw_trials if isinstance(raw_trials, list) else []
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        for key in ("entry_id", "case_id", "task_id", "id"):
            value = trial.get(key)
            safe_value = _safe_scalar_text(value).strip()
            if safe_value:
                task_ids.add(safe_value)
                break
    return {
        "total_tasks": len(task_ids),
        "positive_tasks": 0,
        "negative_tasks": 0,
        "unclassified_tasks": len(task_ids),
        "source": "trials" if task_ids else "unavailable",
    }


def _dataset_composition(dataset: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter({"positive": 0, "negative": 0, "unlabeled": 0})
    for entry in dataset:
        if "expected_skill" not in entry:
            counts["unlabeled"] += 1
        elif entry.get("expected_skill") is None:
            counts["negative"] += 1
        else:
            counts["positive"] += 1
    return counts


def _dataset_composition_label(summary: dict[str, int | str]) -> str:
    positive = int(summary["positive_tasks"])
    negative = int(summary["negative_tasks"])
    unclassified = int(summary["unclassified_tasks"])
    parts = []
    if positive:
        parts.append(f"{positive} positive")
    if negative:
        parts.append(f"{negative} negative")
    if unclassified:
        parts.append(f"{unclassified} unclassified")
    return f" ({', '.join(parts)})" if parts else ""


def _nonnegative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if 0 <= value <= 2**63 - 1 else 0


def _number(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _agent_dimension(agent: dict[str, Any], dim_id: str) -> dict[str, Any] | None:
    raw_dimensions = agent.get("dimensions")
    dimensions = raw_dimensions if isinstance(raw_dimensions, list) else []
    for dimension in dimensions:
        if isinstance(dimension, dict) and dimension.get("id") == dim_id:
            return dimension
    return None


def _score_transition(
    dimension: dict[str, Any] | None,
    *,
    skill_never_activated: bool = False,
    baseline_not_applicable: bool = False,
    baseline_only: bool = False,
) -> str:
    if not dimension:
        return "Not available"
    return _score_transition_values(
        dimension.get("baseline"),
        dimension.get("with_skill", dimension.get("score")),
        skill_never_activated=skill_never_activated,
        baseline_not_applicable=baseline_not_applicable,
        baseline_only=baseline_only,
    )


def _single_score_label(score: float) -> str:
    decimal_places = _score_display_decimal_places(score)
    return _format_percentage(_percentage_point_units(score, decimal_places), decimal_places)


def _agent_has_dimension_signals(agent: dict[str, Any], dim_id: str, *, baseline_only: bool = False) -> bool:
    metrics = agent.get("metrics_without_skill" if baseline_only else "metrics_with_skill")
    if not isinstance(metrics, list):
        return False
    config = DIMENSION_MAPPING.get(dim_id, {})
    signals = {*config.get("evaluators", []), *config.get("fallback_evaluators", [])}
    return any(isinstance(metric, str) and metric in signals for metric in metrics)


def _baseline_coverage(agents: dict[str, dict[str, Any]], dim_id: str, *, baseline_only: bool) -> str:
    """Say whether this run has a no-skill baseline score for one dimension."""
    if not agents:
        return "Compared when the baseline arm runs"
    with_baseline = 0
    eligible = 0
    for agent in agents.values():
        if agent.get("execution_status") == "failed":
            continue
        baseline = _number((_agent_dimension(agent, dim_id) or {}).get("baseline"))
        has_baseline = baseline is not None and 0 <= baseline <= 1
        has_signals = agent.get("execution_status") == "succeeded" and _agent_has_dimension_signals(
            agent, dim_id, baseline_only=baseline_only
        )
        if not has_baseline and not has_signals:
            continue
        eligible += 1
        if has_baseline:
            with_baseline += 1
    if baseline_only:
        if not eligible:
            return "Not available"
        return "Baseline only; no with-skill arm ran" if with_baseline else "Not scored in this run"
    if not eligible:
        return "Not available"
    if with_baseline == eligible:
        return reword("Yes, a no-skill baseline was scored")
    if with_baseline == 0:
        return "No baseline score; uplift unavailable"
    return f"Baseline for {with_baseline} of {eligible} agents"


def _dimension_cell(
    agent: dict[str, Any],
    dim_id: str,
    *,
    skill_never_activated: bool = False,
    baseline_only: bool = False,
) -> str:
    """Render one Results at a Glance dimension cell, explaining a missing score."""
    dimension = _agent_dimension(agent, dim_id)
    if dimension is not None:
        return _score_transition(
            dimension,
            skill_never_activated=skill_never_activated,
            baseline_only=baseline_only,
            baseline_not_applicable=agent_eval_baseline_not_applicable(agent, dimension),
        )
    not_applicable = agent.get("not_applicable_dimensions")
    if isinstance(not_applicable, list) and any(
        isinstance(entry, dict) and entry.get("id") == dim_id for entry in not_applicable
    ):
        return "Not applicable — no eval case gave its signals anything to judge"
    if agent.get("execution_status") == "succeeded" and _agent_has_dimension_signals(agent, dim_id):
        return "Not scored — a signal this dimension needs produced no score"
    return "Not available"


def _score_transition_values(
    baseline: object,
    score: object,
    *,
    skill_never_activated: bool = False,
    baseline_not_applicable: bool = False,
    baseline_only: bool = False,
) -> str:
    """Render ``baseline → score (uplift)`` so the visible arithmetic is exact.

    Scores are fractions in [0, 1]. A missing, non-finite, or out-of-range score,
    or a recorded baseline that is not a valid score, is reported as unavailable
    rather than clamped or published. ``baseline_not_applicable`` marks a
    dimension the baseline ran but could not score because it has no skill.
    """
    parsed_score = _number(score)
    parsed_baseline = _number(baseline)
    if score is None and parsed_baseline is not None and 0 <= parsed_baseline <= 1:
        baseline_label = _single_score_label(parsed_baseline)
        if baseline_only:
            return f"Baseline {baseline_label} — baseline-only run; no with-skill score or uplift"
        return f"Not scored with the skill — baseline {baseline_label}; uplift unavailable"
    if parsed_score is None or not 0 <= parsed_score <= 1:
        return "Not available"
    if skill_never_activated:
        # No uplift is shown, so the baseline neither sets the precision nor withholds the score.
        parsed_baseline = None
    elif (
        baseline is not None
        # A failed baseline arm (see ``_with_incomplete_baseline``) is described below, not scored.
        and not isinstance(baseline, IncompleteArm)
        and (parsed_baseline is None or not 0 <= parsed_baseline <= 1)
    ):
        return "Not available"
    endpoints = (parsed_score,) if parsed_baseline is None else (parsed_baseline, parsed_score)
    decimal_places = _score_display_decimal_places(*endpoints)
    displayed_score = _percentage_point_units(parsed_score, decimal_places)
    skill_label = _format_percentage(displayed_score, decimal_places)
    if skill_never_activated:
        return f"{skill_label} — INCONCLUSIVE: skill never activated; uplift unavailable"
    if isinstance(baseline, IncompleteArm):
        return f"{skill_label} — {baseline}; uplift unavailable"
    if parsed_baseline is None:
        if baseline_not_applicable:
            return f"{skill_label} — baseline N/A (no skill in the baseline arm)"
        return f"{skill_label} — baseline not run; uplift unavailable"
    # Subtract the displayed values, not the raw scores, so a rounding carry can
    # never publish an uplift that disagrees with the two numbers beside it.
    displayed_baseline = _percentage_point_units(parsed_baseline, decimal_places)
    return (
        f"{_format_percentage(displayed_baseline, decimal_places)} → {skill_label} "
        f"({_format_points(displayed_score - displayed_baseline, decimal_places)})"
    )


def _score_band(score: float) -> int:
    """Return the dimension verdict band: 0 for FAIL, 1 for NEUTRAL, 2 for PASS."""
    if score < DIMENSION_VERDICT_NEUTRAL_THRESHOLD:
        return 0
    if score < DIMENSION_VERDICT_PASS_THRESHOLD:
        return 1
    return 2


def _score_display_decimal_places(*scores: float) -> int:
    """Return one decimal place, or more when rounding would move a score into another verdict band."""
    for decimal_places in range(1, 18):
        scale = 100 * 10**decimal_places
        if all(
            _score_band(score) == _score_band(_percentage_point_units(score, decimal_places) / scale)
            for score in scores
        ):
            return decimal_places
    return 17


def _percentage_point_units(score: float, decimal_places: int) -> int:
    """Round a [0, 1] score half-up to whole units of ``10**-decimal_places`` percentage points."""
    with localcontext(_DISPLAY_DECIMAL_CONTEXT):
        scale = Decimal(100 * 10**decimal_places)
        return int((Decimal(str(score)) * scale).to_integral_value(rounding=ROUND_HALF_UP))


def _format_units(value: int, decimal_places: int) -> str:
    sign = "-" if value < 0 else ""
    whole, fractional = divmod(abs(value), 10**decimal_places)
    return f"{sign}{whole}.{fractional:0{decimal_places}d}"


def _format_percentage(value: int, decimal_places: int) -> str:
    return f"{_format_units(value, decimal_places)}%"


def _format_points(delta: int, decimal_places: int) -> str:
    """Format an uplift given in displayed units; an exact zero is shown as ``±0.0 points``."""
    if delta == 0:
        return f"±{_format_units(0, decimal_places)} points"
    sign = "+" if delta > 0 else "-"
    return f"{sign}{_format_units(abs(delta), decimal_places)} points"


def _tier_status(
    tier: str,
    results: list[ValidationResult],
    ae: dict[str, Any] | None,
    benchmark_policy: dict[str, bool],
    *,
    expected_skill_name: str | None = None,
    expected_publication_target: PublicationTargetIdentity | None = None,
) -> tuple[str, str]:
    if not results:
        return "NOT RUN", "No result was recorded"
    incomplete = [result for result in results if result.is_incomplete]
    if incomplete:
        tools = list(dict.fromkeys(tool for result in incomplete for tool in result.incomplete_scans))
        return "INCOMPLETE", f"Missing trustworthy evidence from {', '.join(tools)}"
    if all(is_cleanly_skipped(result) for result in results):
        if tier == "Tier 3" and ae:
            tier3 = assess_tier3_evidence(
                results,
                ae,
                expected_skill_name=expected_skill_name,
            )
            if tier3.status != "skipped":
                return tier3.status.upper(), tier3.reason or "Tier 3 skip evidence is incomplete"
        if tier == "Tier 1":
            optional = False
        elif tier == "Tier 2":
            optional = not benchmark_policy["tier2_required"]
        else:
            optional = not benchmark_policy["tier3_required"] or all(
                is_advisory_agent_eval_skip(result) for result in results
            )
        return ("SKIPPED (ADVISORY)" if optional else "INCOMPLETE"), "; ".join(_skip_reasons(results))

    findings = [finding for result in results for finding in result.findings]
    if any(not result.passed and not is_cleanly_skipped(result) for result in results):
        return "FAILED", f"{len(results)} validator(s); {len(findings)} finding(s)"

    publication_results = results
    if tier in {"Tier 1", "Tier 2"}:
        expected_tier = 1 if tier == "Tier 1" else 2
        publication_results = [
            result for result in results if result_has_publication_evidence(result, tier=expected_tier)
        ]
        if not publication_results:
            return "INCOMPLETE", f"No recognized built-in {tier} producer evidence was recorded"
        if tier == "Tier 2" and (unrecognized := unrecognized_tier2_results(results)):
            validator_names = list(
                dict.fromkeys(result.validator_name or "Tier 2 validator" for result in unrecognized)
            )
            return "INCOMPLETE", f"Unrecognized Tier 2 producer evidence from {', '.join(validator_names)}"

    unbound_results = [
        result
        for result in publication_results
        if not is_cleanly_skipped(result) and not result_matches_publication_target(result, expected_publication_target)
    ]
    if tier in {"Tier 1", "Tier 2"} and unbound_results:
        validator_names = list(
            dict.fromkeys(result.validator_name or f"{tier} validator" for result in unbound_results)
        )
        return "INCOMPLETE", f"Missing canonical source identity from {', '.join(validator_names)}"

    if tier in {"Tier 1", "Tier 2"} and (missing_evidence := _results_without_execution_evidence(publication_results)):
        validator_names = list(
            dict.fromkeys(result.validator_name or f"{tier} validator" for result in missing_evidence)
        )
        return "INCOMPLETE", f"Missing trustworthy execution evidence from {', '.join(validator_names)}"

    if tier == "Tier 1" and (missing_checks := missing_tier1_publication_checks(publication_results)):
        return "INCOMPLETE", f"Required Tier 1 checks did not run: {', '.join(missing_checks)}"

    if tier == "Tier 1" and (unscanned_paths := tier1_unscanned_publication_paths(publication_results)):
        shown = ", ".join(unscanned_paths[:5]) + (", ..." if len(unscanned_paths) > 5 else "")
        return "INCOMPLETE", f"Tier 1 skipped certified paths with generated-artifact names: {shown}"

    skipped = [result for result in publication_results if is_cleanly_skipped(result)]
    if tier in {"Tier 1", "Tier 2"} and skipped:
        reasons = "; ".join(_skip_reasons(skipped))
        completed = len(publication_results) - len(skipped)
        evidence = f"{completed} completed validator(s); {len(findings)} finding(s); {reasons}"
        if any(_is_blocking_publication_skip(result, benchmark_policy, results=results) for result in skipped):
            return "INCOMPLETE", evidence
        return "PASSED WITH OBSERVATIONS", evidence

    if tier == "Tier 3":
        if not ae:
            evidence = (
                "Required Tier 3 evidence is missing"
                if benchmark_policy["tier3_required"]
                else "Present Tier 3 result lacks complete evidence"
            )
            return "INCOMPLETE", evidence
        tier3 = assess_tier3_evidence(results, ae, expected_skill_name=expected_skill_name)
        if tier3.status == "fail":
            return "FAIL", f"{len(_agents(ae))} agent(s); {_dataset_summary(ae)['total_tasks']} task(s)"
        if tier3.status == "inconclusive":
            return "INCONCLUSIVE", tier3.reason or "Skill never activated."
        if not tier3.evidence_complete:
            evidence = tier3.reason or (
                "Required Tier 3 evidence is missing"
                if benchmark_policy["tier3_required"]
                else "Present Tier 3 result lacks complete evidence"
            )
            return "INCOMPLETE", evidence
        if unbound_results:
            validator_names = list(
                dict.fromkeys(result.validator_name or "Tier 3 validator" for result in unbound_results)
            )
            return "INCOMPLETE", f"Missing canonical source identity from {', '.join(validator_names)}"
        if tier3.status in {"pass", "neutral"}:
            return tier3.status.upper(), (f"{len(_agents(ae))} agent(s); {_dataset_summary(ae)['total_tasks']} task(s)")

    status = "PASSED WITH OBSERVATIONS" if findings else "PASSED"
    return status, f"{len(results)} validator(s); {len(findings)} finding(s)"


def _results_without_execution_evidence(
    results: list[ValidationResult],
) -> list[ValidationResult]:
    """Return non-skipped results that do not prove a validator ran."""
    return [
        result for result in results if not is_cleanly_skipped(result) and not result_has_execution_evidence(result)
    ]


def _tier2_results_without_execution_evidence(
    results: list[ValidationResult],
) -> list[ValidationResult]:
    """Backward-compatible alias for the generalized evidence check."""
    return _results_without_execution_evidence(results)


def _skip_reasons(results: list[ValidationResult]) -> list[str]:
    return list(dict.fromkeys(get_skip_reason(result) for result in results))


def _metric_signals(ae: dict[str, Any] | None) -> list[str]:
    seen: set[str] = set()
    signals: list[str] = []
    for agent in _agents(ae).values():
        evaluators = agent.get("evaluators")
        if not isinstance(evaluators, dict):
            continue
        for name, values in evaluators.items():
            safe_name = _safe_scalar_text(name).strip()
            if not safe_name or safe_name in seen or not isinstance(values, dict):
                continue
            if any(values.get(field) is not None for field in ("with_skill", "baseline", "lift")):
                seen.add(safe_name)
                signals.append(safe_name)
    if signals:
        return signals
    metric_ids = (ae or {}).get("metric_ids")
    return (
        [safe for item in metric_ids if (safe := _safe_scalar_text(item).strip())]
        if isinstance(metric_ids, list)
        else []
    )


def _metric_labels(ae: dict[str, Any] | None) -> dict[str, str]:
    labels = (ae or {}).get("metric_labels")
    return labels if isinstance(labels, dict) else {}


def _weighted_signals(config: dict[str, Any]) -> str:
    evaluators = list(config.get("evaluators") or [])
    weights = list(config.get("weights") or [])
    parts = []
    for evaluator, weight in zip(evaluators, weights, strict=False):
        parts.append(f"`{evaluator}` ({float(weight):.0%})")
    return " + ".join(parts) or "Not configured"


def _tier1_results(results: list[ValidationResult]) -> list[ValidationResult]:
    return [result for result in results if not _is_tier3(result) and not _is_tier2(result)]


def _tier2_results(results: list[ValidationResult]) -> list[ValidationResult]:
    return [result for result in results if _is_tier2(result)]


def _tier3_results(results: list[ValidationResult]) -> list[ValidationResult]:
    return [result for result in results if _is_tier3(result)]


def _is_tier2(result: ValidationResult) -> bool:
    producer = result_publication_evidence(result)
    if producer is not None:
        return producer.tier == 2
    return is_tier2_result(result)


def _is_tier3(result: ValidationResult) -> bool:
    return is_tier3_result(result)


def _top_findings(findings: list[Finding], *, limit: int) -> list[Finding]:
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    return sorted(findings, key=lambda finding: (order.get(finding.severity.value, 99), finding.category))[:limit]


def _finding_line(finding: Finding, private_labels: tuple[str, ...] = ()) -> str:
    location = f" (`{_publication_safe_location(finding)}`)" if finding.file_path else ""
    category = _publication_safe_inline(finding.category, private_labels)
    check_name = _publication_safe_inline(finding.check_name, private_labels)
    message = _publication_safe_inline(finding.message, private_labels)
    return f"- **{finding.severity.value.upper()}** {category}/{check_name}: {message}{location}"


def _md_cell(value: object, private_labels: tuple[str, ...] = ()) -> str:
    return _publication_safe_inline(value, private_labels).replace("|", "\\|")


def _trusted_md_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _publication_safe_skill_name(value: object) -> str:
    """Return an exact NFC target identity or a non-injectable fallback."""
    candidate = _exact_publication_text(value)
    if not publication_identity_present(candidate):
        return "skill"
    if _RETIRED_PRODUCT_NAME.search(publication_semantic_text(candidate, strip_marks=True)):
        return "SkillEvaluator"
    return _publication_safe_inline(candidate, preserve_exact_nfc=True)


def _private_environment_labels(ae: dict[str, Any] | None) -> tuple[str, ...]:
    """Return imported non-public environment labels that must not escape in free text."""
    if not ae:
        return ()
    summary = _mapping(ae.get("summary"))
    candidates = [
        summary.get("environment"),
        summary.get("requested_environment"),
        ae.get("environment"),
        ae.get("requested_environment"),
    ]
    labels: list[str] = []
    for value in candidates:
        if not publication_identity_present(value):
            continue
        label = _normalized_publication_text(value)
        if publication_identity_present(label) and label.casefold() not in HARBOR_ENV_MODES and label not in labels:
            labels.append(label)
    return tuple(labels)


def _publication_safe_label(value: object, private_labels: tuple[str, ...] = ()) -> str:
    """Sanitize a classified display label for a public benchmark card."""
    label = _normalized_publication_text(value)
    is_private_label = any(label.casefold() == private_label.casefold() for private_label in private_labels)
    matching_label = publication_semantic_text(label, strip_marks=True)
    if not is_private_label and _RETIRED_PRODUCT_NAME.fullmatch(matching_label):
        label = "SkillEvaluator"
    return _publication_safe_inline(label, private_labels)


def _publication_safe_inline(
    value: object,
    private_labels: tuple[str, ...] = (),
    *,
    preserve_exact_nfc: bool = False,
) -> str:
    """Render untrusted metadata as one publication-safe Markdown line."""
    text = _exact_publication_text(value) if preserve_exact_nfc else _normalized_publication_text(value)
    text = _redact_absolute_paths(text)
    text = _RETIRED_SANDBOX_REFERENCE.sub("isolated sandbox", text)
    for label in sorted(private_labels, key=len, reverse=True):
        text = re.sub(
            rf"(?<![^\W_]){re.escape(label)}(?![^\W_])",
            "Isolated sandbox",
            text,
            flags=re.IGNORECASE,
        )
    text = _replace_semantic_tokens(text, _RETIRED_SANDBOX_REFERENCE, "isolated sandbox")
    text = _replace_retired_product_tokens(text)
    text = _LEGACY_AMBIGUOUS_UPLIFT.sub(r"\g<score> [change \g<change>]", text)
    text = _LEGACY_NUM_HEADER.sub("| Dimension | Count |", text)
    text = text.replace("&", "&amp;").replace("`", "'").replace("<", "&lt;").replace(">", "&gt;")
    text = _PUBLICATION_URL_SCHEME.sub(lambda match: f"{match.group('scheme')}&#58;//", text)
    text = _PUBLICATION_WWW_PREFIX.sub(lambda match: f"{match.group(0)[:-1]}&#46;", text)
    text = text.replace("@", "&#64;")
    text = _MARKDOWN_INLINE_SPECIAL.sub(r"\\\1", text)
    if _contains_publication_decision_phrase(text):
        # Validator output or skill content must not carry the card's decision
        # wording, or a legitimate non-PASS card would fail the public gate.
        # Join the phrase itself first, then the whole value, then withhold it.
        text = _PLAIN_DECISION_PHRASE.sub(lambda match: "-".join(match.group(0).split()), text)
        if _contains_publication_decision_phrase(text):
            text = "-".join(text.split())
        if _contains_publication_decision_phrase(text):
            text = "[text withheld: it contains publication decision wording]"
    if _MARKDOWN_BLOCK_PREFIX.match(text) or _MARKDOWN_THEMATIC_BREAK.fullmatch(text):
        marker_end = text.find(" ")
        marker_end = len(text) if marker_end < 0 else marker_end
        if text[:marker_end].rstrip(".)").isdigit():
            punctuation_index = marker_end - 1
            return f"{text[:punctuation_index]}\\{text[punctuation_index:]}"
        return f"\\{text}"
    return text


def _decision_phrase_surface(value: str) -> str:
    """Project text the way the public gate does before matching decision wording."""
    skeleton = publication_confusable_skeleton(publication_semantic_text(value, strip_marks=True))
    return "".join(
        " " if character.isspace() else character if character.isascii() else _DECISION_ALIAS_SENTINEL
        for character in skeleton
    )


_PUBLICATION_DECISION_PATTERN = re.compile(
    "".join(
        r"\s+"
        if character.isspace()
        else f"(?:{re.escape(character)}|{re.escape(_DECISION_ALIAS_SENTINEL)})"
        if character.isascii() and character.isalnum()
        else re.escape(character)
        for character in publication_confusable_skeleton(
            publication_semantic_text(_PUBLICATION_DECISION_PHRASE, strip_marks=True)
        )
    )
)


def _contains_publication_decision_phrase(value: str) -> bool:
    """Return whether text would read as a publication decision to the public gate."""
    return _PUBLICATION_DECISION_PATTERN.search(_decision_phrase_surface(value)) is not None


def _normalized_publication_text(value: object) -> str:
    """Canonicalize text and discard invisible controls before publication decisions."""
    return " ".join(publication_semantic_text(value).split())


def _exact_publication_text(value: object) -> str:
    """Preserve a filesystem identity only when its exact NFC text is safe."""
    if not isinstance(value, str):
        return ""
    text = value.encode("utf-8", errors="replace").decode("utf-8")
    if text != value:
        return ""
    text = unicodedata.normalize("NFC", text)
    if publication_semantic_text(text) != unicodedata.normalize("NFKC", text):
        return ""
    return text


def _replace_retired_product_tokens(value: str) -> str:
    """Replace retired identity tokens even when Unicode marks split the spelling."""
    return _replace_semantic_tokens(value, _RETIRED_PRODUCT_TOKEN, "SkillEvaluator")


def _replace_semantic_tokens(value: str, pattern: re.Pattern[str], replacement: str) -> str:
    """Replace match-only normalized tokens with one linear source reconstruction."""
    searchable: list[str] = []
    source_offsets: list[int] = []
    for index, character in enumerate(value):
        for semantic_character in publication_semantic_text(character, strip_marks=True):
            searchable.append(semantic_character)
            source_offsets.append(index)
    matches = list(pattern.finditer("".join(searchable)))
    if not matches:
        return value

    # Reconstruct once. Repeated whole-string slicing here is quadratic for
    # dense untrusted metadata such as thousands of adjacent retired tokens.
    parts: list[str] = []
    cursor = 0
    for match in matches:
        start = source_offsets[match.start()]
        end = source_offsets[match.end() - 1] + 1
        if start < cursor:
            continue
        parts.extend((value[cursor:start], replacement))
        cursor = end
    parts.append(value[cursor:])
    return "".join(parts)


def _redact_absolute_paths(value: str) -> str:
    """Reduce absolute POSIX and Windows paths embedded in free text to basenames."""

    def redact_quoted_file_uri(match: re.Match[str]) -> str:
        basename = _absolute_path_basename(match.group("path"))
        return f"{match.group('quote')}{basename}{match.group('quote')}" if basename else match.group(0)

    def redact_file_uri(match: re.Match[str]) -> str:
        candidate = match.group("path")
        core = candidate.rstrip(_TRAILING_PATH_PUNCTUATION)
        suffix = candidate[len(core) :]
        basename = _absolute_path_basename(core)
        return f"{basename}{suffix}" if basename else match.group(0)

    def redact_quoted(match: re.Match[str]) -> str:
        path = match.group("path")
        basename = _absolute_path_basename(path)
        return f"{match.group('quote')}{basename}{match.group('quote')}" if basename else match.group(0)

    def redact_public_user_path(match: re.Match[str]) -> str:
        candidate = match.group("path")
        core = candidate.rstrip(_TRAILING_PATH_PUNCTUATION)
        suffix = candidate[len(core) :]
        basename = _absolute_path_basename(core)
        if not basename:
            return match.group(0)
        is_drive_path = len(core) >= 2 and core[1] == ":"
        preceding = value[match.start("path") - 1] if match.start("path") > 0 else ""
        preserve_separator = (
            not is_drive_path
            and candidate[0] in _POSIX_PATH_SEPARATORS
            and (preceding.isalnum() or preceding in {":", "/"})
        )
        separator = candidate[0] if preserve_separator else ""
        return f"{separator}{basename}{suffix}"

    text = _QUOTED_FILE_URI_PATH.sub(redact_quoted_file_uri, value)
    text = _FILE_URI_PATH.sub(redact_file_uri, text)
    text = _PUBLIC_USER_PATH.sub(redact_public_user_path, text)
    text = _QUOTED_ABSOLUTE_PATH.sub(redact_quoted, text)
    tokens: list[str] = []
    for token in text.split(" "):
        match = _PATH_START.search(token)
        if not match:
            tokens.append(token)
            continue
        prefix = token[: match.start()]
        candidate = token[match.start() :]
        core = candidate.rstrip(_TRAILING_PATH_PUNCTUATION)
        suffix = candidate[len(core) :]
        basename = _absolute_path_basename(core)
        tokens.append(f"{prefix}{basename}{suffix}" if basename else token)
    return " ".join(tokens)


def _absolute_path_basename(value: str) -> str | None:
    canonical_value = value.translate(_PATH_SEPARATOR_TRANSLATION)
    posix_path = PurePosixPath(canonical_value)
    windows_path = PureWindowsPath(canonical_value)
    if posix_path.is_absolute() and not canonical_value.startswith("//"):
        return posix_path.name or "redacted-path"
    if windows_path.is_absolute() or windows_path.root:
        return windows_path.name or "redacted-path"
    return None


def _publication_safe_environment(value: object) -> str:
    environment = _normalized_publication_text(value)
    return environment if environment.casefold() in HARBOR_ENV_MODES else "Isolated sandbox"


def _publication_safe_location(finding: Finding) -> str:
    file_path = str(finding.file_path)
    posix_path = PurePosixPath(file_path)
    windows_path = PureWindowsPath(file_path)
    if posix_path.is_absolute():
        file_path = posix_path.name
    elif windows_path.is_absolute() or windows_path.root:
        file_path = windows_path.name
    if finding.line_number:
        file_path += f":{finding.line_number}"
    return _publication_safe_inline(file_path)
