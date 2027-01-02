# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report-only statistics for an ordinary Tier 3 skill run.

The collector hands this module the arms it has already scored. The module
asks :mod:`skillevaluator.tier3.harbor.stats` for a paired-case lift interval, an
advisory power plan and pass^k beside pass@k, and writes them to
``<agent>/statistics.json``.

Nothing here is scored. A failure never reaches the caller: :func:`attach`
leaves every score, lift, pass@k, status and exit code as it was and adds one
bounded warning.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillevaluator.tier3.harbor import collector, stats
from skillevaluator.tier3.harbor.activation import summarize_skill_activation
from skillevaluator.tier3.harbor.baseline_timeouts import JOB_FAILURE, TOLERATED_EXCEPTION_TYPE
from skillevaluator.tier3.harbor.metrics import average_metrics, dimension_scores, not_applicable_metrics
from skillevaluator.tier3.runtime_arms import ARM_WITH, ARM_WITHOUT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArmInput:
    """One scored arm as the collector holds it.

    ``rewards`` are the arm's logical attempt rewards. ``pass_summary`` is the
    collector's raw pass@k summary, with its ``_pairing_cases``. For the with-skill
    arm, ``activation_rewards`` preserves step evidence lost in logical averages.
    """

    rewards: Sequence[dict[str, Any]]
    execution_status: str
    pass_summary: Mapping[str, Any]
    activation_rewards: Sequence[dict[str, Any]] | None = None


def arm_observations(arm: ArmInput, *, expected_case_ids: Sequence[str] | None) -> stats.ArmObservations:
    """Build the observations of a succeeded arm from the collector's own case and score rules.

    An attempt whose overall score is unavailable is left out, as the headline
    Skill Lift leaves it out.
    """
    expected = set(expected_case_ids) if expected_case_ids else None
    scored: list[stats.TrialObservation] = []
    for reward in sorted(arm.rewards, key=collector._attempt_sort_key):
        case = collector._entry_id(reward, expected)
        if expected and case not in expected:
            continue
        score = collector._overall_score(reward)
        if score is not None:
            logical = score if reward.get("_logical_mixed_contracts") else None
            scored.append(stats.TrialObservation(case, reward, logical_overall=logical))
    return stats.ArmObservations(arm.execution_status, tuple(scored))


def _same_attempts_per_case(arms: Iterable[stats.ArmObservations]) -> bool:
    """Whether every case of each arm has the same number of scored attempts."""
    return all(len(set(Counter(trial.case_id for trial in arm.trials).values())) <= 1 for arm in arms)


def agent_statistics(
    arms: Mapping[str, ArmInput],
    *,
    expected_case_ids: Sequence[str] | None,
    stop_on_pass: bool,
    lift_eligible: bool,
) -> dict[str, Any]:
    """Return the :data:`stats.RUN_STATISTICS_FIELDS` blocks of one agent, or ``{}`` when no arm ran.

    ``arms`` holds the arms that ran, keyed ``with_skill`` and ``without_skill``.
    Reliability requires a succeeded arm. The bootstrap requires
    ``lift_eligible``, which the collector sets when both arms succeeded and
    the activation status permits lift. The bootstrap weights each case
    equally. The headline aggregates paired metric scores across attempts.
    The interval is withheld when an arm's cases made different numbers of
    attempts, as after ``stop_on_pass``. The advisory power plan is produced in
    the same pass over the same paired scores, so both blocks always describe
    the same pairs: an ineligible comparison has no plan, while a plan is kept
    when the interval is only too imprecise to resolve the target lift.
    """
    if not arms:
        return {}
    interval = None
    power = None
    if lift_eligible:
        observed = {name: arm_observations(arm, expected_case_ids=expected_case_ids) for name, arm in arms.items()}
        if _same_attempts_per_case(observed.values()):
            interval, power = stats.paired_lift_and_power(
                observed.get(ARM_WITH),
                observed.get(ARM_WITHOUT),
                treatment_arm=ARM_WITH,
                control_arm=ARM_WITHOUT,
                expected_case_ids=expected_case_ids,
            )
    reliability = {}
    for name, arm in arms.items():
        if arm.execution_status == "succeeded" and (
            summary := stats.reliability_summary(arm.pass_summary, stop_on_pass=stop_on_pass)
        ):
            reliability[name] = summary
    return {"lift_uncertainty": {"effectiveness": interval}, "power_planning": power, "reliability": reliability}


def _only_agent_timeouts(agent: dict[str, Any], name: str) -> bool:
    """Require a recorded agent timeout for every missing attempt and no unrelated runtime failures."""
    condition = agent["conditions"][name]
    missing = condition["expected_attempts"] - condition["scored_attempts"]
    failures = agent["trial_failures"][name]
    return (
        missing > 0
        and len(failures) == missing
        and not condition["reward_failure_details_truncated"]
        and not condition["runtime_failure_details_truncated"]
        and agent["job_failures"][name] in ("", JOB_FAILURE.format(count=missing))
        and all(row["reason"].startswith(f"{TOLERATED_EXCEPTION_TYPE}:") for row in failures)
        and all(row in failures for row in agent["agent_runtime_failures"][name])
    )


def _partial_timeout_comparison(
    agent: dict[str, Any], arms: Mapping[str, ArmInput], expected_case_ids: Sequence[str] | None
) -> dict[str, Any] | None:
    """Describe the complete pairs left after timeouts without changing execution or publication status."""
    if (
        agent.get("execution_status") != "failed"
        or not expected_case_ids
        or not {ARM_WITH, ARM_WITHOUT} <= arms.keys()
        or agent["score_policy_with_skill"] != agent["score_policy_without_skill"]
        or agent["metrics_with_skill"] != agent["metrics_without_skill"]
    ):
        return None
    paired = set(expected_case_ids)
    for name, arm in arms.items():
        # The collector clears the summary on integrity failures, e.g. duplicate attempts.
        if not arm.pass_summary or arm.pass_summary["total_cases"] != len(expected_case_ids):
            return None
        if arm.execution_status != "succeeded" and not _only_agent_timeouts(agent, name):
            return None
        paired.intersection_update(
            case
            for case, row in arm.pass_summary["_pairing_cases"].items()
            if row["attempts"] and not row["attempts_missing"]
        )
    if not paired or len(paired) == len(expected_case_ids):
        return None

    from skillevaluator.evaluation.tier3_report import scored_quality_verdict

    expected = set(expected_case_ids)
    with_rows, baseline_rows = (
        [row for row in arms[name].rewards if collector._entry_id(row, expected) in paired]
        for name in (ARM_WITH, ARM_WITHOUT)
    )
    activation_rows = arms[ARM_WITH].activation_rewards or with_rows
    activation = summarize_skill_activation(
        row for row in activation_rows if collector._entry_id(row, expected) in paired
    )
    if activation["status"] == "never_activated":
        return None
    scores, _, metrics = average_metrics(with_rows)
    lift = collector._compute_lift(
        scores,
        average_metrics(baseline_rows)[0],
        with_rows,
        baseline_rows,
        list(expected_case_ids),
        score_policy=agent["score_policy_with_skill"],
    )
    if "overall" not in lift:
        return None
    # A missing baseline cannot erase a required failure observed in the with-skill arm.
    dimensions = dimension_scores(scores, not_applicable_metrics(with_rows, metrics))
    verdict = scored_quality_verdict(dimensions, arms[ARM_WITH].pass_summary["required_checks"])
    pass_at_k = {}
    for name, arm in arms.items():
        cases = arm.pass_summary["_pairing_cases"]
        passed = sum(cases[case]["passed"] for case in paired)
        pass_at_k[name] = {
            "k": arm.pass_summary["k"],
            "passed_cases": passed,
            "total_cases": len(paired),
            "rate": round(passed / len(paired), 4),
        }
    return {
        "paired_cases": len(paired),
        "expected_cases": len(expected_case_ids),
        "verdict": verdict,
        "lift": lift["overall"]["delta"],
        "pass_at_k": pass_at_k,
    }


def attach(
    all_results: dict[str, Any],
    agent: str,
    *,
    agent_dir: Path,
    output_dir: Path,
    arms: Mapping[str, ArmInput],
    expected_case_ids: Sequence[str] | None,
    stop_on_pass: bool,
    lift_eligible: bool,
    summaries: Mapping[str, dict[str, Any] | None] | None = None,
) -> None:
    """Compute, write and attach one agent's statistics. Never raises.

    On success ``statistics.json`` is written through the collector's bounded,
    link-refusing writer and the agent's results gain the
    :data:`stats.RUN_STATISTICS_FIELDS` blocks and, after an agent timeout, a
    comparison of the remaining complete case pairs. On any failure the results are
    left as they were, apart from one warning that names only the agent and the
    exception type.
    """
    try:
        statistics = agent_statistics(
            arms, expected_case_ids=expected_case_ids, stop_on_pass=stop_on_pass, lift_eligible=lift_eligible
        )
        partial = _partial_timeout_comparison(all_results["agents"][agent], arms, expected_case_ids)
        if partial and summaries:
            partial["evidence_digest"] = stats.partial_comparison_digest(partial, summaries)
            statistics["partial_comparison"] = partial
        if statistics:
            collector._write_generated_root_json(agent_dir / "statistics.json", output_dir, statistics)
            all_results["agents"][agent].update(statistics)
    except Exception as exc:
        logger.debug("Run statistics were not computed for %s", agent, exc_info=True)
        all_results.setdefault("warnings", []).append(
            f"Report-only run statistics were not computed for {agent} ({type(exc).__name__})."
        )


def withdraw_partial_comparison(all_results: dict[str, Any], agent: str, *, agent_dir: Path, output_dir: Path) -> None:
    """Remove the timeout comparison of an agent that no longer failed. Never raises.

    :func:`attach` compares the complete case pairs of an agent that failed.
    Baseline-timeout tolerance later keeps such an agent with no baseline or
    lift, so the comparison leaves its results and ``statistics.json``; the
    other statistics blocks are rewritten unchanged. If that rewrite fails, the
    results still drop the comparison and gain one warning that names only the
    agent and the exception type. Reports omit the comparison the file keeps,
    since the agent did not fail.
    """
    agent_data = all_results["agents"][agent]
    if agent_data.pop("partial_comparison", None) is None:
        return
    statistics = {field: agent_data[field] for field in stats.RUN_STATISTICS_FIELDS if field in agent_data}
    try:
        collector._write_generated_root_json(agent_dir / "statistics.json", output_dir, statistics)
    except Exception as exc:
        logger.debug("Run statistics were not rewritten for %s", agent, exc_info=True)
        all_results.setdefault("warnings", []).append(
            f"statistics.json of {agent} was not rewritten after baseline-timeout tolerance "
            f"({type(exc).__name__}); reports omit its partial comparison."
        )
