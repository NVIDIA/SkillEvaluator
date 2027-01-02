# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report-only Tier 3 statistics computed from collected Harbor trials.

Everything in this module is advisory. It does not change scores or verdicts;
pass-dependent statistics use the canonical Tier 3 attempt verdict. The
collector does all file I/O and hands this module plain observations, so the
functions here are pure and deterministic.

The blocks produced here (``lift_uncertainty``, ``power_planning``,
``reliability``, ``cost``, ``token_efficiency``, ``context_cost_measured``,
``lift_ladder`` and ``integration_completeness``) follow the shared C4
statistics contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from skillevaluator.constants import (
    DIMENSION_MAPPING,
    LIFT_BOOTSTRAP_CONFIDENCE,
    LIFT_BOOTSTRAP_RESAMPLES,
    LIFT_BOOTSTRAP_SEED,
    LIFT_BOOTSTRAP_TAIL_RESAMPLES,
    LIFT_CI_LOW_PRECISION_WIDTH,
    LIFT_CI_MIN_PAIRED_CASES,
    POWER_ANALYSIS_ALPHA,
    POWER_ANALYSIS_POWER,
    POWER_PLANNING_TARGET_LIFT,
    TOKEN_EFFICIENCY_HALF_LIFE,
)
from skillevaluator.tier3.attempt_verdict import attempt_verdict, pass_at_k_score
from skillevaluator.tier3.harbor.lift_basis import pair_metric_scores
from skillevaluator.tier3.harbor.metrics import (
    CUSTOM_SCORE_POLICY,
    LEGACY_SCORE_POLICY,
    SUPPORTED_SCORE_POLICIES,
    finite_number,
    metric_set_for_reward,
    metric_value,
    overall_score,
    weighted_dimension_score,
)
from skillevaluator.tier3.harbor.t_dist import _t_ppf as _student_t_quantile
from skillevaluator.tier3.runtime_arms import ARM_LOOSE_PARTS, ARM_SUM_OF_PARTS, ARM_WITH, ARM_WITHOUT

LIFT_UNCERTAINTY_METHOD = "paired_case_bootstrap"
INTERACTION_UNCERTAINTY_METHOD = "paired_case_interaction_bootstrap"
POWER_PLANNING_METHOD = "student_t_paired_deltas"
CONTEXT_COST_METHOD = "paired_first_turn_prompt_tokens"

PRECISION_ADEQUATE = "adequate"
PRECISION_LOW = "low"
PRECISION_INSUFFICIENT = "insufficient"

MAX_COMPARISON_CASES = 1000
MAX_COMPARISON_TRIALS = 100_000
MAX_BOOTSTRAP_RESAMPLES = 1_000_000
_JUDGE_METRICS = ("accuracy", "goal_accuracy", "behavior_check")

# The statistics blocks of one agent, in the order build_agent_statistics()
# returns them. Each is persisted in statistics.json and in the agent's results.
# ``lift_ladder`` is ``None`` unless the agent ran a loose-parts arm.
STATISTICS_BLOCKS = (
    "lift_uncertainty",
    "power_planning",
    "reliability",
    "cost",
    "token_efficiency",
    "context_cost_measured",
    "lift_ladder",
    "integration_completeness",
    "comparison_eligibility",
)

# The blocks an ordinary skill run (two plain arms) reports on each agent. The
# collector writes them to statistics.json and the agent's results; the report
# loader reads them back.
RUN_STATISTICS_FIELDS = ("lift_uncertainty", "power_planning", "reliability")

_SUCCEEDED = "succeeded"


def partial_comparison_digest(comparison: dict[str, Any], summaries: Mapping[str, Any]) -> str:
    """Detect stale statistics when either arm summary or the paired result changes on disk."""
    result = {key: value for key, value in comparison.items() if key != "evidence_digest"}
    encoded = json.dumps([summaries, result], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrialObservation:
    """One logical Harbor attempt: its case, reward payload and resource usage.

    ``usage`` holds optional non-negative counters read from the trial's ATIF
    trajectory or Harbor ``result.json``: ``prompt_tokens`` (including cached
    tokens), ``cached_tokens``, ``completion_tokens``, ``cost_usd`` and
    ``first_turn_prompt_tokens``. Missing counters are simply absent.

    ``logical_overall`` is set for a multi-step attempt whose steps use
    different metric contracts (standard and custom-only rows). Its dimension
    scores cover only the standard rows, so the attempt is scored by its
    logical overall instead, the score pass@k and the report headline use.
    """

    case_id: str
    reward: Mapping[str, Any]
    usage: Mapping[str, Any] = field(default_factory=dict)
    logical_overall: float | None = None


@dataclass(frozen=True)
class ArmObservations:
    """All logical attempts of one evaluation arm, in attempt order per case.

    ``unscored`` holds the attempts with no score (a judge error, say). They
    feed only statistics that read usage, such as the measured context cost.
    """

    execution_status: str
    trials: Sequence[TrialObservation] = ()
    pass_summary: Mapping[str, Any] = field(default_factory=dict)
    job_failure: str = ""
    unscored: Sequence[TrialObservation] = ()
    observations_complete: bool = True

    @property
    def succeeded(self) -> bool:
        return self.execution_status == _SUCCEEDED


def _case_id(value: Any) -> str | None:
    return value if isinstance(value, str) and value not in {"", "unknown"} and len(value) <= 256 else None


def _logical_score(value: Any) -> float | None:
    number = finite_number(value)
    return number if number is not None and 0 <= number <= 1 and not isinstance(value, bool) else None


def _reward_policy(reward: Mapping[str, Any], *, logical: bool = False) -> str | None:
    payload = dict(reward)
    declared = payload.get("score_policy")
    if declared is not None and (not isinstance(declared, str) or declared not in SUPPORTED_SCORE_POLICIES):
        return None
    if not logical and overall_score(payload) is None:
        return None
    _, metrics = metric_set_for_reward(payload)
    if not metrics:
        return CUSTOM_SCORE_POLICY
    from skillevaluator.tier3.harbor.collector import _score_policy_for_rewards

    return _score_policy_for_rewards([payload], metrics)[0]


class _CaseIndex:
    """One bounded index of logical attempts; comparisons reuse its rows and dimension projections."""

    def __init__(
        self, arms: Mapping[str, ArmObservations], judge_mixed_cases: Mapping[str, Collection[str]] | None = None
    ):
        if len(arms) > 4:
            raise ValueError("Comparison arm limit exceeded")
        if judge_mixed_cases is not None:
            for metric, cases in judge_mixed_cases.items():
                if metric not in _JUDGE_METRICS or isinstance(cases, str | bytes) or len(cases) > MAX_COMPARISON_CASES:
                    raise ValueError("Invalid bounded judge exclusions")
        self.rows: dict[str, dict[str, list[TrialObservation]]] = {}
        self.models: dict[str, dict[str, dict[str, set[str]]]] = {}
        self.trial_policies: dict[int, str | None] = {}
        self.projected: dict[tuple[str, ...], Any] = {}
        self.policies: dict[str, dict[str, set[str]]] = {}
        self.conflicts: dict[tuple[str, ...], tuple[str, ...]] = {}
        self.external_mixed = judge_mixed_cases
        from skillevaluator.tier3.harbor.collector import _reward_judge_models

        count = 0
        for arm, observed in arms.items():
            cases = self.rows.setdefault(arm, {})
            for trial in observed.trials:
                count += 1
                if count > MAX_COMPARISON_TRIALS:
                    raise ValueError("Comparison trial limit exceeded")
                case = _case_id(trial.case_id)
                if case is None:
                    continue
                cases.setdefault(case, []).append(trial)
                policy = _reward_policy(trial.reward, logical=_logical_score(trial.logical_overall) is not None)
                self.trial_policies[id(trial)] = policy
                if policy is not None:
                    self.policies.setdefault(arm, {}).setdefault(case, set()).add(policy)
                if len(cases) > MAX_COMPARISON_CASES:
                    raise ValueError("Comparison case limit exceeded")
                for metric in _JUDGE_METRICS if judge_mixed_cases is None else ():
                    models = _reward_judge_models(dict(trial.reward), metric)
                    if models:
                        self.models.setdefault(case, {}).setdefault(metric, {}).setdefault(arm, set()).update(models)

    def dimensions(self, names: Sequence[str]) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, int]]:
        projection_key = tuple(names)
        if projection_key in self.projected:
            return self.projected[projection_key]
        selected = set(names)
        excluded: dict[str, set[str]] = {}
        counts: dict[str, int] = {}
        universe = set().union(*(set(self.rows.get(arm, {})) for arm in names))
        conflicts = {
            case
            for case in universe
            if len(set().union(*(self.policies.get(arm, {}).get(case, set()) for arm in names))) > 1
        }
        self.conflicts[projection_key] = tuple(sorted(conflicts))
        if self.external_mixed is not None:
            for metric, cases in self.external_mixed.items():
                valid = {case for case in cases if _case_id(case) is not None}
                if valid:
                    counts[metric] = len(valid)
                for case in valid:
                    excluded.setdefault(case, set()).add(metric)
        for case, metrics in self.models.items():
            for metric, by_arm in metrics.items():
                models = [models for arm, models in by_arm.items() if arm in selected]
                if models and len(set().union(*models)) > 1:
                    excluded.setdefault(case, set()).add(metric)
                    counts[metric] = counts.get(metric, 0) + 1
        result: dict[str, dict[str, dict[str, float]]] = {arm: {} for arm in names}
        for case in universe - conflicts:
            rows = {
                arm: [
                    trial
                    for trial in self.rows.get(arm, {}).get(case, ())
                    if self.trial_policies.get(id(trial)) is not None
                    and (trial.logical_overall is None or _logical_score(trial.logical_overall) is not None)
                ]
                for arm in names
            }
            present = {arm: trials for arm, trials in rows.items() if trials}
            for arm, dimensions in self._case_projection(case, present, excluded.get(case, set())).items():
                if dimensions:
                    result[arm][case] = dimensions
        self.projected[projection_key] = (result, counts)
        return result, counts

    def _case_projection(
        self, case: str, rows: Mapping[str, Sequence[TrialObservation]], excluded: set[str]
    ) -> dict[str, dict[str, float]]:
        """Pair raw metrics first, using the current collector's pairing kernel."""
        if not rows:
            return {}
        policies = {self.trial_policies[id(trial)] for trials in rows.values() for trial in trials}
        if policies == {CUSTOM_SCORE_POLICY}:
            return (
                {
                    arm: {
                        OVERALL_DIMENSION: math.fsum(
                            _logical_score(trial.logical_overall)
                            if trial.logical_overall is not None
                            else overall_score(dict(trial.reward))
                            for trial in trials
                        )
                        / len(trials)
                    }
                    for arm, trials in rows.items()
                }
                if not excluded
                else {}
            )
        metric_names = tuple(
            dict.fromkeys(
                metric
                for trials in rows.values()
                for trial in trials
                for metric in metric_set_for_reward(dict(trial.reward))[1]
            )
        )
        first = next(iter(rows))
        reference = [(case, dict(trial.reward)) for trial in rows[first]]
        values: dict[str, dict[str, float]] = {}
        for arm in tuple(rows)[1:] or (first,):
            other = [(case, dict(trial.reward)) for trial in rows[arm]]
            paired = pair_metric_scores(
                reference,
                other,
                arms=("reference", "control"),
                metrics=metric_names,
                judge_mixed_cases=dict.fromkeys(excluded, (case,)),
            )
            values[first] = paired.treatment
            values[arm] = paired.control
        shared = set(metric_names).intersection(*(set(scores) for scores in values.values()))
        if any(trial.logical_overall is not None for trials in rows.values() for trial in trials):
            # An indivisible mixed logical overall cannot be recomputed on a reduced metric basis.
            if excluded or shared != set(metric_names):
                return {}
            return {
                arm: {
                    OVERALL_DIMENSION: math.fsum(
                        _logical_score(trial.logical_overall)
                        if trial.logical_overall is not None
                        else overall_score(dict(trial.reward))
                        for trial in trials
                    )
                    / len(trials)
                }
                for arm, trials in rows.items()
            }
        projected: dict[str, dict[str, float]] = {}
        for arm, scores in values.items():
            if policies == {LEGACY_SCORE_POLICY}:
                projected[arm] = (
                    {OVERALL_DIMENSION: math.fsum(scores[metric] for metric in shared) / len(shared)} if shared else {}
                )
                continue
            dimensions = {}
            for dimension, config in DIMENSION_MAPPING.items():
                value = weighted_dimension_score(
                    lambda metric, scores=scores: scores.get(metric) if metric in shared else None,
                    config,
                    active_metrics=tuple(shared),
                )
                if value is not None:
                    dimensions[dimension] = value
            projected[arm] = dimensions
        return projected


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _round(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


# ---------------------------------------------------------------------------
# Per-trial quality score (the basis of the reported lift)
# ---------------------------------------------------------------------------


OVERALL_DIMENSION = "overall"


def trial_dimension_scores(reward: Mapping[str, Any], *, excluded_metrics: Collection[str] = ()) -> dict[str, float]:
    """Return one trial's score per dimension, skipping dimensions it cannot score.

    Dimension scores are linear in the metrics. A legacy reward without the
    ``security`` metric uses the same ``behavior_check`` fallback as the
    report. Metrics that are missing, non-finite or N/A are skipped, so a
    dimension whose metrics are all N/A (for example Discoverability in an arm
    that has no skill to discover) is left out. A custom-only reward, or one
    without any dimension, is scored by its ``overall`` value alone.
    """
    payload = dict(reward)
    policy = _reward_policy(payload)
    if policy is None:
        return {}
    if policy in {LEGACY_SCORE_POLICY, CUSTOM_SCORE_POLICY}:
        value = overall_score(payload)
        return {OVERALL_DIMENSION: value} if value is not None and not excluded_metrics else {}
    _, active_metrics = metric_set_for_reward(payload)
    if excluded_metrics:
        active_metrics = tuple(metric for metric in active_metrics if metric not in excluded_metrics)
    scores: dict[str, float] = {}
    if active_metrics:

        def value_of(metric: str) -> float | None:
            return None if metric in excluded_metrics else metric_value(payload, metric)

        for dimension, config in DIMENSION_MAPPING.items():
            value = weighted_dimension_score(value_of, config, active_metrics=active_metrics)
            if value is not None:
                scores[dimension] = value
    if not scores and not excluded_metrics:
        overall = overall_score(payload)
        if overall is not None:
            scores[OVERALL_DIMENSION] = overall
    return scores


def trial_quality_score(reward: Mapping[str, Any], dimensions: Sequence[str] | None = None) -> float | None:
    """Return one trial's score on the same basis as the reported lift.

    The score is the mean of the trial's dimension scores. With *dimensions*,
    only those dimensions count, which is how two arms are compared on the
    dimensions both can score. ``None`` means the trial carries no usable score.
    """
    if dimensions is None:
        return overall_score(dict(reward)) if _reward_policy(reward) is not None else None
    scores = trial_dimension_scores(reward)
    if dimensions is not None:
        wanted = set(dimensions)
        scores = {dimension: value for dimension, value in scores.items() if dimension in wanted}
    return _mean(list(scores.values())) if scores else None


def case_dimension_means(trials: Sequence[TrialObservation]) -> dict[str, dict[str, float]]:
    """Average each dimension over the scored attempts of each case (attempts nest in cases)."""
    by_case: dict[str, dict[str, list[float]]] = {}
    for trial in trials:
        if _case_id(trial.case_id) is None:
            continue
        scores = (
            {OVERALL_DIMENSION: score}
            if trial.logical_overall is not None
            and (score := _logical_score(trial.logical_overall)) is not None
            and _reward_policy(trial.reward, logical=True) is not None
            else {}
            if trial.logical_overall is not None
            else trial_dimension_scores(trial.reward)
        )
        for dimension, value in scores.items():
            by_case.setdefault(trial.case_id, {}).setdefault(dimension, []).append(value)
    return {
        case_id: {dimension: math.fsum(values) / len(values) for dimension, values in dimensions.items()}
        for case_id, dimensions in by_case.items()
        if dimensions
    }


_DIMENSION_ORDER = (*DIMENSION_MAPPING, OVERALL_DIMENSION)


def _overall_aligned(
    treatment: dict[str, float], control: dict[str, float]
) -> tuple[dict[str, float], dict[str, float]]:
    """A case scored only by its overall on one side compares with the other side's overall (dimension mean)."""
    if set(treatment) == {OVERALL_DIMENSION} and OVERALL_DIMENSION not in control and control:
        return treatment, {OVERALL_DIMENSION: math.fsum(control.values()) / len(control)}
    if set(control) == {OVERALL_DIMENSION} and OVERALL_DIMENSION not in treatment and treatment:
        return {OVERALL_DIMENSION: math.fsum(treatment.values()) / len(treatment)}, control
    return treatment, control


def shared_case_scores(
    treatment: Sequence[TrialObservation],
    control: Sequence[TrialObservation],
    *,
    judge_mixed_cases: Mapping[str, Collection[str]] | None = None,
    load_failures_by_case: LoadFailures | None = None,
    _index: _CaseIndex | None = None,
    _arms: tuple[str, str] = ("treatment", "control"),
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Score two arms per case on the dimensions both arms scored for that case.

    An arm without the skill under test has no Discoverability or Efficiency
    (the verifier records them as N/A), so a lift over every dimension would
    credit skill activation alone. Each paired case is scored on the
    dimensions both arms have for it, the same set on both sides. Returns the
    treatment and control case scores and the dimensions that were compared.
    """
    index = _index or _CaseIndex(
        {_arms[0]: ArmObservations("succeeded", treatment), _arms[1]: ArmObservations("succeeded", control)},
        judge_mixed_cases,
    )
    cases, _ = index.dimensions(_arms)
    treatment_cases, control_cases = cases[_arms[0]], cases[_arms[1]]
    treatment_scores: dict[str, float] = {}
    control_scores: dict[str, float] = {}
    compared: set[str] = set()
    failures = _clean_load_failures(load_failures_by_case)
    for case_id in sorted(set(treatment_cases) & set(control_cases)):
        if set(failures.get(case_id, {})) & set(_arms):
            continue
        treatment_case, control_case = _overall_aligned(treatment_cases[case_id], control_cases[case_id])
        shared = sorted(set(treatment_case) & set(control_case))
        if not shared:
            continue
        treatment_scores[case_id] = math.fsum(treatment_case[dim] for dim in shared) / len(shared)
        control_scores[case_id] = math.fsum(control_case[dim] for dim in shared) / len(shared)
        compared.update(shared)
    return treatment_scores, control_scores, [dim for dim in _DIMENSION_ORDER if dim in compared]


# ---------------------------------------------------------------------------
# Lift uncertainty
# ---------------------------------------------------------------------------


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Linearly interpolated percentile of an already sorted sequence."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


# A percentile bootstrap over a handful of cases is too narrow (about 82%
# coverage at 5 cases for a nominal 95%), and at small n the narrow intervals
# are the overconfident ones. "adequate" therefore also needs this many cases.
LIFT_CI_ADEQUATE_MIN_CASES = 10
LIFT_INTERVAL_METHOD = "expanded_percentile"


def lift_precision(n_cases: int, ci_low: float | None, ci_high: float | None) -> str:
    """Classify how informative a lift interval is, by case count and width."""
    if n_cases < LIFT_CI_MIN_PAIRED_CASES or ci_low is None or ci_high is None:
        return PRECISION_INSUFFICIENT
    if n_cases < LIFT_CI_ADEQUATE_MIN_CASES or ci_high - ci_low > LIFT_CI_LOW_PRECISION_WIDTH:
        return PRECISION_LOW
    return PRECISION_ADEQUATE


def _normal_cdf(value: float) -> float:
    return 0.5 * math.erfc(-value / math.sqrt(2.0))


def expanded_tail(n_cases: int, confidence: float) -> float:
    """Lower-tail probability of an expanded percentile bootstrap interval.

    A plain percentile bootstrap undercovers at small n. Hesterberg's expanded
    percentile interval uses the percentiles at ``Phi(-sqrt(n / (n - 1)) *
    t_{alpha/2, n-1})`` instead of ``alpha / 2``, which widens the interval at
    small n and converges to the plain interval as n grows.
    """
    alpha = 1.0 - confidence
    if n_cases < 2:
        return alpha / 2.0
    t_value = _student_t_quantile(1.0 - alpha / 2.0, n_cases - 1)
    return _normal_cdf(-math.sqrt(n_cases / (n_cases - 1)) * t_value)


def _constant_resample_mean(values: Sequence[float]) -> float | None:
    """Return the exact resample mean when every case has the same value."""
    if values and all(value == values[0] for value in values):
        return math.fsum(values) / len(values)
    return None


def _resample_means(deltas: Sequence[float], *, resamples: int, seed: int) -> list[float]:
    """The mean of each case resample, in draw order, from a ``random.Random(seed)`` stream.

    This samples one ordered contrast. For joint draws, `_ladder_rungs`
    samples case indices once across steps and supplies the resulting means.
    """
    constant = _constant_resample_mean(deltas)
    if constant is not None:
        return [constant] * resamples
    n_cases = len(deltas)
    rng = random.Random(seed)
    return [math.fsum(rng.choices(deltas, k=n_cases)) / n_cases for _ in range(resamples)]


def _paired_case_deltas(treatment: Mapping[str, float], control: Mapping[str, float]) -> list[float]:
    """``treatment - control`` for every case both arms scored, in case-id order."""
    paired = sorted(
        case
        for case in set(treatment) & set(control)
        if _case_id(case) is not None
        and _logical_score(treatment[case]) is not None
        and _logical_score(control[case]) is not None
    )
    return [float(treatment[case_id]) - float(control[case_id]) for case_id in paired]


def paired_case_bootstrap(
    treatment: Mapping[str, float],
    control: Mapping[str, float],
    *,
    resamples: int = LIFT_BOOTSTRAP_RESAMPLES,
    seed: int = LIFT_BOOTSTRAP_SEED,
    confidence: float = LIFT_BOOTSTRAP_CONFIDENCE,
    _means: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Expanded percentile bootstrap CI for the mean paired per-case lift.

    ``treatment`` and ``control`` map case ids to case-level mean scores. Only
    cases present in both arms are paired. Whole cases are resampled with
    replacement from a ``random.Random(seed)`` stream, so the interval is fully
    deterministic for a given input. The percentiles are widened for small n
    (:func:`expanded_tail`), because a plain percentile bootstrap over 5-10
    cases is overconfident. ``resamples`` is a minimum: with at least
    ``LIFT_CI_MIN_PAIRED_CASES`` cases, enough are drawn that each bound rests on
    ``LIFT_BOOTSTRAP_TAIL_RESAMPLES`` resampled means. A different seed can
    still move the bounds.
    """
    result = case_mean_bootstrap(
        _paired_case_deltas(treatment, control), resamples=resamples, seed=seed, confidence=confidence, _means=_means
    )
    result["method"] = LIFT_UNCERTAINTY_METHOD
    return result


def _start_at_upper_tail(ascending: list[float]) -> bool:
    """Start at the more extreme tail so reversing asymmetric contrasts mirrors the draws."""
    return ascending > [-value for value in reversed(ascending)]


def case_mean_bootstrap(
    values: Sequence[float],
    *,
    resamples: int = LIFT_BOOTSTRAP_RESAMPLES,
    seed: int = LIFT_BOOTSTRAP_SEED,
    confidence: float = LIFT_BOOTSTRAP_CONFIDENCE,
    _means: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Expanded percentile interval for a mean of finite, equally weighted case values.

    Unlike score inputs, a case contrast may fall outside [0, 1]. Each value
    must already combine all paired arms of one case, before resampling.
    """
    if type(resamples) is not int or not 1 <= resamples <= MAX_BOOTSTRAP_RESAMPLES:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if any(finite_number(value) is None for value in values):
        raise ValueError("case values must be finite numbers")
    deltas = [float(value) for value in values]
    n_cases = len(deltas)
    result: dict[str, Any] = {
        "estimate": None,
        "ci_low": None,
        "ci_high": None,
        "confidence": confidence,
        "method": "case_mean_bootstrap",
        "interval": LIFT_INTERVAL_METHOD,
        "resamples": resamples,
        "seed": seed,
        "n_cases": n_cases,
        "precision": PRECISION_INSUFFICIENT,
        "ci_includes_zero": None,
    }
    if not n_cases:
        return result
    if n_cases < 2:
        # One case cannot be resampled: a zero-width interval would look final.
        result["estimate"] = round(deltas[0], 4)
        return result

    tail = expanded_tail(n_cases, confidence)
    resamples = _effective_resamples(n_cases, resamples, confidence)
    if _means is None:
        deltas.sort()
        if _start_at_upper_tail(deltas):
            deltas.reverse()
        _means = _resample_means(deltas, resamples=resamples, seed=seed)
    means = sorted(_means)
    ci_low = _percentile(means, tail)
    ci_high = _percentile(means, 1.0 - tail)
    rounded_low = round(ci_low, 4)
    rounded_high = round(ci_high, 4)
    result.update(
        {
            "estimate": round(math.fsum(deltas) / n_cases, 4),
            "ci_low": rounded_low,
            "ci_high": rounded_high,
            "resamples": resamples,
            "precision": lift_precision(n_cases, ci_low, ci_high),
            "ci_includes_zero": rounded_low <= 0.0 <= rounded_high,
        }
    )
    return result


def _effective_resamples(
    n_cases: int, resamples: int = LIFT_BOOTSTRAP_RESAMPLES, confidence: float = LIFT_BOOTSTRAP_CONFIDENCE
) -> int:
    if n_cases < LIFT_CI_MIN_PAIRED_CASES:
        return resamples
    tail = expanded_tail(n_cases, confidence)
    required = math.ceil(LIFT_BOOTSTRAP_TAIL_RESAMPLES / tail) if tail > 0 else MAX_BOOTSTRAP_RESAMPLES
    return min(MAX_BOOTSTRAP_RESAMPLES, max(resamples, required))


LIFT_BASIS_SHARED_DIMENSIONS = "shared_dimensions_case_weighted"


def paired_lift(
    treatment: ArmObservations | None,
    control: ArmObservations | None,
    *,
    treatment_arm: str,
    control_arm: str,
    expected_case_ids: Sequence[str] | None = None,
    judge_mixed_cases: Mapping[str, Collection[str]] | None = None,
    load_failures_by_case: LoadFailures | None = None,
    _index: _CaseIndex | None = None,
) -> dict[str, Any] | None:
    """Paired lift of *treatment* over *control*, with its interval, on one basis.

    Both arms are scored per case on the dimensions both scored for that case
    (see :func:`shared_case_scores`), so the headline lift, the arm scores
    shown next to it and the interval are all the same case-weighted paired
    mean. ``treatment_score - control_score`` equals ``estimate`` up to rounding.
    Returns ``None`` when no case was scored in both arms.
    """
    if treatment is None or control is None:
        return None
    treatment_scores, control_scores, dimensions = shared_case_scores(
        treatment.trials,
        control.trials,
        judge_mixed_cases=judge_mixed_cases,
        load_failures_by_case=load_failures_by_case,
        _index=_index,
        _arms=(treatment_arm, control_arm),
    )
    if not treatment_scores:
        return None
    return _paired_lift_block(
        treatment,
        control,
        treatment_scores,
        control_scores,
        dimensions,
        treatment_arm=treatment_arm,
        control_arm=control_arm,
        expected_case_ids=expected_case_ids,
    )


def _paired_lift_block(
    treatment: ArmObservations,
    control: ArmObservations,
    treatment_scores: Mapping[str, float],
    control_scores: Mapping[str, float],
    dimensions: Sequence[str],
    *,
    treatment_arm: str,
    control_arm: str,
    expected_case_ids: Sequence[str] | None,
) -> dict[str, Any]:
    """The interval and its case-level context, from scores both arms already share."""
    result = paired_case_bootstrap(treatment_scores, control_scores)
    expected_ids = [str(case_id) for case_id in (expected_case_ids or []) if str(case_id)]
    observed_ids = {trial.case_id for trial in (*treatment.trials, *control.trials)}
    expected_cases = len(set(expected_ids)) if expected_ids else len(observed_ids)
    failed_arms = [
        arm
        for arm, observed in ((treatment_arm, treatment), (control_arm, control))
        if not observed.succeeded or observed.job_failure or not observed.observations_complete
    ]
    result.update(
        {
            "basis": LIFT_BASIS_SHARED_DIMENSIONS,
            "dimensions": dimensions,
            "treatment_arm": treatment_arm,
            "control_arm": control_arm,
            "treatment_score": _round(_mean(list(treatment_scores.values()))),
            "control_score": _round(_mean(list(control_scores.values()))),
            "expected_cases": expected_cases,
            "partial": bool(failed_arms) or int(result["n_cases"]) < expected_cases,
            "failed_arms": failed_arms,
        }
    )
    return result


def paired_lift_and_power(
    treatment: ArmObservations | None,
    control: ArmObservations | None,
    *,
    treatment_arm: str,
    control_arm: str,
    expected_case_ids: Sequence[str] | None = None,
    judge_mixed_cases: Mapping[str, Collection[str]] | None = None,
    load_failures_by_case: LoadFailures | None = None,
    _index: _CaseIndex | None = None,
    alpha: float = POWER_ANALYSIS_ALPHA,
    power: float = POWER_ANALYSIS_POWER,
    target_lift: float = POWER_PLANNING_TARGET_LIFT,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The paired lift interval and its advisory power plan from one paired-score pass.

    Both blocks therefore describe exactly the same pairs, and the plan carries
    the interval's ``expected_cases`` and ``partial`` flags. Returns
    ``(None, None)`` when no case was scored in both arms.
    """
    if treatment is None or control is None:
        return None, None
    treatment_scores, control_scores, dimensions = shared_case_scores(
        treatment.trials,
        control.trials,
        judge_mixed_cases=judge_mixed_cases,
        load_failures_by_case=load_failures_by_case,
        _index=_index,
        _arms=(treatment_arm, control_arm),
    )
    if not treatment_scores:
        return None, None
    interval = _paired_lift_block(
        treatment,
        control,
        treatment_scores,
        control_scores,
        dimensions,
        treatment_arm=treatment_arm,
        control_arm=control_arm,
        expected_case_ids=expected_case_ids,
    )
    plan = power_planning(treatment_scores, control_scores, alpha=alpha, power=power, target_lift=target_lift)
    plan["expected_cases"] = interval["expected_cases"]
    plan["partial"] = interval["partial"]
    return interval, plan


CASE_TYPE_CROSS_COMPONENT = "cross_component"
CASE_TYPE_OTHER = "other"


def lift_by_case_type(
    treatment: ArmObservations | None,
    control: ArmObservations | None,
    cross_component_case_ids: Collection[str],
    *,
    _index: _CaseIndex | None = None,
    load_failures_by_case: LoadFailures | None = None,
    _arms: tuple[str, str] = ("treatment", "control"),
) -> dict[str, Any] | None:
    """Split a paired lift into ``cross_component`` cases and all ``other`` cases.

    Report-only. Each side reuses the paired per-case scores and the paired
    case bootstrap of :func:`paired_lift`, so the case-weighted mean of the two
    sides equals the whole lift. A side with fewer than
    ``LIFT_CI_MIN_PAIRED_CASES`` pairs gets a point estimate and a reason, no interval.
    """
    if treatment is None or control is None:
        return None
    treatment_scores, control_scores, _ = shared_case_scores(
        treatment.trials, control.trials, load_failures_by_case=load_failures_by_case, _index=_index, _arms=_arms
    )
    if not treatment_scores:
        return None
    cross = {str(case_id) for case_id in cross_component_case_ids}
    split: dict[str, Any] = {}
    for case_type, label in ((CASE_TYPE_CROSS_COMPONENT, "cross-component"), (CASE_TYPE_OTHER, "other")):
        is_cross = case_type == CASE_TYPE_CROSS_COMPONENT
        ids = [case_id for case_id in treatment_scores if (case_id in cross) is is_cross]
        result = paired_case_bootstrap(
            {case_id: treatment_scores[case_id] for case_id in ids},
            {case_id: control_scores[case_id] for case_id in ids},
        )
        n_cases = int(result["n_cases"])
        reason = None
        if not n_cases:
            reason = f"No {label} case was scored in both arms."
        elif n_cases < LIFT_CI_MIN_PAIRED_CASES:
            reason = (
                f"Only {n_cases} paired {label} case(s); "
                f"at least {LIFT_CI_MIN_PAIRED_CASES} are needed for an interval."
            )
        interval = reason is None
        split[case_type] = {
            "n": n_cases,
            "lift": result["estimate"],
            "ci_low": result["ci_low"] if interval else None,
            "ci_high": result["ci_high"] if interval else None,
            "reason": reason,
        }
    return split


# ---------------------------------------------------------------------------
# Power planning: what this run could detect, and what a target lift needs
# ---------------------------------------------------------------------------

# Per-case deltas live in [-1, 1], so a real zero spread is float noise near
# 1e-16. An absolute tolerance catches equal lifts that differ only in their
# last bits without hiding a real spread.
_ZERO_SPREAD_TOLERANCE = 1e-9


def _normal_quantiles(alpha: float, power: float) -> tuple[float, float]:
    """Two-sided normal quantile for *alpha* and one-sided normal quantile for *power*."""
    normal = statistics.NormalDist()
    return normal.inv_cdf(1.0 - alpha / 2.0), normal.inv_cdf(power)


def _student_t_quantiles(alpha: float, power: float, n_cases: int) -> tuple[float, float]:
    """Two-sided t quantile for *alpha* and one-sided t quantile for *power*, at *n_cases* pairs."""
    degrees_of_freedom = n_cases - 1
    return (
        _student_t_quantile(1.0 - alpha / 2.0, degrees_of_freedom),
        _student_t_quantile(power, degrees_of_freedom),
    )


def minimum_detectable_lift(
    deltas: Sequence[float],
    *,
    alpha: float = POWER_ANALYSIS_ALPHA,
    power: float = POWER_ANALYSIS_POWER,
) -> float | None:
    """Smallest mean paired lift this many cases could detect at *power*.

    Student's t version of the two-sided test of the mean of *deltas*, the
    per-case paired score differences: ``(t(1 - alpha/2, n-1) + t(power, n-1)) *
    sd / sqrt(n)``. The normal quantiles are optimistic at small n, so the
    value is withheld below ``LIFT_CI_MIN_PAIRED_CASES`` pairs, where the t
    values are too wide to be a useful guide, and when the spread is zero or
    only float noise (:data:`_ZERO_SPREAD_TOLERANCE`). Advisory only: it
    changes no score or verdict.
    """
    n_cases = len(deltas)
    if n_cases < LIFT_CI_MIN_PAIRED_CASES:
        return None
    spread = statistics.stdev(deltas)
    if spread <= _ZERO_SPREAD_TOLERANCE:
        return None
    t_alpha, t_power = _student_t_quantiles(alpha, power, n_cases)
    return round((t_alpha + t_power) * spread / math.sqrt(n_cases), 4)


def _planned_paired_cases(variance: float, target_lift: float, *, alpha: float, power: float) -> int:
    """The smallest pair count the t sample-size formula deems sufficient.

    A count *n* is sufficient when the requirement computed with *n*'s own t
    quantiles no longer exceeds *n*. The t quantiles shrink toward the normal
    quantiles as *n* grows, so the normal-quantile estimate is the smallest
    count that can be sufficient and the search walks up from there.
    """
    z_alpha, z_power = _normal_quantiles(alpha, power)
    n_cases = max(2, math.ceil((z_alpha + z_power) ** 2 * variance / target_lift**2))
    while True:
        t_alpha, t_power = _student_t_quantiles(alpha, power, n_cases)
        required = max(2, math.ceil((t_alpha + t_power) ** 2 * variance / target_lift**2))
        if required <= n_cases:
            return n_cases
        n_cases += 1


def required_cases_for_lift(
    deltas: Sequence[float],
    target_lift: float,
    *,
    alpha: float = POWER_ANALYSIS_ALPHA,
    power: float = POWER_ANALYSIS_POWER,
) -> dict[str, Any] | None:
    """Paired cases needed to detect *target_lift* with the spread of *deltas*.

    Takes the smallest pair count the t sample-size formula deems sufficient,
    then floors at the pairs this run already has. The returned ``n`` is that
    floor; ``n_unfloored`` is the unfloored count, so a reader can tell "just
    enough" from "far fewer would have done". ``None`` when fewer than two
    cases were paired, the spread is zero or only float noise, or
    *target_lift* is not positive. Advisory only.
    """
    n_cases = len(deltas)
    if n_cases < 2 or target_lift <= 0:
        return None
    variance = statistics.variance(deltas)
    if math.sqrt(variance) <= _ZERO_SPREAD_TOLERANCE:
        return None
    planned = _planned_paired_cases(variance, target_lift, alpha=alpha, power=power)
    return {"target_lift": target_lift, "n": max(planned, n_cases), "n_unfloored": planned}


def power_planning(
    treatment: Mapping[str, float],
    control: Mapping[str, float],
    *,
    alpha: float = POWER_ANALYSIS_ALPHA,
    power: float = POWER_ANALYSIS_POWER,
    target_lift: float = POWER_PLANNING_TARGET_LIFT,
) -> dict[str, Any]:
    """Advisory power plan for the paired per-case differences of one comparison.

    ``treatment`` and ``control`` map case ids to case-level mean scores, as
    :func:`paired_case_bootstrap` does, so both blocks describe the same pairs.
    ``minimum_detectable_lift`` is the smallest mean lift this run could
    resolve; ``required_cases`` says how many pairs a *target_lift* would need
    at the observed spread, with both the floored ``n`` and the iteration's
    ``n_unfloored`` value. ``reason`` is ``None`` when the minimum is available,
    ``"too_few_pairs"`` when the comparison is too small, and ``"no_spread"``
    when every difference is identical or only float noise. Nothing here
    changes a score or verdict.
    """
    deltas = _paired_case_deltas(treatment, control)
    n_cases = len(deltas)
    spread = statistics.stdev(deltas) if n_cases >= 2 else None
    if n_cases < 2:
        reason = "too_few_pairs"
    elif spread is not None and spread <= _ZERO_SPREAD_TOLERANCE:
        reason = "no_spread"
    elif n_cases < LIFT_CI_MIN_PAIRED_CASES:
        reason = "too_few_pairs"
    else:
        reason = None
    return {
        "method": POWER_PLANNING_METHOD,
        "alpha": alpha,
        "power": power,
        "n_cases": n_cases,
        "minimum_detectable_lift": minimum_detectable_lift(deltas, alpha=alpha, power=power),
        "required_cases": required_cases_for_lift(deltas, target_lift, alpha=alpha, power=power)
        or {"target_lift": target_lift, "n": None, "n_unfloored": None},
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Lift ladder: four arms on one common basis
# ---------------------------------------------------------------------------

LADDER_SCHEMA_VERSION = "1.0"
LADDER_BASIS = "common_dimensions_all_arms"
GLUE_BASIS = "common_dimensions_skill_arms"
# Every arm can score these, the no-plugin arm included (it has no skill to discover or use).
COMMON_BASIS_DIMENSIONS = ("security", "correctness", "effectiveness")
# The three arms that stage skills can all score every dimension, routing and wasted work included.
GLUE_BASIS_DIMENSIONS = tuple(DIMENSION_MAPPING)
# The ladder's arms, cheapest first: role -> arm key.
LADDER_ARMS = {"none": ARM_WITHOUT, "skills": ARM_SUM_OF_PARTS, "loose": ARM_LOOSE_PARTS, "full": ARM_WITH}
# step -> (treatment arm, control arm). skill + capability + integration = plugin, per case.
LADDER_STEPS = {
    "skill": (ARM_SUM_OF_PARTS, ARM_WITHOUT),
    "capability": (ARM_LOOSE_PARTS, ARM_SUM_OF_PARTS),
    "integration": (ARM_WITH, ARM_LOOSE_PARTS),
    "plugin": (ARM_WITH, ARM_WITHOUT),
}
# Not a rung: capability + integration, the Bundle lift on the ladder's common basis.
LADDER_BUNDLE = (ARM_WITH, ARM_SUM_OF_PARTS)
_GLUE_ARMS = (ARM_SUM_OF_PARTS, ARM_LOOSE_PARTS, ARM_WITH)

EXCLUDED_LOAD_FAILED = "load_failed"
EXCLUDED_NOT_SCORED = "not_scored"
EXCLUDED_NO_COMMON_DIMENSION = "no_common_dimension"

# Per case, the arms whose staged parts did not load: ``{arm: reason}``, or the loose-parts staging's own records
# ``[{arm, attempt, piece, reason}]`` (``skillevaluator.tier3.loose_parts.load_failures_by_case``), folded into one
# bounded reason per arm.
LoadFailures = Mapping[str, Mapping[str, str] | Sequence[Mapping[str, Any]]]
_LOAD_FAILURES_PER_ARM = 4
_LOAD_FAILURE_PIECE_CHARS = 100
_LOAD_FAILURE_REASON_CHARS = 120


@dataclass(frozen=True)
class CommonCaseScores:
    """Every arm scored on one basis: the same cases, and per case the same dimensions.

    ``scores[arm][case_id]`` is the arm's mean over the dimensions every arm
    scored for that case. Every arm holds exactly ``case_ids``. ``dimensions``
    lists the dimensions used for at least one case, in report order.
    ``excluded_cases`` holds one entry per dropped case: ``case``, ``reason``
    (``load_failed``, ``not_scored`` or ``no_common_dimension``, in that
    precedence), ``missing_arms`` (arms with no score for it) and
    ``load_failures`` (``{arm: reason}``).
    """

    scores: Mapping[str, Mapping[str, float]]
    case_ids: tuple[str, ...]
    dimensions: tuple[str, ...]
    excluded_cases: tuple[Mapping[str, Any], ...] = ()
    judge_mixed: Mapping[str, int] = field(default_factory=dict)
    case_dimensions: Mapping[str, Mapping[str, Mapping[str, float]]] = field(default_factory=dict, repr=False)
    policy_conflicts: tuple[str, ...] = ()


def _shared_case_score(
    case_dimensions: Mapping[str, Mapping[str, Mapping[str, float]]],
    case_id: str,
    dimensions: Collection[str],
) -> tuple[list[str], dict[str, float]]:
    """The *dimensions* every arm scored for one case, and each arm's mean over them."""
    shared = set(dimensions)
    for by_case in case_dimensions.values():
        shared &= set(by_case.get(case_id, {}))
    ordered = [dimension for dimension in _DIMENSION_ORDER if dimension in shared]
    if not ordered or not case_dimensions:
        return [], {}
    return ordered, {
        arm: math.fsum(by_case[case_id][dimension] for dimension in ordered) / len(ordered)
        for arm, by_case in case_dimensions.items()
    }


def _failure_records_by_arm(records: Sequence[Any]) -> dict[str, str]:
    """The staging's failure records (``{arm, attempt, piece, reason}``) as one bounded reason per arm.

    One piece that failed in several attempts is listed once with all of them
    (its first reason), so a second failing piece is not hidden behind repeats.
    """
    by_arm: dict[str, dict[str, tuple[list[int], str]]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        piece = str(record.get("piece") or "a staged part")[:_LOAD_FAILURE_PIECE_CHARS]
        reason = str(record.get("reason") or "not loaded")[:_LOAD_FAILURE_REASON_CHARS]
        attempts, _ = by_arm.setdefault(str(record.get("arm") or "unknown"), {}).setdefault(piece, ([], reason))
        attempt = record.get("attempt")
        if type(attempt) is int and attempt not in attempts:
            attempts.append(attempt)
    folded: dict[str, str] = {}
    for arm, pieces in by_arm.items():
        items = []
        for piece, (attempts, reason) in pieces.items():
            label = "attempt" if len(attempts) == 1 else "attempts"
            where = f"{piece} ({label} {', '.join(map(str, sorted(attempts)))})" if attempts else piece
            items.append(f"{where}: {reason}")
        more = len(items) - _LOAD_FAILURES_PER_ARM
        folded[arm] = "; ".join(items[:_LOAD_FAILURES_PER_ARM]) + (f" (+{more} more)" if more > 0 else "")
    return folded


def _clean_load_failures(load_failures_by_case: LoadFailures | None) -> dict[str, dict[str, str]]:
    """``{case: {arm: reason}}`` from either shape :data:`LoadFailures` accepts; an empty entry is no failure."""
    failures: dict[str, dict[str, str]] = {}
    for case_id, recorded in (load_failures_by_case or {}).items():
        if isinstance(recorded, Mapping):
            by_arm = {str(arm): str(reason) for arm, reason in recorded.items()}
        elif isinstance(recorded, Sequence) and not isinstance(recorded, str | bytes):
            by_arm = _failure_records_by_arm(recorded)
        else:
            continue
        if by_arm:
            failures[str(case_id)] = by_arm
    return failures


def common_case_scores(
    arms: Mapping[str, ArmObservations],
    *,
    dimensions: Collection[str] = COMMON_BASIS_DIMENSIONS,
    expected_case_ids: Sequence[str] | None = None,
    load_failures_by_case: LoadFailures | None = None,
    judge_mixed_cases: Mapping[str, Collection[str]] | None = None,
    _index: _CaseIndex | None = None,
) -> CommonCaseScores:
    """Score every arm per case on the *dimensions* that every arm scored for that case.

    Listwise: a case is kept only when every arm scored it, no arm failed its
    load verification for it (``load_failures_by_case``, see
    :data:`LoadFailures`; any arm counts), and the arms share at least one of
    *dimensions* for it. Otherwise it is dropped from every arm and listed in
    ``excluded_cases``. Correctness is N/A in every arm for a case without
    ``ground_truth``, so it drops out of that case for all arms alike. An
    expected case no arm scored is listed with every arm missing.
    """
    names = list(arms)
    index = _index or _CaseIndex(arms, judge_mixed_cases)
    case_dimensions, judge_mixed = index.dimensions(names)
    policy_conflicts = index.conflicts.get(tuple(names), ())
    failures = _clean_load_failures(load_failures_by_case)
    universe = sorted(
        {
            *(case_id for by_case in case_dimensions.values() for case_id in by_case),
            *(case_id for by_case in index.rows.values() for case_id in by_case),
            *(case_id for case_id in expected_case_ids or [] if _case_id(case_id) is not None),
        }
    )
    scores: dict[str, dict[str, float]] = {name: {} for name in names}
    kept: list[str] = []
    used: set[str] = set()
    excluded: list[Mapping[str, Any]] = []
    for case_id in universe:
        missing = [name for name in names if not case_dimensions[name].get(case_id)]
        failed = failures.get(case_id, {})
        shared, case_scores = ([], {}) if missing else _shared_case_score(case_dimensions, case_id, dimensions)
        if (
            not missing
            and not shared
            and all(set(by_case[case_id]) == {OVERALL_DIMENSION} for by_case in case_dimensions.values())
        ):
            shared, case_scores = _shared_case_score(case_dimensions, case_id, (OVERALL_DIMENSION,))
        if failed or missing or not shared:
            if failed:
                reason = EXCLUDED_LOAD_FAILED
            elif case_id in policy_conflicts:
                reason = "score_policy_mismatch"
            elif missing:
                reason = EXCLUDED_NOT_SCORED
            else:
                reason = EXCLUDED_NO_COMMON_DIMENSION
            excluded.append({"case": case_id, "reason": reason, "missing_arms": missing, "load_failures": dict(failed)})
            continue
        kept.append(case_id)
        used.update(shared)
        for name, value in case_scores.items():
            scores[name][case_id] = value
    return CommonCaseScores(
        scores=scores,
        case_ids=tuple(kept),
        dimensions=tuple(dimension for dimension in _DIMENSION_ORDER if dimension in used),
        excluded_cases=tuple(excluded),
        judge_mixed=judge_mixed,
        case_dimensions=case_dimensions,
        policy_conflicts=policy_conflicts,
    )


_STEP_FIELDS = ("estimate", "ci_low", "ci_high", "n_cases", "precision")


def _step_fields(result: Mapping[str, Any], *, split: bool) -> dict[str, Any]:
    """A step's reported fields. A case-type group below the pair minimum keeps its estimate but no interval."""
    step = {field: result[field] for field in _STEP_FIELDS}
    if split and int(result["n_cases"]) < LIFT_CI_MIN_PAIRED_CASES:
        step["ci_low"] = step["ci_high"] = None
    return step


def _ladder_rungs(
    scores: Mapping[str, Mapping[str, float]], case_ids: Sequence[str], *, split: bool = False
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """The four steps and the common-basis Bundle lift over one case set, plus the first step's full result.

    *split* marks a case-type group: as in :func:`lift_by_case_type`, fewer
    than ``LIFT_CI_MIN_PAIRED_CASES`` pairs give a point estimate only.
    """
    definitions = {**LADDER_STEPS, "bundle": LADDER_BUNDLE}
    # Match the standalone effectiveness interval. Break plugin ties with
    # the other contrasts so all rungs share draws independent of case names.
    plugin = list(definitions).index("plugin")
    rows = sorted(
        (tuple(scores[t][case] - scores[c][case] for t, c in definitions.values()) for case in case_ids),
        key=lambda row: (row[plugin], row),
    )
    if _start_at_upper_tail([row[plugin] for row in rows]):
        rows.reverse()
    resamples = _effective_resamples(len(case_ids))
    means: dict[str, list[float]] = {name: [] for name in definitions}
    if len(case_ids) >= 2:
        varying = {}
        for name, values in zip(definitions, zip(*rows, strict=True), strict=True):
            constant = _constant_resample_mean(values)
            if constant is None:
                varying[name] = values
            else:
                means[name] = [constant] * resamples
        rng = random.Random(LIFT_BOOTSTRAP_SEED)
        for _ in range(resamples if varying else 0):
            indices = rng.choices(range(len(case_ids)), k=len(case_ids))
            for name, values in varying.items():
                means[name].append(math.fsum(values[index] for index in indices) / len(indices))
    results = {
        name: paired_case_bootstrap(
            {case: scores[treatment][case] for case in case_ids},
            {case: scores[control][case] for case in case_ids},
            _means=means[name],
        )
        for name, (treatment, control) in definitions.items()
    }
    bundle = results.pop("bundle")
    steps = {name: _step_fields(result, split=split) for name, result in results.items()}
    return steps, _step_fields(bundle, split=split), results["skill"]


def _ladder_glue(
    arms: Mapping[str, ArmObservations],
    basis: CommonCaseScores,
    cross: set[str] | None,
    failed_arms: Sequence[str],
    *,
    index: _CaseIndex,
) -> dict[str, Any]:
    """Full plugin minus loose parts on the cross-component common cases, on all five dimensions.

    The cases are the ladder's own (so a case dropped anywhere is dropped
    here too); per case the dimensions are the ones the three skill arms all
    scored, which keeps routing (discoverability) and wasted work
    (efficiency), where glue mostly shows.
    """
    glue_failed = [arm for arm in failed_arms if arm in _GLUE_ARMS]
    if cross is None:
        case_ids: list[str] = []
        excluded: list[str] = []
        reason: str | None = "The run recorded no case types, so no case is known to be cross-component."
    else:
        case_ids = [case_id for case_id in basis.case_ids if case_id in cross]
        excluded = [str(entry["case"]) for entry in basis.excluded_cases if entry["case"] in cross]
        reason = None
    # Baseline N/A metrics do not erase routing/efficiency from the skill arms.
    case_dimensions, _ = index.dimensions(_GLUE_ARMS)
    full: dict[str, float] = {}
    loose: dict[str, float] = {}
    used: set[str] = set()
    for case_id in case_ids:
        shared, case_scores = _shared_case_score(case_dimensions, case_id, GLUE_BASIS_DIMENSIONS)
        if not shared:  # cannot happen for a ladder case: every arm shares a common-basis dimension
            continue
        used.update(shared)
        full[case_id], loose[case_id] = case_scores[ARM_WITH], case_scores[ARM_LOOSE_PARTS]
    result = paired_case_bootstrap(full, loose)
    n_cases = int(result["n_cases"])
    # The glue is read on one case type, so it follows the case-type split: no interval below the pair minimum.
    interval = n_cases >= LIFT_CI_MIN_PAIRED_CASES
    if reason is None and not n_cases:
        reason = "No cross-component case was scored in every arm."
    elif reason is None and n_cases < LIFT_CI_MIN_PAIRED_CASES:
        reason = (
            f"Only {n_cases} paired cross-component case(s); "
            f"at least {LIFT_CI_MIN_PAIRED_CASES} are needed for an interval."
        )
    return {
        "case_type": CASE_TYPE_CROSS_COMPONENT,
        "basis": GLUE_BASIS,
        "arms": list(_GLUE_ARMS),
        "basis_dimensions": [dimension for dimension in _DIMENSION_ORDER if dimension in used],
        "n": n_cases,
        "lift": result["estimate"],
        "ci_low": result["ci_low"] if interval else None,
        "ci_high": result["ci_high"] if interval else None,
        "precision": result["precision"],
        "confidence": result["confidence"],
        "partial": bool(excluded or glue_failed),
        "failed_arms": glue_failed,
        "excluded_cases": excluded,
        "reason": reason,
    }


def lift_ladder(
    arms: Mapping[str, ArmObservations],
    cross_component_case_ids: Collection[str] | None,
    *,
    expected_case_ids: Sequence[str] | None = None,
    load_failures_by_case: LoadFailures | None = None,
    judge_mixed_cases: Mapping[str, Collection[str]] | None = None,
    _index: _CaseIndex | None = None,
) -> dict[str, Any]:
    """Split the plugin lift into four steps that add up, on one common basis.

    Report-only. ``arms`` is keyed like :data:`LADDER_ARMS`; an arm that is
    absent leaves every case unscored and is listed in ``failed_arms``. All
    four arms are scored by :func:`common_case_scores`, so a case is kept only
    when every arm scored it and passed load verification. :func:`_ladder_rungs`
    draws case indices once for all steps and the common-basis Bundle lift,
    passing their resampled means to :func:`paired_case_bootstrap` via ``_means``.
    Sharing those draws preserves
    ``skill + capability + integration = plugin`` per case, on the means, and
    in every resample (the intervals themselves are percentiles and do not
    add). ``by_case_type`` repeats the steps on the cross-component cases and
    on the others; ``None`` when the case types were not recorded. ``glue``
    is the Integration lift on cross-component cases on the five-dimension
    basis of the three skill arms; the report reads its verdict there.
    """
    observed = {arm: arms.get(arm) for arm in LADDER_ARMS.values()}
    failed_arms = [
        arm
        for arm, observations in observed.items()
        if observations is None
        or not observations.succeeded
        or observations.job_failure
        or not observations.observations_complete
    ]
    ladder_arms = {arm: observations or ArmObservations("missing") for arm, observations in observed.items()}
    index = _index or _CaseIndex(ladder_arms, judge_mixed_cases)
    basis = common_case_scores(
        ladder_arms,
        expected_case_ids=expected_case_ids,
        load_failures_by_case=load_failures_by_case,
        judge_mixed_cases=judge_mixed_cases,
        _index=index,
    )
    steps, bundle, first = _ladder_rungs(basis.scores, basis.case_ids)
    cross = None if cross_component_case_ids is None else {str(case_id) for case_id in cross_component_case_ids}
    by_case_type: dict[str, Any] | None = None
    if cross is not None:
        by_case_type = {}
        for case_type in (CASE_TYPE_CROSS_COMPONENT, CASE_TYPE_OTHER):
            is_cross = case_type == CASE_TYPE_CROSS_COMPONENT
            ids = [case_id for case_id in basis.case_ids if (case_id in cross) is is_cross]
            group_steps, group_bundle, _ = _ladder_rungs(basis.scores, ids, split=True)
            by_case_type[case_type] = {"n_cases": len(ids), "steps": group_steps, "bundle": group_bundle}
    expected_ids = {str(case_id) for case_id in expected_case_ids or [] if str(case_id)}
    expected_cases = len(expected_ids) if expected_ids else len(basis.case_ids) + len(basis.excluded_cases)
    return {
        "schema_version": LADDER_SCHEMA_VERSION,
        "advisory": True,
        "report_only": True,
        "arms": dict(LADDER_ARMS),
        "basis": LADDER_BASIS,
        "dimensions": list(basis.dimensions),
        "n_cases": len(basis.case_ids),
        "expected_cases": expected_cases,
        "partial": bool(basis.excluded_cases or failed_arms or len(basis.case_ids) < expected_cases),
        "failed_arms": failed_arms,
        "excluded_cases": [dict(entry) for entry in basis.excluded_cases],
        "judge_mixed_cases": dict(basis.judge_mixed),
        "score_policy_mismatches": list(basis.policy_conflicts),
        "bootstrap": {field: first[field] for field in ("method", "interval", "confidence", "seed", "resamples")},
        "steps": steps,
        "bundle": bundle,
        "by_case_type": by_case_type,
        "glue": _ladder_glue(ladder_arms, basis, cross, failed_arms, index=index),
    }


# ---------------------------------------------------------------------------
# Reliability (pass^k)
# ---------------------------------------------------------------------------


def reliability_summary(pass_summary: Mapping[str, Any], *, stop_on_pass: bool) -> dict[str, Any] | None:
    """Report pass@k next to pass^k (every one of the k attempts passed).

    pass@k keeps its existing meaning. pass^k needs all k attempts to be
    observed, so it is ``None`` when ``stop_on_pass`` truncated the attempts.
    Unscored attempts never count as passes. The published ``cases`` block is
    capped for size, so the collector's ``_pairing_cases`` (every case and
    attempt) is read when present.
    """
    if not pass_summary:
        return None
    k = int(pass_summary.get("k") or 0)
    n_cases = int(pass_summary.get("total_cases") or 0)
    cases = pass_summary.get("_pairing_cases", pass_summary.get("cases"))
    pass_hat_k: float | None = None
    if k > 0 and n_cases > 0 and isinstance(cases, Mapping) and not (stop_on_pass and k > 1):
        all_passed = 0
        for case in cases.values():
            if not isinstance(case, Mapping) or case.get("extra_case"):
                continue
            attempts = [row for row in case.get("attempts") or [] if isinstance(row, Mapping)]
            if len(attempts) >= k and all(bool(row.get("passed")) for row in attempts[:k]):
                all_passed += 1
        pass_hat_k = round(all_passed / n_cases, 4)
    return {
        "pass_at_k": finite_number(pass_summary.get("rate")),
        "pass_hat_k": pass_hat_k,
        "k": k,
        "n_cases": n_cases,
    }


def arm_not_applicable_metrics(trials: Sequence[TrialObservation]) -> list[str]:
    """Metrics that no trial of an arm scored, in metric-set order.

    In an arm that succeeded these are not applicable, for example the skill
    metrics of an arm without the skill. Each arm's pass@k uses only the
    metrics it scored, so arms with different lists are not a like-for-like
    pass@k comparison.
    """
    active: list[str] = []
    scored: set[str] = set()
    for trial in trials:
        reward = dict(trial.reward)
        _, metrics = metric_set_for_reward(reward)
        for metric in metrics:
            if metric not in active:
                active.append(metric)
            if metric_value(reward, metric) is not None:
                scored.add(metric)
    return [metric for metric in active if metric not in scored]


# ---------------------------------------------------------------------------
# Tokens, cost and token efficiency
# ---------------------------------------------------------------------------


def uncached_tokens(usage: Mapping[str, Any]) -> float | None:
    """Return uncached prompt plus completion tokens, or ``None`` if unknown.

    Prompt counters include cached tokens (ATIF ``total_prompt_tokens`` and
    Harbor ``n_input_tokens`` both do), so cached tokens are subtracted.
    """
    prompt = finite_number(usage.get("prompt_tokens"), non_negative=True)
    completion = finite_number(usage.get("completion_tokens"), non_negative=True)
    if prompt is None or completion is None:
        return None
    cached = finite_number(usage.get("cached_tokens"), non_negative=True) or 0.0
    return max(prompt - cached, 0.0) + completion


def token_efficiency_score(tokens: float | None) -> float | None:
    """Soft-asymptote token score: ``1 / (1 + tokens / TOKEN_EFFICIENCY_HALF_LIFE)``."""
    if tokens is None or tokens <= 0:
        return None
    return 1.0 / (1.0 + tokens / TOKEN_EFFICIENCY_HALF_LIFE)


def arm_token_efficiency(trials: Sequence[TrialObservation]) -> float | None:
    """Mean per-trial token efficiency; ``None`` unless every trial has token counts."""
    scores = [token_efficiency_score(uncached_tokens(trial.usage)) for trial in trials]
    if not scores or any(score is None for score in scores):
        return None
    return _round(_mean([score for score in scores if score is not None]))


def arm_cost(trials: Sequence[TrialObservation], *, successes: int) -> dict[str, Any]:
    """Token and USD cost per passed case, counting every attempt.

    Totals are only reported when every attempt carries the counter, so a
    partial sum is never presented as the arm's cost. USD comes only from
    costs reported by Harbor or the agent trajectory; nothing is priced here.
    """
    token_counts = [uncached_tokens(trial.usage) for trial in trials]
    total_tokens = (
        round(math.fsum(value for value in token_counts if value is not None))
        if token_counts and all(value is not None for value in token_counts)
        else None
    )
    costs = [finite_number(trial.usage.get("cost_usd"), non_negative=True) for trial in trials]
    total_usd = (
        round(math.fsum(value for value in costs if value is not None), 6)
        if costs and all(value is not None for value in costs)
        else None
    )
    return {
        "tokens_per_success": round(total_tokens / successes, 2) if total_tokens is not None and successes else None,
        "usd_per_success": round(total_usd / successes, 6) if total_usd is not None and successes else None,
        "total_tokens": total_tokens,
        "total_usd": total_usd,
        "successes": successes,
    }


# ---------------------------------------------------------------------------
# Measured always-on context cost
# ---------------------------------------------------------------------------


#: Fewer paired cases than this give a delta with status ``insufficient``: shown, but not a measurement.
CONTEXT_COST_MIN_PAIRED_CASES = 3


@dataclass
class _FirstTurns:
    """One arm's per-case mean first-turn prompt tokens, and the trials left out."""

    by_case: dict[str, float]
    used: int = 0
    hosted_search: int = 0
    missing: int = 0  # usage was read, but it has no first-turn count
    no_usage: int = 0  # no usage was collected for the trial at all


def _case_first_turn_tokens(trials: Sequence[TrialObservation]) -> _FirstTurns:
    by_case: dict[str, list[float]] = {}
    turns = _FirstTurns({})
    for trial in trials:
        if _case_id(trial.case_id) is None:
            continue
        tokens = finite_number(trial.usage.get("first_turn_prompt_tokens"), non_negative=True)
        if tokens is not None:
            turns.used += 1
            by_case.setdefault(trial.case_id, []).append(tokens)
        elif finite_number(trial.usage.get("first_turn_hosted_search"), non_negative=True):
            turns.hosted_search += 1
        elif trial.usage:
            turns.missing += 1
        else:
            turns.no_usage += 1
    turns.by_case = {case_id: math.fsum(values) / len(values) for case_id, values in by_case.items()}
    return turns


def _left_out(arm_name: str, turns: _FirstTurns) -> list[str]:
    parts = []
    if turns.no_usage:
        parts.append(f"no usage was collected for {turns.no_usage} trial(s) of the {arm_name}")
    if turns.missing:
        parts.append(f"{turns.missing} trial(s) of the {arm_name} have no first-turn prompt token count")
    if turns.hosted_search:
        parts.append(
            f"{turns.hosted_search} trial(s) of the {arm_name} ran a hosted web search inside the first model call, "
            "whose results count as that call's input"
        )
    return parts


def context_cost_measured(
    with_arm: ArmObservations | None,
    without_arm: ArmObservations | None,
    *,
    expected_case_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Paired mean first-turn prompt-token delta (with minus without), by case.

    The first LLM turn carries the always-on context (system prompt, skill and
    rule preambles, tool schemas) before task work starts, so the paired delta
    measures what the plugin adds to every request. Every trial with a count
    is used, also one with no score or in an arm that failed elsewhere (a
    judge error does not change a token count). Trials without a count, and
    trials whose first call ran a hosted web search, are left out and the
    result says ``partial``.
    Fewer than :data:`CONTEXT_COST_MIN_PAIRED_CASES` pairs give ``insufficient``.
    """
    result: dict[str, Any] = {
        "method": CONTEXT_COST_METHOD,
        "delta_tokens_mean": None,
        "n_pairs": 0,
        "min_pairs": CONTEXT_COST_MIN_PAIRED_CASES,
        "status": "unavailable",
        "partial": False,
        "excluded": {"hosted_search": 0, "missing_tokens": 0},
        "reason": None,
        "missing_cases": [],
    }
    if with_arm is None or without_arm is None or without_arm.execution_status == "skipped":
        result["reason"] = "No baseline (without) arm was run."
        return result
    with_turns = _case_first_turn_tokens((*with_arm.trials, *with_arm.unscored))
    without_turns = _case_first_turn_tokens((*without_arm.trials, *without_arm.unscored))
    result["excluded"] = {
        "hosted_search": with_turns.hosted_search + without_turns.hosted_search,
        "missing_tokens": with_turns.missing + with_turns.no_usage + without_turns.missing + without_turns.no_usage,
    }
    left_out = [*_left_out("with-plugin arm", with_turns), *_left_out("baseline arm", without_turns)]
    for arm_name, turns in (("with-plugin arm", with_turns), ("baseline arm", without_turns)):
        if not turns.by_case:
            result["reason"] = f"The {arm_name} has no trial with a usable first-turn prompt token count" + (
                f" ({'; '.join(left_out)})." if left_out else "."
            )
            return result
    paired = sorted(set(with_turns.by_case) & set(without_turns.by_case))
    expected = {_case_id(case) for case in expected_case_ids or ()} - {None}
    if len(expected) > MAX_COMPARISON_CASES:
        raise ValueError("Comparison case limit exceeded")
    if expected:
        paired = [case for case in paired if case in expected]
        result["missing_cases"] = sorted(expected - set(paired))
    if not paired:
        result["reason"] = "No case has first-turn prompt tokens in both arms."
        return result
    deltas = [with_turns.by_case[case_id] - without_turns.by_case[case_id] for case_id in paired]
    unpaired = len(set(with_turns.by_case) ^ set(without_turns.by_case))
    incomplete_observations = not with_arm.observations_complete or not without_arm.observations_complete
    partial = bool(
        left_out
        or unpaired
        or result["missing_cases"]
        or not with_arm.succeeded
        or not without_arm.succeeded
        or incomplete_observations
    )
    status = "measured" if len(paired) >= CONTEXT_COST_MIN_PAIRED_CASES else "insufficient"
    reasons: list[str] = []
    if status == "insufficient":
        reasons.append(
            f"Only {len(paired)} case(s) have first-turn prompt tokens in both arms; at least "
            f"{CONTEXT_COST_MIN_PAIRED_CASES} are needed."
        )
    if partial:
        detail = [*left_out]
        if incomplete_observations:
            detail.append("executed-trial observation coverage is incomplete")
        if unpaired:
            detail.append(f"{unpaired} case(s) have a count in one arm only")
        if result["missing_cases"]:
            detail.append(f"{len(result['missing_cases'])} expected case(s) lack paired first-turn counts")
        if not detail:
            failed = [name for name, arm in (("with-plugin", with_arm), ("baseline", without_arm)) if not arm.succeeded]
            detail.append(f"the {' and '.join(failed)} arm did not complete, but every collected trial has its count")
        reasons.append("Partial: " + "; ".join(detail) + ".")
    result.update(
        {
            "delta_tokens_mean": round(math.fsum(deltas) / len(deltas), 2),
            "n_pairs": len(paired),
            "status": status,
            "partial": partial,
            "reason": " ".join(reasons) or None,
        }
    )
    return result


# ---------------------------------------------------------------------------
# Per-case Integration completeness
# ---------------------------------------------------------------------------


def _scored_pass_flags(trials: Sequence[TrialObservation], pass_threshold: float) -> dict[str, list[bool]]:
    flags: dict[str, list[bool]] = {}
    for trial in trials:
        if _case_id(trial.case_id) is None:
            continue
        score = (
            _logical_score(trial.logical_overall)
            if trial.logical_overall is not None and _reward_policy(trial.reward, logical=True) is not None
            else trial_quality_score(trial.reward)
            if trial.logical_overall is None
            else None
        )
        if score is None:
            continue
        flags.setdefault(trial.case_id, []).append(
            attempt_verdict(pass_at_k_score(score), pass_threshold, reward=trial.reward).passed
        )
    return flags


def _required_attempts(flags: Sequence[bool], *, n_attempts: int, stop_on_pass: bool) -> int:
    if stop_on_pass:
        first_pass = next((index for index, passed in enumerate(flags, start=1) if passed), None)
        if first_pass is not None:
            return first_pass
    return n_attempts


def integration_completeness(
    with_arm: ArmObservations | None,
    sum_of_parts_arm: ArmObservations | None,
    *,
    expected_case_ids: Sequence[str] | None,
    n_attempts: int,
    stop_on_pass: bool,
    pass_threshold: float,
    requested: bool = True,
    loose_parts_arm: ArmObservations | None = None,
) -> dict[str, Any]:
    """Check that the Integration arms cover the same cases with enough attempts.

    Coverage counts only scoreable attempts. ``complete`` requires every
    compared case to be present in both arms, no failed arm (including a failed
    sum-of-parts Harbor job), and no case below its required attempt count:
    ``n_attempts``, or the first passing attempt when ``stop_on_pass`` legitimately
    ended a case early. ``complete`` is ``None`` when no sum-of-parts arm was
    ``requested`` (effectiveness-only lift, ``--skip-baseline``): there is
    nothing to compare, so nothing is incomplete. A requested arm without
    observations is listed in ``failed_arms``.

    With a ``loose_parts_arm`` the result also holds ``loose_parts``: the same
    check of the loose-parts arm against the full plugin, which the
    Integration lift (glue) verdict reads. The full-versus-skills keys are
    unchanged by it.
    """
    pair = partial(
        _pair_completeness,
        with_arm,
        expected_case_ids=expected_case_ids,
        n_attempts=n_attempts,
        stop_on_pass=stop_on_pass,
        pass_threshold=pass_threshold,
    )
    if requested:
        result = pair(ARM_SUM_OF_PARTS, sum_of_parts_arm)
    else:
        result = {"complete": None, "missing_cases": [], "failed_arms": [], "attempt_shortfall": []}
    if loose_parts_arm is not None:
        result["loose_parts"] = pair(ARM_LOOSE_PARTS, loose_parts_arm)
    return result


def _pair_completeness(
    with_arm: ArmObservations | None,
    control_name: str,
    control_arm: ArmObservations | None,
    *,
    expected_case_ids: Sequence[str] | None,
    n_attempts: int,
    stop_on_pass: bool,
    pass_threshold: float,
) -> dict[str, Any]:
    """The plugin arm against one control arm: missing cases, failed arms and attempt shortfall."""
    if with_arm is None or control_arm is None:
        missing_arms = [
            arm for arm, observed in ((ARM_WITH, with_arm), (control_name, control_arm)) if observed is None
        ]
        return {"complete": False, "missing_cases": [], "failed_arms": missing_arms, "attempt_shortfall": []}

    failed_arms: list[str] = []
    if not with_arm.succeeded or with_arm.job_failure or not with_arm.observations_complete:
        failed_arms.append(ARM_WITH)
    if not control_arm.succeeded or control_arm.job_failure or not control_arm.observations_complete:
        failed_arms.append(control_name)

    with_flags = _scored_pass_flags(with_arm.trials, pass_threshold)
    control_flags = _scored_pass_flags(control_arm.trials, pass_threshold)
    expected = list(dict.fromkeys(str(case_id) for case_id in (expected_case_ids or []) if str(case_id)))
    compared = expected or sorted(set(with_flags) | set(control_flags))

    missing_cases = [case_id for case_id in compared if not with_flags.get(case_id) or not control_flags.get(case_id)]
    attempt_shortfall: list[dict[str, Any]] = []
    for case_id in compared:
        for arm, flags_by_case in ((ARM_WITH, with_flags), (control_name, control_flags)):
            flags = flags_by_case.get(case_id, [])
            required = _required_attempts(flags, n_attempts=n_attempts, stop_on_pass=stop_on_pass)
            if len(flags) < required:
                attempt_shortfall.append({"case": case_id, "arm": arm, "expected": required, "observed": len(flags)})

    return {
        "complete": bool(compared) and not missing_cases and not failed_arms and not attempt_shortfall,
        "missing_cases": missing_cases,
        "failed_arms": failed_arms,
        "attempt_shortfall": attempt_shortfall,
    }


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_agent_statistics(
    arms: Mapping[str, ArmObservations],
    *,
    expected_case_ids: Sequence[str] | None,
    n_attempts: int,
    stop_on_pass: bool,
    pass_threshold: float,
    sum_of_parts_requested: bool,
    baseline_is_sum_of_parts: bool = False,
    cross_component_case_ids: Collection[str] | None = None,
    load_failures_by_case: LoadFailures | None = None,
    never_activated_arms: Collection[str] = (),
    judge_mixed_cases: Mapping[str, Collection[str]] | None = None,
) -> dict[str, Any]:
    """Assemble every C4 statistics block for one agent.

    ``arms`` is keyed by ``with_skill``, ``without_skill``, ``sum_of_parts``
    and ``loose_parts``; absent keys mean the arm was not run. Only an agent
    with ``loose_parts`` observations gets a ``lift_ladder`` block
    (:func:`lift_ladder`, which drops the cases in ``load_failures_by_case``);
    otherwise the block is ``None`` and every other block is unchanged. A lift interval uses every case
    scored in both of its arms: one failed trial (a judge error or a timeout)
    marks it ``partial`` with ``n_cases`` of ``expected_cases`` pairs instead of
    removing it. Reliability requires successful, complete execution. Cost
    and token blocks also retain failed attempts when every observation is available.
    ``power_planning`` is advisory: it describes the same with-skill/baseline
    pairs as the effectiveness interval. It is ``None`` when that comparison is
    structurally invalid (a staged-parts baseline, a never-activated skill or no
    paired case), but it is kept when the interval is only too imprecise to
    resolve the target lift: the plan is what says how many pairs would.

    ``baseline_is_sum_of_parts`` marks a two-arm integration comparison,
    whose only baseline stages the member skills: its
    interval compares the plugin with its parts, so it is filed under
    ``integration`` and no effectiveness interval exists.

    With ``cross_component_case_ids`` (a plugin run whose staged cases were
    read), the integration interval also carries ``by_case_type``: the same
    lift on cross-component cases and on all other cases
    (:func:`lift_by_case_type`). ``None`` records no split.

    ``never_activated_arms`` names the skill-bearing arms whose positive trials
    never activated the skill. As for the Skill Lift, no interval is computed
    for a comparison that uses one of them, and no lift ladder (it splits the
    lift across every skill-bearing arm): the block is ``None``.
    """
    never_activated = set(never_activated_arms)
    index = _CaseIndex(
        {name: observed for name, observed in arms.items() if name != ARM_SUM_OF_PARTS or sum_of_parts_requested},
        judge_mixed_cases,
    )
    with_arm = arms.get(ARM_WITH)
    without_arm = arms.get(ARM_WITHOUT)
    sop_arm = arms.get(ARM_SUM_OF_PARTS) if sum_of_parts_requested else None
    loose_arm = arms.get(ARM_LOOSE_PARTS)
    ladder = None
    # A legacy two-arm run's only baseline holds the member skills, so it has no no-plugin rung to stand on.
    skill_arms = {ARM_WITH, ARM_SUM_OF_PARTS, ARM_LOOSE_PARTS}
    if loose_arm is not None and not baseline_is_sum_of_parts and not never_activated & skill_arms:
        ladder_arms = {
            ARM_WITHOUT: without_arm,
            ARM_SUM_OF_PARTS: sop_arm,
            ARM_LOOSE_PARTS: loose_arm,
            ARM_WITH: with_arm,
        }
        ladder = lift_ladder(
            {arm: observed for arm, observed in ladder_arms.items() if observed is not None},
            cross_component_case_ids,
            expected_case_ids=expected_case_ids,
            load_failures_by_case=load_failures_by_case,
            judge_mixed_cases=judge_mixed_cases,
            _index=index,
        )

    effectiveness = None
    power = None
    if baseline_is_sum_of_parts:
        members_arm, members_name = without_arm, ARM_WITHOUT
    else:
        members_arm, members_name = sop_arm, ARM_SUM_OF_PARTS
        if ARM_WITH not in never_activated:
            # Advisory only, on the same paired scores as the effectiveness
            # interval. One pass produces both blocks, so they cannot drift onto
            # different pairs; an interval kept only because it is too imprecise
            # still gets a plan, since the plan explains how many pairs would
            # sharpen it.
            effectiveness, power = paired_lift_and_power(
                with_arm,
                without_arm,
                treatment_arm=ARM_WITH,
                control_arm=ARM_WITHOUT,
                expected_case_ids=expected_case_ids,
                load_failures_by_case=load_failures_by_case,
                _index=index,
            )
    integration = None
    if not never_activated & {ARM_WITH, members_name}:
        integration = paired_lift(
            with_arm,
            members_arm,
            treatment_arm=ARM_WITH,
            control_arm=members_name,
            expected_case_ids=expected_case_ids,
            load_failures_by_case=load_failures_by_case,
            _index=index,
        )
    if integration is not None and cross_component_case_ids is not None:
        integration["by_case_type"] = lift_by_case_type(
            with_arm,
            members_arm,
            cross_component_case_ids,
            load_failures_by_case=load_failures_by_case,
            _index=index,
            _arms=(ARM_WITH, members_name),
        )

    reliability: dict[str, Any] = {}
    cost: dict[str, Any] = {}
    token_efficiency: dict[str, Any] = {}
    for name, arm in arms.items():
        if name == ARM_SUM_OF_PARTS and not sum_of_parts_requested:
            continue
        executed = (*arm.trials, *arm.unscored)
        summary = (
            reliability_summary(arm.pass_summary, stop_on_pass=stop_on_pass)
            if arm.succeeded and arm.observations_complete
            else None
        )
        if summary is not None:
            summary["not_applicable_metrics"] = arm_not_applicable_metrics(arm.trials)
            reliability[name] = summary
        successes = int(arm.pass_summary.get("passed_cases") or 0) if arm.pass_summary else 0
        if arm.succeeded or executed:
            cost[name] = arm_cost(executed if arm.observations_complete else (), successes=successes)
            cost[name]["observations_complete"] = arm.observations_complete
            token_efficiency[name] = arm_token_efficiency(executed) if arm.observations_complete else None

    completeness = integration_completeness(
        with_arm,
        sop_arm,
        expected_case_ids=expected_case_ids,
        n_attempts=n_attempts,
        stop_on_pass=stop_on_pass,
        pass_threshold=pass_threshold,
        requested=sum_of_parts_requested,
        loose_parts_arm=loose_arm,
    )
    if loose_arm is not None:
        all_pairs = {
            name: _pair_completeness(
                with_arm,
                name,
                observed,
                expected_case_ids=expected_case_ids,
                n_attempts=n_attempts,
                stop_on_pass=stop_on_pass,
                pass_threshold=pass_threshold,
            )
            for name, observed in (
                (ARM_WITHOUT, without_arm),
                (ARM_SUM_OF_PARTS, sop_arm),
                (ARM_LOOSE_PARTS, loose_arm),
            )
        }
        completeness["all_arms"] = {
            "complete": all(pair["complete"] for pair in all_pairs.values()),
            "comparisons": all_pairs,
        }
    return {
        "lift_uncertainty": {"effectiveness": effectiveness, "integration": integration},
        "power_planning": power,
        "reliability": reliability,
        "cost": cost,
        "token_efficiency": token_efficiency,
        "context_cost_measured": context_cost_measured(with_arm, without_arm, expected_case_ids=expected_case_ids),
        "lift_ladder": ladder,
        "integration_completeness": completeness,
        "comparison_eligibility": {
            "effectiveness": {"score_policy_mismatches": list(index.conflicts.get((ARM_WITH, ARM_WITHOUT), ()))},
            "integration": {"score_policy_mismatches": list(index.conflicts.get((ARM_WITH, members_name), ()))},
        },
    }


def integration_claim(
    ladder: Mapping[str, Any] | None,
    content: Mapping[str, Any] | None,
    completeness: Mapping[str, Any] | None,
    *,
    agent: str,
    full_arm_load: str,
) -> dict[str, Any]:
    """Eligibility and advisory integration claim, never an evaluation gate.

    As in the source contract, an interval beginning at +.05 is real and one
    ending at -.05 is negative; cosmetic requires strict containment.
    """
    label = "Integration lift" if full_arm_load == "native" else "Wrapper effect (full wrapper arm minus loose parts)"
    result = {"eligible": False, "label": label, "verdict": None, "point_verdict": None, "reason": None}
    if agent != "claude-code" or full_arm_load != "native":
        result["reason"] = "Only native Claude Code measures plugin integration; wrapper/other loading is not measured."
        return result
    result["verdict"] = "inconclusive"
    ladder = ladder if isinstance(ladder, Mapping) else {}
    content = content if isinstance(content, Mapping) else {}
    completeness = completeness if isinstance(completeness, Mapping) else {}
    glue = ladder.get("glue")
    glue = glue if isinstance(glue, Mapping) else {}
    value = finite_number(glue.get("lift"))
    if value is not None:
        result["point_verdict"] = (
            "real_integration" if value >= 0.05 else "negative_integration" if value <= -0.05 else "cosmetic_bundling"
        )
    reason = None
    if (
        content.get("equal_across_arms") is not True
        or content.get("mismatches")
        or content.get("capability_differences")
    ):
        reason = "Capability equality is false or unverified."
    elif (
        content.get("content_basis") != "emitted Harbor tasks"
        or type(content.get("tasks_hashed")) is not int
        or content["tasks_hashed"] < 1
    ):
        reason = "Capability parity was not measured on emitted tasks."
    elif ladder.get("partial") is not False or glue.get("partial") is not False:
        reason = "The shared comparison is partial."
    elif not all(
        isinstance(item, Mapping) and item.get("complete") is True
        for item in (completeness, completeness.get("loose_parts"), completeness.get("all_arms"))
    ):
        reason = "Expected cases or attempts are incomplete."
    elif (
        type(glue.get("n")) is not int
        or not LIFT_CI_MIN_PAIRED_CASES <= glue["n"] <= MAX_COMPARISON_CASES
        or glue.get("precision") not in {PRECISION_ADEQUATE, PRECISION_LOW}
    ):
        reason = "Too few paired cross-component cases or unusable precision."
    low, high = finite_number(glue.get("ci_low")), finite_number(glue.get("ci_high"))
    if reason is None and (
        value is None or low is None or high is None or not -1 <= value <= 1 or not -1 <= low <= high <= 1
    ):
        reason = "No finite paired interval is available."
    if reason is None:
        if low >= 0.05:
            result["verdict"] = "real_integration"
        elif high <= -0.05:
            result["verdict"] = "negative_integration"
        elif low > -0.05 and high < 0.05:
            result["verdict"] = "cosmetic_bundling"
        else:
            reason = "The paired interval crosses an integration band edge."
    result["eligible"] = reason is None
    result["reason"] = reason
    return result
