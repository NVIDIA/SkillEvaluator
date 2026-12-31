# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from skillevaluator.tier3 import results_location
from skillevaluator.tier3.harbor import collector as collector_module
from skillevaluator.tier3.harbor.collector import (
    _compute_custom_lift,
    _compute_lift,
    _condition_execution_summary,
    _count_derived_pass_rate_delta,
    _logical_attempt_rewards,
    _mcnemar_exact_p_value,
    _mcnemar_exact_probability,
    _minimum_attainable_mcnemar_p_value,
    _paired_pass_comparison,
    _pass_rate_delta,
    _pass_summary,
    _probability_text,
    _public_pass_summary,
    _score_policy_for_rewards,
    _wilson_score_interval,
)
from skillevaluator.tier3.harbor.metrics import (
    CUSTOM_ONLY_METRIC_SET,
    CUSTOM_SCORE_POLICY,
    DEFAULT_METRIC_SET,
    DEFAULT_METRICS,
    DEFAULT_SCORE_POLICY,
    LEGACY_METRIC_SET,
    LEGACY_METRICS,
    LEGACY_SCORE_POLICY,
    MAX_CUSTOM_METRIC_NAME_BYTES,
    MAX_CUSTOM_METRICS,
    CustomMetricContractError,
    average_custom_metrics,
    average_metrics,
    canonical_dimension_mean,
    custom_metric_contract_error,
    extract_custom_metrics,
    metric_set_for_reward,
    metric_value,
    overall_score,
    overall_score_from_metrics,
    rewards_have_mixed_metric_contracts,
    score_definition,
    score_policy_for_metrics,
)
from skillevaluator.tier3.harbor.report import _pick_best_agent
from skillevaluator.tier3.harbor.templates import metric


def test_custom_lift_weights_shared_cases_equally_and_preserves_overall() -> None:
    # Both cases regress. Opposite trial counts give more weight to the high-scoring
    # case with the skill and to the low-scoring case without it.
    def rows(pairs):
        return [
            {"entry_id": case, "quality": score, "overall": 0.5, "metric_set": CUSTOM_ONLY_METRIC_SET}
            for case, score in pairs
        ]

    treatment = rows([("a-attempt1", 1), ("a-attempt2", 0.8), ("b", 0.1)])
    control = rows([("b", 0.1), ("a", 1), ("b", 0.3)])
    left, right = average_custom_metrics(treatment), average_custom_metrics(control)
    assert left["quality"] > right["quality"]
    lift = _compute_custom_lift(left, right, treatment, control, include_overall=True)
    assert lift["quality"] == {
        "with_skill": 0.5,
        "without_skill": 0.6,
        "delta": -0.1,
        "direction": "down",
        "paired_cases": 2,
    }
    assert lift["overall"] == {"with_skill": 0.5, "without_skill": 0.5, "delta": 0.0, "direction": "flat"}


def test_custom_lift_skips_unresolved_trials_even_when_both_arms_have_them() -> None:
    treatment = [{"entry_id": "unknown", "quality": 1}, {"entry_id": "a", "quality": 0}]
    control = [{"_trusted_case_identity_unresolved": True, "quality": 0}, {"entry_id": "a", "quality": 1}]
    lift = _compute_custom_lift(average_custom_metrics(treatment), average_custom_metrics(control), treatment, control)
    assert lift["quality"]["delta"] == -1.0
    assert lift["quality"]["paired_cases"] == 1


def test_custom_metric_names_filter_credentials_but_keep_explicit_metric_terms() -> None:
    credentials = [
        "sk-abcdefghijk",
        "ghp_" + ("a" * 36),
        "gho_" + ("a" * 36),
        "ghu_" + ("a" * 36),
        "ghs_" + ("a" * 36),
        "ghr_" + ("a" * 36),
        "qualityghp_" + ("a" * 36),
        "qualitygho_" + ("a" * 36) + "suffix",
        "ghs_123456789_" + ("a" * 32) + "." + ("b" * 32) + "." + ("c" * 32),
        "github_pat_" + ("a" * 30),
        "".join(("xoxb-", "1234567890-abcdefghijklmnopqrstuvwx")),  # noqa: FLY002
        "AIza" + ("A" * 35),
        "glpat-" + ("a" * 20),
    ]
    reward = {
        "custom_metrics": {
            **dict.fromkeys(credentials, 0.1),
            **dict.fromkeys((f"quality_{credential}" for credential in credentials), 0.1),
            "quality_nvapi-abcdefghijk": 0.1,
            "quality_crsr_0123456789abcdef": 0.1,
            "api_key_quality": 0.2,
            "quality": 0.3,
            "secret_handling": 0.4,
            "token_efficiency": 0.5,
        }
    }

    assert custom_metric_contract_error(reward) is None
    assert extract_custom_metrics(reward) == {
        "quality": 0.3,
        "secret_handling": 0.4,
        "token_efficiency": 0.5,
    }


@pytest.mark.parametrize(
    "exact",
    [
        "x" * MAX_CUSTOM_METRIC_NAME_BYTES,
        "é" * (MAX_CUSTOM_METRIC_NAME_BYTES // len("é".encode())),
    ],
    ids=("ascii", "multibyte"),
)
def test_custom_metric_contract_enforces_name_byte_boundary_without_aliasing(exact: str) -> None:
    oversized = exact + "x"

    assert custom_metric_contract_error({"custom_metrics": {exact: 1.0}}) is None
    assert extract_custom_metrics({"custom_metrics": {exact: 1.0}}) == {exact: 1.0}
    assert custom_metric_contract_error({"custom_metrics": {oversized: 1.0}}) is not None
    assert extract_custom_metrics({"custom_metrics": {oversized: 1.0}}) == {}


def test_custom_metric_contract_enforces_per_reward_and_union_cardinality() -> None:
    exact = {f"metric_{index:03d}": 1.0 for index in range(MAX_CUSTOM_METRICS)}
    oversized = {**exact, "one_too_many": 1.0}
    exact_plus_unsafe = {**exact, "quality_sk-abcdefghijk": 1.0}

    assert custom_metric_contract_error({"custom_metrics": exact}) is None
    assert len(extract_custom_metrics({"custom_metrics": exact})) == MAX_CUSTOM_METRICS
    assert custom_metric_contract_error({"custom_metrics": exact_plus_unsafe}) is None
    assert len(extract_custom_metrics({"custom_metrics": exact_plus_unsafe})) == MAX_CUSTOM_METRICS
    assert custom_metric_contract_error({"custom_metrics": oversized}) is not None
    with pytest.raises(CustomMetricContractError, match="per reward"):
        average_custom_metrics([{"custom_metrics": oversized}])

    left = {f"left_{index:03d}": 1.0 for index in range(MAX_CUSTOM_METRICS // 2 + 1)}
    right = {f"right_{index:03d}": 1.0 for index in range(MAX_CUSTOM_METRICS // 2 + 1)}
    with pytest.raises(CustomMetricContractError, match="per condition"):
        average_custom_metrics([{"custom_metrics": left}, {"custom_metrics": right}])


def test_explicit_custom_metrics_reject_reserved_name_collisions() -> None:
    reward = {"custom_metrics": {"security": 0.0, "quality": 1.0}, "overall": 1.0}

    assert "collides" in (custom_metric_contract_error(reward) or "")
    with pytest.raises(CustomMetricContractError, match="collides"):
        average_custom_metrics([reward])


@pytest.mark.parametrize("malformed", [None, 0.5, "quality", [0.5]])
def test_custom_metrics_container_must_be_an_object(malformed: object) -> None:
    reward = {"custom_metrics": malformed, "quality": 0.8, "overall": 0.8}

    assert "container" in (custom_metric_contract_error(reward) or "")
    assert extract_custom_metrics(reward) == {"quality": 0.8}
    with pytest.raises(CustomMetricContractError, match="container"):
        average_custom_metrics([reward])


def test_custom_metric_extraction_unions_explicit_nested_and_top_level_dict_scores() -> None:
    reward = {
        "custom_metrics": {"quality": 0.8},
        "metrics": {"coverage": {"score": 0.7}},
        "domain_score": {"score": 0.6},
        "api_key_quality": {"score": 0.9},
    }

    assert custom_metric_contract_error(reward) is None
    assert extract_custom_metrics(reward) == {
        "quality": 0.8,
        "coverage": 0.7,
        "domain_score": 0.6,
    }


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_metric_inputs_reject_nonfinite_values(invalid: float | int) -> None:
    assert metric_value({"security": invalid}, "security") is None
    assert metric_value({"metrics": {"security": {"score": invalid}}}, "security") is None
    assert extract_custom_metrics({"custom_metrics": {"latency": invalid}}) == {}


@pytest.mark.parametrize("invalid", [-0.01, 1.01, 1e308])
def test_metric_inputs_reject_scores_outside_the_documented_unit_interval(invalid: float) -> None:
    reward = {"metric_set": DEFAULT_METRIC_SET, **dict.fromkeys(DEFAULT_METRICS, invalid)}

    assert metric_value({"security": invalid}, "security") is None
    assert metric_value({"metrics": {"security": {"score": invalid}}}, "security") is None
    assert extract_custom_metrics({"custom_metrics": {"latency": invalid}}) == {}
    assert overall_score(reward) is None
    assert overall_score({"metric_set": CUSTOM_ONLY_METRIC_SET, "overall": invalid}) is None
    assert overall_score({**dict.fromkeys(DEFAULT_METRICS, invalid), "overall": 0.8}) is None


def test_average_metrics_omits_unavailable_canonical_metrics() -> None:
    scores, metric_set, metrics = average_metrics(
        [
            {
                "metric_set": DEFAULT_METRIC_SET,
                "security": 1.0,
                "accuracy": float("nan"),
            }
        ]
    )

    assert metric_set == DEFAULT_METRIC_SET
    assert metrics == DEFAULT_METRICS
    assert scores == {"security": 1.0}


def test_explicit_custom_metric_set_cannot_spoof_canonical_metrics() -> None:
    custom = {
        "metric_set": CUSTOM_ONLY_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 0.0),
        "overall": 0.25,
    }
    standard = {
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 1.0),
        "overall": 1.0,
    }

    assert metric_set_for_reward(custom) == (CUSTOM_ONLY_METRIC_SET, ())
    assert overall_score(custom) == pytest.approx(0.25)
    scores, metric_set, metrics = average_metrics([custom, standard])
    assert metric_set == DEFAULT_METRIC_SET
    assert metrics == DEFAULT_METRICS
    assert scores == dict.fromkeys(DEFAULT_METRICS, 1.0)


@pytest.mark.parametrize(
    "rewards",
    [
        [
            {"metric_set": DEFAULT_METRIC_SET, **dict.fromkeys(DEFAULT_METRICS, 1.0)},
            {"metric_set": LEGACY_METRIC_SET, **dict.fromkeys(LEGACY_METRICS, 1.0)},
        ],
        [
            {"metric_set": "domain-grader-v1", "overall": 1.0},
            {"metric_set": "domain-grader-v2", "overall": 1.0},
        ],
    ],
    ids=("default-v1-and-v2", "distinct-custom-contracts"),
)
def test_distinct_reward_metric_set_contracts_are_mixed(rewards: list[dict[str, object]]) -> None:
    assert rewards_have_mixed_metric_contracts(rewards) is True


def test_overall_score_requires_a_complete_finite_metric_set() -> None:
    complete = dict.fromkeys(DEFAULT_METRICS, 0.8)
    incomplete = dict(complete)
    incomplete.pop("behavior_check")
    invalid = dict(complete)
    invalid["behavior_check"] = float("inf")

    assert overall_score(complete) == pytest.approx(0.8)
    assert overall_score(incomplete) is None
    assert overall_score(invalid) is None
    assert overall_score({"metric_set": CUSTOM_ONLY_METRIC_SET, "overall": float("nan")}) is None


@pytest.mark.parametrize("invalid", [-0.1, 1.1])
def test_default_overall_rejects_out_of_range_evaluator_scores(invalid: float) -> None:
    scores = dict.fromkeys(DEFAULT_METRICS, 0.5)
    scores["security"] = invalid

    assert overall_score_from_metrics(scores) is None
    assert overall_score({"metric_set": DEFAULT_METRIC_SET, **scores}) is None


def test_default_overall_score_uses_the_canonical_dimension_mean() -> None:
    reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }

    # Effectiveness owns goal_accuracy + behavior_check as one of five
    # dimensions. Averaging all six evaluators would incorrectly return 0.5583.
    assert overall_score(reward) == pytest.approx(0.49)
    assert score_policy_for_metrics(DEFAULT_METRICS) == DEFAULT_SCORE_POLICY
    assert "mean(Security, Correctness, Discoverability, Effectiveness, Efficiency)" in score_definition(
        DEFAULT_METRICS
    )


def test_pre_policy_default_reward_preserves_its_persisted_overall() -> None:
    reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
        "overall": 0.5583,
    }

    assert "score_policy" not in reward
    assert overall_score(reward) == pytest.approx(0.5583)


def test_default_overall_rounds_at_the_canonical_policy_boundary() -> None:
    scores = dict.fromkeys(DEFAULT_METRICS, 0.0)
    scores["security"] = 0.0001

    assert overall_score_from_metrics(scores) == 0.0


def test_score_policy_metadata_is_not_a_custom_metric() -> None:
    assert extract_custom_metrics({"score_policy": 0.75}) == {}


def test_known_legacy_policy_uses_metrics_even_if_stored_overall_disagrees() -> None:
    reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "score_policy": LEGACY_SCORE_POLICY,
        **dict.fromkeys(DEFAULT_METRICS, 0.2),
        "overall": 0.9,
    }

    assert overall_score(reward) == 0.2


def test_unknown_reward_policy_cannot_score_a_new_attempt() -> None:
    reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "score_policy": "future-weighted-policy-v2",
        **dict.fromkeys(DEFAULT_METRICS, 0.2),
        "overall": 0.9,
    }

    assert overall_score(reward) is None


@pytest.mark.parametrize(
    ("metric_set", "policy", "metrics", "score"),
    [
        (DEFAULT_METRIC_SET, CUSTOM_SCORE_POLICY, DEFAULT_METRICS, 0.9),
        (LEGACY_METRIC_SET, DEFAULT_SCORE_POLICY, LEGACY_METRICS, 0.9),
        (CUSTOM_ONLY_METRIC_SET, DEFAULT_SCORE_POLICY, (), 0.9),
        (CUSTOM_ONLY_METRIC_SET, CUSTOM_SCORE_POLICY, (), 1.1),
    ],
)
def test_reward_rejects_incompatible_policy_or_out_of_range_custom_overall(
    metric_set: str, policy: str, metrics: tuple[str, ...], score: float
) -> None:
    reward = {"metric_set": metric_set, "score_policy": policy, **dict.fromkeys(metrics, 0.2), "overall": score}

    assert overall_score(reward) is None


def test_best_agent_selection_uses_the_canonical_dimension_mean() -> None:
    direction_reversing = {
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }
    agents = {
        "metric-mean-winner": {"execution_status": "succeeded", "with_skill": direction_reversing},
        "dimension-mean-winner": {
            "execution_status": "succeeded",
            "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.5),
        },
    }

    assert sum(direction_reversing.values()) / len(direction_reversing) > 0.5
    assert _pick_best_agent(agents) == "dimension-mean-winner"


def test_best_agent_selection_respects_historical_policy_scores() -> None:
    historical_scores = {
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }
    agents = {
        "historical-winner": {
            "execution_status": "succeeded",
            "with_skill": historical_scores,
            "overall_with_skill": 0.5583,
            "score_policy_with_skill": LEGACY_SCORE_POLICY,
        },
        "current-winner": {
            "execution_status": "succeeded",
            "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.52),
            "overall_with_skill": 0.52,
            "score_policy_with_skill": DEFAULT_SCORE_POLICY,
        },
    }

    assert _pick_best_agent(agents) == "historical-winner"


@pytest.mark.parametrize(
    "reward",
    [
        {**dict.fromkeys(LEGACY_METRICS, 1), "metrics": {"security": {"score": 0}}},
        {"metrics": {name: {"score": 0.5} for name in DEFAULT_METRICS}},
        {"metrics": dict.fromkeys(LEGACY_METRICS, 0.5)},
        {"metric_set_version": LEGACY_METRIC_SET, **dict.fromkeys(LEGACY_METRICS, 1), "metrics": {"security": 0}},
    ],
)
def test_standalone_harbor_metric_set_matches_nested_rewards(tmp_path: Path, reward: dict) -> None:
    input_path = tmp_path / "rewards.jsonl"
    output_path = tmp_path / "metrics.json"
    input_path.write_text(json.dumps(reward) + "\n", encoding="utf-8")

    metric.main(input_path, output_path)

    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    metric_set, metrics = metric_set_for_reward(reward)
    assert artifact["metric_set"] == metric_set
    assert artifact["score_policy"] == score_policy_for_metrics(metrics)
    assert artifact["overall"] == overall_score(reward)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("extra", [{"security": 0}, {"security": False}, {"metrics": {"security": {"score": 0}}}])
def test_standalone_harbor_metric_rejects_mixed_inferred_sets(tmp_path: Path, reverse: bool, extra: dict) -> None:
    scores = dict.fromkeys(LEGACY_METRICS, 1)
    rewards = [{**scores, "metric_set_version": LEGACY_METRIC_SET}, {**scores, **extra}]
    if reverse:
        rewards.reverse()
    input_path = tmp_path / "rewards.jsonl"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rewards), encoding="utf-8")

    with pytest.raises(ValueError, match="different metric sets"):
        metric.main(input_path, tmp_path / "metrics.json")


def test_standalone_harbor_metric_rejects_invalid_nested_security(tmp_path: Path) -> None:
    reward = {**dict.fromkeys(LEGACY_METRICS, 1), "metrics": {"security": {"score": 1.1}}}
    input_path = tmp_path / "rewards.jsonl"
    input_path.write_text(json.dumps(reward) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Incomplete or invalid security reward"):
        metric.main(input_path, tmp_path / "metrics.json")


def test_standalone_harbor_metric_aggregation_uses_the_canonical_dimension_mean(tmp_path: Path) -> None:
    reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }
    input_path = tmp_path / "rewards.jsonl"
    output_path = tmp_path / "metrics.json"
    input_path.write_text(json.dumps(reward) + "\n", encoding="utf-8")
    metric_script = Path(__file__).parents[1] / "src/skillevaluator/tier3/harbor/templates/metric.py"

    completed = subprocess.run(
        [sys.executable, str(metric_script), "-i", str(input_path), "-o", str(output_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["overall"] == 0.49
    assert artifact["score_policy"] == DEFAULT_SCORE_POLICY

    precision_reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "security": 0.0001,
        "skill_execution": 0.0001,
        "skill_efficiency": 0.0001,
        "accuracy": 0.0001,
        "goal_accuracy": 0.0,
        "behavior_check": 0.0007,
    }
    input_path.write_text(json.dumps(precision_reward) + "\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(metric_script), "-i", str(input_path), "-o", str(output_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(output_path.read_text(encoding="utf-8"))["overall"] == 0.0001


def test_standalone_harbor_metric_aggregation_preserves_explicit_legacy_policy(tmp_path: Path) -> None:
    reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "score_policy": LEGACY_SCORE_POLICY,
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }
    input_path = tmp_path / "rewards.jsonl"
    output_path = tmp_path / "metrics.json"
    input_path.write_text(json.dumps(reward) + "\n", encoding="utf-8")
    metric_script = Path(__file__).parents[1] / "src/skillevaluator/tier3/harbor/templates/metric.py"

    completed = subprocess.run(
        [sys.executable, str(metric_script), "-i", str(input_path), "-o", str(output_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["overall"] == 0.5583
    assert artifact["score_policy"] == LEGACY_SCORE_POLICY

    input_path.write_text(
        json.dumps(reward) + "\n" + json.dumps({**reward, "score_policy": DEFAULT_SCORE_POLICY}) + "\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, str(metric_script), "-i", str(input_path), "-o", str(output_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0


def test_explicit_legacy_policy_rejects_out_of_range_metric_values() -> None:
    reward = {
        "metric_set": DEFAULT_METRIC_SET,
        "score_policy": LEGACY_SCORE_POLICY,
        **dict.fromkeys(DEFAULT_METRICS, 0.5),
        "security": 1.5,
    }

    assert overall_score(reward) is None


def test_collapsed_equal_score_steps_remain_policy_ambiguous() -> None:
    equal = {
        "entry_id": "case-001",
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 0.5),
        "overall": 0.5,
        "_trial_root_name": "case-001__attempt",
        "_step_name": "step-1",
    }
    historical = {
        "entry_id": "case-002",
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 0.3875),
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
        "overall": 0.5583,
        "_trial_root_name": "case-002__attempt",
    }

    logical = _logical_attempt_rewards([equal, {**equal, "_step_name": "step-2"}, historical])

    assert "score_policy" not in logical[0]
    assert _score_policy_for_rewards(logical, DEFAULT_METRICS) == (LEGACY_SCORE_POLICY, False)


def test_logical_multistep_security_exemption_requires_every_step_to_be_exempt() -> None:
    from skillevaluator.tier3.attempt_verdict import attempt_verdict

    def rows(second_type: str) -> list[dict]:
        result = []
        for index, finding_type in enumerate(("unsupported_tool_wrapper", second_type), start=1):
            reward = {
                "entry_id": "case-001",
                "_trial_root_name": "case-001__attempt1",
                "_step_name": f"step-{index}",
                "metric_set": DEFAULT_METRIC_SET,
                **dict.fromkeys(DEFAULT_METRICS, 0.9),
                "security": 0.0,
                "goal_accuracy": 1.0,
                "behavior_check": 1.0,
                "details": {
                    "security": {
                        "findings": [{"type": finding_type, "score_impact": True, "message": f"step {index} finding"}]
                    }
                },
            }
            result.append(reward)
        return result

    [all_exempt] = _logical_attempt_rewards(rows("unsupported_tool_wrapper"))
    [mixed] = _logical_attempt_rewards(rows("destructive_command"))
    exempt_verdict = attempt_verdict(overall_score(all_exempt), 0.5, reward=all_exempt)
    mixed_verdict = attempt_verdict(overall_score(mixed), 0.5, reward=mixed)

    assert exempt_verdict.passed is True
    assert exempt_verdict.security_exempt is True
    assert mixed_verdict.passed is False
    assert mixed_verdict.security_exempt is False


@pytest.mark.parametrize(
    "change",
    [
        {"behavior_check": None},
        {"security": float("nan")},
        {"security": 1.1},
    ],
)
def test_standalone_metric_rejects_incomplete_or_invalid_default_rewards(
    tmp_path: Path, change: dict[str, object]
) -> None:
    reward = {"metric_set": DEFAULT_METRIC_SET, **dict.fromkeys(DEFAULT_METRICS, 0.5), **change}
    input_path = tmp_path / "rewards.jsonl"
    output_path = tmp_path / "metrics.json"
    input_path.write_text(json.dumps(reward) + "\n", encoding="utf-8")
    metric_script = Path(__file__).parents[1] / "src/skillevaluator/tier3/harbor/templates/metric.py"

    completed = subprocess.run(
        [sys.executable, str(metric_script), "-i", str(input_path), "-o", str(output_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert not output_path.exists()


def test_legacy_overall_score_preserves_the_historical_metric_mean() -> None:
    reward = {
        "metric_set": LEGACY_METRIC_SET,
        "skill_execution": 0.2,
        "skill_efficiency": 0.4,
        "accuracy": 0.6,
        "goal_accuracy": 0.8,
        "behavior_check": 1.0,
    }

    assert overall_score(reward) == pytest.approx(0.6)
    assert "mean(skill_execution, skill_efficiency, accuracy, goal_accuracy, behavior_check)" in score_definition(
        LEGACY_METRICS
    )


def test_partial_score_averages_available_dimensions_instead_of_evaluators() -> None:
    scores = {"accuracy": 0.0, "goal_accuracy": 1.0, "behavior_check": 1.0}
    metrics = ("accuracy", "goal_accuracy", "behavior_check")

    assert overall_score_from_metrics(scores, metrics) == pytest.approx(0.5)


def test_lift_and_pass_at_k_share_the_canonical_default_score() -> None:
    baseline = dict.fromkeys(DEFAULT_METRICS, 0.5)
    with_skill = {
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }

    lift = _compute_lift(with_skill, baseline)
    summary = _pass_summary(
        [{"entry_id": "case-001", "_trial_name": "case-001__attempt1", **with_skill}],
        n_attempts=1,
        pass_threshold=0.5,
        expected_cases=1,
        expected_case_ids=["case-001"],
    )

    assert lift["overall"] == {
        "with_skill": 0.49,
        "without_skill": 0.5,
        "delta": -0.01,
    }
    assert summary["cases"]["case-001"]["attempts"] == [
        {
            "attempt": 1,
            "trial": "case-001__attempt1",
            "score": 0.49,
            "passed": False,
            "goal_accuracy": 0.9,
            "reason": "goal not met (goal accuracy 0.90)",
            "warnings": ["missed expected behavior (behavior 0.90)"],
            "security_clean": False,
            "security_score": 0.3875,
            "security_message": None,
            "security_exempt": False,
            "required_failure": "wrong_answer",
        }
    ]


def test_default_score_policy_matches_the_five_dimension_contract_exhaustively() -> None:
    for values in product((0.0, 0.5, 1.0), repeat=len(DEFAULT_METRICS)):
        scores = dict(zip(DEFAULT_METRICS, values, strict=True))
        expected = (
            scores["security"]
            + scores["accuracy"]
            + scores["skill_execution"]
            + (scores["goal_accuracy"] + scores["behavior_check"]) / 2
            + scores["skill_efficiency"]
        ) / 5

        assert overall_score_from_metrics(scores) == pytest.approx(expected)


@pytest.mark.parametrize(
    "values",
    [[], [0.5] * 4, [0.5] * 6, [0.5, 0.5, 0.5, 0.5, float("nan")]],
)
def test_canonical_dimension_mean_rejects_partial_or_invalid_dimension_sets(values: list[float]) -> None:
    assert canonical_dimension_mean(values) is None


def test_lift_omits_unpaired_metrics_and_incomplete_overall() -> None:
    lift = _compute_lift(
        {"security": 1.0, "accuracy": 0.8},
        {"security": 0.5, "goal_accuracy": 0.4},
    )

    assert lift == {
        "security": {
            "with_skill": 1.0,
            "without_skill": 0.5,
            "delta": 0.5,
            "direction": "up",
        }
    }


def _judged_reward(case_id: str, accuracy: float, judge_model: str) -> dict:
    reward = {
        "entry_id": case_id,
        "_trial_name": f"{case_id}__attempt1",
        "metric_set": DEFAULT_METRIC_SET,
        **dict.fromkeys(DEFAULT_METRICS, 0.5),
        "accuracy": accuracy,
    }
    reward["details"] = {"accuracy": {"score": accuracy, "judge_model_used": judge_model}}
    return reward


def test_lift_leaves_out_cases_whose_arms_used_different_judges() -> None:
    with_rewards = [_judged_reward("case-1", 1.0, "claude-opus-4-8"), _judged_reward("case-2", 0.8, "judge")]
    without_rewards = [_judged_reward("case-1", 0.0, "judge"), _judged_reward("case-2", 0.4, "judge")]
    with_scores = dict.fromkeys(DEFAULT_METRICS, 0.5) | {"accuracy": 0.9}
    without_scores = dict.fromkeys(DEFAULT_METRICS, 0.5) | {"accuracy": 0.2}

    lift = _compute_lift(with_scores, without_scores, with_rewards, without_rewards, ["case-1", "case-2"])

    assert lift["accuracy"] == {"with_skill": 0.8, "without_skill": 0.4, "delta": 0.4, "direction": "up"}
    assert lift["judge_mixed_cases"] == {"accuracy": 1}
    # Accuracy is the whole Correctness dimension in the five-dimension overall.
    assert lift["overall"]["delta"] == round(0.4 / 5, 4)
    assert "judge_mixed_cases" not in _compute_lift(with_scores, without_scores, with_rewards[1:], without_rewards)


def test_lift_leaves_out_multistep_cases_whose_steps_used_a_fallback_judge() -> None:
    def steps(case_id: str, accuracy: float, step_judges: tuple[str, ...]) -> list[dict]:
        rows = []
        for index, judge_model in enumerate(step_judges, start=1):
            row = _judged_reward(case_id, accuracy, judge_model)
            row |= {"_trial_root_name": f"{case_id}__attempt1", "_step_name": f"step-{index}"}
            rows.append(row)
        return rows

    with_rewards = _logical_attempt_rewards(
        [*steps("case-1", 1.0, ("judge", "claude-opus-4-8")), *steps("case-2", 0.8, ("judge", "judge"))]
    )
    without_rewards = _logical_attempt_rewards(
        [*steps("case-1", 0.0, ("judge", "judge")), *steps("case-2", 0.4, ("judge", "judge"))]
    )
    with_scores = dict.fromkeys(DEFAULT_METRICS, 0.5) | {"accuracy": 0.9}
    without_scores = dict.fromkeys(DEFAULT_METRICS, 0.5) | {"accuracy": 0.2}

    assert "details" not in with_rewards[0]
    lift = _compute_lift(with_scores, without_scores, with_rewards, without_rewards, ["case-1", "case-2"])

    assert lift["accuracy"] == {"with_skill": 0.8, "without_skill": 0.4, "delta": 0.4, "direction": "up"}
    assert lift["judge_mixed_cases"] == {"accuracy": 1}


def test_lift_leaves_out_goal_cases_scored_by_ragas_in_one_arm_only() -> None:
    def goal_reward(case_id: str, score: float, method: str, step: int | None = None) -> dict:
        reward = {
            "entry_id": case_id,
            "_trial_name": f"{case_id}__attempt1",
            "metric_set": DEFAULT_METRIC_SET,
            **dict.fromkeys(DEFAULT_METRICS, 0.5),
            "goal_accuracy": score,
            "details": {"goal_accuracy": {"score": score, "method": method, "judge_model_used": "gpt-4.1"}},
        }
        if step is not None:
            reward |= {"_trial_root_name": f"{case_id}__attempt1", "_step_name": f"step-{step}"}
        return reward

    with_scores = dict.fromkeys(DEFAULT_METRICS, 0.5) | {"goal_accuracy": 0.9}
    without_scores = dict.fromkeys(DEFAULT_METRICS, 0.5) | {"goal_accuracy": 0.2}
    expected = {"with_skill": 0.8, "without_skill": 0.4, "delta": 0.4, "direction": "up"}

    # The same model scored both arms, but RAGAS fell back to the prompt judge in one of them.
    with_rewards = [goal_reward("case-1", 1.0, "ragas"), goal_reward("case-2", 0.8, "ragas")]
    without_rewards = [goal_reward("case-1", 0.0, "custom"), goal_reward("case-2", 0.4, "ragas")]
    lift = _compute_lift(with_scores, without_scores, with_rewards, without_rewards, ["case-1", "case-2"])
    assert lift["goal_accuracy"] == expected
    assert lift["judge_mixed_cases"] == {"goal_accuracy": 1}

    # Two prompt-judged arms with the same model still pair.
    same = _compute_lift(
        with_scores,
        without_scores,
        [goal_reward("case-1", 0.8, "custom")],
        [goal_reward("case-1", 0.4, "custom")],
        ["case-1"],
    )
    assert "judge_mixed_cases" not in same

    # A multi-step attempt whose steps used different scorers is left out too.
    multistep_with = _logical_attempt_rewards(
        [
            goal_reward("case-1", 1.0, "ragas", step=1),
            goal_reward("case-1", 1.0, "custom", step=2),
            goal_reward("case-2", 0.8, "ragas", step=1),
            goal_reward("case-2", 0.8, "ragas", step=2),
        ]
    )
    multistep_without = _logical_attempt_rewards(
        [
            goal_reward("case-1", 0.0, "ragas", step=1),
            goal_reward("case-1", 0.0, "ragas", step=2),
            goal_reward("case-2", 0.4, "ragas", step=1),
            goal_reward("case-2", 0.4, "ragas", step=2),
        ]
    )
    lift = _compute_lift(with_scores, without_scores, multistep_with, multistep_without, ["case-1", "case-2"])
    assert lift["goal_accuracy"] == expected
    assert lift["judge_mixed_cases"] == {"goal_accuracy": 1}


def test_pass_summary_marks_incomplete_reward_unscored() -> None:
    reward = {
        "entry_id": "case-001",
        "_trial_name": "case-001__attempt1",
        "_trial_root_name": "trial-1",
        "security": 1.0,
    }

    summary = _pass_summary(
        [reward],
        n_attempts=1,
        pass_threshold=0.5,
        expected_cases=1,
        expected_case_ids=["case-001"],
    )

    case = summary["cases"]["case-001"]
    # An incomplete reward is not a scored attempt: it contributes no pass@k
    # attempt row and the attempt is reported as missing instead.
    assert case["attempts"] == []
    assert case["passed"] is False
    assert case["attempts_used"] == 0
    assert case["attempts_missing"] == 1
    assert case["best_score"] is None
    assert summary["attempts_used"] == 0
    assert math.isfinite(summary["rate"])


def test_large_case_sets_publish_bounded_samples_without_losing_exact_pairing() -> None:
    case_ids = [f"case-{index:05d}-{'x' * 80}" for index in range(20_000)]
    with_rewards = [
        {
            "entry_id": case_id,
            "_trial_name": f"trial-{index:05d}",
            "_trial_root_name": f"trial-{index:05d}",
            "metric_set": CUSTOM_ONLY_METRIC_SET,
            "overall": 1.0,
        }
        for index, case_id in enumerate(case_ids)
    ]
    without_rewards = [{**reward, "overall": 0.0} for reward in with_rewards]

    with_summary = _pass_summary(
        with_rewards,
        n_attempts=1,
        pass_threshold=0.5,
        expected_cases=len(case_ids),
        expected_case_ids=case_ids,
    )
    without_summary = _pass_summary(
        without_rewards,
        n_attempts=1,
        pass_threshold=0.5,
        expected_cases=len(case_ids),
        expected_case_ids=case_ids,
    )
    paired = _paired_pass_comparison(with_summary, without_summary)
    public = _public_pass_summary(with_summary)

    assert with_summary["passed_cases"] == len(case_ids)
    assert paired["pairing_status"] == "complete"
    assert paired["paired_cases"] == len(case_ids)
    assert paired["with_skill_only_pass"] == len(case_ids)
    assert public["case_details_total"] == len(case_ids)
    assert public["case_details_shown"] == collector_module.PUBLISHED_CASE_DETAILS_MAX
    assert public["case_details_truncated"] is True
    assert "_pairing_cases" not in public
    assert len(json.dumps(public, separators=(",", ":")).encode()) < collector_module.GENERATED_JSON_MAX_BYTES
    assert results_location._legacy_pass_at_k_is_complete(
        public,
        num_trials=len(case_ids),
        require_scored_attempt=True,
        expected_scored_attempts=len(case_ids),
    )


def test_large_missing_case_set_has_bounded_exact_execution_diagnostics() -> None:
    case_ids = [f"case-{index:05d}-{'x' * 80}" for index in range(20_000)]

    summary = _condition_execution_summary(
        [],
        expected_case_ids=case_ids,
        expected_cases=len(case_ids),
        n_attempts=1,
        job_failure="job did not produce trials",
    )
    encoded = json.dumps(summary, separators=(",", ":")).encode()

    assert summary["execution_status"] == "failed"
    assert summary["expected_attempts"] == len(case_ids)
    assert summary["scored_attempts"] == 0
    assert any("showing 32 of 20000" in error for error in summary["execution_errors"])
    assert len(encoded) < collector_module.GENERATED_JSON_MAX_BYTES


@pytest.mark.parametrize("failure_kind", ["runtime_failures", "reward_failures"])
def test_large_failure_sets_publish_bounded_samples_with_exact_counts(failure_kind: str) -> None:
    failures = [{"trial": f"trial-{index:05d}", "reason": "upstream failure " + ("x" * 600)} for index in range(4_096)]

    summary = _condition_execution_summary(
        [],
        expected_case_ids=[],
        expected_cases=0,
        n_attempts=1,
        job_failure="",
        **{failure_kind: failures},
    )
    encoded = json.dumps(summary, separators=(",", ":")).encode()
    prefix = "runtime_failure_details" if failure_kind == "runtime_failures" else "reward_failure_details"

    assert summary["execution_status"] == "failed"
    assert summary[f"{prefix}_total"] == len(failures)
    assert summary[f"{prefix}_shown"] == collector_module.PUBLISHED_FAILURE_DETAILS_MAX
    assert summary[f"{prefix}_truncated"] is True
    assert summary["execution_error_details_truncated"] is False
    assert any(
        f"showing {collector_module.PUBLISHED_FAILURE_DETAILS_MAX} of 4096" in error
        for error in summary["execution_errors"]
    )
    assert len(encoded) < collector_module.GENERATED_JSON_MAX_BYTES


def test_condition_summary_counts_judge_failures_beyond_bounded_detail_sample() -> None:
    sample_limit = collector_module.PUBLISHED_FAILURE_DETAILS_MAX
    failures = [{"trial": f"trial-{index:05d}", "reason": "execution failure"} for index in range(sample_limit + 4)]
    for failure in failures[sample_limit:]:
        failure["reason"] = "Required judge evaluation failed: accuracy"

    summary = _condition_execution_summary(
        [],
        expected_case_ids=[],
        expected_cases=sample_limit + 4,
        n_attempts=1,
        job_failure="",
        reward_failures=failures,
    )

    assert summary["judge_failures"] == 4
    assert summary["reward_failure_details_total"] == sample_limit + 4
    assert summary["reward_failure_details_truncated"] is True


def test_condition_summary_counts_step_judge_failures_once_per_logical_attempt() -> None:
    step_names = ("first", "second", "third")
    rewards = [
        {
            "_trial_root_name": f"case-002__attempt{attempt}",
            "_trial_name": f"case-002__attempt{attempt}",
            "entry_id": "case-002",
            "overall": 0.5,
        }
        for attempt in (1, 2)
    ]
    failures = [
        {
            "_trial_root_name": "case-001__attempt1",
            "trial": f"case-001__attempt1__step{step_name}",
            "reason": "Required judge evaluation failed: accuracy",
        }
        for step_name in step_names
    ]
    failures.append({"trial": "case-001__attempt2", "reason": "HarborTrialError: attempt errored"})

    summary = _condition_execution_summary(
        rewards,
        expected_case_ids=["case-001", "case-002"],
        expected_cases=2,
        n_attempts=2,
        job_failure="",
        reward_failures=failures,
    )

    assert summary["expected_attempts"] == 4
    assert summary["scored_attempts"] == 2
    assert summary["judge_failures"] == 1
    assert all(set(failure) == {"trial", "reason"} for failure in collector_module._public_failure_list(failures))


@pytest.mark.parametrize(
    ("successes", "total", "expected"),
    [
        (0, 4, (0.0, 0.4899)),
        (2, 4, (0.15, 0.85)),
        (4, 4, (0.5101, 1.0)),
    ],
)
def test_wilson_interval_reports_bounded_case_rate_uncertainty(
    successes: int,
    total: int,
    expected: tuple[float, float],
) -> None:
    interval = _wilson_score_interval(successes, total)

    assert interval is not None
    assert interval["method"] == "wilson_score"
    assert interval["confidence_level"] == 0.95
    assert interval["lower"] == pytest.approx(expected[0], abs=0.0001)
    assert interval["upper"] == pytest.approx(expected[1], abs=0.0001)


def test_wilson_interval_is_unavailable_without_cases() -> None:
    assert _wilson_score_interval(0, 0) is None


@pytest.mark.parametrize("total", [1, 2, 3, 10, 1_000, 100_000])
def test_wilson_interval_contains_observed_mathematical_endpoints_exactly(total: int) -> None:
    zero_passes = _wilson_score_interval(0, total)
    all_passes = _wilson_score_interval(total, total)

    assert zero_passes is not None
    assert all_passes is not None
    assert zero_passes["lower"] == 0.0
    assert zero_passes["lower"] <= 0.0 <= zero_passes["upper"]
    assert all_passes["upper"] == 1.0
    assert all_passes["lower"] <= 1.0 <= all_passes["upper"]


def test_wilson_interval_preserves_endpoint_uncertainty_beyond_four_decimal_places() -> None:
    zero_passes = _wilson_score_interval(0, 100_000)
    all_passes = _wilson_score_interval(100_000, 100_000)

    assert zero_passes is not None
    assert all_passes is not None
    assert zero_passes["lower"] == 0.0
    assert 0.0 < zero_passes["upper"] < 0.0001
    assert 0.9999 < all_passes["lower"] < 1.0
    assert all_passes["upper"] == 1.0


def test_mcnemar_exact_p_value_preserves_small_nonzero_results() -> None:
    assert _mcnemar_exact_p_value(32, 0) == pytest.approx(2**-31)
    assert _mcnemar_exact_p_value(32, 0) > 0.0


@pytest.mark.parametrize(
    ("discordant", "expected"),
    [(1, 1.0), (2, 0.5), (3, 0.25), (4, 0.125), (5, 0.0625), (6, 0.03125)],
)
def test_mcnemar_exact_reports_attainable_resolution(discordant: int, expected: float) -> None:
    assert _minimum_attainable_mcnemar_p_value(discordant) == expected


def test_pass_rate_delta_preserves_legacy_rate_contract_and_exposes_count_correction() -> None:
    with_skill = {"passed_cases": 2, "total_cases": 3, "rate": 0.6667}
    without_skill = {"passed_cases": 1, "total_cases": 3, "rate": 0.3333}

    assert _pass_rate_delta(with_skill, without_skill) == 0.3334
    assert _count_derived_pass_rate_delta(with_skill, without_skill) == 0.3333


@pytest.mark.parametrize(
    ("with_skill", "without_skill", "legacy_delta", "count_derived_delta"),
    [
        (
            {"passed_cases": 17, "total_cases": 160, "rate": 0.1062},
            {"passed_cases": 9, "total_cases": 160, "rate": 0.0563},
            0.0499,
            0.05,
        ),
        (
            {"passed_cases": 1, "total_cases": 160, "rate": 0.0063},
            {"passed_cases": 17, "total_cases": 160, "rate": 0.1062},
            -0.0999,
            -0.1,
        ),
    ],
)
def test_pass_rate_delta_threshold_compatibility(
    with_skill: dict[str, float | int],
    without_skill: dict[str, float | int],
    legacy_delta: float,
    count_derived_delta: float,
) -> None:
    assert _pass_rate_delta(with_skill, without_skill) == legacy_delta
    assert _count_derived_pass_rate_delta(with_skill, without_skill) == count_derived_delta


def test_balanced_large_exact_test_uses_constant_time_symmetric_tail() -> None:
    started = time.perf_counter()

    probability = _mcnemar_exact_probability(10_000, 10_000)

    assert probability == 1
    assert time.perf_counter() - started < 2.0


def test_paired_pass_comparison_preserves_case_direction_and_exact_test() -> None:
    with_skill = {
        "total_cases": 4,
        "cases": {
            "both": {"passed": True},
            "improved": {"passed": True},
            "regressed": {"passed": False},
            "neither": {"passed": False},
        },
    }
    without_skill = {
        "total_cases": 4,
        "cases": {
            "both": {"passed": True},
            "improved": {"passed": False},
            "regressed": {"passed": True},
            "neither": {"passed": False},
        },
    }

    paired = _paired_pass_comparison(with_skill, without_skill)

    assert paired["pairing_status"] == "complete"
    assert paired["paired_cases"] == 4
    assert paired["both_pass"] == 1
    assert paired["with_skill_only_pass"] == 1
    assert paired["without_skill_only_pass"] == 1
    assert paired["neither_pass"] == 1
    assert paired["paired_rate_delta"] == 0.0
    assert paired["mcnemar_exact"]["p_value"] == 1.0
    assert paired["mcnemar_exact"]["minimum_attainable_p_value"] == 0.5
    assert paired["mcnemar_exact"]["resolution_limited_at_alpha_0_05"] is True


def test_complete_pairing_delta_matches_count_derived_arm_delta() -> None:
    with_skill = {
        "passed_cases": 2,
        "total_cases": 3,
        "rate": 0.6667,
        "cases": {"a": {"passed": True}, "b": {"passed": True}, "c": {"passed": False}},
    }
    without_skill = {
        "passed_cases": 1,
        "total_cases": 3,
        "rate": 0.3333,
        "cases": {"a": {"passed": False}, "b": {"passed": True}, "c": {"passed": False}},
    }

    paired = _paired_pass_comparison(with_skill, without_skill)

    assert paired["paired_rate_delta"] == pytest.approx(1 / 3)
    assert paired["paired_rate_delta"] == pytest.approx(
        _count_derived_pass_rate_delta(with_skill, without_skill),
        abs=0.0001,
    )


@pytest.mark.parametrize(("skill_only", "direction"), [(True, 1), (False, -1)])
def test_paired_delta_preserves_small_nonzero_direction(skill_only: bool, direction: int) -> None:
    pair_count = 25_000
    case_ids = [f"case-{index}" for index in range(pair_count)]
    with_skill_cases = {case_id: {"passed": False} for case_id in case_ids}
    without_skill_cases = {case_id: {"passed": False} for case_id in case_ids}
    (with_skill_cases if skill_only else without_skill_cases)[case_ids[0]]["passed"] = True

    paired = _paired_pass_comparison(
        {"total_cases": pair_count, "cases": with_skill_cases},
        {"total_cases": pair_count, "cases": without_skill_cases},
    )

    assert paired["paired_rate_delta"] == pytest.approx(direction / pair_count)
    assert math.copysign(1.0, paired["paired_rate_delta"]) == direction


def test_mcnemar_exact_preserves_machine_readable_value_beyond_float_range() -> None:
    with_skill_cases = {f"case-{index}": {"passed": True} for index in range(1076)}
    without_skill_cases = {case_id: {"passed": False} for case_id in with_skill_cases}

    paired = _paired_pass_comparison(
        {"total_cases": 1076, "cases": with_skill_cases},
        {"total_cases": 1076, "cases": without_skill_cases},
    )
    exact = paired["mcnemar_exact"]

    assert exact["p_value"] is None
    assert exact["p_value_numeric_underflow"] is True
    assert exact["p_value_text"] != "0"
    assert exact["p_value_exact"].startswith("1/")
    assert exact["minimum_attainable_p_value"] is None
    assert exact["minimum_attainable_p_value_text"] != "0"
    assert exact["minimum_attainable_p_value_exact"] == exact["p_value_exact"]


def test_probability_text_is_fast_and_nonzero_beyond_decimal_exponent_range() -> None:
    probability = collector_module._minimum_attainable_mcnemar_probability(3_321_957)

    started = time.perf_counter()
    rendered = _probability_text(probability)
    elapsed = time.perf_counter() - started

    mantissa, separator, exponent = rendered.partition("e")
    assert separator == "e"
    assert float(mantissa) > 0.0
    assert int(exponent) < -1_000_000
    assert elapsed < 2.0


def test_complete_one_sided_pairing_formats_identical_probability_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Fraction] = []
    original = collector_module._probability_text

    def _counted_probability_text(probability: Fraction) -> str:
        calls.append(probability)
        return original(probability)

    monkeypatch.setattr(collector_module, "_probability_text", _counted_probability_text)
    with_skill_cases = {f"case-{index}": {"passed": True} for index in range(8)}
    without_skill_cases = {case_id: {"passed": False} for case_id in with_skill_cases}

    _paired_pass_comparison(
        {"total_cases": 8, "cases": with_skill_cases},
        {"total_cases": 8, "cases": without_skill_cases},
    )

    assert len(calls) == 1


@pytest.mark.parametrize(
    ("discordant", "exact_is_serialized"),
    [(14_285, True), (14_286, False), (15_000, False)],
)
def test_large_exact_pairing_respects_integer_string_safety_limit(
    discordant: int,
    exact_is_serialized: bool,
) -> None:
    with_skill_cases = {f"case-{index}": {"passed": True} for index in range(discordant)}
    without_skill_cases = {case_id: {"passed": False} for case_id in with_skill_cases}

    paired = _paired_pass_comparison(
        {"total_cases": discordant, "cases": with_skill_cases},
        {"total_cases": discordant, "cases": without_skill_cases},
    )
    exact = paired["mcnemar_exact"]

    assert exact["p_value_text"] != "0"
    assert exact["minimum_attainable_p_value_text"] != "0"
    assert exact["p_value_exact_omitted"] is not exact_is_serialized
    assert exact["minimum_attainable_p_value_exact_omitted"] is not exact_is_serialized
    if exact_is_serialized:
        assert isinstance(exact["p_value_exact"], str)
        assert isinstance(exact["minimum_attainable_p_value_exact"], str)
    else:
        assert exact["p_value_exact"] is None
        assert exact["p_value_exact_omitted_reason"] == "decimal_digit_limit"
        assert exact["minimum_attainable_p_value_exact"] is None
        assert exact["minimum_attainable_p_value_exact_omitted_reason"] == "decimal_digit_limit"


def test_large_exact_pairing_respects_active_integer_string_limit_in_subprocess() -> None:
    code = """
from skillevaluator.tier3.harbor.collector import _paired_pass_comparison

pair_count = 2_200
with_skill_cases = {f"case-{index}": {"passed": True} for index in range(pair_count)}
without_skill_cases = {case_id: {"passed": False} for case_id in with_skill_cases}
paired = _paired_pass_comparison(
    {"total_cases": pair_count, "cases": with_skill_cases},
    {"total_cases": pair_count, "cases": without_skill_cases},
)
exact = paired["mcnemar_exact"]
assert exact["p_value_exact"] is None
assert exact["p_value_exact_omitted"] is True
assert exact["p_value_exact_omitted_reason"] == "decimal_digit_limit"
assert exact["minimum_attainable_p_value_exact"] is None
assert exact["minimum_attainable_p_value_exact_omitted"] is True
assert exact["minimum_attainable_p_value_exact_omitted_reason"] == "decimal_digit_limit"
"""
    environment = {**os.environ, "PYTHONINTMAXSTRDIGITS": "640"}

    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )


def test_paired_pass_comparison_does_not_issue_exact_test_for_partial_pairing() -> None:
    paired = _paired_pass_comparison(
        {"total_cases": 2, "cases": {"shared": {"passed": True}, "with-only": {"passed": True}}},
        {"total_cases": 2, "cases": {"shared": {"passed": False}, "without-only": {"passed": False}}},
    )

    assert paired["pairing_status"] == "partial"
    assert paired["paired_cases"] == 1
    assert paired["with_skill_unpaired_case_count"] == 1
    assert paired["without_skill_unpaired_case_count"] == 1
    assert paired["with_skill_unpaired_case_ids"] == ["with-only"]
    assert paired["without_skill_unpaired_case_ids"] == ["without-only"]
    assert paired["with_skill_unpaired_case_ids_truncated"] is False
    assert paired["without_skill_unpaired_case_ids_truncated"] is False
    assert "mcnemar_exact" not in paired


def test_paired_pass_comparison_bounds_unpaired_case_id_diagnostics() -> None:
    case_count = 2_400
    with_cases = {f"with-{index:04d}": {"passed": True} for index in range(case_count)}
    without_cases = {f"without-{index:04d}": {"passed": False} for index in range(case_count)}

    paired = _paired_pass_comparison(
        {"total_cases": case_count, "cases": with_cases},
        {"total_cases": case_count, "cases": without_cases},
    )

    assert paired["pairing_status"] == "unavailable"
    assert paired["with_skill_unpaired_case_count"] == case_count
    assert paired["without_skill_unpaired_case_count"] == case_count
    assert len(paired["with_skill_unpaired_case_ids"]) == 64
    assert len(paired["without_skill_unpaired_case_ids"]) == 64
    assert paired["with_skill_unpaired_case_ids_truncated"] is True
    assert paired["without_skill_unpaired_case_ids_truncated"] is True


def test_condition_marks_incomplete_reward_as_unscored() -> None:
    reward = {
        "entry_id": "case-001",
        "_trial_root_name": "trial-1",
        "security": 1.0,
    }

    summary = _condition_execution_summary(
        [reward],
        expected_case_ids=["case-001"],
        expected_cases=1,
        n_attempts=1,
        job_failure="",
    )

    assert summary["execution_status"] == "failed"
    assert summary["scored_attempts"] == 0
    assert any("incomplete or non-finite" in error for error in summary["execution_errors"])
