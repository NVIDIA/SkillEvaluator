# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import json
import math
import re
from html import unescape
from pathlib import Path

import pytest
from report_markup_assertions import text_content

from skillevaluator.evaluation.tier3_report import (
    _attach_harbor_evidence_to_conclusions,
    _attach_harbor_evidence_to_recommendations,
    _attach_harbor_evidence_to_suggestions_v2,
    _build_conclusions,
    _cases,
    _evaluator_cards,
    _metric_evidence,
    _normalize_trials,
    _raw_trial_rewards,
    _replace_with_minimal_payload,
    _ReportBudget,
    agent_eval_result_from_directory,
    build_agent_eval_payload,
    render_agent_eval_html_report,
)
from skillevaluator.models import ValidationResult
from skillevaluator.reporting import HTMLReporter, JSONReporter
from skillevaluator.reporting import html as html_module
from skillevaluator.reporting.base import agent_eval_publication_evidence_complete
from skillevaluator.reporting.html import PackageLoader, _compact_json
from skillevaluator.reporting.summary_copy import SKILL_LIFT_DEFINITION
from skillevaluator.tier3.harbor.collector import _paired_pass_comparison, _wilson_score_interval
from skillevaluator.tier3.harbor.metrics import (
    CUSTOM_SCORE_POLICY,
    DEFAULT_METRICS,
    DEFAULT_SCORE_POLICY,
    LEGACY_METRICS,
    LEGACY_SCORE_POLICY,
    MAX_CUSTOM_METRIC_NAME_BYTES,
    PARTIAL_SCORE_POLICY,
)
from skillevaluator.tier3.harbor.report import _extract_findings
from skillevaluator.tier3.harbor.report_data import build_dataset_snapshot, metrics_for_agents


def _write_summary(
    run_dir: Path,
    *,
    status: str = "succeeded",
    errors: list[str] | None = None,
    score: float = 1.0,
) -> None:
    summary = run_dir / "opencode" / "with-skill" / "summary.json"
    summary.parent.mkdir(parents=True)
    scores = dict.fromkeys(DEFAULT_METRICS, score) if status == "succeeded" else {}
    summary.write_text(
        json.dumps(
            {
                "scores": scores,
                "metrics": list(DEFAULT_METRICS),
                "num_trials": 1 if status == "succeeded" else 0,
                "execution_status": status,
                "execution_errors": errors or [],
                "expected_attempts": 1,
                "scored_attempts": 1 if status == "succeeded" else 0,
            }
        ),
        encoding="utf-8",
    )


def _write_authenticated_pre_status_summary(run_dir: Path, *, score: float = 0.8) -> None:
    summary = run_dir / "opencode" / "with-skill" / "summary.json"
    summary.parent.mkdir(parents=True)
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "harbor": {"n_attempts": {"value": 1, "source": "ACES default"}},
                "task_source": "evals_json",
                "agents": {
                    "opencode": {
                        "agent": "opencode",
                        "model": "test-model",
                        "source": "test default",
                        "occurrence": "1",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    summary.write_text(
        json.dumps(
            {
                "agent": "opencode",
                "model": "test-model",
                "model_source": "test default",
                "scores": {"security": score},
                "custom_scores": {},
                "metric_set": "aces-default-v2",
                "metrics": ["security"],
                "dimensions": {"safety": {"score": score, "sources": {"security": 1.0}}},
                "num_trials": 1,
                "pass_at_k": {
                    "k": 1,
                    "pass_threshold": 0.5,
                    "stop_on_pass": False,
                    "passed_cases": 1,
                    "failed_cases": 0,
                    "total_cases": 1,
                    "rate": 1.0,
                    "attempts_used": 1,
                    "max_attempts_possible": 1,
                    "avg_attempts_used": 1.0,
                    "extra_cases": [],
                    "cases": {
                        "case": {
                            "passed": True,
                            "first_pass_attempt": 1,
                            "attempts_used": 1,
                            "attempts_skipped": 0,
                            "attempts_missing": 0,
                            "best_score": score,
                            "attempts": [
                                {
                                    "attempt": 1,
                                    "trial": "case__attempt1",
                                    "score": score,
                                    "passed": True,
                                }
                            ],
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )


def _render_agent_payload(payload: dict) -> str:
    result = ValidationResult(validator_name="AGENT_EVAL", validator_description="Live evaluation")
    result.metadata["agent_eval"] = payload
    return HTMLReporter(include_timestamp=False).render_all([result])


def _tier3_page(html: str, page: str, next_page: str) -> str:
    return html.split(f'id="tier3-page-{page}"', 1)[1].split(f'id="tier3-page-{next_page}"', 1)[0]


def _embedded_tier3_payload(html: str) -> dict:
    match = re.search(
        r'<script type="application/json" id="tier3-full"(?P<attrs>[^>]*)>(?P<body>.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    body = match.group("body").strip()
    if 'data-encoding="base64"' in match.group("attrs"):
        body = base64.b64decode(body).decode("utf-8")
    return json.loads(body)


def test_normalize_trials_preserves_only_trusted_standard_invocation_evidence() -> None:
    standard, custom_spoof, untrusted = _normalize_trials(
        [
            {
                "entry_id": "standard",
                "metric_set": "skill-evaluator-default-v2",
                "skill_execution": 0.0,
                "skill_invoked": True,
                "routing_passed": False,
                "invocation_evidence_source": "trajectory",
            },
            {
                "entry_id": "custom",
                "metric_set": "custom-only",
                "overall": 1.0,
                "skill_execution": 0.0,
                "skill_invoked": True,
                "routing_passed": False,
                "invocation_evidence_source": "trajectory",
            },
            {
                "entry_id": "untrusted",
                "metric_set": "skill-evaluator-default-v2",
                "skill_execution": 0.0,
                "skill_invoked": 1,
                "routing_passed": 0,
                "invocation_evidence_source": "reward",
            },
        ],
        list(DEFAULT_METRICS),
    )

    assert standard["skill_invoked"] is True
    assert standard["routing_passed"] is False
    assert standard["invocation_evidence_source"] == "trajectory"
    assert "required_check_data" not in standard
    assert "goal_accuracy_for_verdict" not in standard
    assert "skill_execution" not in custom_spoof["scores"]
    for trial in (custom_spoof, untrusted):
        assert "skill_invoked" not in trial
        assert "routing_passed" not in trial
        assert "invocation_evidence_source" not in trial


def test_normalize_trials_uses_configured_attempt_threshold_for_attempt_verdict() -> None:
    [trial] = _normalize_trials(
        [
            {
                "trial_id": "case-1__attempt1",
                "entry_id": "case-1",
                "metric_set": "custom-only",
                "score_policy": CUSTOM_SCORE_POLICY,
                "overall": 0.46,
                "goal_accuracy": 1.0,
                "security": 1.0,
            }
        ],
        [],
        pass_threshold=0.3,
    )

    assert trial["overall"] == 0.46
    assert trial["attempt_verdict"]["passed"] is True


@pytest.mark.parametrize(
    "reason",
    ["goal not met (goal accuracy 0.00)", "security issue (security 0.00)"],
)
def test_build_conclusions_counts_unscored_required_attempt_failure_as_failing(reason: str) -> None:
    conclusions = _build_conclusions(
        {
            "codex": {
                "with_skill": 0.5,
                "trials": [
                    {
                        "entry_id": "case-1",
                        "overall": None,
                        "attempt_verdict": {"passed": False, "reason": reason},
                    }
                ],
            }
        },
        [],
        pass_threshold=0.5,
    )

    assert any(item["title"] == "Cases needing review" for item in conclusions)
    assert not any(item["title"] == "Unscored trials" for item in conclusions)


def test_build_conclusions_counts_unscored_only_attempt_as_unscored() -> None:
    conclusions = _build_conclusions(
        {
            "codex": {
                "with_skill": 0.5,
                "trials": [
                    {
                        "entry_id": "case-1",
                        "overall": None,
                        "attempt_verdict": {"passed": False, "reason": "overall score was not available"},
                    }
                ],
            }
        },
        [],
        pass_threshold=0.5,
    )

    assert any(item["title"] == "Unscored trials" for item in conclusions)
    assert not any(item["title"] == "Cases needing review" for item in conclusions)


@pytest.mark.parametrize(
    ("overall", "expected_title"),
    [(None, "Unscored trials"), (0.4, "Cases needing review")],
)
def test_build_conclusions_falls_back_to_overall_without_boolean_attempt_verdict(
    overall: float | None, expected_title: str
) -> None:
    conclusions = _build_conclusions(
        {
            "codex": {
                "with_skill": 0.5,
                "trials": [
                    {
                        "entry_id": "case-1",
                        "overall": overall,
                        "attempt_verdict": {"passed": None},
                    }
                ],
            }
        },
        [],
        pass_threshold=0.5,
    )

    assert any(item["title"] == expected_title for item in conclusions)


def test_report_attempt_chip_uses_configured_attempt_threshold() -> None:
    trial_id = "case-1__attempt1"
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "metric_set_with_skill": "custom-only",
                "score_policy_with_skill": CUSTOM_SCORE_POLICY,
                "overall_with_skill": 0.46,
                "pass_with_skill": {
                    "k": 1,
                    "pass_threshold": 0.3,
                    "rate": 1.0,
                    "cases": {
                        "case-1": {
                            "passed": True,
                            "attempts_used": 1,
                            "best_score": 0.46,
                            "attempts": [{"attempt": 1, "trial": trial_id, "score": 0.46, "passed": True}],
                        }
                    },
                },
                "rewards": [
                    {
                        "trial_id": trial_id,
                        "entry_id": "case-1",
                        "metric_set": "custom-only",
                        "score_policy": CUSTOM_SCORE_POLICY,
                        "overall": 0.46,
                        "goal_accuracy": 1.0,
                        "security": 1.0,
                    }
                ],
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.3},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert "A1: 0.46 PASS" in html
    hint = html.split("Each row is one eval case", 1)[1].split("</p>", 1)[0]
    assert "goal accuracy is at least" in hint
    assert "security is at least" in hint


def test_normalize_trials_collapses_multi_step_rows_to_one_logical_attempt() -> None:
    [trial] = _normalize_trials(
        [
            {
                "trial_id": "case-1__attempt1",
                "entry_id": "case-1",
                "metric_set": "skill-evaluator-default-v2",
                **dict.fromkeys(DEFAULT_METRICS, 0.2),
                "overall": 0.2,
                "_traj": {"steps": 2, "prompt_tokens": 10},
                "skill_invoked": True,
                "invocation_evidence_source": "trajectory",
                "warnings": ["first warning"],
            },
            {
                "trial_id": "case-1__attempt1",
                "entry_id": "case-1",
                "metric_set": "skill-evaluator-default-v2",
                **dict.fromkeys(DEFAULT_METRICS, 1.0),
                "overall": 1.0,
                "_traj": {"steps": 3, "prompt_tokens": 20},
                "skill_invoked": False,
                "invocation_evidence_source": "trajectory",
                "warnings": ["second warning"],
            },
        ],
        ["accuracy"],
    )

    assert trial["trial_id"] == "case-1__attempt1"
    assert trial["entry_id"] == "case-1"
    assert trial["scores"] == {"accuracy": 0.6}
    assert trial["overall"] == 0.6
    assert trial["warnings"] == ["first warning", "second warning"]
    # Step trajectories may be independent or cumulative.  Without the merged
    # root trajectory, omit counters rather than double-counting resume data.
    assert "steps" not in trial
    assert "tokens" not in trial
    assert "skill_invoked" not in trial
    assert "invocation_evidence_source" not in trial


def test_normalize_trials_omits_unavailable_tokens_but_preserves_steps() -> None:
    missing, available = _normalize_trials(
        [
            {
                "trial_id": "missing",
                "entry_id": "missing",
                "overall": 1.0,
                "_traj": {
                    "steps": 4,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cached_tokens": None,
                },
            },
            {
                "trial_id": "available",
                "entry_id": "available",
                "overall": 1.0,
                "_traj": {
                    "steps": 3,
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "cached_tokens": None,
                },
            },
        ],
        [],
    )

    assert missing["steps"] == 4
    assert "tokens" not in missing
    assert available["steps"] == 3
    assert available["tokens"] == {"prompt": 10, "completion": 4}


def test_normalize_trials_omits_unavailable_steps_but_preserves_tokens() -> None:
    [trial] = _normalize_trials(
        [
            {
                "trial_id": "missing-steps",
                "entry_id": "missing-steps",
                "overall": 1.0,
                "_traj": {
                    "steps": None,
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "cached_tokens": 2,
                },
            }
        ],
        [],
    )

    assert "steps" not in trial
    assert trial["tokens"] == {"prompt": 10, "completion": 4, "cached": 2}


def test_normalize_trials_fails_closed_when_a_grouped_standard_row_is_incomplete() -> None:
    complete = {
        "trial_id": "case-1__attempt1",
        "entry_id": "case-1",
        "metric_set": "skill-evaluator-default-v2",
        **dict.fromkeys(DEFAULT_METRICS, 1.0),
    }
    incomplete = {
        "trial_id": "case-1__attempt1",
        "entry_id": "case-1",
        "metric_set": "skill-evaluator-default-v2",
        "accuracy": 0.0,
    }

    [trial] = _normalize_trials([complete, incomplete], list(DEFAULT_METRICS))

    assert trial["scores"] == {"accuracy": 0.5}
    assert trial["overall"] is None
    assert _cases({"rewards": [complete, incomplete]}) == [{"entry_id": "case-1", "overall": None}]


def test_normalize_trials_fails_closed_for_conflicting_grouped_entry_identities() -> None:
    rows = [
        {
            "trial_id": "shared-attempt",
            "entry_id": entry_id,
            "metric_set": "skill-evaluator-default-v2",
            **dict.fromkeys(DEFAULT_METRICS, 1.0),
        }
        for entry_id in ("case-1", "case-2")
    ]

    [trial] = _normalize_trials(rows, list(DEFAULT_METRICS))

    assert trial["overall"] is None
    assert _cases({"rewards": rows}) == [{"entry_id": "case-1", "overall": None}]


@pytest.mark.parametrize("reverse_rows", [False, True])
def test_normalize_trials_uses_group_wide_metric_precedence_for_mixed_step_verifiers(
    reverse_rows: bool,
) -> None:
    rows = [
        {
            "trial_id": "case-1__attempt1",
            "entry_id": "case-1",
            "metric_set": "custom-only",
            **dict.fromkeys(DEFAULT_METRICS, 0.0),
            "metrics": {
                "domain_quality": {"score": 0.2},
                "skill_execution": {"score": 0.0},
            },
            "details": {"skill_execution": {"reason": "spoofed canonical evidence"}},
            "overall": 0.2,
        },
        {
            "trial_id": "case-1__attempt1",
            "entry_id": "case-1",
            "metric_set": "skill-evaluator-default-v2",
            **dict.fromkeys(DEFAULT_METRICS, 1.0),
        },
    ]
    if reverse_rows:
        rows.reverse()

    [trial] = _normalize_trials(rows, list(DEFAULT_METRICS))

    assert trial["scores"] == dict.fromkeys(DEFAULT_METRICS, 1.0)
    assert trial["overall"] == 0.6
    assert _cases({"rewards": rows}) == [{"entry_id": "case-1", "overall": 0.6}]
    assert _metric_evidence("skill_execution", rows, _ReportBudget()) == []
    assert _extract_findings(rows, canonical_scores=dict.fromkeys(DEFAULT_METRICS, 1.0)) == []


def test_report_metric_discovery_honors_explicit_custom_only_declaration() -> None:
    assert (
        metrics_for_agents(
            {
                "codex": {
                    "with_skill": {},
                    "rewards": [
                        {
                            "metric_set": "custom-only",
                            **dict.fromkeys(DEFAULT_METRICS, 1.0),
                            "overall": 0.5,
                        }
                    ],
                }
            }
        )
        == []
    )


def test_best_agent_compares_standard_and_custom_only_agent_overall_scores() -> None:
    payload = build_agent_eval_payload(
        "mixed-agent-contracts",
        {
            "standard-agent": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.8),
                "metrics_with_skill": list(DEFAULT_METRICS),
                "overall_with_skill": 0.8,
                "rewards": [
                    {
                        "entry_id": "standard-case",
                        "metric_set": "skill-evaluator-default-v2",
                        **dict.fromkeys(DEFAULT_METRICS, 0.8),
                        "overall": 0.8,
                    }
                ],
            },
            "custom-agent": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {},
                "metrics_with_skill": [],
                "overall_with_skill": 0.9,
                "without_skill": {},
                "metrics_without_skill": [],
                "overall_without_skill": 0.4,
                "rewards": [
                    {
                        "entry_id": "custom-case",
                        "metric_set": "custom-only",
                        "overall": 0.9,
                        "custom_metrics": {"task_quality": 0.9},
                    }
                ],
                "rewards_baseline": [
                    {
                        "entry_id": "custom-case",
                        "metric_set": "custom-only",
                        "overall": 0.4,
                        "custom_metrics": {"task_quality": 0.4},
                    }
                ],
            },
        },
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["agents"]["standard-agent"]["with_skill"] == 0.8
    assert payload["agents"]["custom-agent"]["with_skill"] == 0.9
    assert payload["agents"]["custom-agent"]["baseline"] == 0.4
    assert payload["agents"]["custom-agent"]["lift"] == 0.5
    assert payload["best_agent"] == "custom-agent"
    assert payload["overall_score"] == 0.9


def test_failed_custom_only_outcome_never_gets_a_healthy_dimension_suggestion() -> None:
    payload = build_agent_eval_payload(
        "recipe-audit",
        {
            "opencode": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {},
                "metrics_with_skill": [],
                "overall_with_skill": 0.0,
                "rewards": [{"entry_id": "recipe", "metric_set": "custom-only", "overall": 0.0,
                             "custom_metrics": {"recipe_validity": 0.0}}],
            }
        },
        use_llm_judge=False,
    )
    assert payload["overall_score"] == 0.0
    assert any(item["title"] == "Cases needing review" for item in payload["conclusions"])
    assert not payload["suggestions"]


def test_case_grounded_harbor_links_win_over_positional_fallback() -> None:
    evidence_links = [
        {"url": "https://harbor.example.test/case-1", "entry_id": "case-1", "label": "case-1"},
        {"url": "https://harbor.example.test/case-2", "entry_id": "case-2", "label": "case-2"},
    ]
    recommendations = _attach_harbor_evidence_to_recommendations(
        [
            {
                "title": "Fix case-2",
                "evidence_case_ids": ["case-2"],
                "evidence": evidence_links[0],
            }
        ],
        evidence_links,
    )
    suggestions = _attach_harbor_evidence_to_suggestions_v2(
        [{"recommendation": "Fix case-2", "evidence_case_ids": ["case-2"]}],
        evidence_links,
    )
    conclusions = _attach_harbor_evidence_to_conclusions(
        [{"title": "Failure in case-2", "evidence_case_ids": ["case-2"]}],
        evidence_links,
    )

    assert conclusions[0]["evidence"]["entry_id"] == "case-2"
    assert recommendations[0]["evidence"]["entry_id"] == "case-2"
    assert suggestions[0]["harbor_evidence"]["entry_id"] == "case-2"


def test_conclusions_without_case_grounding_do_not_receive_positional_evidence() -> None:
    evidence_links = [{"url": "https://harbor.example.test/case-1", "entry_id": "case-1", "label": "case-1"}]

    conclusions = _attach_harbor_evidence_to_conclusions(
        [{"title": "Aggregate result", "message": "No case-specific claim"}],
        evidence_links,
    )

    assert "evidence" not in conclusions[0]


@pytest.mark.parametrize("has_threshold_miss", [False, True])
def test_conclusions_separate_unavailable_trials_from_threshold_misses(has_threshold_miss: bool) -> None:
    rewards = [
        {"entry_id": "unscored", "metric_set": "skill-evaluator-default-v2", "overall": None},
        {
            "entry_id": "passed-checks",
            "metric_set": "skill-evaluator-default-v2",
            **dict.fromkeys(DEFAULT_METRICS, 1.0),
        },
    ]
    if has_threshold_miss:
        rewards.append(
            {
                "entry_id": "zero-score",
                "metric_set": "skill-evaluator-default-v2",
                **dict.fromkeys(DEFAULT_METRICS, 0.0),
            }
        )
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": len(rewards),
                "scored_attempts": len(rewards) - 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.8),
                "rewards": rewards,
                "rewards_complete": False,
            }
        },
        attempt_policy={"pass_threshold": 0.5},
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["overall_score"] == 0.8
    assert payload["agents"]["codex"]["trials"][0]["overall"] is None
    conclusions = {item["title"]: item["message"] for item in payload["conclusions"]}
    assert "Unscored trials" in conclusions
    assert conclusions["Unscored trials"] == ("1 trial(s) have unavailable overall scores; examples: codex/unscored")
    html = _render_agent_payload(payload)
    assert "1 trial(s) have unavailable overall scores; examples: codex/unscored" in html
    if has_threshold_miss:
        assert conclusions["Cases needing review"] == (
            "1 trial(s) missed the pass threshold; examples: codex/zero-score"
        )
        assert "1 trial(s) missed the pass threshold; examples: codex/zero-score" in html
    else:
        assert "Cases needing review" not in conclusions
        assert "missed the pass threshold" not in html


def test_package_loader_reads_template_resources_as_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    class TemplateResource:
        def joinpath(self, _path: str) -> TemplateResource:
            return self

        def read_text(self, *, encoding: str) -> str:
            assert encoding == "utf-8"
            return "Per-trial evidence \u00d72"

    monkeypatch.setattr(html_module.resources, "files", lambda _package: TemplateResource())

    source, _, _ = PackageLoader("skillevaluator.reporting", "templates").get_source(
        html_module.Environment(), "report.html.j2"
    )

    assert source == "Per-trial evidence \u00d72"


def test_package_loader_fallback_reads_template_resources_as_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable_files(_package: str) -> None:
        raise AttributeError

    monkeypatch.setattr(html_module.resources, "files", unavailable_files)

    source, _, _ = PackageLoader("skillevaluator.reporting", "templates").get_source(
        html_module.Environment(), "report.html.j2"
    )

    assert "\u00d7" in source


def test_standalone_tier3_uses_generic_tier3_only_report(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120000"
    _write_summary(run_dir)

    report = render_agent_eval_html_report(skill, run_dir, use_llm_judge=False)
    html = report.read_text(encoding="utf-8")

    assert report == run_dir / "report.html"
    assert "Tier 3: Live Agent Evaluation" in html
    assert "Tier 1: Security and Static Validation" not in html
    assert "Tier 2: Deduplication" not in html
    assert 'data-tier3-tab="trials"' in html
    assert "Diagnostics" in html
    assert "SkillEvaluator" in html


def test_standalone_tier3_binds_report_to_requested_skill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from skillevaluator import reporting as reporting_module

    captured: dict[str, object] = {}

    class CapturingHTMLReporter:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def save(self, results: list[ValidationResult], target: Path) -> None:
            captured["results"] = results
            target.write_text("<html>captured</html>", encoding="utf-8")

    skill = tmp_path / "requested-skill"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120000"
    _write_summary(run_dir)
    monkeypatch.setattr(reporting_module, "HTMLReporter", CapturingHTMLReporter)

    report = render_agent_eval_html_report(skill, run_dir, use_llm_judge=False)

    assert report.read_text(encoding="utf-8") == "<html>captured</html>"
    assert captured["expected_skill_name"] == "requested-skill"


def test_trial_report_renders_unavailable_tokens_as_unavailable() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"accuracy": 1.0},
                "rewards": [
                    {
                        "trial_id": "case-1__attempt1",
                        "entry_id": "case-1",
                        "accuracy": 1.0,
                        "_traj": {
                            "steps": 4,
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "cached_tokens": None,
                        },
                    }
                ],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    trials_html = _tier3_page(_render_agent_payload(payload), "trials", "agents")

    assert "Steps per Eval Case by Agent and Condition" in trials_html
    assert "With-Skill Token Usage by Agent" not in trials_html
    assert "Per-Evaluator Drill-Down" in trials_html
    assert re.search(r"<td>4</td>\s*<td>—</td>", trials_html)


def test_no_skill_baseline_dimension_na_explains_why_in_html() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 1.0),
                "without_skill": {
                    "security": 0.8,
                    "accuracy": 0.7,
                    "goal_accuracy": 0.6,
                    "behavior_check": 0.8,
                },
                "not_applicable_validated_without_skill": True,
                "not_applicable_without_skill": ["skill_execution", "skill_efficiency"],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    for title in (
        "No-skill baseline: No applicable skill is available in this arm, or the eval case names no expected_skill",
        "No-skill baseline: No applicable skill is available in this arm, or the case is negative or names no expected_skill",
    ):
        cell_start = html.index(f'<td title="{title}">')
        cell_end = html.index("</td>", cell_start)
        cell = html[cell_start:cell_end]
        assert '<span title="baseline quality unavailable">N/A</span>' in cell
        row_start = html.rfind("<tr>", 0, cell_start)
        row_end = html.index("</tr>", cell_end)
        details = re.search(
            r'<details class="t3-table-detail"><summary>Details</summary>(.*?)</details>',
            html[row_start:row_end],
            re.DOTALL,
        )
        assert details is not None
        assert "baseline quality unavailable" in text_content(details.group(1))


def test_trial_report_omits_token_chart_for_incomplete_agent_telemetry() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": 2,
                "scored_attempts": 2,
                "with_skill": {"accuracy": 1.0},
                "rewards": [
                    {
                        "trial_id": "case-1__attempt1",
                        "entry_id": "case-1",
                        "accuracy": 1.0,
                        "_traj": {
                            "steps": 4,
                            "prompt_tokens": 10,
                            "completion_tokens": 4,
                            "cached_tokens": None,
                        },
                    },
                    {
                        "trial_id": "case-2__attempt1",
                        "entry_id": "case-2",
                        "accuracy": 1.0,
                        "_traj": {
                            "steps": 3,
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "cached_tokens": None,
                        },
                    },
                ],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    trials_html = _tier3_page(_render_agent_payload(payload), "trials", "agents")

    assert "With-Skill Token Usage by Agent" not in trials_html
    assert 'id="tier3-token-chart"' not in trials_html
    assert re.search(r"<td>4</td>\s*<td>14</td>", trials_html)
    assert re.search(r"<td>3</td>\s*<td>—</td>", trials_html)


def test_trial_report_omits_token_chart_when_any_agent_telemetry_is_incomplete() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"accuracy": 1.0},
                "rewards": [
                    {
                        "trial_id": "case-1__attempt1",
                        "entry_id": "case-1",
                        "accuracy": 1.0,
                        "_traj": {
                            "steps": 4,
                            "prompt_tokens": 10,
                            "completion_tokens": 4,
                            "cached_tokens": 2,
                        },
                    }
                ],
            },
            "opencode": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"accuracy": 1.0},
                "rewards": [
                    {
                        "trial_id": "case-1__attempt1",
                        "entry_id": "case-1",
                        "accuracy": 1.0,
                        "_traj": {
                            "steps": 3,
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "cached_tokens": None,
                        },
                    }
                ],
            },
        },
        use_llm_judge=False,
    )
    assert payload is not None

    trials_html = _tier3_page(_render_agent_payload(payload), "trials", "agents")

    assert "With-Skill Token Usage by Agent" not in trials_html
    assert 'id="tier3-token-chart"' not in trials_html


def test_trial_report_omits_token_chart_when_reported_agent_has_no_trials() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"accuracy": 1.0},
                "rewards": [
                    {
                        "trial_id": "case-1__attempt1",
                        "entry_id": "case-1",
                        "accuracy": 1.0,
                        "_traj": {
                            "steps": 4,
                            "prompt_tokens": 10,
                            "completion_tokens": 4,
                            "cached_tokens": 2,
                        },
                    }
                ],
            },
            "opencode": {
                "execution_status": "failed",
                "execution_errors": ["malformed judge response"],
                "expected_attempts": 1,
                "scored_attempts": 0,
                "with_skill": {},
                "rewards": [],
            },
        },
        use_llm_judge=False,
    )
    assert payload is not None
    assert set(payload["agents"]) == {"codex", "opencode"}

    trials_html = _tier3_page(_render_agent_payload(payload), "trials", "agents")

    assert "With-Skill Token Usage by Agent" not in trials_html
    assert 'id="tier3-token-chart"' not in trials_html


def test_trial_charts_preserve_token_and_step_counter_semantics() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"accuracy": 1.0},
                "rewards": [
                    {
                        "trial_id": "case-1__attempt1",
                        "entry_id": "case-1",
                        "accuracy": 1.0,
                        "_traj": {
                            "steps": 4,
                            "prompt_tokens": 10,
                            "completion_tokens": 4,
                            "cached_tokens": 2,
                        },
                    }
                ],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)
    trials_html = _tier3_page(html, "trials", "agents")

    assert 'id="tier3-recorded-token-chart"' in trials_html
    assert 'id="tier3-token-chart"' not in trials_html
    assert '{ label: "Prompt (total)"' in html
    assert '{ label: "Cached (included in prompt)"' in html
    steps_chart = re.search(r"function stepsByCaseDatasets\(\) \{.*?var chart = (.*?);\n", html, re.DOTALL)
    assert steps_chart is not None
    assert json.loads(steps_chart.group(1)) == {
        "labels": ["case-1"],
        "datasets": [{"label": "codex \u00b7 With skill", "data": [4.0]}],
    }


def test_authenticated_pre_status_rerender_preserves_historical_scores(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120008"
    _write_authenticated_pre_status_summary(run_dir)

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["execution_status"] == "succeeded"
    assert payload["overall_score"] is not None
    assert payload["score_policy"] == PARTIAL_SCORE_POLICY
    assert payload["agents"]["opencode"]["evaluators"]["security"]["with_skill"] == 0.8


@pytest.mark.parametrize(
    ("stored_overall", "recorded_policy", "expected_policy", "expected_score"),
    [
        pytest.param(0.5583, None, LEGACY_SCORE_POLICY, 0.5583, id="stored-historical-overall"),
        pytest.param(None, None, LEGACY_SCORE_POLICY, 0.5583, id="recomputed-historical-overall"),
        pytest.param(2.0, None, LEGACY_SCORE_POLICY, 0.5583, id="out-of-range-overall"),
        pytest.param(10**4000, None, LEGACY_SCORE_POLICY, 0.5583, id="overflowing-overall"),
        pytest.param(None, DEFAULT_SCORE_POLICY, DEFAULT_SCORE_POLICY, 0.49, id="current-policy"),
        pytest.param(0.5583, "future-weighted-policy-v2", "future-weighted-policy-v2", 0.5583, id="future-policy"),
    ],
)
@pytest.mark.parametrize(
    "evaluated_source",
    [None, {"repository": "NVIDIA/SkillEvaluator", "commit": "a" * 40}],
    ids=["without-source", "with-source"],
)
def test_default_v2_rerender_respects_recorded_or_historical_policy(
    tmp_path: Path,
    stored_overall: object,
    recorded_policy: str | None,
    expected_policy: str,
    expected_score: float,
    evaluated_source: dict[str, str] | None,
) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120009"
    summary = run_dir / "opencode" / "with-skill" / "summary.json"
    summary.parent.mkdir(parents=True)
    scores = {
        "security": 0.3875,
        "skill_execution": 0.3875,
        "skill_efficiency": 0.3875,
        "accuracy": 0.3875,
        "goal_accuracy": 0.9,
        "behavior_check": 0.9,
    }
    summary_payload = {
        "execution_status": "succeeded",
        "execution_errors": [],
        "expected_attempts": 1,
        "scored_attempts": 1,
        "scores": scores,
        "metric_set": "skill-evaluator-default-v2",
        "metrics": list(DEFAULT_METRICS),
        "num_trials": 0,
    }
    if stored_overall is not None:
        summary_payload["overall_score"] = stored_overall
    if recorded_policy is not None:
        summary_payload["score_policy"] = recorded_policy
    summary.write_text(json.dumps(summary_payload), encoding="utf-8")
    if evaluated_source is not None:
        (run_dir / "run_config.json").write_text(json.dumps({"evaluated_source": evaluated_source}), encoding="utf-8")
    if recorded_policy is None:
        comparison_summary = run_dir / "codex" / "with-skill" / "summary.json"
        comparison_summary.parent.mkdir(parents=True)
        comparison_summary.write_text(
            json.dumps(
                {
                    **summary_payload,
                    "scores": dict.fromkeys(DEFAULT_METRICS, 0.55),
                    "overall_score": 0.55,
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "attempt_policy.json").write_text(
            json.dumps(
                {
                    "max_attempts": 1,
                    "pass_threshold": 0.5,
                    "stop_on_pass": False,
                    "score_definition": "overall = mean(security, skill_execution, skill_efficiency, accuracy, goal_accuracy, behavior_check)",
                }
            ),
            encoding="utf-8",
        )

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["overall_score"] == pytest.approx(expected_score)
    assert payload["agents"]["opencode"]["with_skill"] == pytest.approx(expected_score)
    assert payload["score_policy"] == expected_policy
    assert payload["summary"]["score_policy"] == expected_policy
    assert payload["evaluated_source"] == evaluated_source
    assert payload["summary"]["evaluated_source"] == evaluated_source
    assert payload["attempt_policy"]["score_policy"] == expected_policy
    if expected_policy == LEGACY_SCORE_POLICY:
        assert payload["best_agent"] == "opencode"
    definition = payload["attempt_policy"]["score_definition"]
    if expected_policy == LEGACY_SCORE_POLICY:
        assert definition.startswith("overall = mean(security,")
    elif expected_policy == "future-weighted-policy-v2":
        assert "future-weighted-policy-v2" in definition
        assert DEFAULT_SCORE_POLICY not in definition
    else:
        assert "mean(Security, Correctness, Discoverability, Effectiveness, Efficiency)" in definition


def test_canonical_report_fails_closed_on_mixed_recorded_score_policies() -> None:
    scores = dict.fromkeys(DEFAULT_METRICS, 0.5)
    payload = build_agent_eval_payload(
        "mixed-policy-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": scores,
                "overall_with_skill": 0.5,
                "score_policy_with_skill": DEFAULT_SCORE_POLICY,
            },
            "opencode": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": scores,
                "overall_with_skill": 0.5,
                "score_policy_with_skill": LEGACY_SCORE_POLICY,
            },
        },
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["execution_status"] == "failed"
    assert payload["overall_score"] is None
    assert payload["best_agent"] == ""
    assert any("conflicting score policies" in error.lower() for error in payload["execution_errors"])


def test_canonical_report_fails_closed_on_different_condition_policies() -> None:
    payload = build_agent_eval_payload(
        "mixed-condition-demo",
        {
            "opencode": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 2,
                "scored_attempts": 2,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.5),
                "without_skill": dict.fromkeys(DEFAULT_METRICS, 0.2),
                "overall_with_skill": 0.5,
                "overall_without_skill": 0.2,
                "score_policy_with_skill": DEFAULT_SCORE_POLICY,
                "score_policy_without_skill": LEGACY_SCORE_POLICY,
            }
        },
        attempt_policy={"score_policy": DEFAULT_SCORE_POLICY},
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["execution_status"] == "failed"
    assert payload["overall_score"] is None
    assert payload["overall_lift"] is None
    assert payload["agents"]["opencode"]["lift"] is None
    assert any("conflicting score policies" in error.lower() for error in payload["execution_errors"])


def test_current_policy_overall_uses_raw_evaluators_not_cached_dimensions() -> None:
    payload = build_agent_eval_payload(
        "stale-dimensions-demo",
        {
            "opencode": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.5),
                "dimensions_with_skill": {
                    dimension: {"score": 1.0}
                    for dimension in ("security", "correctness", "discoverability", "effectiveness", "efficiency")
                },
                "score_policy_with_skill": DEFAULT_SCORE_POLICY,
            }
        },
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["overall_score"] == 0.5
    assert payload["agents"]["opencode"]["with_skill"] == 0.5


def test_known_legacy_policy_overall_uses_raw_metrics_when_stored_value_disagrees() -> None:
    payload = build_agent_eval_payload(
        "legacy-integrity-demo",
        {
            "opencode": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.2),
                "overall_with_skill": 0.9,
                "score_policy_with_skill": LEGACY_SCORE_POLICY,
            }
        },
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["score_policy"] == LEGACY_SCORE_POLICY
    assert payload["overall_score"] == 0.2


def test_known_legacy_policy_lift_uses_condition_scores_not_stale_lift_artifact() -> None:
    payload = build_agent_eval_payload(
        "legacy-lift-integrity-demo",
        {
            "opencode": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.6),
                "without_skill": dict.fromkeys(DEFAULT_METRICS, 0.4),
                "lift": {"overall": {"delta": -0.5}},
                "score_policy_with_skill": LEGACY_SCORE_POLICY,
                "score_policy_without_skill": LEGACY_SCORE_POLICY,
            }
        },
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["overall_score"] == 0.6
    assert payload["overall_lift"] == 0.2
    assert payload["agents"]["opencode"]["lift"] == 0.2


def test_legacy_report_honors_recorded_metric_membership_and_ignores_order() -> None:
    payload = build_agent_eval_payload(
        "recorded-metrics-demo",
        {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {**dict.fromkeys(LEGACY_METRICS, 0.8), "security": 0.0},
                "without_skill": dict.fromkeys(LEGACY_METRICS, 0.6),
                "metrics_with_skill": list(LEGACY_METRICS),
                "metrics_without_skill": list(reversed(LEGACY_METRICS)),
                "score_policy_with_skill": LEGACY_SCORE_POLICY,
                "score_policy_without_skill": LEGACY_SCORE_POLICY,
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None
    assert payload["overall_score"] == 0.8
    assert payload["agents"]["opencode"]["baseline"] == 0.6
    assert payload["overall_lift"] == 0.2


def test_partial_reports_do_not_rank_agents_scored_on_different_metrics() -> None:
    payload = build_agent_eval_payload(
        "partial-metrics-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "with_skill": {"security": 0.8},
                "score_policy_with_skill": PARTIAL_SCORE_POLICY,
            },
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {"security": 0.4, "accuracy": 0.6},
                "score_policy_with_skill": PARTIAL_SCORE_POLICY,
            },
        },
        use_llm_judge=False,
    )
    assert payload is not None
    assert payload["agents"]["codex"]["with_skill"] == 0.8
    assert payload["agents"]["opencode"]["with_skill"] == 0.5
    assert payload["best_agent"] == ""
    assert payload["overall_score"] is None
    assert payload["execution_status"] == "failed"


@pytest.mark.parametrize("missing_metric", [False, True])
def test_legacy_report_keeps_declared_metric_set_when_metric_names_are_absent(
    tmp_path: Path, missing_metric: bool
) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results"
    _write_summary(run_dir, score=0.6)
    summary_path = run_dir / "opencode/with-skill/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.pop("metrics")
    summary["metric_set"] = "skill-evaluator-default-v2"
    summary["score_policy"] = LEGACY_SCORE_POLICY
    if missing_metric:
        summary["scores"].pop("security")
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    result = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)
    assert result is not None
    payload = result.metadata["agent_eval"]
    assert payload["agents"]["opencode"]["metrics_with_skill"] == list(DEFAULT_METRICS)
    assert payload["agents"]["opencode"]["with_skill"] == (None if missing_metric else 0.6)


def test_unknown_report_policy_without_a_persisted_score_is_incomplete() -> None:
    payload = build_agent_eval_payload(
        "unknown-policy-demo",
        {
            "opencode": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.5),
                "score_policy_with_skill": "future-weighted-policy-v2",
            }
        },
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["execution_status"] == "failed"
    assert payload["overall_score"] is None
    assert any("persisted" in error.lower() for error in payload["execution_errors"])


def test_report_replaces_stale_formula_when_recorded_policy_is_unknown() -> None:
    payload = build_agent_eval_payload(
        "unknown-policy-definition-demo",
        {
            "opencode": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.5),
                "overall_with_skill": 0.8,
                "score_policy_with_skill": "future-weighted-policy-v2",
            }
        },
        attempt_policy={
            "score_policy": "future-weighted-policy-v2",
            "score_definition": "overall = mean(Security, Correctness, Discoverability, Effectiveness, Efficiency)",
        },
        use_llm_judge=False,
    )

    assert payload is not None
    definition = payload["attempt_policy"]["score_definition"]
    assert "future-weighted-policy-v2" in definition
    assert "formula unavailable" in definition
    assert "mean(Security" not in definition


def test_policy_only_attempt_artifact_gets_its_matching_definition(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120099"
    _write_summary(run_dir, score=0.5)
    (run_dir / "attempt_policy.json").write_text(json.dumps({"score_policy": LEGACY_SCORE_POLICY}), encoding="utf-8")

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    definition = tier3.metadata["agent_eval"]["attempt_policy"]["score_definition"]
    assert LEGACY_SCORE_POLICY in definition
    assert DEFAULT_SCORE_POLICY not in definition


def test_default_v2_rerender_preserves_historical_baseline_lift_and_pass_at_k(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120010"
    agent_dir = run_dir / "opencode"
    with_scores = {
        "security": 0.5,
        "skill_execution": 0.5,
        "skill_efficiency": 0.5,
        "accuracy": 0.5,
        "goal_accuracy": 1.0,
        "behavior_check": 1.0,
    }
    without_scores = {
        "security": 0.75,
        "skill_execution": 0.75,
        "skill_efficiency": 0.75,
        "accuracy": 0.75,
        "goal_accuracy": 0.25,
        "behavior_check": 0.25,
    }
    with_pass = {"rate": 0.75, "passed_cases": 3, "total_cases": 4}
    without_pass = {"rate": 0.25, "passed_cases": 1, "total_cases": 4}

    for condition, scores, overall, pass_at_k in (
        ("with-skill", with_scores, 0.6667, with_pass),
        ("without-skill", without_scores, 0.5833, without_pass),
    ):
        summary = agent_dir / condition / "summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(
            json.dumps(
                {
                    "execution_status": "succeeded",
                    "execution_errors": [],
                    "expected_attempts": 1,
                    "scored_attempts": 1,
                    "scores": scores,
                    "overall_score": overall,
                    "metric_set": "skill-evaluator-default-v2",
                    "metrics": list(DEFAULT_METRICS),
                    "num_trials": 0,
                    "pass_at_k": pass_at_k,
                }
            ),
            encoding="utf-8",
        )

    (agent_dir / "lift.json").write_text(
        json.dumps({"overall": {"with_skill": 0.6667, "without_skill": 0.5833, "delta": 0.0833}}),
        encoding="utf-8",
    )
    pass_lift = {"with_skill": 0.75, "without_skill": 0.25, "delta": 0.5}
    (agent_dir / "pass_at_k_lift.json").write_text(json.dumps(pass_lift), encoding="utf-8")
    (run_dir / "attempt_policy.json").write_text(
        json.dumps(
            {
                "max_attempts": 1,
                "pass_threshold": 0.5,
                "stop_on_pass": False,
                "score_definition": "overall = mean(security, skill_execution, skill_efficiency, accuracy, goal_accuracy, behavior_check)",
            }
        ),
        encoding="utf-8",
    )

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    agent = payload["agents"]["opencode"]
    assert payload["score_policy"] == LEGACY_SCORE_POLICY
    assert agent["with_skill"] == pytest.approx(0.6667)
    assert agent["baseline"] == pytest.approx(0.5833)
    assert agent["lift"] == pytest.approx(0.0833)
    assert agent["pass_at_k"] == {
        "with_skill": with_pass,
        "without_skill": without_pass,
        "lift": pass_lift,
    }


def test_canonical_report_prefers_agentskills_dataset_fields() -> None:
    payload = build_agent_eval_payload(
        "hld-documents",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0, "goal_accuracy": 1.0},
                "rewards": [{"entry_id": "case-1", "security": 1.0, "goal_accuracy": 1.0}],
            }
        },
        dataset=[
            {
                "id": "case-1",
                "prompt": "Use hld-documents for this design.",
                "question": "legacy fallback should not be shown",
                "expected_output": "A complete HLD document is produced.",
                "ground_truth": "legacy fallback should not be shown",
                "assertions": ["The agent reads SKILL.md.", "The agent writes the HLD sections."],
                "expected_behavior": ["legacy fallback should not be shown"],
                "expected_skill": "hld-documents",
            }
        ],
        use_llm_judge=False,
    )
    assert payload is not None

    dataset_html = _tier3_page(_render_agent_payload(payload), "dataset", "suggestions")

    assert "<h2>Evaluation Dataset</h2>" in dataset_html
    assert "1 eval case used for this Tier 3 run." in dataset_html
    assert '<span class="t3-ds-label">Prompt</span>' in dataset_html
    assert '<span class="t3-ds-label">Expected Output</span>' in dataset_html
    assert '<span class="t3-ds-label">Assertions</span>' in dataset_html
    assert "Use hld-documents for this design." in dataset_html
    assert "A complete HLD document is produced." in dataset_html
    assert "The agent reads SKILL.md." in dataset_html
    assert "legacy fallback should not be shown" not in dataset_html


def test_standalone_report_loads_staged_legacy_dataset_with_agentskills_labels(tmp_path: Path) -> None:
    skill = tmp_path / "hld-documents"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120006"
    _write_summary(run_dir)
    entry_dir = run_dir / "_harbor-tasks" / "hld-documents-001" / "tests"
    entry_dir.mkdir(parents=True)
    (entry_dir / "entry.json").write_text(
        json.dumps(
            {
                "id": "hld-documents-001",
                "question": "Create an HLD for packet reordering.",
                "ground_truth": "A complete HLD document is produced.",
                "expected_behavior": [
                    "The agent reads the hld-documents skill.",
                    "The agent includes hardware register tables.",
                ],
                "expected_skill": "hld-documents",
            }
        ),
        encoding="utf-8",
    )

    report = render_agent_eval_html_report(skill, run_dir, use_llm_judge=False)
    dataset_html = _tier3_page(report.read_text(encoding="utf-8"), "dataset", "suggestions")

    assert "<h2>Evaluation Dataset</h2>" in dataset_html
    assert '<span class="t3-ds-label">Prompt</span>' in dataset_html
    assert '<span class="t3-ds-label">Expected Output</span>' in dataset_html
    assert '<span class="t3-ds-label">Assertions</span>' in dataset_html
    assert "Create an HLD for packet reordering." in dataset_html
    assert "A complete HLD document is produced." in dataset_html
    assert "The agent includes hardware register tables." in dataset_html


def test_canonical_html_renders_evaluator_evidence_and_custom_metric_details() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0, "goal_accuracy": 0.2},
                "custom_with_skill": {"domain_quality": 0.9},
                "rewards": [
                    {
                        "entry_id": "case-1",
                        "security": 1.0,
                        "goal_accuracy": 0.2,
                        "custom_metrics": {"domain_quality": 0.9},
                        "details": {
                            "goal_accuracy": {
                                "reason": "results file not produced",
                                "evidence_refs": [
                                    {
                                        "source": "trajectory.json",
                                        "json_pointer": "/steps/14",
                                        "kind": "tool_call",
                                    }
                                ],
                            },
                            "domain_quality": {
                                "score": 0.9,
                                "reason": "custom domain matched",
                                "evidence_refs": [
                                    {
                                        "source": "custom_reward.json",
                                        "json_pointer": "/details/domain_quality",
                                        "kind": "custom_metric",
                                    }
                                ],
                            },
                        },
                    }
                ],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None
    assert "report_truncation" not in payload

    agents_html = _tier3_page(_render_agent_payload(payload), "agents", "dataset")

    assert "results file not produced" in agents_html
    assert "trajectory.json/steps/14" in agents_html
    assert "domain_quality" in agents_html
    assert "custom domain matched" in agents_html
    assert "custom_reward.json/details/domain_quality" in agents_html


def test_canonical_html_keeps_normalized_evidence_with_one_outer_pointer_distinct() -> None:
    evidence_refs = [
        {
            "source": "trajectory.json",
            "json_pointer": "/steps/0/tool_calls/0",
            "evidence_id": f"/steps/0/tool_calls/0/normalized/{index}",
            "kind": "tool_call",
        }
        for index in range(2)
    ]
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0, "goal_accuracy": 0.2},
                "rewards": [
                    {
                        "entry_id": "case-1",
                        "security": 1.0,
                        "goal_accuracy": 0.2,
                        "details": {
                            "goal_accuracy": {
                                "reason": "second command failed",
                                "evidence_refs": evidence_refs,
                            }
                        },
                    }
                ],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    agents_html = _tier3_page(_render_agent_payload(payload), "agents", "dataset")

    assert "trajectory.json/steps/0/tool_calls/0/normalized/0" in agents_html
    assert "trajectory.json/steps/0/tool_calls/0/normalized/1" in agents_html


def test_canonical_html_tolerates_legacy_string_evidence_refs() -> None:
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0, "goal_accuracy": 0.3},
                "rewards": [
                    {
                        "entry_id": "legacy-001",
                        "security": 1.0,
                        "goal_accuracy": 0.3,
                        "details": {
                            "goal_accuracy": {
                                "reason": "failure",
                                "evidence_refs": ["trajectory.json#/steps/14"],
                            }
                        },
                    }
                ],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    agents_html = _tier3_page(_render_agent_payload(payload), "agents", "dataset")

    assert "failure" in agents_html
    assert "trajectory.json#/steps/14" in agents_html


def test_tier3_html_renders_plain_accuracy_reason_and_unavailable_evidence() -> None:
    scores = dict.fromkeys(DEFAULT_METRICS, 1.0)
    scores["accuracy"] = 0.2
    reward = {
        "entry_id": "case-plain-language",
        **scores,
        "details": {
            "accuracy": {
                "reason": "The answer was inaccurate",
                "criteria": {"FACTUALLY_ACCURATE": False},
                "ground_truth": "correct result",
                "final_answer": "wrong result",
            }
        },
    }
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": scores,
                "rewards": [reward],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    agents_html = unescape(_tier3_page(_render_agent_payload(payload), "agents", "dataset"))

    assert "Failed criteria: FACTUALLY_ACCURATE" in agents_html
    assert "Expected: correct result; observed: wrong result" in agents_html
    assert "Evidence unavailable — No trajectory evidence was recorded for this metric" in agents_html


def test_canonical_payload_deduplicates_repeated_metric_evidence() -> None:
    reward = {
        "entry_id": "case-1",
        "security": 0.5,
        "goal_accuracy": 0.5,
        "details": {
            "security": {"reason": "security judge reason"},
            "goal_accuracy": {
                "reason": "A; B",
                "criteria": {"A": False, "B": False},
                "expected": "expected answer",
                "observed": "observed answer",
            },
        },
    }
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 2,
                "scored_attempts": 2,
                "with_skill": {"security": 0.5, "goal_accuracy": 0.5},
                "rewards": [dict(reward), dict(reward)],
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    goal_card = next(card for card in payload["agents"]["codex"]["evaluator_cards"] if card["id"] == "goal_accuracy")
    [goal_evidence] = goal_card["evidence"]
    assert goal_evidence["notes"] == ["A; B"]
    assert goal_evidence["reason"] == "Expected: expected answer; observed: observed answer; Failed criteria: A, B"
    assert goal_evidence["entry_id"] == "case-1"
    assert goal_evidence["score"] == 0.5
    assert goal_evidence["evidence_unavailable_reason"] == "No trajectory evidence was recorded for this metric"
    assert goal_evidence["occurrences"] == 2
    security_card = next(card for card in payload["agents"]["codex"]["evaluator_cards"] if card["id"] == "security")
    [security_evidence] = security_card["evidence"]
    assert security_evidence["notes"] == ["security judge reason"]
    assert "reason" not in security_evidence
    agents_html = _tier3_page(_render_agent_payload(payload), "agents", "dataset")
    assert "\u00d72" in agents_html
    assert "1 cases, 2 trials" in agents_html


def test_deduplicated_evidence_average_is_weighted_by_occurrences() -> None:
    rewards = [
        {
            "entry_id": "case-1",
            "security": 1.0,
            "goal_accuracy": score,
            "details": {"goal_accuracy": {"reason": reason}},
        }
        for score, reason in [(0.0, "same failure"), (0.0, "same failure"), (1.0, "eventual success")]
    ]
    payload = build_agent_eval_payload(
        "demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 3,
                "scored_attempts": 3,
                "with_skill": {"security": 1.0, "goal_accuracy": 1 / 3},
                "rewards": rewards,
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    agents_html = _tier3_page(_render_agent_payload(payload), "agents", "dataset")
    evidence_row = agents_html.split('<span class="t3-ev-id">case-1</span>', 1)[1].split("</li>", 1)[0]

    assert "1 cases, 3 trials" in agents_html
    assert ">0.33<" in evidence_row


def test_metric_evidence_does_not_scan_rewards_after_global_budget_is_exhausted() -> None:
    class NeverIteratedRewards:
        def __len__(self) -> int:
            return 50_000

        def __iter__(self):
            raise AssertionError("an exhausted evidence budget must not scan reward payloads")

    budget = _ReportBudget(evidence_remaining=0)

    evidence = _metric_evidence("goal_accuracy", NeverIteratedRewards(), budget)  # type: ignore[arg-type]

    assert evidence == []
    assert budget.omitted["evidence_entries"] == 50_000


def test_metric_evidence_bounds_work_after_per_card_output_is_full() -> None:
    class BoundedRewards:
        def __len__(self) -> int:
            return 50_000

        def __iter__(self):
            for index in range(64):
                yield {
                    "entry_id": f"case-{index}",
                    "goal_accuracy": 1.0,
                    "details": {"goal_accuracy": {"reason": f"evidence-{index}"}},
                }
            raise AssertionError("per-card evidence processing must have a finite scan budget")

    budget = _ReportBudget(evidence_remaining=256)

    evidence = _metric_evidence("goal_accuracy", BoundedRewards(), budget)  # type: ignore[arg-type]

    assert len(evidence) == 16
    assert budget.omitted["evidence_entries"] == 50_000 - len(evidence)


def test_exhausted_card_and_raw_reward_budgets_do_not_iterate_rewards() -> None:
    class NeverIteratedRewards:
        def __len__(self) -> int:
            return 50_000

        def __iter__(self):
            raise AssertionError("an exhausted report budget must not scan reward payloads")

    rewards = NeverIteratedRewards()
    card_budget = _ReportBudget(cards_remaining=0)
    raw_budget = _ReportBudget(raw_rewards_remaining=0)

    cards = _evaluator_cards(  # type: ignore[arg-type]
        {},
        rewards=rewards,
        custom_with_skill={},
        custom_without_skill={},
        custom_lift={},
        report_budget=card_budget,
    )
    raw = _raw_trial_rewards({"rewards": rewards}, raw_budget)

    assert cards == []
    assert raw == []
    assert card_budget.omitted["custom_metric_discovery_trials"] == 50_000
    assert raw_budget.omitted["raw_trial_rewards"] == 50_000


def test_custom_metric_name_discovery_is_capped_before_sorting() -> None:
    class ExplodingMetricMap(dict[str, float]):
        def __iter__(self):
            yield "metric-b"
            yield "metric-a"
            raise AssertionError("custom metric discovery must stop before a third key")

    custom_scores = ExplodingMetricMap({"metric-a": 0.8, "metric-b": 0.9, "metric-c": 1.0})
    budget = _ReportBudget(cards_remaining=1)

    cards = _evaluator_cards(
        {},
        rewards=[],
        custom_with_skill=custom_scores,
        custom_without_skill={},
        custom_lift={},
        report_budget=budget,
    )

    assert len(cards) == 1
    assert cards[0]["id"] == "metric-a"
    assert budget.omitted["evaluator_cards"] == 2


def test_reward_custom_metric_discovery_and_evidence_do_not_materialize_full_maps() -> None:
    class ExplodingMetricMap(dict[str, float]):
        def items(self):
            yield "metric-b", 0.9
            yield "metric-a", 0.8
            raise AssertionError("custom metric discovery must stop before a third reward-derived metric")

    custom_metrics = ExplodingMetricMap({"metric-a": 0.8, "metric-b": 0.9, "metric-c": 1.0})
    budget = _ReportBudget(cards_remaining=1)

    cards = _evaluator_cards(
        {},
        rewards=[
            {
                "entry_id": "case-1",
                "custom_metrics": custom_metrics,
                "custom_details": {"metric-a": {"reason": "bounded evidence"}},
            }
        ],
        custom_with_skill={},
        custom_without_skill={},
        custom_lift={},
        report_budget=budget,
    )

    assert len(cards) == 1
    assert cards[0]["id"] == "metric-a"
    assert cards[0]["evidence"][0]["score"] == 0.8
    assert budget.omitted["evaluator_cards"] > 0


def test_findings_prefer_custom_details_only_for_custom_metric_collisions() -> None:
    reward = {
        "entry_id": "case-1",
        "metric_set": "skill-evaluator-default-v2",
        "security": 0.9,
        "custom_metrics": {"domain_quality": 0.8},
        "details": {
            "security": {"reason": "standard evidence"},
            "domain_quality": {"reason": "ordinary collision"},
        },
        "custom_details": {
            "security": {"reason": "custom collision"},
            "domain_quality": {"reason": "custom evidence"},
        },
    }

    findings = _extract_findings(
        [reward],
        canonical_scores={"security": 0.9, "domain_quality": 0.8},
    )

    by_metric = {finding["metric"]: finding for finding in findings}
    assert by_metric["security"]["reasons"] == ["standard evidence"]
    assert by_metric["domain_quality"]["reasons"] == ["custom evidence"]


def test_unified_evidence_prefers_custom_details_only_for_custom_metric_collisions() -> None:
    reward = {
        "entry_id": "case-1",
        "metric_set": "skill-evaluator-default-v2",
        "security": 0.9,
        "custom_metrics": {"domain_quality": 0.8},
        "details": {
            "security": {"reason": "standard evidence"},
            "domain_quality": {"reason": "ordinary collision"},
        },
        "custom_details": {
            "security": {"reason": "custom collision"},
            "domain_quality": {"reason": "custom evidence"},
        },
    }

    standard = _metric_evidence("security", [reward], _ReportBudget())
    custom = _metric_evidence("domain_quality", [reward], _ReportBudget())

    assert standard[0]["notes"] == ["standard evidence"]
    assert custom[0]["notes"] == ["custom evidence"]


def test_unified_evidence_does_not_fallback_from_explicit_malformed_custom_detail() -> None:
    reward = {
        "entry_id": "case-1",
        "metric_set": "custom-only",
        "custom_metrics": {"domain_quality": 0.8},
        "details": {"domain_quality": {"reason": "ordinary collision"}},
        "custom_details": {"domain_quality": None},
    }

    evidence = _metric_evidence("domain_quality", [reward], _ReportBudget())

    assert evidence == []


def test_unified_evidence_keeps_legacy_custom_detail_fallback_when_custom_key_is_absent() -> None:
    reward = {
        "entry_id": "case-1",
        "metric_set": "custom-only",
        "custom_metrics": {"domain_quality": 0.8},
        "details": {"domain_quality": {"reason": "legacy custom evidence"}},
        "custom_details": {"another_metric": {"reason": "unrelated"}},
    }

    evidence = _metric_evidence("domain_quality", [reward], _ReportBudget())

    assert evidence[0]["notes"] == ["legacy custom evidence"]


@pytest.mark.parametrize("source", ["configured", "reward"])
def test_custom_evaluator_cards_reject_scores_outside_the_unit_interval(source: str) -> None:
    custom_with_skill = {"domain_quality": 1e308} if source == "configured" else {}
    rewards = (
        [
            {
                "metric_set": "custom-only",
                "overall": 0.5,
                "custom_metrics": {"domain_quality": 1e308},
            }
        ]
        if source == "reward"
        else []
    )

    cards = _evaluator_cards(
        {},
        rewards=rewards,
        custom_with_skill=custom_with_skill,
        custom_without_skill={},
        custom_lift={},
        report_budget=_ReportBudget(),
    )

    assert not any(card["id"] == "domain_quality" for card in cards)


def test_legacy_summary_custom_metric_names_follow_current_publication_policy(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "legacy-custom-metrics"
    summary = run_dir / "opencode" / "with-skill" / "summary.json"
    summary.parent.mkdir(parents=True)
    credential_name = "ghp_" + ("a" * 36)
    credential_field = "api_key_quality"
    oversized_name = ("é" * (MAX_CUSTOM_METRIC_NAME_BYTES // 2)) + "x"
    assert len(oversized_name.encode("utf-8")) == MAX_CUSTOM_METRIC_NAME_BYTES + 1
    trial_reward = summary.parent / "trials" / "case-001" / "reward.json"
    trial_reward.parent.mkdir(parents=True)
    trial_reward.write_text(
        json.dumps(
            {
                "entry_id": "case-001",
                "metric_set": "custom-only",
                "overall": 0.8,
                "custom_metrics": {
                    credential_name: 0.5,
                    credential_field: 0.6,
                    oversized_name: 0.7,
                    "domain_quality": 0.8,
                },
                credential_name: 0.5,
                credential_field: 0.6,
                oversized_name: 0.7,
                "domain_quality": 0.8,
            }
        ),
        encoding="utf-8",
    )
    summary.write_text(
        json.dumps(
            {
                "scores": {},
                "custom_scores": {
                    credential_name: 0.5,
                    credential_field: 0.6,
                    oversized_name: 0.7,
                    "domain_quality": 0.8,
                },
                "overall_score": 0.8,
                "metrics": [],
                "num_trials": 1,
                "num_reward_rows": 1,
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
            }
        ),
        encoding="utf-8",
    )

    result = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert result is not None
    payload = result.metadata["agent_eval"]
    custom_card_ids = [
        card["id"] for card in payload["agents"]["opencode"]["evaluator_cards"] if card["label"].startswith("Custom: ")
    ]
    assert custom_card_ids == ["domain_quality"]
    [raw_reward] = payload["provenance"]["raw_trial_rewards"]["opencode"]
    assert raw_reward["entry_id"] == "case-001"
    assert raw_reward["metric_set"] == "custom-only"
    assert raw_reward["overall"] == 0.8
    assert raw_reward["custom_metrics"] == {"domain_quality": 0.8}
    assert raw_reward["domain_quality"] == 0.8
    serialized = json.dumps(payload)
    assert credential_name not in serialized
    assert credential_field not in serialized
    assert oversized_name not in serialized


def test_legacy_non_mapping_custom_scores_and_lift_degrade_safely(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "legacy-malformed-custom-maps"
    agent_dir = run_dir / "opencode"

    for variant, overall, custom_scores in (
        ("with-skill", 0.8, {"domain_quality": 0.8}),
        ("without-skill", 0.4, "not-a-custom-score-map"),
    ):
        summary = agent_dir / variant / "summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(
            json.dumps(
                {
                    "scores": {},
                    "custom_scores": custom_scores,
                    "overall_score": overall,
                    "metrics": [],
                    "num_trials": 0,
                    "num_reward_rows": 0,
                    "execution_status": "succeeded",
                    "execution_errors": [],
                    "expected_attempts": 0,
                    "scored_attempts": 0,
                }
            ),
            encoding="utf-8",
        )
    (agent_dir / "custom_lift.json").write_text(json.dumps("not-a-custom-lift-map"), encoding="utf-8")

    result = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert result is not None
    payload = result.metadata["agent_eval"]
    [custom_card] = [
        card for card in payload["agents"]["opencode"]["evaluator_cards"] if card["id"] == "domain_quality"
    ]
    assert custom_card["with_skill"] == 0.8
    assert custom_card["baseline"] is None
    assert custom_card["lift"] is None


def test_raw_reward_projection_bulk_stops_when_field_budget_is_full() -> None:
    class ExplodingReward(dict[str, float]):
        def items(self):
            for index in range(97):
                yield f"field-{index:03d}", float(index)
            raise AssertionError("raw reward projection must stop after detecting the exhausted field budget")

    reward = ExplodingReward({f"field-{index:03d}": float(index) for index in range(200)})
    budget = _ReportBudget(raw_rewards_remaining=1)

    projected = _raw_trial_rewards({"rewards": [reward]}, budget)

    assert len(projected[0]) == 96
    assert budget.omitted["raw_reward_fields"] == 104


def test_canonical_payload_bounds_high_cardinality_custom_report_details() -> None:
    metric_count = 100
    trial_count = 100
    custom_scores = {f"custom_metric_{index:03d}": 0.75 for index in range(metric_count)}
    custom_details = {
        metric: {
            "reason": f"representative evidence for {metric} " + ("x" * 2_000),
            "evidence_refs": [{"source": "custom_reward.json", "json_pointer": f"/details/{metric}"}],
        }
        for metric in custom_scores
    }
    rewards = [
        {
            "entry_id": f"case-{index:03d}",
            "security": 1.0,
            "custom_metrics": dict(custom_scores),
            "custom_details": custom_details,
        }
        for index in range(trial_count)
    ]

    payload = build_agent_eval_payload(
        "high-cardinality-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": trial_count,
                "scored_attempts": trial_count,
                "with_skill": {"security": 1.0},
                "custom_with_skill": custom_scores,
                "rewards": rewards,
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    cards = payload["agents"]["codex"]["evaluator_cards"]
    raw_rewards = payload["provenance"]["raw_trial_rewards"]["codex"]
    encoded = json.dumps(payload, separators=(",", ":")).encode()

    assert len(cards) <= 64
    assert all(len(card["evidence"]) <= 16 for card in cards)
    assert sum(len(card["evidence"]) for card in cards) <= 256
    assert all("custom_details" not in reward for reward in raw_rewards)
    assert any(card["evidence"] for card in cards), "representative evidence should survive bounded reporting"
    assert payload["report_truncation"]["truncated"] is True
    assert payload["report_truncation"]["omitted"]["evaluator_cards"] > 0
    assert payload["report_truncation"]["omitted"]["evidence_entries"] > 0
    assert payload["report_truncation"]["payload_budget_bytes"] == 2 * 1024 * 1024
    assert len(encoded) <= payload["report_truncation"]["payload_budget_bytes"]

    html = _render_agent_payload(payload)
    assert "Embedded report details were bounded" in html
    assert "evaluator cards omitted:" in html
    assert str(payload["report_truncation"]["omitted"]["evaluator_cards"]) in html


def test_global_report_budget_prioritizes_best_agent_details() -> None:
    custom_scores = {f"custom_metric_{index:03d}": 0.2 for index in range(80)}
    low_agent_rewards = [
        {
            "entry_id": f"low-{index:03d}",
            "security": 0.1,
            "goal_accuracy": 0.1,
            "custom_metrics": custom_scores,
        }
        for index in range(256)
    ]
    payload = build_agent_eval_payload(
        "multi-agent-budget",
        {
            "aaa": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": len(low_agent_rewards),
                "scored_attempts": len(low_agent_rewards),
                "with_skill": {"security": 0.1, "goal_accuracy": 0.1},
                "custom_with_skill": custom_scores,
                "rewards": low_agent_rewards,
            },
            "zzz": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0, "goal_accuracy": 1.0},
                "rewards": [
                    {
                        "entry_id": "best-case",
                        "security": 1.0,
                        "goal_accuracy": 1.0,
                        "details": {"goal_accuracy": {"reason": "best-agent evidence"}},
                    }
                ],
            },
        },
        use_llm_judge=False,
    )
    assert payload is not None

    assert payload["best_agent"] == "zzz"
    best_cards = payload["agents"]["zzz"]["evaluator_cards"]
    assert best_cards
    assert payload["evaluator_cards"] == best_cards
    assert any(card["evidence"] for card in best_cards)
    assert payload["provenance"]["raw_trial_rewards"]["zzz"]


def test_payload_prunes_oversized_non_best_conditions_before_best_evidence() -> None:
    payload = build_agent_eval_payload(
        "multi-agent-pruning",
        {
            "aaa": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 0.1, "goal_accuracy": 0.1},
                "conditions": {"with_skill": {"diagnostic": "x" * (3 * 1024 * 1024)}},
                "rewards": [{"entry_id": "low-case", "security": 0.1, "goal_accuracy": 0.1}],
            },
            "zzz": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0, "goal_accuracy": 1.0},
                "rewards": [
                    {
                        "entry_id": "best-case",
                        "security": 1.0,
                        "goal_accuracy": 1.0,
                        "details": {"goal_accuracy": {"reason": "best-agent evidence"}},
                    }
                ],
            },
        },
        use_llm_judge=False,
    )
    assert payload is not None

    best_cards = payload["agents"]["zzz"]["evaluator_cards"]
    assert any(card["evidence"] for card in best_cards)
    assert any(card["evidence"] for card in payload["evaluator_cards"])
    assert payload["provenance"]["raw_trial_rewards"]["zzz"]
    assert payload["agents"]["aaa"]["conditions"] == {
        "with_skill": {
            "execution_status": None,
            "execution_errors": None,
            "expected_attempts": 0,
            "scored_attempts": 0,
        }
    }
    assert payload["report_truncation"]["omitted"]["non_best_agent_details"] > 0


def _publication_ready_oversized_condition_payload(*, extra_condition: bool = False) -> dict:
    from skillevaluator.tier3.harbor.metrics import DEFAULT_METRICS

    conditions = {
        "with_skill": {
            "execution_status": "succeeded",
            "execution_errors": [],
            "expected_attempts": 1,
            "scored_attempts": 1,
            "diagnostic": "x" * (3 * 1024 * 1024),
        },
        "without_skill": {
            "execution_status": "succeeded",
            "execution_errors": [],
            "expected_attempts": 1,
            "scored_attempts": 1,
        },
    }
    if extra_condition:
        conditions["forged"] = {"execution_status": "succeeded"}
    payload = build_agent_eval_payload(
        "condition-budget",
        {
            "codex": {
                "model": "test-model",
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 2,
                "scored_attempts": 2,
                "conditions": conditions,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.9),
                "without_skill": dict.fromkeys(DEFAULT_METRICS, 0.4),
                "lift": dict.fromkeys(DEFAULT_METRICS, 0.5),
                "rewards": [{"entry_id": "case-1", **dict.fromkeys(DEFAULT_METRICS, 0.9)}],
                "rewards_baseline": [{"entry_id": "case-1", **dict.fromkeys(DEFAULT_METRICS, 0.4)}],
            }
        },
        dataset=[{"id": "case-1", "expected_skill": "condition-budget"}],
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5, "stop_on_pass": False},
        env_mode="docker",
        evaluated_at="2026-09-12T12:00:00+00:00",
        evaluator_version="1.0.0",
        run_id="condition-budget-run",
        publication_target={
            "skill_name": "condition-budget",
            "skill_digest": "sha256:" + "a" * 64,
            "skill_digest_algorithm": "skill-evaluator-source-tree/2",
        },
        use_llm_judge=False,
    )
    assert payload is not None
    return payload


def test_payload_budget_preserves_publication_condition_truth_fields() -> None:
    payload = _publication_ready_oversized_condition_payload()

    assert agent_eval_publication_evidence_complete(payload) is True
    assert payload["agents"]["codex"]["conditions"] == {
        "with_skill": {
            "execution_status": "succeeded",
            "execution_errors": [],
            "expected_attempts": 1,
            "scored_attempts": 1,
        },
        "without_skill": {
            "execution_status": "succeeded",
            "execution_errors": [],
            "expected_attempts": 1,
            "scored_attempts": 1,
        },
    }


def test_payload_budget_does_not_repair_extra_condition_keys() -> None:
    payload = _publication_ready_oversized_condition_payload(extra_condition=True)

    conditions = payload["agents"]["codex"]["conditions"]
    assert "invalid_condition_shape" in conditions
    assert agent_eval_publication_evidence_complete(payload) is False


def test_non_finite_report_numbers_are_sanitized_before_canonical_json() -> None:
    payload = build_agent_eval_payload(
        "finite-json",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0, "goal_accuracy": 0.5},
                "custom_with_skill": {"unrepresentable": 10**10_000},
                "lift": {"security": float("inf")},
                "conditions": {"with_skill": {"score": float("-inf")}},
                "rewards": [
                    {
                        "entry_id": "case-1",
                        "security": 1.0,
                        "goal_accuracy": float("nan"),
                        "overall": float("inf"),
                        "details": {"goal_accuracy": {"reason": "invalid score"}},
                    }
                ],
            }
        },
        dataset=[{"id": "case-1", "score": float("inf")}],
        comparison={"delta": float("nan")},
        runtime_seconds=float("inf"),
        use_llm_judge=False,
    )
    assert payload is not None

    encoded = json.dumps(payload, allow_nan=False)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded
    assert payload["runtime_seconds"] == 0.0
    assert payload["dataset"][0]["score"] is None
    assert payload["provenance"]["comparison"]["delta"] is None
    goal_card = next(card for card in payload["agents"]["codex"]["evaluator_cards"] if card["id"] == "goal_accuracy")
    assert goal_card["evidence"][0]["score"] is None
    assert not any(card["id"] == "unrepresentable" for card in payload["agents"]["codex"]["evaluator_cards"])
    assert all(
        not isinstance(value, float) or math.isfinite(value)
        for value in (payload["overall_score"], payload["overall_lift"], payload["composite_lift"])
    )

    html = _render_agent_payload(payload)
    assert _embedded_tier3_payload(html)["dataset"][0]["score"] is None


def test_canonical_payload_sanitizes_unsafe_integers_for_browser_json_semantics() -> None:
    safe_integer_metadata = {
        "max_safe": (1 << 53) - 1,
        "min_safe": -((1 << 53) - 1),
        "enabled": True,
    }
    unsafe_integer_metadata = {
        **safe_integer_metadata,
        "too_large": 10**400,
        "too_small": -(10**400),
    }
    payload = build_agent_eval_payload(
        "browser-safe-json",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0},
                "rewards": [
                    {
                        "entry_id": "case-1",
                        "security": 1.0,
                        "overall": 1.0,
                        "metadata": unsafe_integer_metadata,
                    }
                ],
            }
        },
        dataset=[{"id": "case-1", "metadata": unsafe_integer_metadata}],
        use_llm_judge=False,
    )
    assert payload is not None

    canonical_metadata = (
        payload["dataset"][0]["metadata"],
        payload["provenance"]["raw_trial_rewards"]["codex"][0]["metadata"],
    )
    for metadata in canonical_metadata:
        assert metadata["too_large"] is None
        assert metadata["too_small"] is None
        assert metadata["max_safe"] == (1 << 53) - 1
        assert type(metadata["max_safe"]) is int
        assert metadata["min_safe"] == -((1 << 53) - 1)
        assert type(metadata["min_safe"]) is int
        assert metadata["enabled"] is True

    encoded = json.dumps(payload, allow_nan=False)
    browser_payload = json.loads(encoded, parse_int=float)
    dataset_metadata = browser_payload["dataset"][0]["metadata"]
    raw_metadata = browser_payload["provenance"]["raw_trial_rewards"]["codex"][0]["metadata"]

    for metadata in (dataset_metadata, raw_metadata):
        assert metadata["too_large"] is None
        assert metadata["too_small"] is None
        assert metadata["max_safe"] == float((1 << 53) - 1)
        assert metadata["min_safe"] == -float((1 << 53) - 1)
        assert metadata["enabled"] is True


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_invalid_legacy_attempt_threshold_does_not_crash_canonical_report(invalid: float | int) -> None:
    payload = build_agent_eval_payload(
        "invalid-policy-number",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 1.0),
            }
        },
        attempt_policy={"pass_threshold": invalid},
        use_llm_judge=False,
    )

    assert payload is not None
    assert payload["verdict_policy"]["attempt_pass_threshold"] is None
    json.dumps(payload, allow_nan=False)


def test_canonical_report_serializers_disclose_non_finite_numbers() -> None:
    with pytest.raises(ValueError, match="Out of range float values"):
        _compact_json({"score": float("nan")})

    result = ValidationResult(validator_name="AGENT_EVAL", validator_description="Live evaluation")
    result.metadata["agent_eval"] = {"score": float("inf")}
    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result]))

    assert payload["tier3"]["score"] is None
    assert payload["tier3"]["_serialization_truncated"] is True
    assert payload["publication_status"] == "incomplete"


def test_sampled_evidence_carries_lower_bound_metadata_and_honest_wording() -> None:
    rewards = [
        {
            "entry_id": "case-1",
            "security": 1.0,
            "goal_accuracy": 0.5,
            "details": {"goal_accuracy": {"reason": "same sampled evidence"}},
        }
        for _ in range(100)
    ]
    payload = build_agent_eval_payload(
        "sampled-evidence",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 100,
                "scored_attempts": 100,
                "with_skill": {"security": 1.0, "goal_accuracy": 0.5},
                "rewards": rewards,
            }
        },
        use_llm_judge=False,
    )
    assert payload is not None

    goal_card = next(card for card in payload["agents"]["codex"]["evaluator_cards"] if card["id"] == "goal_accuracy")
    assert goal_card["evidence_sampling"] == {
        "truncated": True,
        "counts_are_lower_bounds": True,
        "scanned_trials": 64,
        "total_trials": 100,
        "represented_cases": 1,
        "represented_trials": 64,
    }

    agents_html = _tier3_page(_render_agent_payload(payload), "agents", "dataset")
    assert "&gt;=64 of 100 trials" in agents_html
    assert "1 cases, 64 trials" not in agents_html


def test_escape_heavy_payload_has_bounded_html_and_one_recoverable_canonical_copy() -> None:
    escape_heavy_prompt = "<" * 1_500_000
    payload = build_agent_eval_payload(
        "escape-heavy",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0},
                "rewards": [{"entry_id": "case-1", "security": 1.0}],
            }
        },
        dataset=[{"id": "case-1", "prompt": escape_heavy_prompt}],
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert len(html.encode("utf-8")) <= 4 * 1024 * 1024
    assert html.count('id="tier3-full"') == 1
    assert 'id="tier3-raw-evaluators"' not in html
    assert 'id="tier3-raw-lift"' not in html
    assert 'id="tier3-comparison"' not in html
    assert _embedded_tier3_payload(html)["dataset"][0]["prompt"] == escape_heavy_prompt
    assert "HTML preview omitted" in html
    assert "characters" in html
    # ``notice.items`` once resolved to the dict method and rendered its repr.
    assert re.search(r"HTML preview omitted \d+ characters\.", html)
    assert "built-in method" not in html


def test_canonical_payload_enforces_total_serialized_budget() -> None:
    payload = build_agent_eval_payload(
        "oversized-comparison-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": {"security": 1.0},
                "rewards": [{"entry_id": "case-1", "security": 1.0}],
            }
        },
        comparison={"unrendered_blob": "x" * (3 * 1024 * 1024)},
        use_llm_judge=False,
    )
    assert payload is not None

    encoded = json.dumps(payload, separators=(",", ":")).encode()
    truncation = payload["report_truncation"]

    assert payload["summary"]["execution_status"] == "succeeded"
    assert payload["provenance"]["comparison"] == {}
    assert truncation["truncated"] is True
    assert truncation["omitted"]["comparison_payloads"] == 1
    assert len(encoded) <= truncation["payload_budget_bytes"]


def test_minimal_payload_preserves_score_policy() -> None:
    payload = {
        "summary": {"score_policy": DEFAULT_SCORE_POLICY},
        "score_policy": DEFAULT_SCORE_POLICY,
        "attempt_policy": {
            "score_definition": "x" * (3 * 1024 * 1024),
            "score_policy": DEFAULT_SCORE_POLICY,
        },
    }

    _replace_with_minimal_payload(payload, _ReportBudget())

    assert payload["summary"]["score_policy"] == DEFAULT_SCORE_POLICY
    assert payload["score_policy"] == DEFAULT_SCORE_POLICY
    assert payload["attempt_policy"]["score_policy"] == DEFAULT_SCORE_POLICY
    assert len(payload["attempt_policy"]["score_definition"]) == 1024


def test_unpaired_id_artifact_survives_loader_report_budget_and_html(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260825_120000"
    agent_dir = run_dir / "opencode"
    case_count = 2_400

    for variant, rate, passed_cases in (("with-skill", 1.0, 1), ("without-skill", 0.0, 0)):
        summary_path = agent_dir / variant / "summary.json"
        summary_path.parent.mkdir(parents=True)
        score = rate
        summary_path.write_text(
            json.dumps(
                {
                    "scores": dict.fromkeys(DEFAULT_METRICS, score),
                    "metrics": list(DEFAULT_METRICS),
                    "num_trials": 1,
                    "execution_status": "succeeded",
                    "execution_errors": [],
                    "expected_attempts": 1,
                    "scored_attempts": 1,
                    "overall_score": score,
                    "pass_at_k": {
                        "rate": rate,
                        "passed_cases": passed_cases,
                        "total_cases": 1,
                        "attempts_used": 1,
                        "max_attempts_possible": 1,
                    },
                }
            ),
            encoding="utf-8",
        )

    full_with_ids = [f"with-{index:04d}" for index in range(case_count)]
    full_without_ids = [f"without-{index:04d}" for index in range(case_count)]
    pass_lift_path = agent_dir / "pass_at_k_lift.json"
    pass_lift_path.write_text(
        json.dumps(
            {
                "with_skill": 1.0,
                "without_skill": 0.0,
                "delta": 1.0,
                "paired_comparison": {
                    "pairing_status": "unavailable",
                    "paired_cases": 0,
                    "with_skill_unpaired_case_ids": full_with_ids,
                    "without_skill_unpaired_case_ids": full_without_ids,
                },
            }
        ),
        encoding="utf-8",
    )
    assert pass_lift_path.stat().st_size < 2 * 1024 * 1024

    result = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert result is not None
    payload = result.metadata["agent_eval"]
    paired = payload["agents"]["opencode"]["pass_at_k"]["lift"]["paired_comparison"]
    assert payload["agents"]
    assert payload["pass_at_k"]
    assert paired["with_skill_unpaired_case_count"] == case_count
    assert paired["without_skill_unpaired_case_count"] == case_count
    assert len(paired["with_skill_unpaired_case_ids"]) == 64
    assert len(paired["without_skill_unpaired_case_ids"]) == 64
    assert paired["with_skill_unpaired_case_ids_truncated"] is True
    assert paired["without_skill_unpaired_case_ids_truncated"] is True
    # The canonical payload intentionally carries both a best-agent projection
    # and the top-level pass@k projection, so the omission signal counts both
    # serialized copies that were bounded.
    assert payload["report_truncation"]["omitted"]["unpaired_case_ids"] == 4 * (case_count - 64)
    assert len(json.dumps(payload, separators=(",", ":")).encode()) <= 2 * 1024 * 1024

    html = HTMLReporter(include_timestamp=False).render_all([result])
    assert "Paired comparison unavailable; exact test not computed." in html
    assert "Pass@" in html


def test_standalone_tier3_persists_the_canonical_feedback_payload(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120005"
    _write_summary(run_dir, score=0.2)
    engine_result: dict[str, object] = {"execution_status": "succeeded"}

    render_agent_eval_html_report(
        skill,
        run_dir,
        engine_result=engine_result,
        use_llm_judge=False,
    )
    persisted = json.loads(json.dumps(engine_result))

    assert persisted["tier3_feedback"] == {
        "schema_version": "1.0",
        "conclusions": persisted["tier3_feedback"]["conclusions"],
        "recommendations": persisted["tier3_feedback"]["recommendations"],
        "suggestions": persisted["tier3_feedback"]["suggestions"],
        "suggestions_v2": persisted["tier3_feedback"]["suggestions_v2"],
    }
    assert persisted["tier3_feedback"]["recommendations"]
    assert persisted["tier3_feedback"]["suggestions"]
    assert persisted["tier3_feedback"]["conclusions"]
    assert "agent_eval" not in persisted


def test_rerender_uses_run_owned_dataset_and_evaluator_version(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    (skill / "evals").mkdir(parents=True)
    (skill / "evals" / "evals.json").write_text(
        json.dumps([{"id": "current-1"}, {"id": "current-2"}]),
        encoding="utf-8",
    )
    run_dir = tmp_path / "results" / "20260709_120006"
    _write_summary(run_dir)
    snapshot = build_dataset_snapshot(
        [{"id": "historical-1", "expected_skill": "demo"}],
        evaluator_version="evaluated-version-1.2.3",
    )
    (run_dir / "dataset_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")

    tier3 = agent_eval_result_from_directory(
        skill,
        run_dir,
        use_llm_judge=False,
    )

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["dataset"] == [{"id": "historical-1", "expected_skill": "demo"}]
    assert payload["dataset_summary"] == snapshot["dataset_summary"]
    assert payload["dataset_digest"] == snapshot["dataset_digest"]
    assert payload["evaluator_version"] == "evaluated-version-1.2.3"


@pytest.mark.parametrize("manifest_source", ["absent", "disk", "engine"])
def test_rerender_preserves_legacy_snapshot_dataset_with_corrected_summary(
    tmp_path: Path, manifest_source: str
) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "historical-run"
    _write_summary(run_dir)
    original = (Path(__file__).parents[1] / "fixtures" / "legacy-routing-dataset-snapshot-1.0.json").read_bytes()
    snapshot_path = run_dir / "dataset_snapshot.json"
    snapshot_path.write_bytes(original)
    historical = json.loads(original)
    manifest = {key: value for key, value in historical.items() if key != "dataset"}
    engine_result = {"dataset_snapshot": manifest} if manifest_source == "engine" else None
    if manifest_source == "disk":
        (run_dir / "result.json").write_text(json.dumps({"dataset_snapshot": manifest}), encoding="utf-8")

    tier3 = agent_eval_result_from_directory(skill, run_dir, engine_result=engine_result, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["dataset"] == historical["dataset"]
    expected_summary = {
        "total_tasks": 3,
        "positive_tasks": 1,
        "negative_tasks": 2,
        "unclassified_tasks": 0,
        "source": "dataset",
    }
    assert payload["dataset_summary"] == expected_summary
    assert payload["summary"]["dataset_summary"] == expected_summary
    assert payload["dataset_digest"] == historical["dataset_digest"]
    assert payload["evaluator_version"] == "0.8.0"
    embedded = _embedded_tier3_payload(_render_agent_payload(payload))
    for rendered, original_case in zip(embedded["dataset"], historical["dataset"], strict=True):
        assert original_case.items() <= rendered.items()
    assert embedded["dataset_summary"] == expected_summary
    assert snapshot_path.read_bytes() == original
    if manifest_source == "disk":
        assert json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["dataset_snapshot"] == manifest


@pytest.mark.parametrize("schema_version", [[], {}, "9.9"], ids=["array", "object", "unknown"])
def test_rerender_falls_back_from_invalid_snapshot_schema(tmp_path: Path, schema_version: object) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "historical-run"
    _write_summary(run_dir)
    snapshot = build_dataset_snapshot([{"id": "invalid-snapshot-case"}], evaluator_version="0.8.0")
    snapshot["schema_version"] = schema_version
    snapshot_path = run_dir / "dataset_snapshot.json"
    original = json.dumps(snapshot).encode("utf-8")
    snapshot_path.write_bytes(original)
    fallback = {"id": "fallback-case", "expected_skill": "demo", "should_trigger": False}
    staged = run_dir / "_harbor-tasks" / "fallback-case" / "tests"
    staged.mkdir(parents=True)
    (staged / "entry.json").write_text(json.dumps(fallback), encoding="utf-8")

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["dataset"] == [fallback]
    assert payload["dataset_summary"] == {
        "total_tasks": 1,
        "positive_tasks": 0,
        "negative_tasks": 1,
        "unclassified_tasks": 0,
        "source": "dataset",
    }
    assert snapshot_path.read_bytes() == original


def test_rerender_uses_persisted_publication_identity_after_live_source_changes(tmp_path: Path) -> None:
    from skillevaluator.publication_identity import publication_target_from_path

    skill = tmp_path / "demo"
    skill.mkdir()
    manifest = skill / "SKILL.md"
    manifest.write_text("# evaluated source\n", encoding="utf-8")
    persisted_target = publication_target_from_path(skill)
    assert persisted_target is not None

    run_dir = tmp_path / "results" / "20260709_120009"
    _write_summary(run_dir)
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "publication_target": persisted_target,
            }
        ),
        encoding="utf-8",
    )
    manifest.write_text("# changed after evaluation\n", encoding="utf-8")

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["publication_target"] == persisted_target
    assert payload["summary"]["publication_target"] == persisted_target
    assert payload["run_id"] == run_dir.name
    assert payload["summary"]["run_id"] == run_dir.name
    assert tier3.metadata["publication_target"] == persisted_target
    assert tier3.metadata["run_id"] == run_dir.name


def test_rerender_preserves_persisted_skill_name_when_live_path_is_renamed(tmp_path: Path) -> None:
    from skillevaluator.publication_identity import publication_target_from_path

    original_skill = tmp_path / "demo"
    original_skill.mkdir()
    (original_skill / "SKILL.md").write_text("# evaluated source\n", encoding="utf-8")
    persisted_target = publication_target_from_path(original_skill)
    assert persisted_target is not None

    renamed_skill = original_skill.rename(tmp_path / "renamed")
    run_dir = tmp_path / "results" / "20260709_120012"
    _write_summary(run_dir)
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "publication_target": persisted_target,
            }
        ),
        encoding="utf-8",
    )

    tier3 = agent_eval_result_from_directory(renamed_skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["skill_name"] == persisted_target["skill_name"] == "demo"
    assert payload["summary"]["skill_name"] == "demo"


def test_rerender_rejects_canonical_target_when_run_marks_identity_conflict(tmp_path: Path) -> None:
    from skillevaluator.publication_identity import publication_target_from_path
    from skillevaluator.reporting.base import assess_tier3_evidence

    skill = tmp_path / "demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# evaluated source\n", encoding="utf-8")
    run_start_target = publication_target_from_path(skill)
    assert run_start_target is not None
    run_end_target = {**run_start_target, "skill_digest": "sha256:" + "f" * 64}

    run_dir = tmp_path / "results" / "20260709_120010"
    _write_summary(run_dir)
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "publication_target": run_start_target,
                "publication_target_conflict": {
                    "run_start": run_start_target,
                    "run_end": run_end_target,
                },
            }
        ),
        encoding="utf-8",
    )

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["publication_target"] is None
    assert payload["summary"]["publication_target"] is None
    assert payload["publication_target_conflict"] == "source changed during evaluation"
    assert payload["summary"]["publication_target_conflict"] == "source changed during evaluation"
    assert "publication_target" not in tier3.metadata
    assert tier3.metadata["publication_target_conflict"] == "source changed during evaluation"
    assert tier3.metadata["run_id"] == run_dir.name
    assessment = assess_tier3_evidence([tier3], payload, expected_skill_name="demo")
    assert assessment.evidence_complete is False
    assert assessment.reason == "Tier 3 source identity changed during evaluation."
    report = json.loads(JSONReporter(include_timestamp=False).render_all([tier3]))
    assert report["results"][0]["publication_target_conflict"] == "source changed during evaluation"


def test_rerender_reports_runtime_context_conflict_without_claiming_source_mutation(tmp_path: Path) -> None:
    from skillevaluator.publication_identity import publication_target_from_path
    from skillevaluator.reporting.base import assess_tier3_evidence

    skill = tmp_path / "demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# evaluated source\n", encoding="utf-8")
    run_start_target = publication_target_from_path(skill)
    assert run_start_target is not None

    run_dir = tmp_path / "results" / "20260709_120013"
    _write_summary(run_dir)
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "publication_target": None,
                "publication_target_conflict": {
                    "run_start": run_start_target,
                    "run_end": None,
                    "reason_code": "runtime_context_outside_publication_target",
                },
            }
        ),
        encoding="utf-8",
    )

    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    marker = "runtime context is not bound to publication target"
    assert payload["publication_target"] is None
    assert payload["summary"]["publication_target"] is None
    assert payload["publication_target_conflict"] == marker
    assert payload["summary"]["publication_target_conflict"] == marker
    assert "publication_target" not in tier3.metadata
    assert tier3.metadata["publication_target_conflict"] == marker
    assessment = assess_tier3_evidence([tier3], payload, expected_skill_name="demo")
    assert assessment.evidence_complete is False
    assert assessment.reason == "Tier 3 runtime context is not bound to the publication target."
    report = json.loads(JSONReporter(include_timestamp=False).render_all([tier3]))
    assert report["results"][0]["publication_target_conflict"] == marker


def test_rerender_does_not_replace_malformed_persisted_identity_with_engine_claim(tmp_path: Path) -> None:
    from skillevaluator.publication_identity import publication_target_from_path

    skill = tmp_path / "demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# evaluated source\n", encoding="utf-8")
    engine_target = publication_target_from_path(skill)
    assert engine_target is not None

    run_dir = tmp_path / "results" / "20260709_120011"
    _write_summary(run_dir)
    (run_dir / "result.json").write_text("{not-json", encoding="utf-8")

    tier3 = agent_eval_result_from_directory(
        skill,
        run_dir,
        engine_result={
            "run_id": run_dir.name,
            "publication_target": engine_target,
        },
        use_llm_judge=False,
    )

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["publication_target"] is None
    assert payload["summary"]["publication_target"] is None
    assert payload["run_id"] is None
    assert payload["summary"]["run_id"] is None
    assert "publication_target" not in tier3.metadata
    assert "run_id" not in tier3.metadata


def test_legacy_rerender_does_not_claim_current_dataset_or_reader_version(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    (skill / "evals").mkdir(parents=True)
    (skill / "evals" / "evals.json").write_text(
        json.dumps([{"id": "current-1"}, {"id": "current-2"}]),
        encoding="utf-8",
    )
    run_dir = tmp_path / "results" / "20260709_120007"
    _write_summary(run_dir)

    tier3 = agent_eval_result_from_directory(
        skill,
        run_dir,
        use_llm_judge=False,
    )

    assert tier3 is not None
    payload = tier3.metadata["agent_eval"]
    assert payload["dataset"] == []
    assert payload["dataset_summary"]["source"] == "unavailable"
    assert payload["dataset_digest"] is None
    assert payload["evaluator_version"] is None


def test_standalone_failed_tier3_report_shows_error_without_score(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120001"
    _write_summary(run_dir, status="failed", errors=["No Harbor job result"])

    report = render_agent_eval_html_report(skill, run_dir, use_llm_judge=False)
    html = report.read_text(encoding="utf-8")

    assert "No Harbor job result" in html
    assert "Quality measurements unavailable" in html
    assert ">N/A<" in html
    assert "Default agent is the top performer" not in html
    assert 'onclick="tier3CopyText(this, "' not in html


def test_view_regenerates_missing_report_with_canonical_renderer(monkeypatch, tmp_path: Path) -> None:
    from skillevaluator.tier3 import commands

    skill = tmp_path / "demo"
    skill.mkdir()
    results_root = tmp_path / "results"
    run_dir = results_root / skill.name / "20260709_120002"
    run_dir.mkdir(parents=True)
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(
        json.dumps({"run_id": run_dir.name}),
        encoding="utf-8",
    )
    (results_root / skill.name / "latest").symlink_to(run_dir.name)
    calls: list[tuple[Path, Path]] = []

    def render(skill_path: Path, target: Path, **_kwargs) -> Path:
        calls.append((skill_path, target))
        report = target / "report.html"
        report.write_text("<html>canonical</html>", encoding="utf-8")
        return report

    monkeypatch.setattr(commands, "render_agent_eval_html_report", render)
    monkeypatch.setattr(commands.webbrowser, "open", lambda _uri: True)

    report = commands.view_results(skill, results_dir=results_root)

    assert calls == [(skill, run_dir)]
    assert report.read_text(encoding="utf-8") == "<html>canonical</html>"


def test_legacy_tier3_html_renderer_is_removed() -> None:
    package_root = Path(__file__).parents[2] / "src" / "skillevaluator"

    assert not (package_root / "tier3" / "harbor" / "html_report.py").exists()
    for source in package_root.rglob("*.py"):
        assert "generate_html_report" not in source.read_text(encoding="utf-8")


def test_generic_report_sections_match_executed_tier_combinations(tmp_path: Path) -> None:
    tier1 = ValidationResult(validator_name="Schema Check", validator_description="Tier 1")
    tier1.add_success("schema", "valid")
    tier2 = ValidationResult(validator_name="Similarity Check", validator_description="Tier 2")
    tier2.add_success("similarity", "no duplicates")

    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120003"
    _write_summary(run_dir)
    tier3 = agent_eval_result_from_directory(skill, run_dir, use_llm_judge=False)
    assert tier3 is not None

    cases = (
        ([tier1], {"tier1"}),
        ([tier2], {"tier2"}),
        ([tier1, tier2], {"tier1", "tier2"}),
        ([tier3], {"tier3"}),
        ([tier1, tier2, tier3], {"tier1", "tier2", "tier3"}),
    )
    for results, expected in cases:
        html = HTMLReporter(include_timestamp=False).render_all(results)
        rendered = set(re.findall(r'data-target-tab="(tier[123])"', html))
        assert rendered == expected


def test_partial_pass_at_k_case_without_attempts_skipped_still_renders(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    run_dir = tmp_path / "results" / "20260709_120004"
    _write_summary(run_dir)
    summary_path = run_dir / "opencode" / "with-skill" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["pass_at_k"] = {
        "cases": {
            "case-001": {
                "attempts": [{"attempt": 1, "score": 1.0}],
                "attempts_used": 1,
                "attempts_missing": 0,
                "best_score": 1.0,
                "passed": True,
                "first_pass_attempt": 1,
            }
        }
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    report = render_agent_eval_html_report(skill, run_dir, use_llm_judge=False)

    assert "Attempt Details" in report.read_text(encoding="utf-8")


def test_pass_at_k_uncertainty_and_paired_evidence_render() -> None:
    payload = build_agent_eval_payload(
        "paired-evidence-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 8,
                "scored_attempts": 8,
                "overall_with_skill": 0.75,
                "overall_without_skill": 0.5,
                "pass_with_skill": {
                    "rate": 0.75,
                    "rate_interval": {"lower": 0.3006, "upper": 0.9544},
                    "passed_cases": 3,
                    "total_cases": 4,
                    "attempts_used": 4,
                    "max_attempts_possible": 4,
                },
                "pass_without_skill": {
                    "rate": 0.5,
                    "rate_interval": {"lower": 0.15, "upper": 0.85},
                    "passed_cases": 2,
                    "total_cases": 4,
                    "attempts_used": 4,
                    "max_attempts_possible": 4,
                },
                "pass_lift": {
                    "delta": 0.25,
                    "paired_comparison": {
                        "pairing_status": "complete",
                        "paired_cases": 4,
                        "with_skill_only_pass": 1,
                        "without_skill_only_pass": 0,
                        "both_pass": 2,
                        "neither_pass": 1,
                        "discordant_cases": 1,
                        "paired_rate_delta": 0.25,
                        "mcnemar_exact": {
                            "p_value": 1.0,
                            "p_value_text": "1",
                            "minimum_attainable_p_value": 1.0,
                            "minimum_attainable_p_value_text": "1",
                            "resolution_limited_at_alpha_0_05": True,
                        },
                    },
                },
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert "30%\u201395%" in html
    assert "15%\u201385%" in html
    assert "skill-only passes 1" in html
    assert "baseline-only passes 0" in html
    assert "Pairing: complete" in html
    assert "Paired pass-rate delta: +25.0%" in html
    assert "Exact McNemar p=1" in html
    assert "Minimum attainable p with 1 observed discordant pair:" in html
    assert "resolution-limited at \N{GREEK SMALL LETTER ALPHA}=0.05" in html


def _render_paired_comparison(paired_comparison: object) -> str:
    payload = build_agent_eval_payload(
        "paired-sanitization-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 2,
                "scored_attempts": 2,
                "overall_with_skill": 1.0,
                "overall_without_skill": 0.0,
                "pass_with_skill": {"rate": 1.0, "passed_cases": 1, "total_cases": 1},
                "pass_without_skill": {"rate": 0.0, "passed_cases": 0, "total_cases": 1},
                "pass_lift": {"delta": 1.0, "paired_comparison": paired_comparison},
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None
    return _render_agent_payload(payload)


@pytest.mark.parametrize("paired_comparison", [[1], "bad"], ids=["list", "string"])
def test_pass_at_k_render_drops_nonmapping_paired_comparison(paired_comparison: object) -> None:
    html = _render_paired_comparison(paired_comparison)
    retained = _embedded_tier3_payload(html)

    assert "Paired cases:" not in html
    assert "Exact McNemar p=" not in html
    assert retained["agents"]["codex"]["pass_at_k"]["lift"]["paired_comparison"] == paired_comparison


@pytest.mark.parametrize(
    "mcnemar_exact",
    [
        [1],
        "bad",
        {},
        {"p_value": None},
        {"p_value": "bad"},
        {"p_value": []},
        {"p_value": {}},
    ],
    ids=["list", "string", "missing", "none", "numeric-string", "nested-list", "nested-mapping"],
)
def test_pass_at_k_render_drops_malformed_mcnemar_exact(mcnemar_exact: object) -> None:
    html = _render_paired_comparison(
        {
            "pairing_status": "complete",
            "paired_cases": 1,
            "with_skill_only_pass": 1,
            "without_skill_only_pass": 0,
            "both_pass": 0,
            "neither_pass": 0,
            "discordant_cases": 1,
            "paired_rate_delta": 1.0,
            "mcnemar_exact": mcnemar_exact,
        }
    )

    assert "Paired cases: 1" in html
    assert "Exact McNemar p=" not in html


@pytest.mark.parametrize(
    "minimum_attainable_p_value",
    [None, "bad", [], {}],
    ids=["none", "string", "list", "mapping"],
)
def test_pass_at_k_render_drops_malformed_minimum_attainable_probability(
    minimum_attainable_p_value: object,
) -> None:
    html = _render_paired_comparison(
        {
            "pairing_status": "complete",
            "paired_cases": 1,
            "with_skill_only_pass": 1,
            "without_skill_only_pass": 0,
            "both_pass": 0,
            "neither_pass": 0,
            "discordant_cases": 1,
            "paired_rate_delta": 1.0,
            "mcnemar_exact": {
                "p_value": 1.0,
                "p_value_text": "1",
                "minimum_attainable_p_value": minimum_attainable_p_value,
            },
        }
    )

    assert "Exact McNemar p=1." in html
    assert "Minimum attainable p" not in html


def test_pass_at_k_render_preserves_valid_underflow_and_omission_contract() -> None:
    html = _render_paired_comparison(
        {
            "pairing_status": "complete",
            "paired_cases": 15_000,
            "with_skill_only_pass": 15_000,
            "without_skill_only_pass": 0,
            "both_pass": 0,
            "neither_pass": 0,
            "discordant_cases": 15_000,
            "paired_rate_delta": 1.0,
            "mcnemar_exact": {
                "p_value": None,
                "p_value_text": "1.395e-4515",
                "p_value_exact": None,
                "p_value_exact_omitted": True,
                "p_value_exact_omitted_reason": "decimal_digit_limit",
                "p_value_numeric_underflow": True,
                "minimum_attainable_p_value": None,
                "minimum_attainable_p_value_text": "1.395e-4515",
                "minimum_attainable_p_value_exact": None,
                "minimum_attainable_p_value_exact_omitted": True,
                "minimum_attainable_p_value_exact_omitted_reason": "decimal_digit_limit",
                "minimum_attainable_p_value_numeric_underflow": True,
                "resolution_limited_at_alpha_0_05": False,
            },
        }
    )
    embedded = _embedded_tier3_payload(html)
    exact = embedded["agents"]["codex"]["pass_at_k"]["lift"]["paired_comparison"]["mcnemar_exact"]

    assert "Exact McNemar p=1.395e-4515." in html
    assert exact["p_value"] is None
    assert exact["minimum_attainable_p_value"] is None
    assert exact["p_value_exact"] is None
    assert exact["minimum_attainable_p_value_exact"] is None
    assert exact["p_value_exact_omitted"] is True
    assert exact["minimum_attainable_p_value_exact_omitted"] is True


@pytest.mark.parametrize(
    ("p_value_text", "underflow_flag"),
    [("0.5", True), ("0", True), ("1e-5000", False), ("1e-5000", None)],
    ids=["representable", "zero", "false-flag", "missing-flag"],
)
def test_pass_at_k_render_rejects_false_mcnemar_underflow(
    p_value_text: str,
    underflow_flag: bool | None,
) -> None:
    mcnemar_exact: dict[str, object] = {
        "p_value": None,
        "p_value_text": p_value_text,
    }
    if underflow_flag is not None:
        mcnemar_exact["p_value_numeric_underflow"] = underflow_flag
    html = _render_paired_comparison(
        {
            "pairing_status": "complete",
            "paired_cases": 1,
            "with_skill_only_pass": 1,
            "without_skill_only_pass": 0,
            "both_pass": 0,
            "neither_pass": 0,
            "discordant_cases": 1,
            "mcnemar_exact": mcnemar_exact,
        }
    )

    assert "Exact McNemar p=" not in html


@pytest.mark.parametrize(
    ("minimum_text", "underflow_flag"),
    [("0.5", True), ("0", True), ("1e-5000", False), ("1e-5000", None)],
    ids=["representable", "zero", "false-flag", "missing-flag"],
)
def test_pass_at_k_render_rejects_false_minimum_attainable_underflow(
    minimum_text: str,
    underflow_flag: bool | None,
) -> None:
    mcnemar_exact: dict[str, object] = {
        "p_value": 1.0,
        "p_value_text": "1",
        "minimum_attainable_p_value": None,
        "minimum_attainable_p_value_text": minimum_text,
    }
    if underflow_flag is not None:
        mcnemar_exact["minimum_attainable_p_value_numeric_underflow"] = underflow_flag
    html = _render_paired_comparison(
        {
            "pairing_status": "complete",
            "paired_cases": 1,
            "with_skill_only_pass": 1,
            "without_skill_only_pass": 0,
            "both_pass": 0,
            "neither_pass": 0,
            "discordant_cases": 1,
            "mcnemar_exact": mcnemar_exact,
        }
    )

    assert "Exact McNemar p=1." in html
    assert "Minimum attainable p" not in html


@pytest.mark.parametrize(
    "paired_comparison",
    [
        {
            "pairing_status": "partial",
            "paired_cases": 1,
            "with_skill_only_pass": 1,
            "without_skill_only_pass": 0,
            "both_pass": 0,
            "neither_pass": 0,
            "discordant_cases": 1,
            "mcnemar_exact": {"p_value": 1.0, "p_value_text": "1"},
        },
        {
            "pairing_status": "complete",
            "paired_cases": 1,
            "with_skill_only_pass": 10,
            "without_skill_only_pass": 5,
            "both_pass": 10,
            "neither_pass": 5,
            "discordant_cases": 15,
            "mcnemar_exact": {"p_value": 1.0, "p_value_text": "1"},
        },
        {
            "pairing_status": "complete",
            "paired_cases": 1,
            "with_skill_only_pass": 1,
            "without_skill_only_pass": 0,
            "both_pass": 0,
            "neither_pass": 0,
            "discordant_cases": 99,
            "mcnemar_exact": {"p_value": 1.0, "p_value_text": "1"},
        },
    ],
    ids=["partial", "outcome-sum", "discordant-sum"],
)
def test_pass_at_k_render_drops_exact_test_for_inconsistent_pairing(
    paired_comparison: dict[str, object],
) -> None:
    html = _render_paired_comparison(paired_comparison)

    assert "Exact McNemar p=" not in html


def test_pass_at_k_render_derives_paired_delta_from_validated_outcomes() -> None:
    html = _render_paired_comparison(
        {
            "pairing_status": "complete",
            "paired_cases": 4,
            "with_skill_only_pass": 1,
            "without_skill_only_pass": 0,
            "both_pass": 2,
            "neither_pass": 1,
            "discordant_cases": 1,
            "paired_rate_delta": -1.0,
            "mcnemar_exact": {"p_value": 1.0, "p_value_text": "1"},
        }
    )
    embedded = _embedded_tier3_payload(html)
    paired = embedded["agents"]["codex"]["pass_at_k"]["lift"]["paired_comparison"]

    assert "Paired pass-rate delta: +25.0%." in html
    assert paired["paired_rate_delta"] == -1.0  # Export preserves original; visible delta above is validated.


def test_pass_at_k_render_preserves_rounded_subnormal_mcnemar_probability() -> None:
    pair_count = 1_024
    case_ids = [f"case-{index}" for index in range(pair_count)]
    paired = _paired_pass_comparison(
        {
            "total_cases": pair_count,
            "cases": {case_id: {"passed": True} for case_id in case_ids},
        },
        {
            "total_cases": pair_count,
            "cases": {case_id: {"passed": False} for case_id in case_ids},
        },
    )

    html = _render_paired_comparison(paired)

    assert paired["mcnemar_exact"]["p_value_text"] == "1.112536929e-308"
    assert "Exact McNemar p=1.112536929e-308." in html
    assert "Minimum attainable p with 1024 observed discordant pairs: 1.112536929e-308." in html


def test_pass_at_k_render_preserves_adjacent_subnormal_mcnemar_probability() -> None:
    pair_count = 1_079
    case_ids = [f"case-{index}" for index in range(pair_count)]
    paired = _paired_pass_comparison(
        {
            "total_cases": pair_count,
            "cases": {case_id: {"passed": index < pair_count - 1} for index, case_id in enumerate(case_ids)},
        },
        {
            "total_cases": pair_count,
            "cases": {case_id: {"passed": index == pair_count - 1} for index, case_id in enumerate(case_ids)},
        },
    )
    expected_text = paired["mcnemar_exact"]["p_value_text"]

    html = _render_paired_comparison(paired)

    assert f"Exact McNemar p={expected_text}." in html


def test_pass_at_k_render_preserves_exact_subnormal_mcnemar_probability() -> None:
    pair_count = 1_086
    case_ids = [f"case-{index}" for index in range(pair_count)]
    with_skill_cases = {case_id: {"passed": index < 1_085} for index, case_id in enumerate(case_ids)}
    without_skill_cases = {case_id: {"passed": index == 1_085} for index, case_id in enumerate(case_ids)}
    paired = _paired_pass_comparison(
        {"total_cases": pair_count, "cases": with_skill_cases},
        {"total_cases": pair_count, "cases": without_skill_cases},
    )

    payload = build_agent_eval_payload(
        "subnormal-mcnemar-probability-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": pair_count * 2,
                "scored_attempts": pair_count * 2,
                "overall_with_skill": 1.0,
                "overall_without_skill": 0.0,
                "pass_with_skill": {
                    "rate": 1_085 / pair_count,
                    "passed_cases": 1_085,
                    "total_cases": pair_count,
                },
                "pass_without_skill": {
                    "rate": 1 / pair_count,
                    "passed_cases": 1,
                    "total_cases": pair_count,
                },
                "pass_lift": {
                    "delta": 1_084 / pair_count,
                    "paired_comparison": paired,
                },
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert paired["mcnemar_exact"]["p_value_text"] == "2.622311314e-324"
    assert "Exact McNemar p=2.622311314e-324." in html
    assert "4.940656458e-324" not in html


def test_pass_at_k_render_preserves_narrow_intervals_and_small_paired_delta() -> None:
    payload = build_agent_eval_payload(
        "adaptive-pass-evidence-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 20_000,
                "scored_attempts": 20_000,
                "overall_with_skill": 0.5,
                "overall_without_skill": 0.5,
                "pass_with_skill": {
                    "rate": 0.0,
                    "rate_interval": {"lower": 0.0, "upper": 0.0038},
                    "passed_cases": 0,
                    "total_cases": 1_000,
                },
                "pass_without_skill": {
                    "rate": 1.0,
                    "rate_interval": {"lower": 0.9962, "upper": 1.0},
                    "passed_cases": 1_000,
                    "total_cases": 1_000,
                },
                "pass_lift": {
                    "delta": -1.0,
                    "paired_comparison": {
                        "pairing_status": "complete",
                        "paired_cases": 10_000,
                        "with_skill_only_pass": 1,
                        "without_skill_only_pass": 0,
                        "both_pass": 0,
                        "neither_pass": 9_999,
                        "discordant_cases": 1,
                        "paired_rate_delta": 0.0001,
                    },
                },
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert "0%\u20130.38%" in html
    assert "99.62%\u2013100%" in html
    assert "Paired pass-rate delta: +0.01%" in html


def test_pass_at_k_render_preserves_sub_basis_point_endpoint_uncertainty() -> None:
    payload = build_agent_eval_payload(
        "endpoint-precision-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 200_000,
                "scored_attempts": 200_000,
                "overall_with_skill": 0.5,
                "overall_without_skill": 0.5,
                "pass_with_skill": {
                    "rate": 0.0,
                    "rate_interval": {"lower": 0.0, "upper": 0.000038413},
                    "passed_cases": 0,
                    "total_cases": 100_000,
                },
                "pass_without_skill": {
                    "rate": 1.0,
                    "rate_interval": {"lower": 0.999961587, "upper": 1.0},
                    "passed_cases": 100_000,
                    "total_cases": 100_000,
                },
                "pass_lift": {
                    "delta": -1.0,
                    "paired_comparison": {
                        "pairing_status": "complete",
                        "paired_cases": 25_000,
                        "with_skill_only_pass": 1,
                        "without_skill_only_pass": 0,
                        "both_pass": 0,
                        "neither_pass": 24_999,
                        "discordant_cases": 1,
                        "paired_rate_delta": 1 / 25_000,
                    },
                },
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert "0%\u20130.004%" in html
    assert "99.996%\u2013100%" in html
    assert "Paired pass-rate delta: +0.004%" in html


def test_pass_at_k_render_preserves_distinct_central_high_n_wilson_bounds() -> None:
    interval = _wilson_score_interval(50_000, 100_000)
    assert interval is not None
    payload = build_agent_eval_payload(
        "central-interval-precision-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 200_000,
                "scored_attempts": 200_000,
                "overall_with_skill": 0.5,
                "overall_without_skill": 0.5,
                "pass_with_skill": {
                    "rate": 0.5,
                    "rate_interval": interval,
                    "passed_cases": 50_000,
                    "total_cases": 100_000,
                },
                "pass_without_skill": {
                    "rate": 0.5,
                    "rate_interval": interval,
                    "passed_cases": 50_000,
                    "total_cases": 100_000,
                },
                "pass_lift": {"delta": 0.0},
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert "49.7%\u201350.3%" in html
    assert "50%\u201350%" not in html


def test_pass_at_k_final_column_has_a_narrow_viewport_scroll_contract() -> None:
    payload = build_agent_eval_payload(
        "responsive-pass-evidence-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 2,
                "scored_attempts": 2,
                "overall_with_skill": 1.0,
                "overall_without_skill": 0.0,
                "pass_with_skill": {"rate": 1.0, "passed_cases": 1, "total_cases": 1},
                "pass_without_skill": {"rate": 0.0, "passed_cases": 0, "total_cases": 1},
                "pass_lift": {"delta": 1.0},
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)
    region = re.search(
        r'<div class="table-scroll" tabindex="0" role="region" '
        r'aria-label="Pass at K summary table">(?P<table>.*?)</div>',
        html,
        re.DOTALL,
    )

    assert region is not None
    assert 'class="summary-table pass-at-k-table"' in region.group("table")
    assert re.search(r"<th>Pass-rate difference</th>\s*</tr>", region.group("table"))
    assert "Pass@1 (supporting reliability)" in html
    assert "attempt passes at Overall ≥ 0.50 when no required goal or security check fails." in html
    number_key = re.search(r'<details[^>]*id="tier3-number-key">(.*?)</details>', html, re.DOTALL)
    assert number_key is not None
    assert "<summary>What each number means</summary>" in number_key.group(1)
    lift_note = re.search(r"<li><strong>Skill Lift</strong>:(.*?)</li>", number_key.group(1), re.DOTALL)
    assert lift_note is not None
    assert text_content(lift_note.group(1)).strip().startswith(SKILL_LIFT_DEFINITION.removeprefix("Skill Lift "))
    assert '<a href="#tier3-number-key">How lift is measured</a>' in html
    assert ".table-scroll { max-width: 100%; overflow-x: auto;" in html
    assert ".pass-at-k-table { min-width: 720px; }" in html


@pytest.mark.parametrize(
    "mode,baseline,expected",
    [
        ("skipped", {}, "N/A"),
        ("skipped", {"attempts_used": 0, "max_attempts_possible": 0}, "N/A"),
        ("skipped", {"rate": 0.0}, "N/A"),
        ("fresh", {"attempts_used": 0, "max_attempts_possible": 0}, "N/A"),
        ("fresh", {"rate": None}, "N/A"),
        ("fresh", {"rate": 0.0, "passed_cases": 0, "total_cases": 1}, "0%"),
        ("fresh", {"rate": 1.0, "passed_cases": 1, "total_cases": 1}, "100%"),
    ],
)
def test_supporting_baseline_pass_rate_distinguishes_unavailable_from_observed_zero(mode, baseline, expected):
    # The retained skipped-baseline result has {}, which the canonical loader
    # normalizes to zero attempt counters without supplying an observed rate.
    payload = build_agent_eval_payload(
        "supporting-pass-rate",
        {
            "opencode": {
                "execution_status": "succeeded",
                "expected_attempts": 1,
                "scored_attempts": 1,
                "with_skill": dict.fromkeys(DEFAULT_METRICS, 1.0),
                "pass_with_skill": {"rate": 1.0, "passed_cases": 1, "total_cases": 1},
                "pass_without_skill": baseline,
            }
        },
        run_config={"baseline": {"mode": mode}},
        use_llm_judge=False,
    )
    assert payload is not None
    html = _render_agent_payload(payload)
    table = re.search(r'<table class="summary-table pass-at-k-table".*?</table>', html, re.DOTALL)
    assert table is not None
    baseline_row = re.search(r"<td>Without skill</td>\s*<td>(.*?)</td>", table.group(), re.DOTALL)
    assert baseline_row is not None
    assert baseline_row.group(1).strip() == expected
    assert baseline.get("rate") == payload["agents"]["opencode"]["pass_at_k"]["without_skill"].get("rate")


def test_shared_metric_pass_lift_is_labelled_separately_from_arm_rates() -> None:
    from skillevaluator.reporting.summary_copy import pass_at_k_summary
    from skillevaluator.tier3.harbor.collector import _shared_metric_pass_lift
    from skillevaluator.tier3.harbor.metrics import DEFAULT_METRIC_SET, DEFAULT_METRICS, DEFAULT_SCORE_POLICY

    with_skill_reward = {
        **dict.fromkeys(DEFAULT_METRICS, 0.4),
        "entry_id": "case-1",
        "metric_set": DEFAULT_METRIC_SET,
        "score_policy": DEFAULT_SCORE_POLICY,
        "details": {"skill_execution": {"activation": {"passed": True, "score": 1.0}}},
    }
    with_skill_reward["skill_execution"] = 1.0
    with_skill_reward["skill_efficiency"] = 1.0
    without_skill_reward = {
        **dict.fromkeys(DEFAULT_METRICS, 0.4),
        "entry_id": "case-1",
        "metric_set": DEFAULT_METRIC_SET,
        "score_policy": DEFAULT_SCORE_POLICY,
        "skill_execution": None,
        "skill_efficiency": None,
        "details": {
            "skill_execution": {"score": None, "status": "not_applicable"},
            "skill_efficiency": {"score": None, "status": "not_applicable"},
        },
    }
    shared_lift = _shared_metric_pass_lift(
        [with_skill_reward],
        [without_skill_reward],
        n_attempts=1,
        pass_threshold=0.5,
        stop_on_pass=False,
        expected_cases=1,
        expected_case_ids=["case-1"],
    )
    assert shared_lift["basis"] == "shared_metrics"
    assert shared_lift["with_skill"] == shared_lift["without_skill"] == 0.0

    pass_at_k = {
        "with_skill": {"k": 1, "pass_threshold": 0.5, "rate": 1.0, "passed_cases": 1, "total_cases": 1},
        "without_skill": {"k": 1, "pass_threshold": 0.5, "rate": 0.0, "passed_cases": 0, "total_cases": 1},
        "lift": shared_lift,
    }
    summary = pass_at_k_summary(pass_at_k, {"max_attempts": 1, "pass_threshold": 0.5})
    assert summary is not None
    assert "with skill 100.0%, without skill 0.0%" in summary
    assert "Pass-rate difference +100.0 percentage points" in summary
    assert "Shared-metric pass-rate difference +0.0 percentage points" in summary

    payload = build_agent_eval_payload(
        "shared-metric-pass-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 2,
                "scored_attempts": 2,
                "overall_with_skill": 0.64,
                "overall_without_skill": 0.4,
                "pass_with_skill": pass_at_k["with_skill"],
                "pass_without_skill": pass_at_k["without_skill"],
                "pass_lift": shared_lift,
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None
    html = _render_agent_payload(payload)
    assert "Shared-metric pass-rate difference: +0 percentage points (with skill 0%, without skill 0%)." in html
    assert "<td>With skill</td>" in html and "<td>100%</td>" in html
    assert "<td>Without skill</td>" in html and "<td>0%</td>" in html


def test_unavailable_pairing_does_not_render_a_zero_evidence_row() -> None:
    payload = build_agent_eval_payload(
        "unpaired-evidence-demo",
        {
            "codex": {
                "execution_status": "succeeded",
                "execution_errors": [],
                "expected_attempts": 2,
                "scored_attempts": 2,
                "overall_with_skill": 1.0,
                "overall_without_skill": 0.0,
                "pass_with_skill": {"rate": 1.0, "passed_cases": 1, "total_cases": 1},
                "pass_without_skill": {"rate": 0.0, "passed_cases": 0, "total_cases": 1},
                "pass_lift": {
                    "delta": 1.0,
                    "paired_comparison": {"pairing_status": "unavailable", "paired_cases": 0},
                },
            }
        },
        attempt_policy={"max_attempts": 1, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    assert payload is not None

    html = _render_agent_payload(payload)

    assert "Paired cases: 0" not in html
    assert "Paired comparison unavailable; exact test not computed." in html
