# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from collections.abc import Callable

import pytest
from test_behavior_evidence import _evidence_section, _load_harbor_template_module, _trajectory_with_late_write

from skillevaluator.tier3.eval_core import atif_helpers
from skillevaluator.tier3.eval_core.atif_helpers import build_conversation_summary

METRICS = ("accuracy", "goal_accuracy", "behavior_check")


def test_bundle_shape_has_all_metrics_and_fields() -> None:
    bundles = atif_helpers.build_metric_evidence_bundles(
        _trajectory_with_late_write(),
        "Update the suite for GPU execution.",
        ground_truth="A GPU test file is written to /workspace/output/.",
        expected_behavior=["The agent writes a GPU engine test."],
    )
    assert set(bundles) == set(METRICS)
    for metric in METRICS:
        b = bundles[metric]
        assert isinstance(b["prompt_evidence"], str) and b["prompt_evidence"].strip()
        assert isinstance(b["evidence_refs"], list)
        assert set(b["omitted"]) >= {"count", "truncated", "reason"}


def test_late_write_survives_into_accuracy_and_goal_evidence() -> None:
    traj = _trajectory_with_late_write()
    old = build_conversation_summary(traj, "question")[:3000]
    assert "test_gpu_engine_selection.py" not in old  # old judge would miss it

    bundles = atif_helpers.build_metric_evidence_bundles(
        traj, "question", ground_truth="GPU test written", expected_behavior=["writes GPU test"]
    )
    for metric in ("accuracy", "goal_accuracy", "behavior_check"):
        assert "test_gpu_engine_selection.py" in bundles[metric]["prompt_evidence"], metric


def test_over_budget_sets_truncated_and_reason_not_silent() -> None:
    steps = [{"source": "user", "message": "go"}]
    for i in range(60):
        steps.append({
            "source": "agent",
            "message": f"step {i} " + ("y" * 1200),
            "tool_calls": [{
                "tool_call_id": f"t{i}", "function_name": "bash",
                "arguments": {"command": f"echo {i} " + ("z" * 1200)},
            }],
            "observation": {"results": [{"source_call_id": f"t{i}", "content": "out " + ("w" * 1200)}]},
        })
    steps.append({"source": "agent", "message": "FINAL_MARKER done"})
    bundles = atif_helpers.build_metric_evidence_bundles({"steps": steps}, "q", ground_truth="gt")
    goal = bundles["goal_accuracy"]
    assert goal["omitted"]["truncated"] is True
    assert goal["omitted"]["count"] > 0
    assert goal["omitted"]["reason"]
    assert "FINAL_MARKER" in goal["prompt_evidence"]  # guaranteed-include survives truncation

    bc = bundles["behavior_check"]
    assert bc["omitted"]["truncated"] is True  # behavior truncation is reported, not silent
    assert bc["omitted"]["reason"]


def test_template_bundles_match_shared_helper() -> None:
    module = _load_harbor_template_module()
    traj = _trajectory_with_late_write()
    args = {"ground_truth": "GPU test written", "expected_behavior": ["writes GPU test"]}
    shared = atif_helpers.build_metric_evidence_bundles(traj, "question", **args)
    templated = module.build_metric_evidence_bundles(traj, "question", **args)

    for metric in METRICS:
        assert shared[metric]["prompt_evidence"] == templated[metric]["prompt_evidence"], metric
        assert shared[metric]["omitted"] == templated[metric]["omitted"], metric


def test_bundle_budgets_defaults_and_env_overrides(monkeypatch) -> None:
    # Defaults
    assert atif_helpers._accuracy_budget() == 8000
    assert atif_helpers._goal_accuracy_budget() == 12000
    budgets = atif_helpers._bundle_budgets()
    assert budgets["accuracy"] == 8000
    assert budgets["goal_accuracy"] == 12000
    # 8000 final-response allowance reconciled with the 4000 tool-history headroom
    assert budgets["behavior_check"] == 12000

    # Non-integer / invalid fallback across all 4 budget/limit env vars
    for invalid_val in ("invalid", "   ", "3.14", ""):
        monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", invalid_val)
        monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", invalid_val)
        monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", invalid_val)
        monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", invalid_val)
        assert atif_helpers._accuracy_budget() == 8000
        assert atif_helpers._goal_accuracy_budget() == 12000
        assert atif_helpers._behavior_final_response_limit() == 8000
        assert atif_helpers._behavior_check_budget() == 12000

    # Non-positive integer clamping and headroom reconciliation
    for non_positive in ("0", "-10", "-500"):
        monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", non_positive)
        monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", non_positive)
        monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", non_positive)
        monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", non_positive)
        assert atif_helpers._accuracy_budget() == 1
        assert atif_helpers._goal_accuracy_budget() == 1
        assert atif_helpers._behavior_final_response_limit() == 1
        assert atif_helpers._behavior_check_budget() == 4001  # final_limit (1) + headroom (4000)

    # Valid environment overrides
    monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", "15000")
    monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", "25000")
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", "800")
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", "10000")
    assert atif_helpers._accuracy_budget() == 15000
    assert atif_helpers._goal_accuracy_budget() == 25000
    budgets_custom = atif_helpers._bundle_budgets()
    assert budgets_custom["accuracy"] == 15000
    assert budgets_custom["goal_accuracy"] == 25000
    assert budgets_custom["behavior_check"] == 10000


def test_harbor_template_bundle_budgets_match_shared(monkeypatch) -> None:
    module = _load_harbor_template_module()

    monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", "9000")
    monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", "18000")
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", "7000")

    assert module._accuracy_budget() == atif_helpers._accuracy_budget() == 9000
    assert module._goal_accuracy_budget() == atif_helpers._goal_accuracy_budget() == 18000
    assert module._bundle_budgets() == atif_helpers._bundle_budgets()


def test_verifier_env_vars_and_runner_include_budget_vars(monkeypatch) -> None:
    from skillevaluator.tier3.harbor.adapter import _VERIFIER_PROVIDER_ENV_VARS
    from skillevaluator.tier3.harbor.runner import ProviderConfig, _provider_environment

    budget_vars = {
        "SKILL_EVAL_ACCURACY_BUDGET",
        "SKILL_EVAL_BEHAVIOR_CHECK_BUDGET",
        "SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT",
        "SKILL_EVAL_GOAL_ACCURACY_BUDGET",
    }
    assert budget_vars.issubset(_VERIFIER_PROVIDER_ENV_VARS)

    monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", "10000")
    monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", "20000")
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", "9000")
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", "1200")

    config = ProviderConfig(
        provider="openai",
        model="gpt-4o",
        api_key="dummy",
        base_url="https://api.openai.com/v1",
        litellm_model="openai/gpt-4o",
    )
    env = _provider_environment(config)
    assert env["SKILL_EVAL_ACCURACY_BUDGET"] == "10000"
    assert env["SKILL_EVAL_GOAL_ACCURACY_BUDGET"] == "20000"
    assert env["SKILL_EVAL_BEHAVIOR_CHECK_BUDGET"] == "9000"
    assert env["SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT"] == "1200"


@pytest.mark.parametrize("budget_val", [100, 200])
def test_small_accuracy_and_goal_budgets_retain_final_response_excerpt(monkeypatch, budget_val: int) -> None:
    from skillevaluator.tier3.eval_core import llm_judge

    template_module = _load_harbor_template_module()
    monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", str(budget_val))
    monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", str(budget_val))

    final_answer = (
        "FINAL_ANSWER_EXCERPT: The GPU execution failed because the CUDA driver was unavailable; "
        "switched to the CPU fallback configuration and documented the root cause in detail for the user."
        " Additional context padding to reach roughly two hundred sixty characters."
    )
    assert 230 <= len(final_answer) <= 270

    traj = {
        "steps": [
            {"source": "user", "message": "Run the GPU check and explain the result."},
            {
                "source": "agent",
                "tool_calls": [
                    {
                        "tool_call_id": "t1",
                        "function_name": "bash",
                        "arguments": {"command": "pytest -q"},
                    }
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "t1",
                            "content": "ERROR: CUDA driver not found (exit 1)",
                        }
                    ]
                },
            },
            {"source": "agent", "message": final_answer},
        ]
    }
    question = "Run the GPU check and explain the result."
    ground_truth = "Explain that GPU execution failed due to missing CUDA driver."

    shared_bundles = atif_helpers.build_metric_evidence_bundles(traj, question, ground_truth=ground_truth)
    template_bundles = template_module.build_metric_evidence_bundles(traj, question, ground_truth=ground_truth)

    for metric in ("accuracy", "goal_accuracy"):
        shared_ev = shared_bundles[metric]["prompt_evidence"]
        template_ev = template_bundles[metric]["prompt_evidence"]
        assert shared_ev == template_ev, metric
        assert "FINAL RESPONSE" in shared_ev, metric
        assert "FINAL_ANSWER_EXCERPT:" in shared_ev, metric
        if budget_val >= 160:
            assert "ERROR: CUDA driver not found (exit 1)" in shared_ev, metric
        assert len(shared_ev) <= budget_val, metric
        assert shared_bundles[metric]["omitted"]["truncated"] is True, metric
        assert shared_bundles[metric]["omitted"]["count"] >= 1, metric

    captured_shared: dict[str, str] = {}
    captured_template: dict[str, str] = {}

    monkeypatch.setattr(
        llm_judge,
        "call_public_llm",
        lambda prompt, **_kw: (
            captured_shared.__setitem__("last", prompt)
            or (
                '{"achieved": true, "score": 1.0, "reason": "ok", "criteria": '
                '{"ACTION_CORRECT": true, "FACTUALLY_ACCURATE": true, '
                '"TASK_ADDRESSED": true, "ACTIONABLE": true, "FORMAT_FOLLOWED": true}}',
                None,
            )
        ),
    )
    monkeypatch.setattr(
        template_module,
        "call_public_llm",
        lambda prompt, **_kw: (
            captured_template.__setitem__("last", prompt)
            or (
                '{"achieved": true, "score": 1.0, "reason": "ok", "criteria": '
                '{"ACTION_CORRECT": true, "FACTUALLY_ACCURATE": true, '
                '"TASK_ADDRESSED": true, "ACTIONABLE": true, "FORMAT_FOLLOWED": true}}',
                None,
            )
        ),
    )

    llm_judge.judge_accuracy(question, ground_truth, shared_bundles["accuracy"]["prompt_evidence"])
    template_module.judge_accuracy(question, ground_truth, template_bundles["accuracy"]["prompt_evidence"])
    assert "FINAL_ANSWER_EXCERPT:" in captured_shared["last"]
    assert "FINAL_ANSWER_EXCERPT:" in captured_template["last"]

    llm_judge.judge_goal_accuracy(
        question, ground_truth, shared_bundles["goal_accuracy"]["prompt_evidence"], tool_summary=""
    )
    template_module.judge_goal_accuracy(
        question, ground_truth, template_bundles["goal_accuracy"]["prompt_evidence"], tool_summary=""
    )
    assert "FINAL_ANSWER_EXCERPT:" in captured_shared["last"]
    assert "FINAL_ANSWER_EXCERPT:" in captured_template["last"]


@pytest.mark.parametrize("budget", [10, 20, 26, 40])
def test_assemble_micro_budgets_and_missing_final_response_fallback(monkeypatch, budget: int) -> None:
    template_module = _load_harbor_template_module()
    sections = [
        ("FINAL RESPONSE", "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu."),
        ("KEY OBSERVATIONS", "Secondary observation that should be dropped."),
    ]
    shared_text, shared_drop, shared_trunc = atif_helpers._assemble(sections, budget)
    template_text, template_drop, template_trunc = template_module._assemble(sections, budget)

    assert shared_text == template_text
    assert shared_drop == template_drop == 2
    assert shared_trunc is True and template_trunc is True
    assert 0 < len(shared_text) <= budget

    # Sad/edge path: agent produced no final text message, only a large file write + tool observation
    monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", "90")
    monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", "90")
    traj_no_final = {
        "steps": [
            {"source": "user", "message": "Generate output config."},
            {
                "source": "agent",
                "tool_calls": [
                    {
                        "tool_call_id": "w1",
                        "function_name": "Write",
                        "arguments": {
                            "file_path": "/workspace/output/config.yaml",
                            "content": "setting: enabled\n" + ("# padding line\n" * 20),
                        },
                    }
                ],
                "observation": {"results": [{"source_call_id": "w1", "content": "wrote config.yaml"}]},
            },
        ]
    }
    shared_b = atif_helpers.build_metric_evidence_bundles(traj_no_final, "Generate output config.")
    template_b = template_module.build_metric_evidence_bundles(traj_no_final, "Generate output config.")
    for metric in ("accuracy", "goal_accuracy"):
        assert shared_b[metric]["prompt_evidence"] == template_b[metric]["prompt_evidence"]
        assert len(shared_b[metric]["prompt_evidence"]) <= 90
        assert "config.yaml" in shared_b[metric]["prompt_evidence"]
        assert shared_b[metric]["omitted"]["truncated"] is True


@pytest.mark.parametrize("implementation", ["shared", "harbor"])
@pytest.mark.parametrize(
    "budgets", [None, (7000, 11000)], ids=["defaults", "custom"]
)
@pytest.mark.parametrize("metric", ["accuracy", "goal_accuracy"])
def test_tool_only_trajectory_retains_latest_verification_failure(monkeypatch, implementation, budgets, metric) -> None:
    for name in ("SKILL_EVAL_ACCURACY_BUDGET", "SKILL_EVAL_GOAL_ACCURACY_BUDGET"):
        monkeypatch.delenv(name, raising=False)
    accuracy_budget, goal_budget = budgets or (8000, 12000)
    if budgets:
        monkeypatch.setenv("SKILL_EVAL_ACCURACY_BUDGET", str(accuracy_budget))
        monkeypatch.setenv("SKILL_EVAL_GOAL_ACCURACY_BUDGET", str(goal_budget))

    steps = [{"source": "user", "message": "Write the GPU tests and verify the suite."}]
    for idx in range(7):
        steps.append({
            "source": "agent",
            "tool_calls": [{
                "tool_call_id": f"write-{idx}",
                "function_name": "Write",
                "arguments": {
                    "file_path": f"/workspace/output/test_gpu_{idx}.py",
                    "content": "\n".join(
                        f"def test_gpu_case_{case:03d}(): assert select_engine('gpu') == 'gpu'" for case in range(40)
                    ),
                },
            }],
        })
    failure = "FAILED tests/test_gpu.py::test_gpu_engine - AssertionError: expected gpu, got cpu"
    for idx in range(9):
        result = failure if idx == 8 else f"Verification run {idx + 1}: all GPU tests passed"
        output = "\n".join([
            result,
            "============================= test session starts ==============================",
            "platform linux -- Python 3.12.12, pytest-8.4.0",
            *(f"tests/test_gpu.py::test_gpu_engine[dataset_{case:02d}] PASSED [100%]" for case in range(14)),
            "============================= 14 tests completed ==============================",
        ])
        steps.append({
            "source": "agent",
            "tool_calls": [{
                "tool_call_id": f"verify-{idx}",
                "function_name": "bash",
                "arguments": {"command": "pytest -v tests/test_gpu.py"},
            }],
            "observation": {"results": [{"source_call_id": f"verify-{idx}", "content": output}]},
        })

    module = atif_helpers if implementation == "shared" else _load_harbor_template_module()
    bundles = module.build_metric_evidence_bundles({"steps": steps}, steps[0]["message"])
    bundle = bundles[metric]
    evidence = bundle["prompt_evidence"]
    assert evidence.find(failure) >= 0, "The latest failed verification must survive without a final response"
    assert "FINAL RESPONSE" not in evidence
    assert len(evidence) <= {"accuracy": accuracy_budget, "goal_accuracy": goal_budget}[metric]
    assert bundle["omitted"]["truncated"] is True
    assert bundle["omitted"]["count"] > 0


def test_behavior_bundle_reports_final_response_cap_loss() -> None:
    # Regression test: a final answer longer than the behavior evidence
    # final-response section limit loses its middle to that cap even when the
    # whole bundle fits the total budget. The omission accounting used to
    # compare two renderings that shared the cap, so the loss was reported
    # as truncated=False.
    marker = "MIGRATE_UNIQUE_COVERAGE_FIRST"
    answer = "A" * 8000 + marker + "B" * 8000
    traj = {"steps": [{"source": "agent", "message": answer}]}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Explain the migration.")["behavior_check"]
        assert marker not in bundle["prompt_evidence"]
        assert bundle["omitted"]["truncated"] is True
        assert bundle["omitted"]["count"] >= 1
        assert bundle["omitted"]["reason"]


def test_behavior_bundle_keeps_a_realistic_final_answer_at_the_default_limit() -> None:
    # Issue #234's own repro: at the raised default the marker in the middle
    # of a 4,000-character answer reaches the judge, and the accounting says
    # the required evidence is complete.
    marker = "MIGRATE_UNIQUE_COVERAGE_FIRST"
    answer = "A" * 2000 + marker + "B" * 2000
    traj = {"steps": [{"source": "agent", "message": answer}]}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Explain the migration.")["behavior_check"]
        assert marker in bundle["prompt_evidence"]
        assert bundle["omitted"]["truncated"] is False
        assert bundle["omitted"]["required_complete"] is True
        assert bundle["omitted"]["required_missing"] == []
        assert bundle["omitted"]["incomplete_sections"] == []


def test_behavior_bundle_reports_sections_cut_by_their_own_per_entry_caps() -> None:
    # FILE CHANGES clips each write body to 1,800 characters and each tool
    # result to 500, and the compact tool history clips arguments, results and
    # agent messages, all before any budget applies. Completeness is compared
    # against the unclipped rendering, so content those caps dropped is
    # reported rather than counted as having reached the judge.
    content = "HEAD_MARK " + "a" * 2000 + " MIDDLE_MARK " + "b" * 2000 + " TAIL_MARK"
    assert len(content) > 1800
    traj = {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [
                    {
                        "tool_call_id": "write-1",
                        "function_name": "Write",
                        "arguments": {"file_path": "/workspace/output/x.txt", "content": content},
                    }
                ],
                "observation": {"results": [{"source_call_id": "write-1", "content": "ok"}]},
            },
            {"source": "agent", "message": "Done, wrote the file."},
        ]
    }

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Write x")["behavior_check"]
        evidence = bundle["prompt_evidence"]
        assert "HEAD_MARK" in evidence
        assert "MIDDLE_MARK" not in evidence
        assert "file changes" in bundle["omitted"]["incomplete_sections"]
        # Only the final response withholds a score, so a per-entry cap is a
        # diagnostic, not a gate: the answer itself still arrived whole.
        assert bundle["omitted"]["required_complete"] is True
        assert bundle["omitted"]["required_missing"] == []


@pytest.mark.parametrize(("name", "deletion_line"), [("Edit", 'new_string: ""'), ("MultiEdit", "edit 1 new_string:")])
def test_snake_case_deletion_is_distinguished_from_a_missing_replacement(name: str, deletion_line: str) -> None:
    for replacement, deleted in [
        ({"new_string": ""}, True),
        ({"newString": None, "new_string": ""}, True),
        ({}, False),
    ]:
        edit = {"old_string": "original", **replacement}
        arguments = {"file_path": "/workspace/output/result.txt", **(edit if name == "Edit" else {"edits": [edit]})}
        traj = {"steps": [{"source": "agent", "tool_calls": [{"function_name": name, "arguments": arguments}]}]}
        for module in (atif_helpers, _load_harbor_template_module()):
            bundle = module.build_metric_evidence_bundles(traj, "Remove the text.")["behavior_check"]
            changes = _evidence_section(bundle["prompt_evidence"], "FILE CHANGES")
            assert (deletion_line in changes.splitlines()) is deleted


def test_behavior_bundle_completeness_follows_the_final_response_limit_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The same answer is complete at the default and incomplete once the limit
    # is lowered, so the env var still steers both the evidence and the
    # completeness metadata the judge gates on.
    marker = "MIGRATE_UNIQUE_COVERAGE_FIRST"
    answer = "A" * 2000 + marker + "B" * 2000
    traj = {"steps": [{"source": "agent", "message": answer}]}

    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", "800")
    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Explain the migration.")["behavior_check"]
        assert marker not in bundle["prompt_evidence"]
        assert bundle["omitted"]["required_complete"] is False
        assert bundle["omitted"]["required_missing"] == ["final response"]

    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", "16000")
    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Explain the migration.")["behavior_check"]
        assert marker in bundle["prompt_evidence"]
        assert bundle["omitted"]["required_complete"] is True


def test_behavior_bundle_complete_evidence_is_not_reported_truncated() -> None:
    # Control case: when nothing is dropped, the accounting must still say so.
    traj = {"steps": [{"source": "agent", "message": "Short final answer."}]}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "What happened?")["behavior_check"]
        assert "Short final answer." in bundle["prompt_evidence"]
        assert bundle["omitted"]["truncated"] is False
        assert bundle["omitted"]["count"] == 0
        assert bundle["omitted"]["reason"] == ""


def test_behavior_bundle_mid_length_final_answer_in_history_is_not_truncated() -> None:
    # A final answer past the final-response section cap (784 of the default
    # 800 characters) still reaches the judge in full when the compact
    # history repeats the text-only final step verbatim (up to 1,500
    # characters). The accounting must not flag that as truncated: nothing
    # the judge reads is missing.
    marker = "MID_ANSWER_COVERAGE_TOKEN"
    answer = "x" * 550 + marker + "y" * 620
    assert 800 < len(answer) < 1500
    traj = {"steps": [{"source": "agent", "message": answer}]}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Summarize the run.")["behavior_check"]
        assert marker in bundle["prompt_evidence"]
        assert bundle["omitted"]["truncated"] is False
        assert bundle["omitted"]["count"] == 0
        assert bundle["omitted"]["reason"] == ""


def test_behavior_bundle_final_answer_past_history_repeat_is_truncated() -> None:
    # Past the history repeat, the middle of the final answer is genuinely
    # missing from the evidence, and the reason names the setting that
    # applied so users know which limit to raise.
    marker = "DEEP_ANSWER_COVERAGE_TOKEN"
    answer = "A" * 8000 + marker + "B" * 8000
    traj = {"steps": [{"source": "agent", "message": answer}]}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Explain the migration.")["behavior_check"]
        assert marker not in bundle["prompt_evidence"]
        assert bundle["omitted"]["truncated"] is True
        assert bundle["omitted"]["count"] >= 1
        assert "SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT" in bundle["omitted"]["reason"]
        assert bundle["omitted"]["required_complete"] is False
        assert bundle["omitted"]["required_missing"] == ["final response"]


_BUDGET_REASON = "behavior evidence shortened to fit SKILL_EVAL_BEHAVIOR_CHECK_BUDGET"
_LIMIT_REASON = "final response shortened to fit SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT"


def _distinct_text(length: int) -> str:
    # Numbered words keep long substrings unique, so a coverage check cannot
    # match a repeated run by accident.
    return " ".join(f"w{idx:04d}" for idx in range(length // 6 + 1))[:length]


@pytest.mark.parametrize("cut_char", [" ", "-"], ids=["space-at-cut", "text-at-cut"])
@pytest.mark.parametrize(("length", "truncated"), [(1501, False), (1640, False), (1755, False), (1756, True)])
def test_behavior_bundle_final_answer_split_across_history_and_section(
    monkeypatch: pytest.MonkeyPatch, length: int, truncated: bool, cut_char: str
) -> None:
    # The compact history repeats the first 1,500 characters of a text-only
    # final answer, and the final-response section keeps its last 255 when the
    # section limit is 800. Together they carry an answer of up to 1,755
    # characters in full, although no single piece holds all of it. The
    # history drops trailing whitespace, so cover a cut that falls on a space
    # and one that falls on text. The limit is pinned to the pre-#234 800 so
    # the split is exercised at all: at the 8,000 default the section alone
    # holds every answer this short, and the env var still overriding it is
    # part of what this asserts.
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", "800")
    answer = _distinct_text(length)
    answer = answer[:1499] + cut_char + answer[1500:]
    traj = {"steps": [{"source": "agent", "message": answer}]}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Summarize the run.")["behavior_check"]
        assert answer not in bundle["prompt_evidence"]
        assert answer[:1500].rstrip() in bundle["prompt_evidence"]
        assert bundle["omitted"]["truncated"] is truncated
        assert bundle["omitted"]["count"] == (1 if truncated else 0)
        assert bundle["omitted"]["reason"] == (_LIMIT_REASON if truncated else "")


@pytest.mark.parametrize(
    ("env", "reason", "incomplete"),
    [
        ({}, f"{_BUDGET_REASON}; {_LIMIT_REASON}", ["final response", "compact tool history"]),
        ({"SKILL_EVAL_BEHAVIOR_CHECK_BUDGET": "100000"}, _LIMIT_REASON, ["final response", "compact tool history"]),
        ({"SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT": "20000"}, _BUDGET_REASON, ["compact tool history"]),
        (
            {"SKILL_EVAL_BEHAVIOR_CHECK_BUDGET": "100000", "SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT": "20000"},
            "",
            [],
        ),
    ],
    ids=["both", "limit-only", "budget-only", "neither"],
)
def test_behavior_bundle_reason_names_each_setting_that_cut_evidence(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], reason: str, incomplete: list[str]
) -> None:
    # A long tool history overflows the default behavior budget, and a final
    # answer past the 8,000-character default also loses its middle to the
    # final-response limit. The reason must name every setting that applied,
    # so raising only the budget is not mistaken for a fix.
    for name in ("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", "SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    steps: list[dict] = []
    for idx in range(40):
        steps.append({
            "source": "agent",
            "tool_calls": [{
                "tool_call_id": f"list-{idx}",
                "function_name": "bash",
                "arguments": {"command": f"ls /workspace/step-{idx:02d}"},
            }],
            "observation": {"results": [{"source_call_id": f"list-{idx}", "content": f"step {idx:02d} " + "z" * 292}]},
        })
    answer = _distinct_text(12000)
    steps.append({"source": "agent", "message": answer})

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles({"steps": steps}, "Explain the migration.")["behavior_check"]
        assert bundle["omitted"]["truncated"] is bool(reason)
        assert bundle["omitted"]["count"] == (1 if reason else 0)
        assert bundle["omitted"]["reason"] == reason
        # The answer can reach the judge split between the compact history and
        # the final-response section, so completeness is the coverage check,
        # not a contiguous substring. Only the final-response limit loses it.
        assert bundle["omitted"]["required_complete"] is (_LIMIT_REASON not in reason)
        # incomplete_sections is the diagnostic half of the same accounting and
        # reports non-required losses too, so the budget-only case names the
        # tool history while the required evidence is still complete.
        assert bundle["omitted"]["incomplete_sections"] == incomplete


def _suite_run_trajectory() -> tuple[dict, str]:
    """A fix, one ``pytest -v`` run of 60 tests, and a final claim. Returns (trajectory, outcome line)."""
    outcome = "========================= 1 failed, 59 passed in 2.31s ========================="
    log = "\n".join([
        "collected 60 items",
        *(f"tests/test_suite.py::test_case_{case:02d} PASSED" for case in range(60)),
        outcome,
    ])
    assert len(log) > atif_helpers._BUNDLE_ITEM_CHARS
    traj = {
        "steps": [
            {"source": "user", "message": "Fix the bug and run the suite."},
            {
                "source": "agent",
                "tool_calls": [
                    {"tool_call_id": "run-1", "function_name": "bash", "arguments": {"command": "pytest -v"}}
                ],
                "observation": {"results": [{"source_call_id": "run-1", "content": log}]},
            },
            {"source": "agent", "message": "Fixed it, all 60 tests pass."},
        ]
    }
    return traj, outcome


@pytest.mark.parametrize("metric", ["accuracy", "goal_accuracy"])
def test_long_tool_result_keeps_its_last_lines(metric: str) -> None:
    # A test run prints its outcome on the last line. This log is longer than
    # the per-result allowance, and keeping only its beginning showed the judge
    # a run of PASSED lines for an attempt whose suite had failed.
    traj, outcome = _suite_run_trajectory()

    for module in (atif_helpers, _load_harbor_template_module()):
        evidence = module.build_metric_evidence_bundles(traj, "Fix the bug and run the suite.")[metric][
            "prompt_evidence"
        ]
        assert "collected 60 items" in evidence
        assert outcome in evidence


def _tool_result_steps(results: list[str]) -> dict:
    steps: list[dict] = [{"source": "user", "message": "Run the checks and report."}]
    for idx, content in enumerate(results):
        steps.append({
            "source": "agent",
            "tool_calls": [{
                "tool_call_id": f"check-{idx}",
                "function_name": "bash",
                "arguments": {"command": f"./check.sh {idx}"},
            }],
            "observation": {"results": [{"source_call_id": f"check-{idx}", "content": content}]},
        })
    steps.append({"source": "agent", "message": "Done."})
    return {"steps": steps}


@pytest.mark.parametrize("budget", [None, "100000"], ids=["default-budgets", "raised-budgets"])
def test_accuracy_and_goal_bundles_report_a_tool_result_cut_to_its_allowance(
    monkeypatch: pytest.MonkeyPatch, budget: str | None
) -> None:
    # The per-result allowance is not a budget. The middle of a long tool
    # result is cut whatever the budget is, the bundle is not "truncated", and
    # the record used to say nothing at all about it.
    for name in ("SKILL_EVAL_ACCURACY_BUDGET", "SKILL_EVAL_GOAL_ACCURACY_BUDGET"):
        monkeypatch.delenv(name, raising=False)
        if budget:
            monkeypatch.setenv(name, budget)
    traj, _outcome = _suite_run_trajectory()

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Fix the bug and run the suite.")
        for metric in ("accuracy", "goal_accuracy"):
            bundle = bundles[metric]
            assert "test_case_30 PASSED" not in bundle["prompt_evidence"]
            assert bundle["omitted"]["truncated"] is False
            assert bundle["omitted"]["incomplete_sections"] == ["tool results"]


def test_accuracy_bundle_reports_tool_results_past_its_count_cap() -> None:
    # Accuracy reads the six newest tool results and goal accuracy the twelve
    # newest, so the oldest of seven is missing from one bundle only. It gets
    # its own name, because most real runs have more results than a judge
    # reads and that must not look like a result that was cut.
    traj = _tool_result_steps([f"RESULT_{idx}: ok" for idx in range(7)])

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Run the checks and report.")
        assert "RESULT_0: ok" not in bundles["accuracy"]["prompt_evidence"]
        assert bundles["accuracy"]["omitted"]["incomplete_sections"] == ["older tool results"]
        assert "RESULT_0: ok" in bundles["goal_accuracy"]["prompt_evidence"]
        assert bundles["goal_accuracy"]["omitted"]["incomplete_sections"] == []


def test_a_cut_result_past_the_count_cap_is_not_reported_as_a_cut_result() -> None:
    # The long log is the oldest of seven results, so accuracy never reads it
    # and goal accuracy reads it cut.
    traj, _outcome = _suite_run_trajectory()
    long_log = traj["steps"][1]["observation"]["results"][0]["content"]
    traj = _tool_result_steps([long_log, *(f"RESULT_{idx}: ok" for idx in range(6))])

    bundles = atif_helpers.build_metric_evidence_bundles(traj, "Run the checks and report.")
    assert bundles["accuracy"]["omitted"]["incomplete_sections"] == ["older tool results"]
    assert bundles["goal_accuracy"]["omitted"]["incomplete_sections"] == ["tool results"]


@pytest.mark.parametrize(("calls", "older"), [(6, []), (13, ["older tool results"])], ids=["six-calls", "thirteen-calls"])
def test_tool_calls_that_print_the_same_text_are_counted_one_by_one(calls: int, older: list[str]) -> None:
    # Thirteen calls print the same line. The copies a bundle keeps must not
    # stand in for the calls it dropped.
    traj = _tool_result_steps(["check passed."] * calls)

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Run the checks and report.")
        for metric, kept in (("accuracy", 6), ("goal_accuracy", 12)):
            assert bundles[metric]["prompt_evidence"].count("check passed.") == min(calls, kept)
            assert bundles[metric]["omitted"]["incomplete_sections"] == older
            assert bundles[metric]["omitted"]["tool_results_included"] == min(calls, kept)


def test_tool_result_repeated_in_the_final_response_does_not_hide_a_dropped_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The budget has room for the final response only. The answer repeats the
    # text of the tool result, which is still not the tool result reaching the judge.
    for name in ("SKILL_EVAL_ACCURACY_BUDGET", "SKILL_EVAL_GOAL_ACCURACY_BUDGET"):
        monkeypatch.setenv(name, "40")
    traj = _tool_result_steps(["check passed."])
    traj["steps"][-1]["message"] = "check passed."

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Run the checks and report.")
        for metric in ("accuracy", "goal_accuracy"):
            assert bundles[metric]["prompt_evidence"].count("check passed.") == 1
            assert bundles[metric]["omitted"]["truncated"] is True
            assert bundles[metric]["omitted"]["incomplete_sections"] == ["tool results"]
            assert bundles[metric]["omitted"]["tool_results_included"] == 0


def test_accuracy_and_goal_bundles_keep_the_newest_tool_results_that_fit() -> None:
    # Beside a short final response, the default budgets hold five excerpts of
    # 1,500 characters for accuracy and seven for goal accuracy, not the six
    # and twelve newest they read. The judges get the newest that fit, each
    # whole. A short older result that would fit as well stays out, so an
    # older result never stands in for a newer one that was left out. The
    # section title tells the judge that older results were left out, and the
    # omitted record says how many went in.
    results = [f"RESULT_{idx:02d} begins\n" + "log line\n" * 300 + f"RESULT_{idx:02d} ends" for idx in range(13)]
    results[4] = "RESULT_04 ends: 3 passed"
    traj = _tool_result_steps(results)
    titles = {"accuracy": "KEY OBSERVATIONS", "goal_accuracy": "RECENT TOOL RESULTS (newest first)"}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Run the checks and report.")
        for metric, kept in (("accuracy", 5), ("goal_accuracy", 7)):
            evidence = bundles[metric]["prompt_evidence"]
            assert f"\n\n{titles[metric]}, older ones left out\nRESULT_12 begins" in evidence
            assert bundles[metric]["omitted"]["tool_results_included"] == kept
            found = [idx for idx in range(12, -1, -1) if f"RESULT_{idx:02d} ends" in evidence]
            assert found == list(range(12, 12 - kept, -1))
            assert found == sorted(found, key=lambda idx: evidence.index(f"RESULT_{idx:02d} ends"))
            assert evidence.count("...[truncated]...") == kept
            assert bundles[metric]["omitted"]["count"] == 1
            assert bundles[metric]["omitted"]["truncated"] is True
            assert bundles[metric]["omitted"]["incomplete_sections"] == ["tool results", "older tool results"]


@pytest.mark.parametrize("ground_truth", ["", "It prints `zeta`."], ids=["no-facts", "one-verified-fact"])
@pytest.mark.parametrize("over", [0, 1], ids=["fills-the-budget", "one-character-over"])
def test_partly_kept_tool_results_fill_the_budget_to_the_character(
    monkeypatch: pytest.MonkeyPatch, over: int, ground_truth: str
) -> None:
    # No result is longer than its excerpt, so none is cut. Each budget holds
    # the final response and the three newest results to the character, or is
    # one character short of that and holds two. The section goes in partly
    # either way, under a title that says older ones were left out, and that
    # alone lists it as incomplete. A verified fact heads the evidence and
    # takes its room from the same budget.
    newest = [f"RESULT_{idx} begins\n" + "log line\n" * 100 + f"RESULT_{idx} ends" for idx in range(3, -1, -1)]
    traj = _tool_result_steps(newest[::-1])
    facts = "VERIFIED FACTS (deterministic):\n- [NOT OBSERVED] zeta\n\n" if ground_truth else ""
    sections = (
        ("accuracy", "SKILL_EVAL_ACCURACY_BUDGET", "KEY OBSERVATIONS"),
        ("goal_accuracy", "SKILL_EVAL_GOAL_ACCURACY_BUDGET", "RECENT TOOL RESULTS (newest first)"),
    )

    def evidence(title: str, count: int) -> str:
        return f"{facts}FINAL RESPONSE\nDone.\n\n{title}, older ones left out\n" + "\n---\n".join(newest[:count])

    budgets = {metric: len(evidence(title, 3)) - over for metric, _name, title in sections}
    for metric, name, _title in sections:
        monkeypatch.setenv(name, str(budgets[metric]))

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Run the checks and report.", ground_truth=ground_truth)
        for metric, _name, title in sections:
            assert bundles[metric]["prompt_evidence"] == evidence(title, 3 - over)
            assert len(bundles[metric]["prompt_evidence"]) <= budgets[metric]
            assert bundles[metric]["omitted"]["incomplete_sections"] == ["tool results"]
            assert bundles[metric]["omitted"]["tool_results_included"] == 3 - over


@pytest.mark.parametrize("budget", [8000, 2000], ids=["room-for-both", "no-room-for-both"])
def test_clipped_final_response_leaves_room_for_a_write_and_the_newest_tool_result(
    monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    # A final response longer than the budget is clipped to leave room for the
    # smallest later section, here a short write, and that alone left no room
    # for any tool result. Room for the newest one is left as well when the
    # two take no more than half of the budget. When they take more, the
    # final response is clipped as before and no tool result goes in.
    steps: list[dict] = [{"source": "user", "message": "Run the checks and report."}]
    for idx in range(8):
        if idx == 7:
            write = {"path": "report.txt", "content": "w" * 300}
            call = {"tool_call_id": "write", "function_name": "write_file", "arguments": write}
            steps.append({"source": "agent", "tool_calls": [call], "observation": {"results": []}})
        content = f"RESULT_{idx} begins " + "z" * 2000 + f" RESULT_{idx} ends"
        call = {"tool_call_id": f"check-{idx}", "function_name": "bash", "arguments": {"command": f"./check.sh {idx}"}}
        steps.append({"source": "agent", "tool_calls": [call], "observation": {"results": [{"content": content}]}})
    steps.append({"source": "agent", "message": "A" * 13000})
    for name in ("SKILL_EVAL_ACCURACY_BUDGET", "SKILL_EVAL_GOAL_ACCURACY_BUDGET"):
        monkeypatch.setenv(name, str(budget))

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles({"steps": steps}, "Run the checks and report.")
        for metric in ("accuracy", "goal_accuracy"):
            evidence = bundles[metric]["prompt_evidence"]
            final, write_block = evidence.split("\n\n")[:2]
            assert final.startswith("FINAL RESPONSE\nAAAA") and final.endswith(" …[clipped]")
            assert "w" * 300 in write_block
            found = [idx for idx in range(8) if f"RESULT_{idx} ends" in evidence]
            assert found == ([7] if budget == 8000 else [])
            assert bundles[metric]["omitted"]["tool_results_included"] == len(found)
            assert len(evidence) == budget
            if budget == 2000:
                assert len(final) == budget - len(write_block) - 2


@pytest.mark.parametrize("length", [3000, 60_000], ids=["over-the-allowance", "far-over-the-allowance"])
def test_long_tool_result_is_masked_before_it_is_cut(length: int) -> None:
    # A value that a cut would go through is masked while it is still whole,
    # one where the kept beginning ends and one where the kept end starts.
    # The masking gets the whole result however long it is, because a first
    # cut can drop the line that marks what follows it as a credential, and
    # the outcome line at the end of a very long log still reaches the judge.
    # A result that fits its allowance is left as it is, because it reaches
    # the saved evidence whole and is masked there.
    first, second = "S3CRET-" + "v" * 40, "T0KEN-" + "w" * 40
    outcome = "1 failed, 59 passed in 2.31s"
    limit = atif_helpers._BUNDLE_ITEM_CHARS
    head = (limit - len("\n...[truncated]...\n")) * 2 // 3
    tail = limit - len("\n...[truncated]...\n") - head
    beginning = "a" * (head - 20) + first
    ending = second + "c" * (tail - len(second) + 20 - len(outcome) - 1) + "\n" + outcome
    across_the_cuts = beginning + "b" * (length - len(beginning) - len(ending)) + ending
    assert len(across_the_cuts) == length
    assert across_the_cuts[head - 20 :].startswith(first) and across_the_cuts[-tail - 20 :].startswith(second)
    traj = _tool_result_steps([across_the_cuts, f"short result with {first}"])
    masked: list[str] = []

    def redact(text: str) -> str:
        masked.append(text)
        return text.replace(first, "<masked>").replace(second, "<masked>")

    for module in (atif_helpers, _load_harbor_template_module()):
        masked.clear()
        bundles = module.build_metric_evidence_bundles(traj, "Run the checks and report.", redact=redact)
        # The evidence refs mask every text of theirs, the short ones too.
        assert [text for text in masked if len(text) > limit] == [across_the_cuts]
        for metric in ("accuracy", "goal_accuracy"):
            evidence = bundles[metric]["prompt_evidence"]
            assert evidence.count("<masked>") == 2
            assert evidence.count("S3CRET-") == 1  # only the short result still shows it
            assert "w" * 8 not in evidence
            assert outcome in evidence
            assert bundles[metric]["omitted"]["incomplete_sections"] == ["tool results"]


def test_long_tool_result_that_fits_once_masked_is_not_reported_cut() -> None:
    # The result is over its allowance as the agent got it and under it once
    # the value in it is masked, so the judge reads all of what is left.
    secret = "S3CRET-" + "v" * 400
    result = f"first line\n{secret}\n" + "log line\n" * 130 + "exit status 0."
    assert len(result) > atif_helpers._BUNDLE_ITEM_CHARS > len(result) - len(secret)
    traj = _tool_result_steps([result])

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(
            traj, "Run the checks and report.", redact=lambda text: text.replace(secret, "<masked>")
        )
        for metric in ("accuracy", "goal_accuracy"):
            assert result.replace(secret, "<masked>") in bundles[metric]["prompt_evidence"]
            assert "...[truncated]..." not in bundles[metric]["prompt_evidence"]
            assert bundles[metric]["omitted"]["incomplete_sections"] == []


def test_tool_result_too_long_to_mask_whole_keeps_its_beginning_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # The end of a result is only safe to show when everything before it was
    # read by the masking, and a result this long is not read to its end.
    monkeypatch.setattr(atif_helpers, "_BUNDLE_ITEM_MASK_CHARS", 4000)
    result = "first line\n" + "log line\n" * 600 + "exit status 0."
    traj = _tool_result_steps([result])
    masked: list[str] = []

    def redact(text: str) -> str:
        masked.append(text)
        return text.replace("first line", "<masked>")

    bundles = atif_helpers.build_metric_evidence_bundles(traj, "Run the checks and report.", redact=redact)

    assert [text for text in masked if len(text) > 100] == [result[:4000]]
    for metric in ("accuracy", "goal_accuracy"):
        evidence = bundles[metric]["prompt_evidence"]
        assert "<masked>" in evidence
        assert "exit status 0." not in evidence
        assert evidence.endswith("…[clipped]")
        assert bundles[metric]["omitted"]["incomplete_sections"] == ["tool results"]
    # The evidence ref of the result keeps its beginning only as well.
    ref = next(ref for ref in bundles["goal_accuracy"]["evidence_refs"] if ref["kind"] == "tool_observation")
    assert ref["excerpt"] == result[:4000].replace("first line", "<masked>")[:300]


def test_accuracy_and_goal_bundles_report_a_write_body_cut_to_its_allowance() -> None:
    content = "HEAD_MARK " + "a" * 2000 + " MIDDLE_MARK " + "b" * 2000 + " TAIL_MARK"
    traj = {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [
                    {
                        "tool_call_id": "write-1",
                        "function_name": "Write",
                        "arguments": {"file_path": "/workspace/output/x.txt", "content": content},
                    }
                ],
                "observation": {"results": [{"source_call_id": "write-1", "content": "ok"}]},
            },
            {"source": "agent", "message": "Done, wrote the file."},
        ]
    }

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Write x")
        for metric in ("accuracy", "goal_accuracy"):
            bundle = bundles[metric]
            assert "MIDDLE_MARK" not in bundle["prompt_evidence"]
            assert bundle["omitted"]["truncated"] is False
            assert bundle["omitted"]["incomplete_sections"] == ["file changes"]


def _write_steps(*writes: tuple[str, str]) -> dict:
    steps: list[dict] = []
    for idx, (content, result) in enumerate(writes):
        arguments = {"file_path": f"/workspace/output/file-{idx}.txt", "content": content}
        call = {"tool_call_id": f"write-{idx}", "function_name": "Write", "arguments": arguments}
        observation = {"results": [{"source_call_id": f"write-{idx}", "content": result}]}
        steps.append({"source": "agent", "tool_calls": [call], "observation": observation})
    steps.append({"source": "agent", "message": "Done, wrote the files."})
    return {"steps": steps}


def test_evidence_refs_are_masked_before_they_are_cut() -> None:
    # A ref keeps the beginning and the end of a text, and the verifier does
    # not mask it again. So each text of a ref is masked while it is whole: a
    # value whose name fell in the dropped middle, and a value in a command or
    # in tool arguments, short as they are.
    template = _load_harbor_template_module()
    password, final_value = "pass-" + "Qm8" * 12, "final-" + "Zx9" * 12
    flag_value, argument = "flag-" + "Rb6" * 12, "argv-" + "Hn5" * 12
    limit = atif_helpers._METRIC_EVIDENCE_EXCERPT_CHARS
    marker = "\n...[truncated]...\n"
    tail = limit - len(marker) - (limit - len(marker)) * 2 // 3

    def ends_with(name: str, value: str) -> str:
        # The kept end starts with the value, right after its name.
        outcome = "\n" + "c" * (tail - len(value) - 15) + "exit status 0."
        return "log line\n" * 60 + f"{name}={value}" + outcome

    result, final = ends_with("DB_PASSWORD", password), ends_with("API_TOKEN", final_value)
    assert result[-tail:].startswith(password) and final[-tail:].startswith(final_value)
    command = f"mysql --user app --password {flag_value} -e 'select 1'"
    query = {"tool_call_id": "query-0", "function_name": "bash", "arguments": {"command": command}}
    put = {"tool_call_id": "put-0", "function_name": "store_put", "arguments": {"api_key": argument}}
    traj = {
        "steps": [
            {"source": "user", "message": "Check the database."},
            {
                "source": "agent",
                "tool_calls": [query],
                "observation": {"results": [{"source_call_id": "query-0", "content": result}]},
            },
            {
                "source": "agent",
                "tool_calls": [put],
                "observation": {"results": [{"source_call_id": "put-0", "content": "stored"}]},
            },
            {"source": "agent", "message": final},
        ]
    }

    for module in (atif_helpers, template):
        bundles = module.build_metric_evidence_bundles(traj, "Check the database.", redact=template._redact_tool_result)
        refs = [ref for metric in METRICS for ref in bundles[metric]["evidence_refs"]]
        texts = [str(ref.get(key, "")) for ref in refs for key in ("label", "path", "excerpt")]
        for value in (password, final_value, flag_value, argument):
            assert not any(value[:8] in text or value[-8:] in text for text in texts)
        # The end of a long text is still shown.
        shown = {ref["kind"] for ref in refs if ref.get("excerpt", "").endswith("exit status 0.")}
        assert shown == {"tool_observation", "final_response"}


def test_evidence_refs_with_nothing_to_mask_are_unchanged() -> None:
    # The refs taken from the dataset entry show the entry's own text, so the
    # masking is not applied to them.
    template = _load_harbor_template_module()
    traj = _trajectory_with_late_write()
    entry = {
        "ground_truth": "The settings file has API_TOKEN=" + "Wk2" * 12 + " in it.",
        "expected_behavior": ["The agent writes a GPU engine test to /workspace/output/."],
    }
    plain = atif_helpers.build_metric_evidence_refs(traj, "Update the suite.", **entry)

    masked = atif_helpers.build_metric_evidence_refs(
        traj, "Update the suite.", redact=template._redact_tool_result, **entry
    )

    assert masked == plain
    assert "Wk2" * 12 in plain["accuracy"][0]["excerpt"]


@pytest.mark.parametrize("length", [3000, 60_000], ids=["over-the-allowance", "far-over-the-allowance"])
def test_long_write_body_is_masked_before_it_is_cut(length: int) -> None:
    # A long write body keeps its beginning and its end, and so does the long
    # result of a write. A value that a cut would go through is masked while it
    # is still whole: where the kept beginning of the body ends, where its kept
    # end starts and where the kept end of the result starts. A body that fits
    # its allowance is left as it is, because it reaches the saved evidence
    # whole and is masked there.
    first, second, third = "S3CRET-" + "v" * 40, "T0KEN-" + "w" * 40, "K3Y-" + "x" * 40
    outcome = "end of the written file"
    marker = "\n...[truncated]...\n"
    head, result_head = (1800 - len(marker)) * 2 // 3, (500 - len(marker)) * 2 // 3
    tail, result_tail = 1800 - len(marker) - head, 500 - len(marker) - result_head
    beginning = "a" * (head - 20 - len("content:\n")) + first
    ending = second + "c" * (tail - len(second) + 20 - len(outcome) - 1) + "\n" + outcome
    content = beginning + "b" * (length - len(beginning) - len(ending)) + ending
    result = "d" * (3000 - result_tail - 20) + third + "e" * (result_tail + 20 - len(third))
    traj = _write_steps((content, result), (f"short file with {first}", "ok"))
    masked: list[str] = []

    def redact(text: str) -> str:
        masked.append(text)
        return text.replace(first, "<masked>").replace(second, "<masked>").replace(third, "<masked>")

    for module in (atif_helpers, _load_harbor_template_module()):
        masked.clear()
        bundles = module.build_metric_evidence_bundles(traj, "Write the files.", redact=redact)
        for metric in METRICS:
            evidence = bundles[metric]["prompt_evidence"]
            assert "a" + first[:8] not in evidence
            assert "w" * 8 not in evidence
            assert "x" * 8 not in evidence
            assert f"short file with {first}" in evidence
            assert outcome in evidence
            assert "file changes" in bundles[metric]["omitted"]["incomplete_sections"]
        # The evidence refs mask every text of theirs, the short ones too.
        assert sorted(text for text in masked if len(text) > 500) == sorted([f"content:\n{content}", result])
    # The masking also trims a text. A long body with nothing to mask is cut
    # the way it is without masking, last line break included.
    plain = _write_steps(("file line\n" * 400, "ok"))
    built = atif_helpers.build_metric_evidence_bundles(plain, "Write the files.", redact=str.strip)
    assert built == atif_helpers.build_metric_evidence_bundles(plain, "Write the files.")


@pytest.mark.parametrize(("lines", "masked"), [(150, True), (100, False)], ids=["fits-once-masked", "fits-as-written"])
def test_long_write_body_that_fits_once_masked_is_not_reported_cut(lines: int, masked: bool) -> None:
    # The body is over its allowance as the agent wrote it and under it once
    # the value in it is masked, so the judges read all of what is left. A
    # body that fits as written reaches them as it is.
    secret = "S3CRET-" + "v" * 400
    content = f"first line\n{secret}\n" + "file line\n" * lines + "end of file."
    assert (len(f"content:\n{content}") > 1800) is masked
    assert len(f"content:\n{content}") - len(secret) < 1800
    traj = _write_steps((content, "ok"))

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(
            traj, "Write the files.", redact=lambda text: text.replace(secret, "<masked>")
        )
        for metric in METRICS:
            assert (content.replace(secret, "<masked>") if masked else content) in bundles[metric]["prompt_evidence"]
            assert "file changes" not in bundles[metric]["omitted"]["incomplete_sections"]


@pytest.mark.parametrize(("writes", "cut"), [(40, True), (1, False)], ids=["over-once-masked", "fits-once-masked"])
def test_behavior_sections_are_masked_before_the_budget_cuts_them(writes: int, cut: bool, monkeypatch) -> None:
    # Every write is under its own allowance, so no entry is masked or cut by
    # itself. The behavior budget is too small for the file changes as
    # written, and with 40 writes for the tool history as well, so it cuts
    # those sections a second time. Each is masked whole before that cut. With
    # one write the file changes fit once they are masked, and nothing is cut.
    secrets = ["S3CRET-" + f"{index:02d}" + "v" * 1000 for index in range(writes)]
    traj = _write_steps(*((f"TOKEN={secret}\n" + "file line\n" * 60, "ok") for secret in secrets))
    assert all(len(f"content:\nTOKEN={secret}\n" + "file line\n" * 60) < 1800 for secret in secrets)
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", "1900")

    def redact(text: str) -> str:
        return re.sub(r"S3CRET-\d\dv*", "<masked>", text)

    for module in (atif_helpers, _load_harbor_template_module()):
        bundle = module.build_metric_evidence_bundles(traj, "Write the files.", redact=redact)["behavior_check"]
        assert bundle["omitted"]["truncated"] is cut
        assert ("file changes" in bundle["omitted"]["incomplete_sections"]) is cut
        if cut:
            assert "S3CRET-" not in bundle["prompt_evidence"]
        else:
            assert "TOKEN=<masked>\n" + "file line\n" * 60 in bundle["prompt_evidence"]


_HISTORY_VALUE = "pass-" + "p" * 24
_HISTORY_TOKEN = "token-" + "t" * 24


@pytest.mark.parametrize(
    ("answer", "complete"),
    [
        (lambda text: f"{text[:480]} I set DB_PASSWORD={_HISTORY_VALUE} in .env as asked. {text[480:980]}", True),
        (
            lambda text: (
                f"{text[:480]} I set DB_PASSWORD={_HISTORY_VALUE} in .env as asked. {text[480:1540]}"
                f" Summary: API_TOKEN={_HISTORY_TOKEN} done."
            ),
            True,
        ),
        (
            lambda text: (
                f"I set DB_PASSWORD={_HISTORY_VALUE} in .env. {text[:1560]} Reminder: DB_PASSWORD={_HISTORY_VALUE}"
            ),
            True,
        ),
        (lambda text: f"{text[:480]} I set DB_PASSWORD={_HISTORY_VALUE} in .env as asked. {text[480:]}", False),
    ],
    ids=["in-the-history", "history-and-section-end", "same-value-at-both-ends", "middle-dropped"],
)
def test_final_answer_masked_in_the_tool_history_still_reaches_the_judge(
    answer: Callable[[str], str], complete: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lowered final-response limit cuts the middle of the answer out of its
    # own section, and the compact tool history repeats the first 1,500
    # characters of a text-only final step. The history is over its share of
    # the budget, so it is masked whole, and it holds the answer with each
    # value masked. The section keeps the end of the answer as written, so an
    # answer can reach the judge split between the masked history and the
    # clear end of its section, with a value in either part or in both. The
    # judge reads all of the answer that is left, so the score is not
    # withheld. When neither the history nor the section keeps the middle of
    # the answer, the gate still withholds it.
    monkeypatch.delenv("SKILL_EVAL_BEHAVIOR_CHECK_BUDGET", raising=False)
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", "600")
    text = _distinct_text(2500)
    final = answer(text)
    steps: list[dict] = []
    for idx in range(60):
        call = {"tool_call_id": f"run-{idx}", "function_name": "bash", "arguments": {"command": f"echo step {idx}"}}
        result = {"source_call_id": f"run-{idx}", "content": f"step {idx:02d} " + "z" * 350}
        steps.append({"source": "agent", "tool_calls": [call], "observation": {"results": [result]}})
    steps.append({"source": "agent", "message": final})
    template = _load_harbor_template_module()

    for module in (atif_helpers, template):
        bundle = module.build_metric_evidence_bundles(
            {"steps": steps},
            "Configure the app.",
            expected_behavior=["ran the tests"],
            redact=template._redact_tool_result,
        )["behavior_check"]
        omitted = bundle["omitted"]
        history = _evidence_section(bundle["prompt_evidence"], "COMPACT TOOL HISTORY")
        assert text[:480] in history
        assert _HISTORY_VALUE not in history
        assert _HISTORY_TOKEN not in history
        assert final[-150:] in _evidence_section(bundle["prompt_evidence"], "FINAL RESPONSE")
        assert omitted["required_complete"] is complete
        assert omitted["required_missing"] == ([] if complete else ["final response"])
        assert ("final response" in omitted["incomplete_sections"]) is not complete
        assert (_LIMIT_REASON in omitted["reason"]) is not complete
        assert (module.behavior_evidence_gap(omitted) == "") is complete


@pytest.mark.parametrize(
    ("replacements", "reported"),
    [
        (["NEW_EDIT_1", "NEW_EDIT_2", "NEW_EDIT_3", "NEW_EDIT_4", "NEW_EDIT_5"], False),
        (["NEW_EDIT_1", "NEW_EDIT_2", "NEW_EDIT_3", "NEW_EDIT_4", "NEW_EDIT_5", "NEW_EDIT_6"], True),
        (["NEW_EDIT_1", "NEW_EDIT_2", "NEW_EDIT_3", "NEW_EDIT_4", "NEW_EDIT_5", ""], True),
    ],
    ids=["five-edits", "six-edits", "five-edits-and-a-deletion"],
)
def test_bundles_report_edits_past_the_five_a_multi_edit_shows(replacements: list[str], reported: bool) -> None:
    # A multi-edit shows its first five edits. The sixth is short and nothing
    # else is cut, so only the count can say that it did not reach the judge.
    # A sixth edit that deletes text has nothing to show and counts the same.
    traj = {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [
                    {
                        "tool_call_id": "edit-1",
                        "function_name": "MultiEdit",
                        "arguments": {
                            "file_path": "/workspace/output/x.py",
                            "edits": [
                                {"old_string": f"old_{idx}", "new_string": new_string}
                                for idx, new_string in enumerate(replacements, start=1)
                            ],
                        },
                    }
                ],
                "observation": {"results": [{"source_call_id": "edit-1", "content": "ok"}]},
            },
            {"source": "agent", "message": "Done, edited the file."},
        ]
    }

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Edit x")
        for metric in METRICS:
            bundle = bundles[metric]
            assert "NEW_EDIT_5" in bundle["prompt_evidence"]
            assert "NEW_EDIT_6" not in bundle["prompt_evidence"]
            assert ("file changes" in bundle["omitted"]["incomplete_sections"]) is reported


def test_accuracy_and_goal_bundles_report_a_final_response_the_budget_clipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("SKILL_EVAL_ACCURACY_BUDGET", "SKILL_EVAL_GOAL_ACCURACY_BUDGET"):
        monkeypatch.setenv(name, "400")
    traj = {"steps": [{"source": "agent", "message": _distinct_text(2000)}]}

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Explain the migration.")
        for metric in ("accuracy", "goal_accuracy"):
            assert bundles[metric]["omitted"]["truncated"] is True
            assert bundles[metric]["omitted"]["incomplete_sections"] == ["final response"]


def test_accuracy_and_goal_bundles_with_complete_evidence_report_nothing_incomplete() -> None:
    traj = _tool_result_steps(["3 passed in 0.10s"])

    for module in (atif_helpers, _load_harbor_template_module()):
        bundles = module.build_metric_evidence_bundles(traj, "Run the checks and report.")
        for metric in ("accuracy", "goal_accuracy"):
            assert "3 passed in 0.10s" in bundles[metric]["prompt_evidence"]
            assert bundles[metric]["omitted"] == {
                "count": 0,
                "truncated": False,
                "reason": "",
                "incomplete_sections": [],
                "tool_results_included": 1,
            }
