# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge reply contracts: verdicts in, scores computed in code, specific retries, saved evidence."""

from __future__ import annotations

import json
import random
import string
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from tests.conftest import load_harbor_eval_template
from tests.tier3.test_security_finding_evidence import (
    _CONFIGURED_CREDENTIAL,
    _JWT,
    _KEY_BLOCK,
    _READINGS_THAT_START_THE_TEXT,
    _generated_texts,
    _grows_linearly,
    _masking_seconds,
    _only_adds_markers,
)

from skillevaluator.tier3.eval_core import atif_helpers, llm_judge
from skillevaluator.tier3.harbor.metrics import RESERVED_METRIC_NAMES

eval_template = load_harbor_eval_template("harbor_template_eval_judge_contracts")

_CRITERIA = {
    "ACTION_CORRECT": True,
    "FACTUALLY_ACCURATE": False,
    "TASK_ADDRESSED": True,
    "ACTIONABLE": False,
    "FORMAT_FOLLOWED": True,
}
_ACCURACY_RESPONSE = json.dumps({"criteria": _CRITERIA, "reason": "judged from evidence"})
_GOAL_RESPONSE = json.dumps(
    {"user_goal": "complete the task", "end_state": "task completed", "achieved": True, "reason": "met"}
)
_BEHAVIOR_RESPONSE = json.dumps(
    {
        "results": [
            {"step": 1, "passed": True, "reason": "ran the script"},
            {"step": 2, "passed": False, "reason": "no report"},
        ],
        "summary": "one of two",
    }
)


@pytest.fixture(params=["shared", "template"])
def judge_module(request: pytest.FixtureRequest) -> ModuleType:
    return llm_judge if request.param == "shared" else eval_template


def _script(responses: list[tuple[str | None, str | None]], calls: list[dict[str, Any]]):
    def call(prompt: str, **kwargs: Any):
        calls.append({"prompt": prompt, "kwargs": kwargs})
        return responses[min(len(calls) - 1, len(responses) - 1)]

    return call


def _use_goal_script(module: ModuleType, monkeypatch: pytest.MonkeyPatch, responses, calls) -> None:
    if module is llm_judge:
        monkeypatch.setattr(module, "call_public_llm", _script(responses, calls))
        return
    scripted = _script(responses, calls)

    def with_provenance(prompt: str, **kwargs: Any):
        content, error = scripted(prompt, **kwargs)
        return content, error, {"provider": "openai", "model": "judge-model"}

    monkeypatch.setattr(module, "_ragas_goal_accuracy_enabled", lambda: False)
    monkeypatch.setattr(module, "_call_public_llm_with_provenance", with_provenance)


def _prompt_example(prompt: str) -> dict[str, Any]:
    marker = "(the values are only an illustration):\n"
    example, _end = json.JSONDecoder().raw_decode(prompt[prompt.index(marker) + len(marker) :])
    return example


def _capture_prompts(module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    prompts: list[str] = []

    def capture(prompt: str, **_kwargs: Any):
        prompts.append(prompt)
        return None, "stop after capturing the prompt"

    monkeypatch.setattr(module, "call_public_llm", capture)
    if module is eval_template:
        monkeypatch.setattr(module, "_ragas_goal_accuracy_enabled", lambda: False)
        monkeypatch.setattr(
            module, "_call_public_llm_with_provenance", lambda prompt, **kwargs: (*capture(prompt, **kwargs), {})
        )
    return prompts


# ── Prompt contracts ─────────────────────────────────────────────────────────


def test_every_judge_prompt_example_passes_its_own_validator(judge_module, monkeypatch) -> None:
    prompts = _capture_prompts(judge_module, monkeypatch)

    judge_module.judge_accuracy("q", "gt", "evidence")
    judge_module.judge_goal_accuracy("q", "gt", "evidence")
    judge_module.judge_behavior_check("conversation", ["first", "second"])

    accuracy, goal, behavior = (_prompt_example(prompt) for prompt in prompts)
    assert judge_module._accuracy_payload_error(accuracy) is None
    assert judge_module._goal_payload_error(goal) is None
    assert judge_module._behavior_payload_error(behavior, 2) is None
    for example in (accuracy, goal, behavior):
        assert "score" not in example


def test_placeholder_only_expected_behavior_is_not_applicable(judge_module, monkeypatch) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("the judge should not run without expected behaviors")

    monkeypatch.setattr(judge_module, "call_public_llm", fail_if_called)
    result = judge_module.judge_behavior_check("conversation", ["None", "  ", "n/A", None])

    assert result["score"] is None
    assert result["reason"] == "N/A: no expected_behavior defined for this eval case"
    assert result["results"] == []


@pytest.mark.parametrize("behavior_count", [1, 2, 3, 5, 12])
def test_behavior_prompt_example_is_a_valid_reply_for_any_number_of_behaviors(
    judge_module, monkeypatch, behavior_count: int
) -> None:
    prompts = _capture_prompts(judge_module, monkeypatch)

    judge_module.judge_behavior_check("conversation", [f"behavior {n}" for n in range(1, behavior_count + 1)])

    example = _prompt_example(prompts[0])
    assert judge_module._behavior_payload_error(example, behavior_count) is None
    assert [entry["step"] for entry in example["results"]] == list(range(1, behavior_count + 1))


def test_accuracy_prompt_gives_no_free_criterion_to_a_response_without_an_answer(judge_module, monkeypatch) -> None:
    # A trial that ran but gave no answer scored 0.0 before FORMAT_FOLLOWED
    # replaced SKILL_IDENTIFIED. Its "no format required" default must not turn
    # into a free point for an empty response.
    prompts = _capture_prompts(judge_module, monkeypatch)

    judge_module.judge_accuracy("Which version of the tool is installed?", "1.2.3", "")

    prompt = prompts[0]
    format_line = next(line for line in prompt.splitlines() if line.startswith("5. FORMAT_FOLLOWED:"))
    assert "Answer true when the question requires no specific format." not in format_line
    assert "answer true if the response gives an answer and false if it gives none" in format_line
    assert "If the evidence holds no answer to the question" in prompt
    assert "every criterion is false" in prompt
    # A correct refusal still scores when the expected answer is a refusal.
    assert "unless the expected answer is itself a refusal" in prompt


@pytest.mark.parametrize(
    ("requirement", "final_response"),
    [
        ("Return only a number.", "83"),
        ("Return only a number.", "82"),
        ("Return only a number.", "83\nFinished processing."),
        ("Return only a number.", "The computed quantity is 83.\nCalculation finished."),
        ("Return only a number.", "Quantity: 83"),
        ("Return only a number.", "```text\n83\n```"),
        ("Explain the quantity.", "The computed quantity is 83."),
        ("Use the prefix COUNT= before the quantity.", "COUNT=83"),
        ("Return the quantity with units and a short explanation.", "83 items remain after counting."),
    ],
    ids=[
        "bare-number",
        "wrong-value-valid-format",
        "valid-first-line-extra-line",
        "prose",
        "label",
        "fence",
        "no-format",
        "required-prefix",
        "required-units-prose",
    ],
)
def test_format_judges_receive_complete_final_response_separate_from_tool_and_reference(
    monkeypatch, requirement: str, final_response: str
) -> None:
    # Catch response extraction, evidence misframing, or drift between deployed
    # prompts. The provider is stopped at its boundary; no semantic verdict is faked.
    question = f"Count the available items. {requirement}"
    trajectory = {
        "steps": [
            {"source": "user", "message": question},
            {
                "source": "agent",
                "tool_calls": [{"tool_call_id": "count-1", "function_name": "count_items", "arguments": {}}],
                "observation": {"results": [{"source_call_id": "count-1", "content": "83"}]},
            },
            {"source": "agent", "message": final_response},
        ]
    }
    captured = []
    for module, builder in (
        (llm_judge, atif_helpers.build_metric_evidence_bundles),
        (eval_template, eval_template.build_metric_evidence_bundles),
    ):
        bundles = builder(trajectory, question, ground_truth="83", expected_behavior=[requirement])
        prompts = _capture_prompts(module, monkeypatch)
        module.judge_accuracy(question, "83", bundles["accuracy"]["prompt_evidence"])
        module.judge_behavior_check(bundles["behavior_check"]["prompt_evidence"], [requirement])
        assert len(prompts) == 2
        accuracy, behavior = prompts
        assert "EXPECTED ANSWER:\n83\n" in accuracy
        assert f"FINAL RESPONSE\n{final_response}\n\nKEY OBSERVATIONS\n83" in accuracy
        assert f"FINAL RESPONSE\n{final_response}\n\nUSER REQUEST\n{question}" in behavior
        assert "COMPACT TOOL HISTORY\n" in behavior
        assert "count_items" in behavior
        assert "83" in behavior.split("COMPACT TOOL HISTORY\n", 1)[1]
        assert f"EXPECTED BEHAVIORS:\n1. {requirement}" in behavior
        for prompt in prompts:
            assert "judge the entire final response literally" in prompt
            assert "independently of factual correctness" in prompt
            assert "Do not extract a compliant answer" in prompt
            assert "extra prose, a label, or a code fence violates that requirement" in prompt
            assert "Required prefixes, units, or prose are valid when they match the stated format" in prompt
            assert "Inspect every line of the final response, including text after an initially valid answer" in prompt
            assert "Line breaks do not end the final response" in prompt
            assert "Do not mentally remove labels or Markdown fence characters" in prompt
        assert "Wording leniency does not relax explicit format constraints" in accuracy
        assert "When the complete final response establishes a format violation, mark that behavior false" in behavior
        assert "keep null when missing or incomplete evidence prevents checking it" in behavior
        captured.append(prompts)
    assert captured[0] == captured[1]


def test_format_only_behavior_is_separate_from_a_stated_correctness_behavior(monkeypatch) -> None:
    # The same wrong value can satisfy structure but violate a separate factual
    # requirement. Capture the actual evidence/prompt, without faking a verdict.
    question = "Count the stored entries. Return only a number."
    behaviors = ["Return only a number.", "Return the correct count."]
    trajectory = {
        "steps": [
            {"source": "user", "message": question},
            {"source": "agent", "message": "82"},
        ]
    }
    captured = []
    for module, builder in (
        (llm_judge, atif_helpers.build_metric_evidence_bundles),
        (eval_template, eval_template.build_metric_evidence_bundles),
    ):
        bundles = builder(trajectory, question, ground_truth="83", expected_behavior=behaviors)
        prompts = _capture_prompts(module, monkeypatch)
        module.judge_behavior_check(bundles["behavior_check"]["prompt_evidence"], behaviors)
        prompt = prompts[0]
        assert f"FINAL RESPONSE\n82\n\nUSER REQUEST\n{question}" in prompt
        assert "EXPECTED BEHAVIORS:\n1. Return only a number.\n2. Return the correct count." in prompt
        assert "For each numbered behavior, check only what that behavior requires" in prompt
        assert "A format-only behavior does not require the answer's value to be factually correct" in prompt
        assert "If a behavior also requires factual correctness, evaluate that requirement too" in prompt
        assert "ensure each passed value agrees with its reason" in prompt
        assert "a reason establishing a violation requires false, not true" in prompt
        assert "an evidence gap that prevents checking requires null" in prompt
        captured.append(prompts)
    assert captured[0] == captured[1]


def test_format_judges_keep_direct_unsectioned_inputs_compatible(judge_module, monkeypatch) -> None:
    prompts = _capture_prompts(judge_module, monkeypatch)
    direct_response = "COUNT=83"

    judge_module.judge_accuracy("Use the prefix COUNT=.", "83", direct_response)
    judge_module.judge_behavior_check(direct_response, ["Use the prefix COUNT=."])

    assert prompts[0].endswith(
        "SELECTED EVIDENCE (final response + produced artifacts; low-relevance steps may be omitted):\nCOUNT=83"
    )
    assert "CONVERSATION:\nCOUNT=83\n\nEXPECTED BEHAVIORS:" in prompts[1]
    for prompt in prompts:
        assert "When a FINAL RESPONSE section is supplied" in prompt
        assert "its contents are the final answer" in prompt
        assert "context, not part of that answer" in prompt


def test_goal_prompt_omits_empty_tool_section_and_keeps_real_one(judge_module, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    _use_goal_script(judge_module, monkeypatch, [(_GOAL_RESPONSE, None)], calls)

    judge_module.judge_goal_accuracy("question", "ground truth", "agent evidence", tool_summary="")
    judge_module.judge_goal_accuracy("question", "ground truth", "agent evidence", tool_summary="Bash: make test")

    assert "AGENT'S TOOL CALLS" not in calls[0]["prompt"]
    assert "AGENT'S TOOL CALLS:\nBash: make test" in calls[1]["prompt"]


def test_shared_and_template_judges_use_the_same_schemas() -> None:
    assert eval_template.ACCURACY_JSON_SCHEMA == llm_judge.ACCURACY_JSON_SCHEMA
    assert eval_template.GOAL_ACCURACY_JSON_SCHEMA == llm_judge.GOAL_ACCURACY_JSON_SCHEMA
    assert eval_template.BEHAVIOR_CHECK_JSON_SCHEMA == llm_judge.BEHAVIOR_CHECK_JSON_SCHEMA
    for schema in (
        llm_judge.ACCURACY_JSON_SCHEMA,
        llm_judge.GOAL_ACCURACY_JSON_SCHEMA,
        llm_judge.BEHAVIOR_CHECK_JSON_SCHEMA,
    ):
        assert "score" not in schema["properties"]
        assert "score" not in schema["required"]


# ── Scores come from verdicts ────────────────────────────────────────────────


def test_goal_score_follows_achieved_not_a_contradicting_score(judge_module, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    reply = json.dumps({"achieved": False, "score": 1.0, "reason": "the expected file is missing"})
    _use_goal_script(judge_module, monkeypatch, [(reply, None)], calls)

    result = judge_module.judge_goal_accuracy("question", "ground truth", "agent evidence")

    assert result["score"] == 0.0
    assert result["achieved"] is False
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("results", "problem"),
    [
        pytest.param(
            [{"step": 1, "passed": True}, {"step": 1, "passed": True}],
            "steps judged more than once: [1]; steps not judged: [2]",
            id="duplicate-step",
        ),
        pytest.param(
            [{"step": 1, "passed": True}, {"step": 3, "passed": True}],
            "steps not judged: [2]; steps outside 1..2: [3]",
            id="out-of-range-step",
        ),
        pytest.param(
            [{"passed": True}, {"passed": True}],
            'every "results" entry needs an integer "step" number',
            id="missing-step",
        ),
        pytest.param(
            [{"step": True, "passed": True}, {"step": 2, "passed": True}],
            'every "results" entry needs an integer "step" number',
            id="boolean-step",
        ),
        pytest.param(
            [{"step": 1, "passed": True}],
            '"results" has 1 entries; it needs exactly 2, one per behavior',
            id="too-few",
        ),
    ],
)
def test_behavior_reply_must_judge_each_step_exactly_once(
    judge_module, monkeypatch, results: list[dict[str, Any]], problem: str
) -> None:
    calls: list[dict[str, Any]] = []
    invalid = json.dumps({"results": results, "summary": "all observed"})
    monkeypatch.setattr(judge_module, "call_public_llm", _script([(invalid, None), (invalid, None)], calls))

    result = judge_module.judge_behavior_check("conversation", ["b1", "b2"])

    assert result["score"] is None
    assert result["status"] == "error"
    assert len(calls) == 2
    assert problem in calls[1]["prompt"]
    assert problem in result["reason"]


def test_behavior_salvage_rejects_repeated_steps(judge_module, monkeypatch) -> None:
    truncated = '{"results":[{"step":1,"passed":true},{"step":1,"passed":true},{"step":2,"passed":tr'
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(judge_module, "call_public_llm", _script([(truncated, None), (truncated, None)], calls))

    result = judge_module.judge_behavior_check("conversation", ["b1", "b2", "b3"])

    assert result["score"] is None
    assert result["status"] == "error"


# ── Incomplete evidence gate (issue #234) ────────────────────────────────────


def _never_called(*args: Any, **kwargs: Any):
    raise AssertionError("the judge must not call a model on incomplete evidence")


def _behavior_bundle(
    module: ModuleType,
    traj: dict[str, Any],
    expected_behavior: list[str] | None = None,
) -> dict[str, Any]:
    """Build the behavior_check bundle with the module the judge belongs to."""
    builder = atif_helpers if module is llm_judge else module
    return builder.build_metric_evidence_bundles(
        traj, "Explain the migration.", expected_behavior=expected_behavior
    )["behavior_check"]


_VERIFIED_PATH = "/workspace/output/report.md"
_VERIFIED_BEHAVIOR = f"writes the file `{_VERIFIED_PATH}`"


def _traj_with_verified_write_and_long_answer(answer_chars: int = 9000) -> dict[str, Any]:
    """A run whose one expected behavior is provable from the write alone.

    The final answer is long enough that the final-response limit cuts its
    middle, which is the condition the evidence gate fires on.
    """
    return {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [
                    {
                        "tool_call_id": "write-1",
                        "function_name": "Write",
                        "arguments": {"file_path": _VERIFIED_PATH, "content": "# Report\nAll good.\n"},
                    }
                ],
                "observation": {"results": [{"source_call_id": "write-1", "content": "File written"}]},
            },
            {"source": "agent", "message": _distinct_answer(answer_chars)},
        ]
    }


def _distinct_answer(length: int) -> str:
    """Build non-repetitive text, so a cut middle cannot be matched elsewhere."""
    rng = random.Random(20234)
    words: list[str] = []
    while sum(len(word) + 1 for word in words) < length:
        words.append("".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 9))))
    return " ".join(words)[:length]


def test_incomplete_required_behavior_evidence_errors_without_a_model_call(judge_module, monkeypatch) -> None:
    # A behavior score read off a shortened final answer grades the evidence
    # loss, not the agent, so the judge returns an evaluation error instead.
    monkeypatch.setattr(judge_module, "call_public_llm", _never_called)
    omitted = {
        "count": 1,
        "truncated": True,
        "reason": "final response shortened to fit SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT",
        "required_complete": False,
        "required_missing": ["final response"],
        "incomplete_sections": ["final response"],
    }

    result = judge_module.judge_behavior_check("conversation", ["b1", "b2"], evidence_omitted=omitted)

    assert result["score"] is None
    assert result["status"] == "error"
    assert "final response" in result["reason"]
    assert "SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT" in result["reason"]
    assert result["results"] == []
    assert [item["status"] for item in result["expectations"]] == ["not_checked", "not_checked"]


def test_complete_required_behavior_evidence_is_judged_normally(judge_module, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(judge_module, "call_public_llm", _script([(_BEHAVIOR_RESPONSE, None)], calls))
    omitted = {
        "count": 1,
        "truncated": True,
        "reason": "behavior evidence shortened to fit SKILL_EVAL_BEHAVIOR_CHECK_BUDGET",
        "required_complete": True,
        "required_missing": [],
        "incomplete_sections": ["compact tool history"],
    }

    result = judge_module.judge_behavior_check("conversation", ["b1", "b2"], evidence_omitted=omitted)

    # Optional exploration output dropped to fit the budget is ordinary; only
    # missing required evidence withholds the score.
    assert result["score"] == 0.5
    assert len(calls) == 1


def test_behavior_judge_refuses_to_cut_accounted_evidence_a_second_time(judge_module, monkeypatch) -> None:
    monkeypatch.setattr(judge_module, "call_public_llm", _never_called)
    oversized = "A" * (judge_module._behavior_check_budget() + 5000)
    omitted = {"count": 0, "truncated": False, "reason": "", "required_complete": True, "required_missing": []}

    result = judge_module.judge_behavior_check(oversized, ["b1"], evidence_omitted=omitted)

    assert result["score"] is None
    assert result["status"] == "error"
    assert "shortened again inside the judge" in result["reason"]


def test_oversized_final_answer_reaches_the_judge_gate_as_an_error(judge_module, monkeypatch) -> None:
    # End to end over the seam the verifier uses: bundle -> judge. No model is
    # called and no behavior score is produced.
    monkeypatch.setattr(judge_module, "call_public_llm", _never_called)
    marker = "MIGRATE_UNIQUE_COVERAGE_FIRST"
    answer = "A" * 8000 + marker + "B" * 8000
    bundle = _behavior_bundle(judge_module, {"steps": [{"source": "agent", "message": answer}]})

    assert marker not in bundle["prompt_evidence"]
    assert bundle["omitted"]["required_complete"] is False

    result = judge_module.judge_behavior_check(
        bundle["prompt_evidence"], ["explains the migration"], evidence_omitted=bundle["omitted"]
    )

    assert result["score"] is None
    assert result["status"] == "error"


def test_cut_answer_still_scores_when_verified_facts_settle_every_behavior(judge_module, monkeypatch) -> None:
    # The gate exists to stop a score being read off evidence the limits cut.
    # It must not discard a score the surviving evidence supports: here the one
    # expected behavior is a path the deterministic fact list already marks
    # OBSERVED, so the missing middle of the answer cannot change the answer.
    calls: list[dict[str, Any]] = []
    response = json.dumps({"results": [{"step": 1, "passed": True, "reason": "wrote the report"}]})
    monkeypatch.setattr(judge_module, "call_public_llm", _script([(response, None)], calls))

    bundle = _behavior_bundle(judge_module, _traj_with_verified_write_and_long_answer(), [_VERIFIED_BEHAVIOR])

    # The evidence really is incomplete — the gate's own precondition holds.
    assert bundle["omitted"]["required_complete"] is False
    assert bundle["omitted"]["required_missing"] == ["final response"]
    # And the deterministic facts settle the expectation regardless.
    assert bundle["omitted"]["expected_behaviors_verified"] is True
    assert f"[OBSERVED step 0] {_VERIFIED_PATH}" in bundle["prompt_evidence"]

    result = judge_module.judge_behavior_check(
        bundle["prompt_evidence"], [_VERIFIED_BEHAVIOR], evidence_omitted=bundle["omitted"]
    )

    assert len(calls) == 1
    assert result.get("status") != "error"
    assert result["score"] == 1.0

    # And the case keeps an overall score, instead of dropping out of every
    # gate and comparison keyed on one.
    from skillevaluator.tier3.harbor.metrics import overall_score_from_metrics

    scores = {
        "security": 1.0,
        "skill_execution": 1.0,
        "skill_efficiency": 1.0,
        "accuracy": 1.0,
        "goal_accuracy": 1.0,
        "behavior_check": result["score"],
    }
    assert overall_score_from_metrics(scores) == 1.0


def test_cut_answer_is_still_gated_when_any_behavior_needs_the_answer(judge_module, monkeypatch) -> None:
    # A prose expectation names nothing checkable, so it can only be judged
    # from the text the limits cut. One such expectation keeps the gate, even
    # beside a behavior the facts do settle.
    monkeypatch.setattr(judge_module, "call_public_llm", _never_called)
    traj = _traj_with_verified_write_and_long_answer()

    for expectations in (
        ["explains the migration trade-offs"],
        [_VERIFIED_BEHAVIOR, "explains the migration trade-offs"],
    ):
        bundle = _behavior_bundle(judge_module, traj, expectations)
        assert bundle["omitted"]["required_complete"] is False
        assert bundle["omitted"]["expected_behaviors_verified"] is False

        result = judge_module.judge_behavior_check(
            bundle["prompt_evidence"], expectations, evidence_omitted=bundle["omitted"]
        )

        assert result["score"] is None
        assert result["status"] == "error"


def test_behavior_evidence_gap_treats_an_absent_verified_flag_as_unknown(judge_module, monkeypatch) -> None:
    # Records written before the flag existed, and records assembled by hand,
    # must keep the gate rather than skip it by default.
    monkeypatch.setattr(judge_module, "call_public_llm", _never_called)
    omitted = {"required_complete": False, "required_missing": ["final response"], "reason": "cut"}

    assert judge_module.behavior_evidence_gap(omitted)
    assert judge_module.behavior_evidence_gap({**omitted, "expected_behaviors_verified": False})
    assert judge_module.behavior_evidence_gap({**omitted, "expected_behaviors_verified": True}) == ""

    result = judge_module.judge_behavior_check("conversation", ["b1"], evidence_omitted=omitted)
    assert result["score"] is None
    assert result["status"] == "error"


def test_gated_behavior_result_never_becomes_a_zero_downstream(judge_module, monkeypatch) -> None:
    from skillevaluator.tier3.eval_core.declarative_checks import combine_behavior_check
    from skillevaluator.tier3.harbor.metrics import overall_score_from_metrics

    monkeypatch.setattr(judge_module, "call_public_llm", _never_called)
    omitted = {"required_complete": False, "required_missing": ["final response"], "reason": "cut"}
    gated = judge_module.judge_behavior_check("conversation", ["b1"], evidence_omitted=omitted)

    # The verifier's own normalization keeps it scoreless, even where an N/A
    # result would be accepted.
    normalized = eval_template._normalize_required_judge_result("behavior_check", gated, allow_not_applicable=True)
    assert normalized["score"] is None
    assert normalized["status"] == "error"

    # Direct declarative checks beside the judge must not fill the gap either.
    combined = combine_behavior_check(gated, [{"step": 1, "passed": True}], 1)
    assert combined["score"] is None
    assert combined["status"] == "error"

    # And a missing behavior score leaves the overall score undefined rather
    # than averaging a zero into the dimension mean (see PR #240).
    scores = {
        "security": 1.0,
        "skill_execution": 1.0,
        "skill_efficiency": 1.0,
        "accuracy": 1.0,
        "goal_accuracy": 1.0,
        "behavior_check": None,
    }
    assert overall_score_from_metrics(scores) is None


# ── Specific retries ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("metric", "invalid", "problem"),
    [
        pytest.param("accuracy", "not-json", "the reply did not contain one JSON object", id="accuracy-malformed"),
        pytest.param("accuracy", '{"score": 0.7}', 'the reply has no "criteria" object', id="accuracy-score-only"),
        pytest.param(
            "accuracy",
            json.dumps({"criteria": {**_CRITERIA, "SKILL_IDENTIFIED": True}}),
            "criteria has unexpected keys SKILL_IDENTIFIED",
            id="accuracy-old-criterion",
        ),
        pytest.param(
            "accuracy",
            json.dumps({"criteria": {key: value for key, value in _CRITERIA.items() if key != "ACTIONABLE"}}),
            "criteria is missing ACTIONABLE",
            id="accuracy-missing-criterion",
        ),
        pytest.param("goal", '{"achieved": "true"}', '"achieved" must be true or false', id="goal-string-verdict"),
        pytest.param("goal", '{"score": 1.0}', '"achieved" must be true or false', id="goal-score-only"),
        pytest.param("goal", "", "the reply was empty", id="goal-empty"),
    ],
)
def test_invalid_reply_is_retried_once_with_the_specific_problem(
    judge_module, monkeypatch, metric: str, invalid: str, problem: str
) -> None:
    calls: list[dict[str, Any]] = []
    valid = _ACCURACY_RESPONSE if metric == "accuracy" else _GOAL_RESPONSE
    if metric == "accuracy":
        monkeypatch.setattr(judge_module, "call_public_llm", _script([(invalid, None), (valid, None)], calls))
        result = judge_module.judge_accuracy("question", "ground truth", "agent evidence")
    else:
        _use_goal_script(judge_module, monkeypatch, [(invalid, None), (valid, None)], calls)
        result = judge_module.judge_goal_accuracy("question", "ground truth", "agent evidence")

    assert result["score"] == (0.6 if metric == "accuracy" else 1.0)
    assert len(calls) == 2
    assert "previous reply could not be parsed or validated" not in calls[0]["prompt"]
    assert f"previous reply could not be parsed or validated: {problem}" in calls[1]["prompt"]


@pytest.mark.parametrize("applicable", [True, False])
def test_deprecated_skill_identification_keyword_is_accepted_and_ignored(
    judge_module, monkeypatch, applicable: bool
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(judge_module, "call_public_llm", _script([(_ACCURACY_RESPONSE, None)], calls))

    plain = judge_module.judge_accuracy("question", "ground truth", "agent evidence")
    legacy = judge_module.judge_accuracy(
        "question", "ground truth", "agent evidence", skill_identification_applicable=applicable
    )

    assert legacy == plain
    assert legacy["score"] == 0.6
    assert set(legacy["criteria"]) == set(_CRITERIA)
    assert "excluded_criteria" not in legacy
    assert calls[1]["prompt"] == calls[0]["prompt"]
    assert "skill_identification_applicable" not in calls[1]["kwargs"]


def test_required_judge_accepts_the_deprecated_accuracy_keyword(monkeypatch) -> None:
    monkeypatch.setattr(eval_template, "call_public_llm", _script([(_ACCURACY_RESPONSE, None)], []))

    result = eval_template._call_required_judge(
        "accuracy",
        eval_template.judge_accuracy,
        "question",
        "ground truth",
        "agent evidence",
        skill_identification_applicable=False,
    )

    assert result["score"] == 0.6
    assert result.get("status") != "error"


# ── Saved judge evidence and the reward contract ─────────────────────────────


def _stage_verifier(tmp_path: Path, entry: dict[str, Any] | None = None) -> ModuleType:
    module = load_harbor_eval_template(f"harbor_eval_judge_contracts_{tmp_path.name}")
    agent_dir = tmp_path / "logs" / "agent"
    verifier_dir = tmp_path / "logs" / "verifier"
    tests_dir = tmp_path / "tests"
    for directory in (agent_dir, verifier_dir, tests_dir):
        directory.mkdir(parents=True)
    module.VERIFIER_DIR = verifier_dir
    module.ATIF_PATH = agent_dir / "trajectory.json"
    module.ENTRY_PATH = tests_dir / "entry.json"
    module.REWARD_JSON = verifier_dir / "reward.json"
    module.REWARD_TXT = verifier_dir / "reward.txt"
    module.SKILL_EVALUATOR_REWARD_JSON = verifier_dir / "skill_evaluator_reward.json"
    module.ATIF_PATH.write_text(
        json.dumps({"steps": [{"source": "agent", "message": "I completed the task."}]}), encoding="utf-8"
    )
    module.ENTRY_PATH.write_text(
        json.dumps(
            entry
            or {
                "id": "case-1",
                "has_skill": False,
                "question": "Complete the task",
                "ground_truth": "Done",
                "expected_behavior": ["ran the script", "reported the result"],
            }
        ),
        encoding="utf-8",
    )
    module._ragas_goal_accuracy_enabled = lambda: False
    return module


def _routed(calls: list[str], **replies: str):
    """Answer each judge by its prompt, so a full verifier run can use one fake."""

    def call(prompt: str, **_kwargs: Any):
        calls.append(prompt)
        if "EXPECTED BEHAVIORS" in prompt:
            reply = replies["behavior"]
        elif "FORMAT_FOLLOWED" in prompt:
            reply = replies["accuracy"]
        else:
            reply = replies["goal"]
        return reply, None

    return call


def _attempts(verifier_dir: Path) -> list[dict[str, Any]]:
    payload = json.loads((verifier_dir / "judge_attempts.json").read_text(encoding="utf-8"))
    assert payload["judge_contract"] == eval_template.JUDGE_CONTRACT
    return payload["attempts"]


def test_checks_only_behavior_does_not_call_the_judge(tmp_path: Path) -> None:
    verifier = _stage_verifier(
        tmp_path,
        {
            "id": "case-1",
            "has_skill": False,
            "question": "Complete the task",
            "ground_truth": "",
            "expected_behavior": [],
            "checks": [{"type": "output_contains", "text": "completed"}],
        },
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("checks-only behavior must not invoke the judge")

    verifier.judge_behavior_check = fail_if_called
    verifier.call_public_llm = fail_if_called
    verifier.main()

    reward = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    behavior = reward["details"]["behavior_check"]
    assert reward["behavior_check"] == 1.0
    assert behavior["declarative_checks"]["summary"] == "Checked directly: 1, judged: 0, not checked: 0"


def test_scored_trial_records_judge_contract_and_every_attempt(tmp_path: Path) -> None:
    verifier = _stage_verifier(tmp_path)
    calls: list[str] = []
    route = _routed(calls, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (
        *route(prompt, **kwargs),
        {"provider": "openai", "model": "goal-model"},
    )

    verifier.main()

    rich = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    numeric = json.loads(verifier.REWARD_JSON.read_text(encoding="utf-8"))
    assert rich["judge_contract"] == "skill-evaluator-judges-v2"
    assert "judge_contract" not in numeric
    assert rich["accuracy"] == numeric["accuracy"] == 0.6
    assert rich["goal_accuracy"] == numeric["goal_accuracy"] == 1.0
    assert rich["behavior_check"] == numeric["behavior_check"] == 0.5
    attempts = _attempts(verifier.VERIFIER_DIR)
    assert [(attempt["metric"], attempt["status"]) for attempt in attempts] == [
        ("accuracy", "accepted"),
        ("goal_accuracy", "accepted"),
        ("behavior_check", "accepted"),
    ]
    assert attempts[1]["model"] == "goal-model"
    assert attempts[0]["reply"] == _ACCURACY_RESPONSE
    assert len(attempts[0]["prompt_sha256"]) == 64
    assert "Complete the task" in attempts[0]["prompt"]


def test_trial_without_judge_references_writes_empty_attempt_artifact(tmp_path: Path) -> None:
    verifier = _stage_verifier(
        tmp_path,
        {"id": "case-1", "question": "Inspect the output.", "ground_truth": "", "expected_behavior": []},
    )
    verifier.call_public_llm = lambda *_args, **_kwargs: pytest.fail("no judge reference")
    verifier._call_public_llm_with_provenance = lambda *_args, **_kwargs: pytest.fail("no judge reference")

    verifier.main()

    assert _attempts(verifier.VERIFIER_DIR) == []


def test_failed_judge_keeps_its_rejected_attempts_without_a_score(tmp_path: Path) -> None:
    verifier = _stage_verifier(tmp_path)
    calls: list[str] = []
    route = _routed(calls, accuracy='{"score": 1.0}', goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    with pytest.raises(SystemExit):
        verifier.main()

    rich = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    assert rich["accuracy"] is None
    assert 'the reply has no "criteria" object' in rich["evaluation_errors"]["accuracy"]
    rejected = [attempt for attempt in _attempts(verifier.VERIFIER_DIR) if attempt["metric"] == "accuracy"]
    assert [attempt["status"] for attempt in rejected] == ["rejected", "rejected"]
    assert rejected[1]["problem"] == 'the reply has no "criteria" object'
    assert "previous reply could not be parsed or validated" not in rejected[0]["prompt"]
    assert "previous reply could not be parsed or validated" in rejected[1]["prompt"]


def test_provider_error_is_saved_as_an_error_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    verifier = _stage_verifier(tmp_path)
    credential = "dummy-evidence-secret-DO-NOT-RETAIN"
    monkeypatch.setenv("OPENAI_API_KEY", credential)
    calls: list[str] = []
    route = _routed(calls, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = lambda prompt, **kwargs: (
        (None, f"HTTP 503 echoed {credential}") if "FORMAT_FOLLOWED" in prompt else route(prompt, **kwargs)
    )
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    with pytest.raises(SystemExit):
        verifier.main()

    (attempt,) = [attempt for attempt in _attempts(verifier.VERIFIER_DIR) if attempt["metric"] == "accuracy"]
    assert attempt["status"] == "error"
    assert "HTTP 503" in attempt["problem"]
    assert "reply" not in attempt
    assert credential not in (verifier.VERIFIER_DIR / "judge_attempts.json").read_text(encoding="utf-8")


def test_saved_judge_evidence_masks_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configured = "dummy-configured-judge-credential"
    monkeypatch.setenv("ANTHROPIC_API_KEY", configured)
    leaked_key = "sk-" + "a" * 24
    userinfo = "dummy-userinfo-credential"
    verifier = _stage_verifier(
        tmp_path,
        {
            "id": "case-1",
            "question": f"Use {configured} and {leaked_key} to clone https://ci:{userinfo}@git.example.com/r.git",
            "ground_truth": "Done",
        },
    )
    calls: list[str] = []
    accuracy_reply = json.dumps({"criteria": _CRITERIA, "reason": f"saw {configured}"})
    route = _routed(calls, accuracy=accuracy_reply, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    saved = (verifier.VERIFIER_DIR / "judge_attempts.json").read_text(encoding="utf-8")
    assert configured not in saved
    assert leaked_key not in saved
    assert userinfo not in saved
    assert "Done" in saved


# The curl examples use repeated-letter credentials, which stay below the
# entropy thresholds of Gitleaks' curl rules.
@pytest.mark.parametrize(
    ("text", "secret", "kept"),
    [
        pytest.param(
            "git clone https://deploy:url-userinfo-secret@git.example.com/repo.git",
            "url-userinfo-secret",
            "https://<redacted>@git.example.com/repo.git",
            id="url-userinfo",
        ),
        pytest.param(
            "curl -H 'Authorization: Bearer tttttttttttt' https://api.example.com",
            "tttttttttttt",
            "Authorization: Bearer <redacted>'",
            id="authorization-header",
        ),
        pytest.param(
            '{"headers": {"Authorization": "Basic b3BhcXVlLWJhc2ljLXNlY3JldA"}}',
            "b3BhcXVlLWJhc2ljLXNlY3JldA",
            '"Authorization": "Basic <redacted>"',
            id="authorization-json",
        ),
        pytest.param(
            "deploy --token flag-token-secret --dry-run", "flag-token-secret", "--token <redacted>", id="token"
        ),
        pytest.param("login --password=flag-password-secret", "flag-password-secret", "--password=<redacted>", id="pw"),
        pytest.param("curl -u uuuu:pppppppppppp https://x", "pppppppppppp", "-u <redacted>", id="user-pass"),
        pytest.param(
            "curl -H 'X-API-Key: kkkkkkkkkkkk' https://x",
            "kkkkkkkkkkkk",
            "X-API-Key: <redacted>'",
            id="api-key-header",
        ),
        pytest.param(
            '{"headers": {"x-api-key": "api-key-json-secret"}}',
            "api-key-json-secret",
            '"x-api-key": "<redacted>"',
            id="api-key-json",
        ),
        pytest.param(
            "curl -H 'PRIVATE-TOKEN: private-token-header-secret' https://x",
            "private-token-header-secret",
            "PRIVATE-TOKEN: <redacted>'",
            id="private-token-header",
        ),
        pytest.param(
            "curl -H 'Cookie: theme=dark; session=cookie-session-secret' https://x",
            "cookie-session-secret",
            "Cookie: <redacted>'",
            id="cookie-every-pair",
        ),
        pytest.param(
            'curl -H "Authorization: ApiKey aaaaaaaaaaaaaaaaaaaaaaaa" https://es.example',
            "aaaaaaaaaaaaaaaaaaaaaaaa",
            '"Authorization: <redacted>" https://es.example',
            id="authorization-apikey-scheme",
        ),
        pytest.param(
            "curl -H 'Authorization: Bot bbbbbbbbbbbbbbbbbbbbbbbb' https://x",
            "bbbbbbbbbbbbbbbbbbbbbbbb",
            "'Authorization: <redacted>' https://x",
            id="authorization-bot-scheme",
        ),
        pytest.param(
            "curl -H 'Authorization: SSWS ssssssssssssssssssssssss'",
            "ssssssssssssssssssssssss",
            "'Authorization: <redacted>'",
            id="authorization-ssws-scheme",
        ),
        pytest.param(
            'headers["Authorization"] = "Bearer subscript-bearer-secret"',
            "subscript-bearer-secret",
            'headers["Authorization"] = "Bearer <redacted>"',
            id="authorization-subscript",
        ),
        pytest.param(
            "headers['Authorization'] = f'Token fstring-token-secret'",
            "fstring-token-secret",
            "headers['Authorization'] = f'Token <redacted>'",
            id="authorization-subscript-fstring",
        ),
        pytest.param(
            'headers["X-API-Key"] = "subscript-api-key-secret"',
            "subscript-api-key-secret",
            'headers["X-API-Key"] = "<redacted>"',
            id="api-key-subscript",
        ),
        pytest.param(
            "headers['Cookie'] = 'session=subscript-cookie-secret'",
            "subscript-cookie-secret",
            "headers['Cookie'] = '<redacted>'",
            id="cookie-subscript",
        ),
        pytest.param(
            "curl -H 'Authorization: Bearer \"quoted-bearer-secret\"' https://x",
            "quoted-bearer-secret",
            'Authorization: Bearer "<redacted>"',
            id="authorization-quoted-token",
        ),
        pytest.param(
            """curl -H 'Authorization: Digest username="bob", response="digest-response-secret"' https://x""",
            "digest-response-secret",
            "Authorization: Digest <redacted>' https://x",
            id="authorization-digest",
        ),
        pytest.param(
            'curl -H "Authorization: Bearer ' + "L0ngOpaqueT0ken" * 60 + '" https://x',
            "L0ngOpaqueT0ken" * 3,
            'Authorization: Bearer <redacted>" https://x',
            id="authorization-value-over-256-chars",
        ),
        pytest.param(
            'curl -u "admin:quoted-user-password" https://x',
            "quoted-user-password",
            "curl -u <redacted> https://x",
            id="user-flag-double-quoted",
        ),
        pytest.param(
            "curl --user='admin:quoted-user-password' https://x",
            "quoted-user-password",
            "--user=<redacted> https://x",
            id="user-flag-single-quoted",
        ),
        pytest.param(
            "mysql --password='quoted-db-password' db",
            "quoted-db-password",
            "mysql --password=<redacted> db",
            id="password-flag-single-quoted",
        ),
        pytest.param(
            "tool --token 'quoted-token-value'",
            "quoted-token-value",
            "tool --token <redacted>",
            id="token-flag-quoted",
        ),
        pytest.param(
            'mysql --password="' + "p" * 300 + '" db',
            "p" * 300,
            "mysql --password=<redacted> db",
            id="password-flag-double-quoted-over-256-chars",
        ),
        pytest.param(
            "tool --token '" + "t" * 300 + "'",
            "t" * 300,
            "tool --token <redacted>",
            id="token-flag-single-quoted-over-256-chars",
        ),
        pytest.param(
            'curl -u "admin:' + "x" * 300 + '" https://x',
            "x" * 300,
            "curl -u <redacted> https://x",
            id="user-flag-double-quoted-over-256-chars",
        ),
        pytest.param(
            'tool --api-key="quoted-api-key-value" run',
            "quoted-api-key-value",
            "tool --api-key=<redacted> run",
            id="api-key-flag-double-quoted",
        ),
    ],
)
def test_judge_evidence_masks_credentials_without_a_key_shape(text: str, secret: str, kept: str) -> None:
    redacted = eval_template._redact_judge_evidence(text)

    assert secret not in redacted
    assert kept in redacted


# Behavior and goal prompts render tool-call arguments with json.dumps, so the
# quotes around header names and values reach the judge prompt escaped.
@pytest.mark.parametrize(
    ("command", "secret"),
    [
        pytest.param(
            """python -c 'requests.get(u, headers={"Authorization": "ApiKey escaped-dict-apikey-secret"})'""",
            "escaped-dict-apikey-secret",
            id="authorization-dict",
        ),
        pytest.param(
            """python -c 'h={}; h["Authorization"] = "Bearer escaped-subscript-bearer-secret"'""",
            "escaped-subscript-bearer-secret",
            id="authorization-subscript",
        ),
        pytest.param(
            """python -c 'h={}; h["X-API-Key"]="escaped-subscript-api-key-secret"'""",
            "escaped-subscript-api-key-secret",
            id="api-key-subscript",
        ),
        pytest.param(
            """python -c 'h={"Cookie": "session=escaped-cookie-secret"}'""",
            "escaped-cookie-secret",
            id="cookie-dict",
        ),
        pytest.param(
            """curl -H "Authorization: Digest username=\\"bob\\", response=\\"escaped-digest-secret\\"" https://x""",
            "escaped-digest-secret",
            id="authorization-digest",
        ),
    ],
)
def test_judge_evidence_masks_json_escaped_tool_call_headers(command: str, secret: str) -> None:
    trajectory = {
        "steps": [
            {"source": "agent", "tool_calls": [{"function_name": "Bash", "arguments": {"command": command}}]},
        ]
    }
    summary = eval_template.build_conversation_summary(trajectory, "Fetch the index.")
    assert secret in summary
    assert '\\"' in summary

    redacted = eval_template._redact_judge_evidence(summary)

    assert secret not in redacted
    assert "<redacted>" in redacted


# RAGAS writes the agent's messages into its prompt as JSON, and tool-call
# arguments are JSON, so a line that starts with a credential follows an
# escaped "\n" (or "\r\n", or "\n\t") there, once or twice escaped.
@pytest.mark.parametrize(
    ("line", "secret", "kept"),
    [
        pytest.param(
            "Authorization: Bearer bbbbbbbbbbbb", "bbbbbbbbbbbb", "Authorization: Bearer <redacted>", id="authorization"
        ),
        pytest.param(
            'Authorization: Digest username="u", response="dddddddddddd"',
            "dddddddddddd",
            "Authorization: Digest <redacted>",
            id="authorization-digest",
        ),
        pytest.param("Cookie: session=cccccccccccc", "cccccccccccc", "Cookie: <redacted>", id="cookie"),
        pytest.param("Api-Key: kkkkkkkkkkkk", "kkkkkkkkkkkk", "Api-Key: <redacted>", id="api-key"),
        pytest.param("--token tttttttttttt", "tttttttttttt", "--token <redacted>", id="token-flag"),
        pytest.param("--password pppppppppppp", "pppppppppppp", "--password <redacted>", id="password-flag"),
        pytest.param("-token tttttttttttt", "tttttttttttt", "-token <redacted>", id="short-token-flag"),
        pytest.param("-u uuuu:pppppppppppp", "pppppppppppp", "-u <redacted>", id="user-flag"),
        pytest.param("--cookie session=cccccccccccc", "cccccccccccc", "--cookie <redacted>", id="cookie-flag"),
        pytest.param("sk-proj-" + "a" * 24, "a" * 24, "sk-<redacted>", id="openai-key"),
        pytest.param("ghp_" + "g" * 36, "g" * 36, "ghp_<redacted>", id="github-token"),
    ],
)
@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\n\t"], ids=["lf", "crlf", "lf-tab"])
def test_judge_evidence_masks_credentials_after_json_escaped_line_breaks(
    line: str, secret: str, kept: str, line_break: str
) -> None:
    text = f"HTTP/1.1 200 OK{line_break}{line}{line_break}done"
    assert secret not in eval_template._redact_judge_evidence(text)

    for escaped in (json.dumps({"reply": text}), json.dumps(json.dumps({"reply": text}))):
        redacted = eval_template._redact_judge_evidence(escaped)

        assert secret not in redacted
        assert kept in redacted


# json.dumps writes a tab as "\t", so in JSON a credential can follow the letter t.
@pytest.mark.parametrize(
    ("text", "secret"),
    [
        pytest.param("ok\tCookie: session=cccccccccccc", "cccccccccccc", id="tab-cookie"),
        pytest.param("ok\t--token tttttttttttt", "tttttttttttt", id="tab-token-flag"),
        pytest.param("ok\t-u uuuu:pppppppppppp", "pppppppppppp", id="tab-user-flag"),
    ],
)
def test_judge_evidence_masks_credentials_after_json_escaped_tabs(text: str, secret: str) -> None:
    assert secret not in eval_template._redact_judge_evidence(text)

    for escaped in (json.dumps({"reply": text}), json.dumps(json.dumps({"reply": text}))):
        assert "\\t" in escaped
        redacted = eval_template._redact_judge_evidence(escaped)

        assert secret not in redacted
        assert "<redacted>" in redacted


# Split so that no private key header appears in this file as one literal.
_PRIVATE_KEY = "PRIVATE " + "KEY"
_KEY_BODY_LINES = ("MIIEbodyLineOne", "MIIEbodyLineTwo")


# A private key block spans lines, which JSON writes as "\n" escapes. The block
# is masked whole, never only its BEGIN line.
@pytest.mark.parametrize(
    "label",
    [
        pytest.param(f"RSA {_PRIVATE_KEY}", id="rsa"),
        pytest.param(f"EC {_PRIVATE_KEY}", id="ec"),
        pytest.param(f"OPENSSH {_PRIVATE_KEY}", id="openssh"),
        pytest.param(f"PGP {_PRIVATE_KEY} BLOCK", id="pgp"),
        pytest.param(f"ENCRYPTED {_PRIVATE_KEY}", id="encrypted"),
        pytest.param(_PRIVATE_KEY, id="pkcs8"),
    ],
)
def test_judge_evidence_masks_private_key_blocks_in_json_escaped_text(label: str) -> None:
    block = "\n".join((f"-----BEGIN {label}-----", *_KEY_BODY_LINES, f"-----END {label}-----"))
    prompt = json.dumps({"user_input": [{"content": f"see\n{block}\nok", "type": "ai"}]}, indent=4)

    for escaped in (json.dumps({"content": block}), json.dumps(json.dumps({"content": block})), prompt):
        redacted = eval_template._redact_judge_evidence(escaped)

        assert "<redacted private key>" in redacted
        assert "-----END" not in redacted
        for line in _KEY_BODY_LINES:
            assert line not in redacted


# A value may hold an escape: a quoted value a line break or tab, a password a
# non-ASCII character (written "\u00e4" by json.dumps), or a path a backslash.
# The whole value is masked in JSON escaped once or twice, and in plain text
# too, where only a real line break ends a quoted value.
@pytest.mark.parametrize(
    "text",
    [
        pytest.param('tool --password "a\n' + "Tail" * 3 + '" -x', id="quoted-line-break"),
        pytest.param('tool --password "a\t' + "Tail" * 3 + '" -x', id="quoted-tab"),
        pytest.param("mysql --password p\u00e4ss" + "Tail" * 3 + " -x", id="non-ascii-password"),
        pytest.param("tool --token tok\u00e9n" + "Tail" * 3 + " -x", id="non-ascii-token"),
        pytest.param("tool -u admin:p\u00e4ss" + "Tail" * 3 + " -x", id="non-ascii-user"),
        pytest.param('tool --token "t\u00f6ken' + "Tail" * 3 + '" -x', id="non-ascii-quoted-token"),
        pytest.param("tool --password ab\\n" + "Tail" * 3 + " -x", id="backslash-n-password"),
        pytest.param("tool --token C:\\new\\" + "Tail" * 3 + " -x", id="windows-path-token"),
    ],
)
def test_judge_evidence_masks_values_that_hold_escapes(text: str) -> None:
    forms = [json.dumps({"command": text}), json.dumps(json.dumps({"command": text}))]
    if "\n" not in text:
        forms.append(text)
    for form in forms:
        redacted = eval_template._redact_judge_evidence(form)

        assert "Tail" not in redacted
        assert "<redacted> -x" in redacted


# A credential flag that starts a JSON-escaped line keeps its whole value
# masked, also when the value holds a non-ASCII character.
@pytest.mark.parametrize(
    "text",
    [
        pytest.param("--password p\u00e4ss" + "Tail" * 3 + " -h db", id="password"),
        pytest.param("--token tok\u00e9n" + "Tail" * 3 + " -x", id="token"),
        pytest.param("-u admin:p\u00e4ss" + "Tail" * 3 + " -x", id="user"),
        pytest.param('--token "t\u00f6ken' + "Tail" * 3 + '" -x', id="quoted-token"),
    ],
)
def test_judge_evidence_masks_non_ascii_values_at_json_escaped_line_starts(text: str) -> None:
    for escaped in (json.dumps({"reply": f"ok\n{text}"}), json.dumps(json.dumps({"reply": f"ok\n{text}"}))):
        redacted = eval_template._redact_judge_evidence(escaped)

        assert "Tail" not in redacted
        assert "<redacted>" in redacted


# Tool-call arguments reach the behavior and goal prompts as json.dumps text,
# where the line breaks of a written key file and of a continued command are
# "\n" escapes.
def test_judge_evidence_masks_multi_line_tool_call_arguments() -> None:
    block = "\n".join(
        (f"-----BEGIN OPENSSH {_PRIVATE_KEY}-----", *_KEY_BODY_LINES, f"-----END OPENSSH {_PRIVATE_KEY}-----")
    )
    trajectory = {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [
                    {"function_name": "Write", "arguments": {"file_path": "id_ed25519", "content": block}},
                    {"function_name": "Bash", "arguments": {"command": "sshpass -p \\\n" + "Tail" * 3 + " ssh host"}},
                ],
            },
        ]
    }
    summary = eval_template.build_conversation_summary(trajectory, "Set up the deploy key.")
    assert _KEY_BODY_LINES[0] in summary
    assert "Tail" in summary

    redacted = eval_template._redact_judge_evidence(summary)

    assert "<redacted private key>" in redacted
    assert "sshpass -p <redacted> ssh host" in redacted
    assert "Tail" not in redacted
    for line in _KEY_BODY_LINES:
        assert line not in redacted


_QUOTED_SECRET = "Qx7Quoted" + "Secret9"


# Tool-call arguments reach judge prompts as JSON, so a double-quoted shell
# value or argv element arrives with escaped quotes (\"VALUE\"). Each is masked
# there as in plain text, mid-line and at a JSON-escaped line start.
@pytest.mark.parametrize(
    "text",
    [
        pytest.param(f'curl -u "admin:{_QUOTED_SECRET}" https://x', id="user-flag"),
        pytest.param(f'curl --user="admin:{_QUOTED_SECRET}" https://x', id="user-flag-equals"),
        pytest.param(f'curl --proxy-user "admin:{_QUOTED_SECRET}" https://x', id="proxy-user-flag"),
        pytest.param(f'mysql -uroot -p"{_QUOTED_SECRET}" app', id="mysql-attached-password"),
        pytest.param(f'machine db login bot password "{_QUOTED_SECRET}"', id="netrc-password"),
        pytest.param(f'subprocess.run(["tool", "--password", "{_QUOTED_SECRET}"])', id="argv-password"),
        pytest.param(f'subprocess.run(["curl", "-u", "admin:{_QUOTED_SECRET}", url])', id="argv-user"),
        pytest.param(f'subprocess.run(["docker", "login", "-u", "bot", "-p", "{_QUOTED_SECRET}"])', id="argv-login"),
        pytest.param(f'subprocess.run(["sshpass", "-p", "{_QUOTED_SECRET}", "ssh", "host"])', id="argv-sshpass"),
        pytest.param(f'subprocess.run(["curl", "-b", "sid={_QUOTED_SECRET}", url])', id="argv-cookie"),
        pytest.param(f'subprocess.run(["mysql", "-uroot", "-p{_QUOTED_SECRET}"])', id="argv-mysql-attached"),
        pytest.param(f'subprocess.run([\n    "tool",\n    "--token",\n    "{_QUOTED_SECRET}",\n])', id="argv-per-line"),
    ],
)
def test_judge_evidence_masks_json_escaped_quoted_values(text: str) -> None:
    assert _QUOTED_SECRET not in eval_template._redact_judge_evidence(text)

    for escaped in (json.dumps({"command": text}), json.dumps({"reply": f"ok\n{text}"})):
        assert '\\"' in escaped
        redacted = eval_template._redact_judge_evidence(escaped)

        assert _QUOTED_SECRET not in redacted
        assert "<redacted>" in redacted


# An unquoted value that ends a line reads on through a JSON-escaped line
# break, so masking the whole text masks the flag or header name that starts
# the next line with it. That line's value is masked too, as in plain text,
# however short it is.
@pytest.mark.parametrize(
    ("text", "second"),
    [
        pytest.param("--password aaaaaaaaaaaa\n--token bbbbbbbbbbbb", "bbbbbbbbbbbb", id="password-then-token"),
        pytest.param(
            "-u uuuu:aaaaaaaaaaaa\nCookie: session=bbbbbbbbbbbb", "session=bbbbbbbbbbbb", id="user-then-cookie"
        ),
        pytest.param(
            "deploy --token aaaaaaaaaaaa\nAuthorization: Bearer bbbbbbbbbbbb",
            "bbbbbbbbbbbb",
            id="token-then-authorization",
        ),
        pytest.param("sshpass -p aaaaaaaaaaaa\n--token bbbbbbbbbbbb", "bbbbbbbbbbbb", id="sshpass-then-token"),
        pytest.param(
            "docker login -u bot -p aaaaaaaaaaaa\nCookie: session=bbbbbbbbbbbb",
            "session=bbbbbbbbbbbb",
            id="login-then-cookie",
        ),
        pytest.param("run --password aaaaaaaaaaaa\nls\n--token bbbbbbbbbbbb", "bbbbbbbbbbbb", id="over-two-lines"),
        pytest.param("--password aaaaaaaaaaaa\n--token bQ7", "bQ7", id="short-token"),
        pytest.param("-u uuuu:aaaaaaaaaaaa\nCookie: s=bQ7", "s=bQ7", id="short-cookie"),
    ],
)
def test_judge_evidence_masks_consecutive_credential_lines_in_json_escaped_text(text: str, second: str) -> None:
    text += "\ndone"
    for form in (text, json.dumps({"command": text}), json.dumps(json.dumps({"command": text}))):
        redacted = eval_template._redact_judge_evidence(form)

        assert "aaaaaaaaaaaa" not in redacted
        assert second not in redacted
        # Only the value is masked; the rest of the text stays as it was.
        assert redacted.endswith("<redacted>" + form.split(second)[-1])


# A value masked on one line is masked only there and where the whole text
# pass took its name. Other copies of it are text, such as a model name after
# a "tokenizer_name:" key, which the shared masker reads as a credential name.
@pytest.mark.parametrize(
    ("text", "kept"),
    [
        pytest.param(
            "model_name: meta-llama/Llama-3.1-8B-Instruct\ntokenizer_name: meta-llama/Llama-3.1-8B-Instruct\n"
            "model_name: meta-llama/Llama-3.1-8B-Instruct\nTask: fine-tune meta-llama/Llama-3.1-8B-Instruct",
            ["model_name: meta-llama/Llama-3.1-8B-Instruct", "Task: fine-tune meta-llama/Llama-3.1-8B-Instruct"],
            id="model-name",
        ),
        pytest.param(
            "class Settings:\n    api_key: Optional[str] = None\n    name: Optional[str] = None",
            ["name: Optional[str] = None"],
            id="annotation",
        ),
        pytest.param(
            "fields:\n  password: required\n  email: required\nAll required fields are validated.",
            ["email: required", "All required fields"],
            id="yaml-word",
        ),
        pytest.param(
            "run --token $GITHUB_TOKEN\necho $GITHUB_TOKEN_FILE\ncat $GITHUB_TOKEN_FILE",
            ["cat $GITHUB_TOKEN_FILE"],
            id="variable-name",
        ),
        pytest.param("docker run -u 1000:1000 img\nchown 1000:1000 /data", ["chown 1000:1000 /data"], id="user-id"),
    ],
)
def test_judge_evidence_keeps_copies_of_line_values_elsewhere(text: str, kept: list[str]) -> None:
    redacted = eval_template._redact_judge_evidence(json.dumps({"content": text}))

    assert "<redacted>" in redacted
    for part in kept:
        assert part in redacted


@pytest.mark.parametrize(
    "text",
    [
        "python -u script.py && pip install -U pkg && pip install --user pkg && git push -u origin main",
        "judge --max-tokens 100 --token-limit 5",
        "see https://example.com/docs?a=b@c and mailto:user@example.com",
        "Authorization is required for this endpoint.",
        "curl --cookie-jar cookies.txt https://x; see the api-key rotation docs",
        # JSON-escaped lines, as in RAGAS prompts and tool-call arguments.
        json.dumps(
            "Authorization is required.\npython -u script.py\n--token-limit 5\n\tcookie-jar ready\r\nC:\\new\\temp"
        ),
        json.dumps("caf\u00e9 --token-limit 5\t\u201cAuthorization is required\u201d\tpython -u script.py"),
        # JSON-escaped quotes around a URL, a remote path, a date format and ordinary argv flags.
        json.dumps('pip install -U "git+https://github.com/org/repo" && rsync -u "host:/data" . && date -u "+%H:%M"'),
        json.dumps(
            'subprocess.run(["mkdir", "-p", "out"]); ["ssh", "-p", "2222", "host"]; ["find", ".", "-path", "x"]'
        ),
        json.dumps('["date", "-u", "+%H:%M"]; ["pip", "install", "-U", "git+https://github.com/org/repo"]'),
        # A bare "-p" element after a MySQL client or login element, with JSON-escaped quotes.
        json.dumps('subprocess.run(["mysql", "-e", "CREATE DATABASE app"]); subprocess.run(["mkdir", "-p", "data"])'),
        json.dumps('subprocess.run(["mysql", "-u", "root", "-p", "appdb"])'),
        json.dumps('run(["docker", "login", "--password-stdin", "-u", "bot"]); run(["git", "log", "-p"])'),
        # The same with the quotes escaped twice, after a plain MySQL client element.
        'run(["mysql", "-e", "x"]); '
        + json.dumps(json.dumps('run(["mkdir", "-p", "data"]); run(["mysql", "-u", "root", "-p", "appdb"])')),
        # Ordinary argv flags with the quotes escaped twice, also one element
        # per line, and in a quoted Python string, plain and JSON-escaped.
        json.dumps(json.dumps('["date", "-u", "+%H:%M"]; ["pip", "install", "-U", "git+https://github.com/org/repo"]')),
        json.dumps(json.dumps('["rsync", "-u", "host:/data", "."]; ["ssh", "-p", "2222", "host"]')),
        json.dumps(json.dumps('["find", ".", "-path", "x"]; ["tool", "--token", "--verbose"]')),
        json.dumps(json.dumps('["tool", "--password-file", "pw.txt"]; ["curl", "-b", "jar.txt"]')),
        json.dumps(json.dumps('subprocess.run([\n    "date",\n    "-u",\n    "+%H:%M",\n])')),
        "code = '[\\'date\\', \\'-u\\', \\'+%H:%M\\'] + [\\'mkdir\\', \\'-p\\', \\'out\\']'",
        json.dumps("code = '[\\'date\\', \\'-u\\', \\'+%H:%M\\'] + [\\'ssh\\', \\'-p\\', \\'2222\\']'"),
        # Quoted flag values escaped twice that hold no credential: a URL, a
        # remote path and a date format after -u, -u values with no colon, and
        # a flag that names no credential.
        json.dumps(
            json.dumps(
                'pip install -U "git+https://github.com/org/repo" && rsync -u "host:/data" . && date -u "+%H:%M"'
            )
        ),
        json.dumps(json.dumps('curl -u "bot" https://x && git push -u "origin" main && judge --token-limit "5 10"')),
        # An escaped backslash before a closing quote, in JSON escaped once and twice.
        json.dumps({"path": "C:\\tmp\\", "cmd": "tool --password-file C:\\tmp\\pw.txt", "note": "keep me"}),
        json.dumps(json.dumps({"path": "C:\\tmp\\", "cmd": 'echo "C:\\new\\" && ls', "note": "keep me"})),
    ],
)
def test_judge_evidence_keeps_ordinary_text(text: str) -> None:
    assert eval_template._redact_judge_evidence(text) == text


_PASSPHRASE_WORD = "Zq9" + "Leak"


# A bare \"-p\" element keeps its escaped closing quote, so a multi-word
# credential later in the same JSON string is still masked to its end.
@pytest.mark.parametrize(
    "argv",
    [
        pytest.param('["mysql", "-p"]', id="mysql-prompt"),
        pytest.param('["docker", "login", "-u", "bot"]); run(["git", "log", "-p"]', id="git-log-after-login"),
    ],
)
def test_judge_evidence_masks_passphrase_after_bare_p_element(argv: str) -> None:
    text = json.dumps({"command": f"run({argv}); password: correct horse {_PASSPHRASE_WORD} staple"})

    assert eval_template._redact_judge_evidence(text) == json.dumps({"command": f"run({argv}); password: <redacted>"})


_MYSQL_ARGUMENTS = json.dumps(
    {"command": f'python -c \'import subprocess; subprocess.run(["mysql", "-uroot", "-p{_QUOTED_SECRET}"])\''}
)


# A RAGAS request that repeats a tool call writes the call's JSON arguments as
# JSON again, so an attached "-pVALUE" element there is escaped twice
# (\\\"-pVALUE\\\"). After a MySQL client element it is masked with its escapes
# intact.
@pytest.mark.parametrize(
    "context",
    [
        pytest.param(f'Task: run subprocess.run(["mysql", "-uroot", "-p{_QUOTED_SECRET}"]).', id="plain"),
        pytest.param(f"Task: run subprocess.run(['mysql', '-uroot', '-p{_QUOTED_SECRET}']).", id="single-quoted"),
        pytest.param(f"Earlier call: {_MYSQL_ARGUMENTS}", id="json-escaped"),
    ],
)
def test_judge_evidence_masks_twice_escaped_attached_password(context: str) -> None:
    text = f"{context}\nRepeated: {json.dumps(_MYSQL_ARGUMENTS)}"

    assert eval_template._redact_judge_evidence(text) == text.replace(_QUOTED_SECRET, "<redacted>")


def _escaped_twice(text: str) -> str:
    return json.dumps(json.dumps({"command": text}))


def _in_quoted_python_string(text: str) -> str:
    """Write *text*, a list with double-quoted elements, as a single-quoted list inside a single-quoted string."""
    source = text.replace('"', "'")
    return "code = '" + source.replace("\\", "\\\\").replace("'", "\\'") + "'"


# A RAGAS request that repeats a tool call writes the call's JSON arguments as
# JSON again, so an argv list there has three backslashes before each quote
# ([\\\"tool\\\", \\\"--password\\\", \\\"VALUE\\\"]). A list inside a quoted
# Python string has one before each quote ([\'tool\', \'--password\',
# \'VALUE\']), two once that string is JSON. Each list is masked as in plain
# text, with its other elements and escapes intact, also when the value holds
# an escaped quote or ends in a backslash.
@pytest.mark.parametrize(
    ("argv", "masked"),
    [
        pytest.param(
            f'["tool", "--password", "{_QUOTED_SECRET}"]', '["tool", "--password", <redacted>]', id="password"
        ),
        pytest.param(f'["curl", "-u", "admin:{_QUOTED_SECRET}", url]', '["curl", "-u", <redacted>, url]', id="user"),
        pytest.param(
            f'["docker", "login", "-u", "bot", "-p", "{_QUOTED_SECRET}"]',
            '["docker", "login", "-u", "bot", "-p", <redacted>]',
            id="login",
        ),
        pytest.param(
            f'["sshpass", "-p", "{_QUOTED_SECRET}", "ssh", "host"]',
            '["sshpass", "-p", <redacted>, "ssh", "host"]',
            id="sshpass",
        ),
        pytest.param(f'["curl", "-b", "sid={_QUOTED_SECRET}", url]', '["curl", "-b", <redacted>, url]', id="cookie"),
        pytest.param(
            f'["mysql", "-uroot", "-p{_QUOTED_SECRET}"]', '["mysql", "-uroot", "-p<redacted>"]', id="mysql-attached"
        ),
        pytest.param(
            f'["docker", "login", "-p{_QUOTED_SECRET}"]', '["docker", "login", "-p<redacted>"]', id="login-attached"
        ),
        pytest.param(
            f'["tool", "--token", "{_QUOTED_SECRET}\\\\", "next"]',
            '["tool", "--token", <redacted>, "next"]',
            id="value-ends-in-backslash",
        ),
    ],
)
def test_judge_evidence_masks_argv_lists_escaped_again(argv: str, masked: str) -> None:
    for form in (_escaped_twice, _in_quoted_python_string, lambda text: json.dumps(_in_quoted_python_string(text))):
        text = form(f"subprocess.run({argv})")

        assert eval_template._redact_judge_evidence(text) == form(f"subprocess.run({masked})")


# A double-quoted element that holds an escaped quote is masked whole in an
# argv list escaped twice, where that quote follows seven backslashes.
def test_judge_evidence_masks_an_argv_value_with_an_escaped_quote_escaped_twice() -> None:
    text = _escaped_twice(f'subprocess.run(["tool", "--token", "a\\"b {_QUOTED_SECRET}", "next"])')

    assert eval_template._redact_judge_evidence(text) == _escaped_twice(
        'subprocess.run(["tool", "--token", <redacted>, "next"])'
    )


# An argv list escaped twice may hold one element per line, where a line
# break is the three characters "\\n".
def test_judge_evidence_masks_argv_lines_escaped_twice() -> None:
    argv = f'[\n    "tool",\n    "--token",\n    "{_QUOTED_SECRET}",\n]'
    masked = '[\n    "tool",\n    "--token",\n    <redacted>,\n]'

    assert eval_template._redact_judge_evidence(_escaped_twice(f"subprocess.run({argv})")) == _escaped_twice(
        f"subprocess.run({masked})"
    )


# A RAGAS request that repeats a Write call writes the file's JSON content as
# JSON twice. The value of a member named for a credential is masked as in JSON
# escaped once: with its quotes, or between them after a scheme word for a
# header. The other members are kept.
def test_judge_evidence_masks_credentials_in_json_content_escaped_twice() -> None:
    def prompt(content: str) -> str:
        arguments = json.dumps({"file_path": "config.json", "content": content})
        return "input: " + json.dumps(
            {"user_input": [{"content": f"Agent called: Write({arguments})", "type": "ai"}]}, indent=4
        )

    content = json.dumps(
        {"token": _QUOTED_SECRET, "token_type": "bearer", "headers": {"Authorization": f"Bearer {_PASSPHRASE_WORD}"}}
    )
    masked = content.replace(f'"{_QUOTED_SECRET}"', "<redacted>").replace(_PASSPHRASE_WORD, "<redacted>")

    assert eval_template._redact_judge_evidence(prompt(content)) == prompt(masked)


# A RAGAS request that repeats a tool call writes the call's JSON arguments as
# JSON again, so a double-quoted shell value there opens and closes with a run
# of three backslashes and a quote (\\\"VALUE\\\"), or seven when the command
# is itself a quoted shell string or the request is quoted once more. The whole
# value is masked, also past a space, and the text around it is kept.
@pytest.mark.parametrize(
    ("text", "value", "times"),
    [
        pytest.param(f'tool --password "{_QUOTED_SECRET} two" -x', f'"{_QUOTED_SECRET} two"', 2, id="password-flag"),
        pytest.param(f'tool --password "{_QUOTED_SECRET} two" -x', f'"{_QUOTED_SECRET} two"', 3, id="password-flag-3"),
        pytest.param(f'deploy --token "a {_QUOTED_SECRET}" -x', f'"a {_QUOTED_SECRET}"', 2, id="token-flag"),
        pytest.param(f'curl -u "admin:{_QUOTED_SECRET}" https://x', f'"admin:{_QUOTED_SECRET}"', 2, id="user-flag"),
        pytest.param(f'curl -u "admin:{_QUOTED_SECRET}" https://x', f'"admin:{_QUOTED_SECRET}"', 3, id="user-flag-3"),
        pytest.param(
            f'curl --user="admin:{_QUOTED_SECRET}" https://x', f'"admin:{_QUOTED_SECRET}"', 2, id="user-flag-equals"
        ),
        pytest.param(
            f'curl --proxy-user "admin:{_QUOTED_SECRET} two" https://x',
            f'"admin:{_QUOTED_SECRET} two"',
            2,
            id="proxy-user-flag",
        ),
        pytest.param(f'sshpass -p "{_QUOTED_SECRET} two" ssh host', f'"{_QUOTED_SECRET} two"', 2, id="sshpass"),
        pytest.param(
            f'docker login -u bot -p "{_QUOTED_SECRET} two" registry.example.com',
            f'"{_QUOTED_SECRET} two"',
            2,
            id="login-password",
        ),
        pytest.param(f'mysql -uroot -p"{_QUOTED_SECRET} two" app', f'"{_QUOTED_SECRET} two"', 2, id="mysql-password"),
        pytest.param(
            f'machine db login bot password "{_QUOTED_SECRET} two"', f'"{_QUOTED_SECRET} two"', 2, id="netrc-password"
        ),
        pytest.param(
            f'bash -c "tool --password \\"{_QUOTED_SECRET} two\\" -x"',
            f'\\"{_QUOTED_SECRET} two\\"',
            2,
            id="shell-string-2",
        ),
    ],
)
def test_judge_evidence_masks_quoted_values_escaped_again(text: str, value: str, times: int) -> None:
    escaped = json.dumps({"command": text})
    expected = json.dumps({"command": text.replace(value, "<redacted>")})
    for _ in range(times - 1):
        escaped, expected = json.dumps(escaped), json.dumps(expected)

    assert eval_template._redact_judge_evidence(escaped) == expected
    assert eval_template._redact_judge_evidence(f"ok\n{escaped}\ndone") == f"ok\n{expected}\ndone"


# An argv value escaped twice that the passes mask only in part, at a token
# that ends it, is masked whole: the marker of its reading and the token's
# marker are one marker, and none of the token is kept.
@pytest.mark.parametrize(
    "value",
    [
        pytest.param("{token}", id="token"),
        pytest.param("word {token}", id="word-and-token"),
        pytest.param("user:{token}", id="user-and-token"),
    ],
)
def test_judge_evidence_masks_a_partly_masked_value_escaped_twice_as_one_value(value: str) -> None:
    token = "gh" + "p_" + "Ab3" * 12
    text = _escaped_twice(f'subprocess.run(["tool", "--token", "{value.format(token=token)}"], check=True)')

    assert eval_template._redact_judge_evidence_as_written(text) != text
    assert eval_template._redact_judge_evidence(text) == _escaped_twice(
        'subprocess.run(["tool", "--token", <redacted>], check=True)'
    )


# A value of a reading ends at the quote that ends the string it was read
# from. A double-quoted value that does not close before the end of its JSON
# string is masked to that end, and the quote and the members after it stay.
@pytest.mark.parametrize("times", [1, 2])
def test_judge_evidence_masks_an_unclosed_quoted_value_to_the_end_of_its_string(times: int) -> None:
    escaped = json.dumps({"command": f'tool --password "{_QUOTED_SECRET} two && echo done', "note": "keep me"})
    masked = json.dumps({"command": "tool --password <redacted>", "note": "keep me"})
    for _ in range(times - 1):
        escaped, masked = json.dumps(escaped), json.dumps(masked)

    assert eval_template._redact_judge_evidence(escaped) == masked


# A double quote after an escaped backslash ends a JSON string, also in the
# readings: a line continuation that ends a string after a credential flag is
# masked, and the string's closing quote and the members after it stay.
def test_judge_evidence_keeps_the_quote_after_a_continuation_that_ends_a_string() -> None:
    text = json.dumps({"lines": ["tool --token \\", "  --verbose"], "note": "keep me"})

    assert eval_template._redact_judge_evidence(text) == json.dumps(
        {"lines": ["tool --token <redacted>", "  --verbose"], "note": "keep me"}
    )


# Tool output with a NUL byte reaches a RAGAS prompt as \u0000, which the
# readings keep as written, so a tool call elsewhere in the prompt is still
# read with its escapes removed.
def test_judge_evidence_reads_a_prompt_with_an_escaped_nul_again() -> None:
    def prompt(command: str) -> str:
        call = json.dumps({"command": command})
        return "input: " + json.dumps(
            {
                "user_input": [
                    {"content": f"Agent called: Bash({call})", "type": "ai"},
                    {"content": "tool output: bin\x00ary", "type": "tool"},
                ]
            }
        )

    text = prompt(f'tool --password "{_QUOTED_SECRET} two" && echo done')

    assert "\\u0000" in text
    assert eval_template._redact_judge_evidence(text) == prompt("tool --password <redacted> && echo done")


# The readings place what they mask by the text kept between markers, so a
# JWT's jwt-<redacted>, a private key's marker and the [REDACTED] written for a
# configured credential are read as markers too: a value escaped again in the
# same prompt is still masked.
@pytest.mark.parametrize(
    ("output", "masked_output"),
    [
        pytest.param(f"session {_JWT} saved", "session jwt-<redacted> saved", id="jwt"),
        pytest.param(f"key:\n{_KEY_BLOCK}\ndone", "key:\n<redacted private key>\ndone", id="private-key"),
        pytest.param(
            f"auth failed for {_CONFIGURED_CREDENTIAL}", "auth failed for [REDACTED]", id="configured-credential"
        ),
    ],
)
def test_judge_evidence_masks_a_value_escaped_again_next_to_a_marker_of_another_kind(
    output: str, masked_output: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", _CONFIGURED_CREDENTIAL)

    def prompt(value: str, output: str) -> str:
        call = json.dumps({"command": f'subprocess.run(["tool", "--password", {value}])'})
        return json.dumps({"call": call, "output": output})

    text = prompt(f'"{_QUOTED_SECRET}"', output)

    assert _QUOTED_SECRET in eval_template._redact_judge_evidence_as_written(text)
    assert eval_template._redact_judge_evidence(text) == prompt("<redacted>", masked_output)


# The text that a reading keeps before its first marker is placed at the
# start of the reading, also when it is found again inside the masked value
# or is empty (see test_security_finding_evidence.py).
@pytest.mark.parametrize(("text", "expected"), _READINGS_THAT_START_THE_TEXT)
def test_judge_evidence_places_the_text_a_reading_keeps_before_its_first_marker(text: str, expected: str) -> None:
    assert eval_template._redact_judge_evidence_as_written(text) != expected
    assert eval_template._redact_judge_evidence(text) == expected


# Reading the text with its escapes removed only adds markers to what the
# judge evidence passes write for the text as written, also next to the
# [REDACTED] written for a configured credential.
def test_judge_evidence_masking_escaped_again_only_adds_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", _CONFIGURED_CREDENTIAL)
    changed = 0
    for text in _generated_texts(400):
        as_written = eval_template._redact_judge_evidence_as_written(text)
        masked = eval_template._redact_judge_evidence(text)

        assert _only_adds_markers(as_written, masked), (text, as_written, masked)
        changed += masked != as_written
    assert changed > 50


# The judge passes read whole prompts and replies, with no scan window, so
# their readings also take time in proportion to the text's length on long
# adversarial input.
@pytest.mark.parametrize(
    "unit",
    [
        pytest.param('\\\\\\"', id="escaped-quotes"),
        pytest.param("\\n\\t\\u00e4\\/\\'", id="escape-runs"),
        pytest.param('password=\\\\\\"', id="credential-names-before-escaped-quotes"),
        pytest.param('--password \\\\\\"a b\\\\\\" ', id="values-escaped-twice"),
        pytest.param('<redacted>\\\\\\"', id="markers-and-escaped-quotes"),
    ],
)
def test_judge_evidence_masking_escaped_again_stays_linear_on_adversarial_input(unit: str) -> None:
    in_pieces, whole = _masking_seconds(eval_template._redact_judge_evidence, unit, 20_000, 200_000)
    # The text masked whole takes about as long as in ten pieces, with the
    # same margin for a slow CI runner as the finding evidence tests. Masking
    # that grows with the square of the text takes ten times as long whole.
    assert _grows_linearly(in_pieces, whole), (in_pieces, whole)


def test_salvaged_behavior_score_is_saved_as_a_salvage_attempt(tmp_path: Path) -> None:
    verifier = _stage_verifier(tmp_path)
    truncated = '{"results":[{"step":1,"passed":true,"reason":"ran the script"},{"step":2,"passed":tr'
    calls: list[str] = []
    route = _routed(calls, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=truncated)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    rich = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    assert rich["behavior_check"] == 0.5
    assert "Salvaged 1/2" in rich["details"]["behavior_check"]["reason"]
    attempts = [attempt for attempt in _attempts(verifier.VERIFIER_DIR) if attempt["metric"] == "behavior_check"]
    assert [(attempt["attempt"], attempt["method"], attempt["status"]) for attempt in attempts] == [
        (1, "llm", "rejected"),
        (2, "llm", "rejected"),
        (2, "salvage", "accepted"),
    ]
    salvaged = attempts[2]
    assert "prompt" not in salvaged
    assert salvaged["problem"] is None
    assert salvaged["model"] == attempts[1]["model"]
    assert json.loads(salvaged["reply"])["results"] == [{"step": 1, "passed": True, "reason": "ran the script"}]


def test_salvage_after_a_failed_retry_keeps_each_attempt_status(tmp_path: Path) -> None:
    # The first reply is cut off and the retry fails in transport: the LLM
    # attempts keep their own status, and the salvage entry is numbered like
    # the truncated attempt it was rebuilt from.
    verifier = _stage_verifier(tmp_path)
    truncated = '{"results":[{"step":1,"passed":true,"reason":"ran the script"},{"step":2,"passed":tr'
    calls: list[str] = []
    route = _routed(calls, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=truncated)
    behavior_calls: list[str] = []

    def call(prompt: str, **kwargs: Any):
        if "EXPECTED BEHAVIORS" in prompt:
            behavior_calls.append(prompt)
            return (truncated, None) if len(behavior_calls) == 1 else (None, "request timed out")
        return route(prompt, **kwargs)

    verifier.call_public_llm = call
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*call(prompt, **kwargs), {})

    verifier.main()

    rich = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    assert rich["behavior_check"] == 0.5
    attempts = [attempt for attempt in _attempts(verifier.VERIFIER_DIR) if attempt["metric"] == "behavior_check"]
    assert [(attempt["attempt"], attempt["method"], attempt["status"]) for attempt in attempts] == [
        (1, "llm", "rejected"),
        (2, "llm", "error"),
        (1, "salvage", "accepted"),
    ]
    assert attempts[1]["problem"] == "request timed out"


def _cut_point(limit: int) -> int:
    # Where _truncate_for_behavior ends the kept head of a text longer than *limit*.
    marker = "\n...[truncated]...\n"
    return (limit - len(marker)) * 2 // 3


def test_long_judge_evidence_is_bounded_and_redacted_before_it_is_cut(tmp_path: Path, monkeypatch) -> None:
    verifier = _stage_verifier(tmp_path)
    credential = "configured-cut-credential-DO-NOT-SAVE"
    monkeypatch.setenv("ANTHROPIC_API_KEY", credential)
    # Each credential crosses the point where the raw text would be cut, so
    # cutting before redaction would save its first characters in clear.
    prompt_cut = _cut_point(eval_template.JUDGE_EVIDENCE_PROMPT_CHARS)
    reply_cut = _cut_point(eval_template.JUDGE_EVIDENCE_REPLY_CHARS)
    prompt = "p" * (prompt_cut - 12) + credential + "p" * 50_000
    reply = "r" * (reply_cut - 12) + credential + "r" * 50_000

    token = verifier._ACTIVE_JUDGE_EVIDENCE.set([])
    try:
        verifier._record_judge_attempt("accuracy", 1, prompt=prompt, reply=reply, problem="too long")
    finally:
        verifier._ACTIVE_JUDGE_EVIDENCE.reset(token)

    saved_text = (verifier.VERIFIER_DIR / "judge_attempts.json").read_text(encoding="utf-8")
    (entry,) = _attempts(verifier.VERIFIER_DIR)
    assert entry["prompt_chars"] == len(prompt)
    assert entry["reply_chars"] == len(reply)
    assert len(entry["prompt"]) <= eval_template.JUDGE_EVIDENCE_PROMPT_CHARS
    assert len(entry["reply"]) <= eval_template.JUDGE_EVIDENCE_REPLY_CHARS
    assert "...[truncated]..." in entry["prompt"]
    assert "...[truncated]..." in entry["reply"]
    assert "[REDACTED]" in entry["prompt"]
    assert "[REDACTED]" in entry["reply"]
    assert credential[:8] not in saved_text
    assert credential[-8:] not in saved_text


def _tool_result_with(text: str, *, at: int, length: int = 3000) -> str:
    """A log of *length* characters in short lines, with *text* lying across character *at*."""
    start = at - len(text) // 2
    before = ("log line before the value\n" * (start // 26 + 1))[: start - 1] + "\n"
    after = "\n" + "log line after the value\n" * (length // 25)
    return (before + text + after)[: length - 14] + "exit status 0."


def test_credential_across_the_cut_of_a_long_tool_result_is_not_saved(tmp_path: Path, monkeypatch) -> None:
    # The accuracy and goal judges get the beginning and the end of a long
    # tool result. A credential that the cut goes through must be masked while
    # it is whole. After the cut its end stands alone in the kept tail, away
    # from the name or the first lines that the masking reads.
    verifier = _stage_verifier(tmp_path)
    configured = "configured-" + "Kq7" * 10
    monkeypatch.setenv("ANTHROPIC_API_KEY", configured)
    password, flag_value = "pass-" + "Zx9" * 12, "flag-" + "Jv4" * 12
    rng = random.Random(816)
    key_lines = ["".join(rng.choices(string.ascii_letters + string.digits, k=64)) for _ in range(26)]
    private_key = "PRIVATE " + "KEY"
    key_block = "\n".join([f"-----BEGIN {private_key}-----", *key_lines, f"-----END {private_key}-----"])
    # A key block of 13,000 characters that ends just before the end of a
    # result of 40,000. Its first line is far from the kept end, so no window
    # around that end would have it.
    key_lines += ["".join(rng.choices(string.ascii_letters + string.digits, k=64)) for _ in range(200)]
    pgp_key = f"PGP {private_key} BLOCK"
    long_block = "\n".join([f"-----BEGIN {pgp_key}-----", *key_lines[26:], f"-----END {pgp_key}-----"])
    head_end = _cut_point(atif_helpers._BUNDLE_ITEM_CHARS)
    tail_start = 3000 - (atif_helpers._BUNDLE_ITEM_CHARS - len("\n...[truncated]...\n") - head_end)
    results = [
        _tool_result_with(f"export DB_PASSWORD={password}", at=head_end),
        _tool_result_with(f"mysql --password {flag_value} --host db", at=tail_start),
        _tool_result_with(configured, at=tail_start),
        _tool_result_with(key_block, at=tail_start - 400),
        _tool_result_with(long_block, at=40_000 - 300 - len(long_block) // 2, length=40_000),
    ]
    assert [len(result) for result in results] == [3000, 3000, 3000, 3000, 40_000]
    steps: list[dict[str, Any]] = []
    for index, result in enumerate(results):
        call = {"tool_call_id": f"run-{index}", "function_name": "bash", "arguments": {"command": f"./step-{index}.sh"}}
        observation = {"results": [{"source_call_id": f"run-{index}", "content": result}]}
        steps.append({"source": "agent", "tool_calls": [call], "observation": observation})
    steps.append({"source": "agent", "message": "I completed the task."})
    verifier.ATIF_PATH.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    prompts: list[str] = []
    route = _routed(prompts, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    saved_text = (verifier.VERIFIER_DIR / "judge_attempts.json").read_text(encoding="utf-8")
    for value in (password, flag_value, configured):
        assert value[:8] not in saved_text
        assert value[-8:] not in saved_text
    assert not any(line in saved_text for line in key_lines)
    # The end of each result still reaches the two judges that read tool results.
    goal_prompt = next(prompt for prompt in prompts if "EXPECTED BEHAVIORS" not in prompt and "FORMAT_FOLLOWED" not in prompt)
    assert goal_prompt.count("exit status 0.") == len(results)


def _judge_prompts_for_tool_results(
    verifier: Any, results: list[str], final: str = "I completed the task."
) -> tuple[str, str, str]:
    """Run the verifier on one tool call per result. Return the accuracy prompt, the goal prompt and the saved file."""
    steps: list[dict[str, Any]] = []
    for index, result in enumerate(results):
        call = {"tool_call_id": f"run-{index}", "function_name": "bash", "arguments": {"command": f"./step-{index}.sh"}}
        observation = {"results": [{"source_call_id": f"run-{index}", "content": result}]}
        steps.append({"source": "agent", "tool_calls": [call], "observation": observation})
    steps.append({"source": "agent", "message": final})
    verifier.ATIF_PATH.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    prompts: list[str] = []
    route = _routed(prompts, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    accuracy_prompt = next(prompt for prompt in prompts if "FORMAT_FOLLOWED" in prompt)
    goal_prompt = next(prompt for prompt in prompts if "EXPECTED BEHAVIORS" not in prompt and "FORMAT_FOLLOWED" not in prompt)
    return accuracy_prompt, goal_prompt, (verifier.VERIFIER_DIR / "judge_attempts.json").read_text(encoding="utf-8")


def test_key_header_with_no_end_line_does_not_hide_the_end_of_a_tool_result(tmp_path: Path) -> None:
    # The masking of saved evidence reads a key header that has no END line as
    # a key that runs to the end of the text. A long tool result is masked
    # before it is cut, so a header that a grep only mentions would take the
    # rest of the result with it, the last lines included. A key that was cut
    # off is still masked, to the last line that holds its data.
    verifier = _stage_verifier(tmp_path)
    private_key = "PRIVATE " + "KEY"
    header = f"-----BEGIN RSA {private_key}-----"
    rng = random.Random(816)
    key_lines = ["".join(rng.choices(string.ascii_letters + string.digits + "+/", k=64)) for _ in range(25)]
    key_lines.append("Ab3x9Q==")
    context = [f"./src/app/module_{index:02d}.py:{index + 3}: a line of grep context" for index in range(60)]
    log = [f"log line {index}" for index in range(200)]
    results = [
        "\n".join([
            f"./docs/setup.md:14:{header}",
            f'./keys.py:7:HEADER = "{header}"',
            *context,
            "Found 2 matches in 3 files.",
        ]),
        "\n".join([*log, f"./docs/setup.md:14:{header}", "Found 1 match."]),
        "\n".join([*log, f'no "{header}" in the repo, check passed.']),
        "\n".join(["cat id_rsa", header, *key_lines, *log, "exit status 0."]),
        "\n".join([*(f"{number:6d}\t{line}" for number, line in enumerate([header, *key_lines], 1)), *log, "Done."]),
    ]
    assert all(len(result) > atif_helpers._BUNDLE_ITEM_CHARS for result in results)

    accuracy_prompt, goal_prompt, saved_text = _judge_prompts_for_tool_results(verifier, results)

    for prompt in (accuracy_prompt, goal_prompt):
        for last_line in (
            "Found 2 matches in 3 files.",
            "Found 1 match.",
            " in the repo, check passed.",
            "exit status 0.",
            "Done.",
        ):
            assert last_line in prompt
    for text in (accuracy_prompt, goal_prompt, saved_text):
        assert not any(line in text for line in key_lines)
        assert verifier._PRIVATE_KEY_CLOSING_LINE not in text


def test_cut_off_key_in_short_lines_does_not_reach_the_judges(tmp_path: Path) -> None:
    # Key data is not always wrapped at 64 characters. A key that is wrapped
    # again at 24 still parses, so the lines of nothing but key characters
    # that follow a header are key data whatever their length. A tool can put
    # a file name, a line number or a time in front of every line it prints.
    verifier = _stage_verifier(tmp_path)
    private_key = "PRIVATE " + "KEY"
    header = f"-----BEGIN {private_key}-----"
    rng = random.Random(8165)
    key_lines = ["".join(rng.choices(string.ascii_letters + string.digits + "+/", k=length)) for length in (24, 24, 16)]
    log = [f"log line {index}" for index in range(200)]
    results = [
        "\n".join(["cat id_ed25519", header, *key_lines, *log, "Read the key."]),
        "\n".join([*(f"id_ed25519:{number}:{line}" for number, line in enumerate([header, *key_lines], 1)), *log, "Searched the key."]),
        "\n".join(
            f"2026-11-20T17:03:{index % 60:02d}.{index:07d}Z {line}"
            for index, line in enumerate(["Run cat deploy_key", header, *key_lines, *log, "Process completed with exit code 0."])
        ),
    ]
    assert all(len(result) > atif_helpers._BUNDLE_ITEM_CHARS for result in results)

    accuracy_prompt, goal_prompt, saved_text = _judge_prompts_for_tool_results(verifier, results)

    for prompt in (accuracy_prompt, goal_prompt):
        for last_line in ("Read the key.", "Searched the key.", "Process completed with exit code 0."):
            assert last_line in prompt
    for text in (accuracy_prompt, goal_prompt, saved_text):
        assert not any(line in text for line in key_lines)
        assert verifier._PRIVATE_KEY_CLOSING_LINE not in text


@pytest.mark.parametrize("failing", [False, True], ids=["suite-passes", "suite-fails"])
@pytest.mark.parametrize("reads", [7, 2], ids=["seven-long-reads", "two-short-reads"])
def test_goal_judge_sees_the_suite_run_after_long_tool_results(tmp_path: Path, reads: int, failing: bool) -> None:
    # The goal judge decides the attempt. Seven long file reads and the suite
    # run do not all fit its budget, and it got none of them, only the claim
    # that the suite passes. A judge that wants to see the suite pass failed
    # the correct attempt, and one that trusts the claim passed the failing one.
    entry = {"id": "case-1", "question": "Fix the sync and run the suite.", "ground_truth": "The suite passes."}
    verifier = _stage_verifier(tmp_path, entry)
    outcome = "1 failed, 59 passed in 2.31s" if failing else "60 passed in 2.27s"
    source = "\n".join(f"def helper_{line}(items):\n    return [i for i in items if i != {line}]" for line in range(40))
    tests = [f"tests/test_sync.py::test_case_{case:02d} PASSED" for case in range(60)]
    results = [source if reads == 7 else source[:300]] * reads + ["\n".join(["collected 60 items", *tests, outcome])]
    commands = [f"cat sync/part_{index}.py" for index in range(reads)] + ["pytest -v"]
    steps: list[dict[str, Any]] = []
    for index, (command, result) in enumerate(zip(commands, results, strict=True)):
        call = {"tool_call_id": f"call-{index}", "function_name": "bash", "arguments": {"command": command}}
        observation = {"results": [{"source_call_id": f"call-{index}", "content": result}]}
        steps.append({"source": "agent", "tool_calls": [call], "observation": observation})
    steps.append({"source": "agent", "message": "Fixed the sync. I ran the suite and all 60 tests pass."})
    verifier.ATIF_PATH.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    goal_prompts: list[str] = []

    def goal(prompt: str, **_kwargs: Any):
        goal_prompts.append(prompt)
        evidence = prompt.split("END-STATE EVIDENCE:", 1)[1]
        if failing:  # A judge that trusts the claim unless it sees a failure.
            achieved = " failed" not in evidence
        else:  # A judge that credits only a passing suite run it can see.
            achieved = " passed in " in evidence and " failed" not in evidence
        return json.dumps({"user_goal": "g", "end_state": "s", "achieved": achieved, "reason": "r"}), None, {}

    verifier.call_public_llm = lambda _prompt, **_kwargs: (_ACCURACY_RESPONSE, None)
    verifier._call_public_llm_with_provenance = goal

    verifier.main()

    rich = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    assert rich["goal_accuracy"] == (0.0 if failing else 1.0)
    assert outcome in goal_prompts[0]
    assert rich["details"]["goal_accuracy"]["omitted"]["truncated"] is (reads == 7)
    # The judge and the saved record both say when older results were left out.
    assert ("RECENT TOOL RESULTS (newest first), older ones left out\n" in goal_prompts[0]) is (reads == 7)
    assert rich["details"]["goal_accuracy"]["omitted"]["tool_results_included"] == (7 if reads == 7 else 3)


def test_tool_results_kept_beside_dropped_ones_are_masked_before_they_are_cut(tmp_path: Path) -> None:
    # Eight long results do not all fit, so the goal judge gets the newest
    # seven and the accuracy judge the newest five, each cut to its beginning
    # and its end. A value that a cut goes through is masked while it is
    # whole, as it is when every result fits.
    verifier = _stage_verifier(tmp_path)
    password, flag_value = "pass-" + "Zx9" * 12, "flag-" + "Jv4" * 12
    head_end = _cut_point(atif_helpers._BUNDLE_ITEM_CHARS)
    tail_start = 3000 - (atif_helpers._BUNDLE_ITEM_CHARS - len("\n...[truncated]...\n") - head_end)
    results = [_tool_result_with(f"step {index} done", at=500) for index in range(6)]
    results += [
        _tool_result_with(f"mysql --password {flag_value} --host db", at=tail_start),
        _tool_result_with(f"export DB_PASSWORD={password}", at=head_end),
    ]

    accuracy_prompt, goal_prompt, saved_text = _judge_prompts_for_tool_results(verifier, results)

    assert goal_prompt.count("exit status 0.") == 7
    assert accuracy_prompt.count("exit status 0.") == 5
    for text in (accuracy_prompt, goal_prompt, saved_text):
        for value in (password, flag_value):
            assert value[:8] not in text
            assert value[-8:] not in text


def test_verified_facts_come_out_of_the_accuracy_and_goal_budgets(tmp_path: Path) -> None:
    # Five and eight of these results leave 26 and 9 characters of the default
    # budgets, and the verified fact with its blank line takes 55. The fact
    # goes in first, so each judge gets one result fewer and what it reads
    # stays inside its budget.
    entry = {"id": "case-1", "question": "Run the steps.", "ground_truth": "The last step prints `zeta`."}
    verifier = _stage_verifier(tmp_path, entry)
    results = [f"step {index:02d}\n" + "log line\n" * 146 + "ok 1/1" for index in range(12)]

    prompts = _judge_prompts_for_tool_results(verifier, results, final="I completed the task. " * 58 + "Done")[:2]

    budgets = verifier._bundle_budgets()
    for prompt, metric, kept in zip(prompts, ("accuracy", "goal_accuracy"), (4, 7), strict=True):
        evidence = prompt[prompt.index("VERIFIED FACTS (deterministic):") :].split("\n\nRespond with ONLY", 1)[0]
        assert evidence.count("ok 1/1") == kept
        assert len(evidence) <= budgets[metric]


@pytest.mark.parametrize(
    ("result", "masked"),
    [
        ("grep hit {begin}\nFound 1 match.", "grep hit <key>\nFound 1 match."),
        ('no "{begin}" here, check passed.', 'no "<key>" here, check passed.'),
        ("{begin}\n{data}\n{data}\nAb3x9Q==\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\nVersion: 2\n\n{data}\n{data}\n=Zk3a\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\\n{data}\\n{data}\nexit status 0.", "<key>\nexit status 0."),
        ("id_rsa:1:{begin}\nid_rsa:2:{data}\nid_rsa:3:Ab3x9Q==\nexit status 0.", "id_rsa:1:<key>\nexit status 0."),
        ("{begin}\n{data}\ngrep hit {begin}\nFound 1 match.", "<key>\ngrep hit <key>\nFound 1 match."),
        ("{begin}\n{data}\n{end}\ngrep hit {begin}\nFound 1 match.", "<key>\ngrep hit <key>\nFound 1 match."),
        ("grep hit {begin}\n{begin}\n{data}\n{end}\nexit status 0.", "grep hit <key>\nexit status 0."),
        ("{begin}\n{data}", "<key>"),
        ("{begin}\n{short}\n{short}\nZm9v\nexit status 0.", "<key>\nexit status 0."),
        ("id_rsa:1:{begin}\nid_rsa:2:{short}\nid_rsa:3:{short}\nexit status 0.", "id_rsa:1:<key>\nexit status 0."),
        (
            "17:03:01.004Z {begin}\n17:03:01.015Z {short}\n17:03:02.100Z Zm9v\n17:03:02.101Z exit status 0.",
            "17:03:01.004Z <key>\n17:03:02.101Z exit status 0.",
        ),
        ("{begin}\n{short}\n{data}\n{short}\nexit status 0.", "<key>\nexit status 0."),
        ("id_rsa:1:{begin}\nid_rsa-2-{short}\nid_rsa-3-{short}\nexit status 0.", "id_rsa:1:<key>\nexit status 0."),
        ("{begin}\r\n{short}\r\n{short}\r\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\n{short}\nAb3x9Q==\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\n{short}\n{short}\nAb\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\n{short}\n{short}\nexit status 0.\r\nDone.", "<key>\nexit status 0.\r\nDone."),
        ("key: {begin}\n  {short}\n  {short}\nexit status 0.", "key: <key>\nexit status 0."),
        ("app.py:12: UserWarning: key {begin}\n{short}\n{short}\nexit status 0.", "app.py:12: UserWarning: key <key>\nexit status 0."),
        (
            "17:03:01.004Z DEPLOY_KEY={begin}\n17:03:01.015Z {short}\n17:03:01.016Z {short}\n17:03:02.101Z exit status 0.",
            "17:03:01.004Z DEPLOY_KEY=<key>\n17:03:02.101Z exit status 0.",
        ),
        (
            "cat -n notes\n     7\tkey = {begin}\n     8\t{short}\n     9\t{short}\nexit status 0.",
            "cat -n notes\n     7\tkey = <key>\nexit status 0.",
        ),
        (
            "Nov  9 17:03:01 host {begin}\nNov 10 17:03:02 host {short}\nNov 10 17:03:03 host exit status 0.",
            "Nov  9 17:03:01 host <key>\nNov 10 17:03:03 host exit status 0.",
        ),
        ('id_rsa:1:key = "{begin}\nid_rsa:2:{short}\nid_rsa:3:{short}\nexit status 0.', 'id_rsa:1:key = "<key>\nexit status 0.'),
        ("{begin}\n\n{short}\n{short}\n=Zk3a\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\nVersion: 2\nComment: none\n\n{short}\n{short}\nexit status 0.", "<key>\nexit status 0."),
        (
            "cat -n key.asc\n     1\t{begin}\n     2\tVersion: 2\n     3\t\n     4\t{short}\n     5\t{short}\nexit status 0.",
            "cat -n key.asc\n     1\t<key>\nexit status 0.",
        ),
        (
            "17:03:01.004Z {begin}\n17:03:01.005Z\n17:03:01.006Z {short}\n17:03:01.007Z {short}\n17:03:01.008Z exit status 0.",
            "17:03:01.004Z <key>\n17:03:01.008Z exit status 0.",
        ),
        (
            "id_rsa:1:{begin}\nid_rsa:2:Proc-Type: 4,ENCRYPTED\nid_rsa:3:DEK-Info: AES-128-CBC,0123456789ABCDEF\n"
            "id_rsa:4:\nid_rsa:5:{short}\nid_rsa:6:{short}\nexit status 0.",
            "id_rsa:1:<key>\nexit status 0.",
        ),
        ("{begin}\n{data}\n{begin}\n{data}\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\n{data}\nnote {begin} {data}\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\nsome text\n{data}\nAb3x9Q==\n=Zk3a\nexit status 0.", "<key>\nexit status 0."),
        ("{begin}\n{data}\n{short}\n{short}\n{short}\nexit status 0.", "<key>\nexit status 0."),
        (
            "grep hit {begin}\nlog line 1\nlog line 2\nid_rsa:1:{begin}\nid_rsa:2:{short}\nFound 2 matches.",
            "grep hit <key>\nlog line 1\nlog line 2\nid_rsa:1:<key>\nFound 2 matches.",
        ),
        ("grep hit {begin}\nOK\nFound 1 match.", "grep hit <key>\nOK\nFound 1 match."),
        ("grep hit {begin}\n3fc7cdd\n33b5734\n0d745fe", "grep hit <key>\n3fc7cdd\n33b5734\n0d745fe"),
        ("grep hit {begin}\nDone.\nFound 1 match.", "grep hit <key>\nDone.\nFound 1 match."),
        (
            "{begin}\nabc12\nlog line\ngrep hit {begin}\nOK\nFound 1 match.",
            "<key>\nabc12\nlog line\ngrep hit <key>\nOK\nFound 1 match.",
        ),
        ("id_rsa:1:{begin}\nid_rsa:2:\tAbcDef\nexit status 0.", "id_rsa:1:<key>\nid_rsa:2:\tAbcDef\nexit status 0."),
        ("notes.md:3:{begin}\n0 errors\nFound 1 match.", "notes.md:3:<key>\n0 errors\nFound 1 match."),
        ("grep hit {begin}\nDEBUG=true\nFound 1 match.", "grep hit <key>\nDEBUG=true\nFound 1 match."),
        ("grep hit {begin}\nVersion: 2\n\nFound 1 match.", "grep hit <key>\nVersion: 2\n\nFound 1 match."),
        ("grep hit {begin}\nsee Version: 2\n{short}\nexit status 0.", "grep hit <key>\nsee Version: 2\n{short}\nexit status 0."),
        ("{begin}\n{data}\n\nexit status 0.", "<key>\n\nexit status 0."),
        ("{begin}\n{short}\n{short}\n\nOK\nexit status 0.", "<key>\n\nOK\nexit status 0."),
        (
            "cat -n notes.md\n     1\t{begin} {data}\n     2\tsome text\n     3\tmore text\n     4\tDone.",
            "cat -n notes.md\n     1\t<key>\n     2\tsome text\n     3\tmore text\n     4\tDone.",
        ),
        ("grep hit {begin} in {data}\nmysql -p\\\npppppppppppp db", "grep hit <key>\nmysql -p<redacted> db"),
        ("grep hit {begin}\nFound 1 match.\n{short}\n{short}\n{short}\nexit status 0.", "grep hit <key>\nFound 1 match.\n{short}\n{short}\n{short}\nexit status 0."),
    ],
    ids=[
        "mention",
        "mention-inside-a-line",
        "cut-off-key",
        "cut-off-pgp-block",
        "cut-off-key-with-escaped-line-breaks",
        "cut-off-key-with-line-numbers",
        "cut-off-key-then-mention",
        "whole-key-then-mention",
        "mention-then-whole-key",
        "cut-off-key-at-the-end",
        "cut-off-key-in-short-lines",
        "cut-off-key-in-short-lines-with-line-numbers",
        "cut-off-key-in-short-lines-behind-a-time",
        "cut-off-key-in-lines-of-mixed-length",
        "cut-off-key-in-short-lines-around-a-grep-hit",
        "cut-off-key-in-short-lines-with-carriage-returns",
        "cut-off-key-in-short-lines-with-padding",
        "cut-off-key-in-short-lines-with-a-last-line-of-two",
        "cut-off-key-in-short-lines-then-carriage-returns",
        "cut-off-key-in-indented-short-lines",
        "cut-off-key-in-short-lines-after-a-warning",
        "cut-off-key-in-short-lines-behind-a-time-and-a-name",
        "cut-off-key-in-short-lines-with-numbers-and-text-on-the-header-line",
        "cut-off-key-in-short-lines-behind-a-padded-date",
        "cut-off-key-in-short-lines-after-text-on-the-header-line",
        "cut-off-pgp-block-in-short-lines",
        "cut-off-pgp-block-in-short-lines-with-header-lines",
        "cut-off-pgp-block-in-short-lines-with-line-numbers",
        "cut-off-pgp-block-in-short-lines-behind-a-time",
        "cut-off-encrypted-key-in-short-lines-with-line-numbers",
        "cut-off-key-then-cut-off-key",
        "cut-off-key-then-a-header-on-the-last-key-line",
        "cut-off-key-with-a-line-of-text-inside",
        "cut-off-key-with-short-lines-after-a-long-one",
        "mention-then-cut-off-key-in-short-lines",
        "mention-then-a-status-word",
        "mention-then-short-hashes",
        "mention-then-a-word-and-a-full-stop",
        "one-case-lines-after-two-headers",
        "line-start-with-a-tab-the-header-line-lacks",
        "mention-then-a-count",
        "mention-then-a-setting",
        "mention-then-a-version-line",
        "short-lines-after-text-that-names-a-version",
        "empty-line-after-the-last-key-line",
        "empty-line-after-short-lines-ends-the-key",
        "numbered-lines-after-the-last-key-line",
        "password-option-after-the-last-key-line",
        "short-lines-that-follow-no-header",
    ],
)
def test_tool_result_masking_ends_an_open_key_block_where_its_data_ends(result: str, masked: str) -> None:
    private_key = "PRIVATE " + "KEY"
    forms = {
        "begin": f"-----BEGIN RSA {private_key}-----",
        "end": f"-----END RSA {private_key}-----",
        "data": "Zm9v" * 16,
        "short": "Zm9v" * 6,
    }
    result = result.format(**forms)
    masked = masked.format(**forms)

    assert eval_template._redact_tool_result(result) == masked.replace("<key>", "<redacted private key>")
    # Saved evidence keeps reading an open block to the end of the text.
    if forms["end"] not in result:
        assert eval_template._redact_judge_evidence(result).endswith("<redacted private key>")


def test_credential_across_the_cut_of_a_long_write_body_is_not_saved(tmp_path: Path, monkeypatch) -> None:
    # The judges get the beginning and the end of a long write body, and of a
    # long result of a write. A credential that a cut goes through must be
    # masked while it is whole. A key block that the cut leaves without its
    # header must leave no line, and one that it leaves without its END line
    # must not take the rest of the saved prompt with it.
    for name in ("SKILL_EVAL_ACCURACY_BUDGET", "SKILL_EVAL_GOAL_ACCURACY_BUDGET", "SKILL_EVAL_BEHAVIOR_CHECK_BUDGET"):
        monkeypatch.setenv(name, "100000")
    verifier = _stage_verifier(tmp_path)
    configured = "configured-" + "Hn5" * 10
    monkeypatch.setenv("ANTHROPIC_API_KEY", configured)
    password, token, teed_value = "pass-" + "Qm8" * 12, "ghp_" + "Tr4Ys2" * 6, "teed-" + "Rb6" * 12
    rng = random.Random(1003)
    key_lines = ["".join(rng.choices(string.ascii_letters + string.digits, k=64)) for _ in range(12)]
    private_key = "PRIVATE " + "KEY"
    key_block = "\n".join([f"-----BEGIN {private_key}-----", *key_lines, f"-----END {private_key}-----"])
    # A body is "content:" and a line break, then the 3,000 characters written.
    marker = "\n...[truncated]...\n"
    head_end = _cut_point(1800) - len("content:\n")
    tail_start = 3000 - (1800 - len(marker) - _cut_point(1800))

    def written(at_head: str, at_tail: str) -> str:
        content = _tool_result_with(at_tail, at=tail_start)
        start = head_end - len(at_head) // 2
        return content[: start - 1] + "\n" + at_head + "\n" + content[start + len(at_head) + 1 :]

    contents = [
        written(configured, key_block),
        _tool_result_with(f"DB_PASSWORD={password}", at=tail_start),
        _tool_result_with(token, at=tail_start),
        _tool_result_with(key_block, at=head_end),
    ]
    steps: list[dict[str, Any]] = []
    for index, content in enumerate(contents):
        arguments = {"file_path": f"/workspace/output/file-{index}.txt", "content": content}
        call = {"tool_call_id": f"write-{index}", "function_name": "Write", "arguments": arguments}
        observation = {"results": [{"source_call_id": f"write-{index}", "content": "File written."}]}
        steps.append({"source": "agent", "tool_calls": [call], "observation": observation})
    result = _tool_result_with(f"export API_TOKEN={teed_value}", at=3000 - (500 - len(marker) - _cut_point(500)))
    call = {"tool_call_id": "tee-0", "function_name": "bash", "arguments": {"command": "tee .env < staged.env"}}
    observation = {"results": [{"source_call_id": "tee-0", "content": result}]}
    steps.insert(-1, {"source": "agent", "tool_calls": [call], "observation": observation})
    steps.append({"source": "agent", "message": "I completed the task."})
    verifier.ATIF_PATH.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    prompts: list[str] = []
    route = _routed(prompts, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    saved_text = (verifier.VERIFIER_DIR / "judge_attempts.json").read_text(encoding="utf-8")
    assert len(prompts) == 3
    for text in (saved_text, *prompts):
        for value in (password, token, configured, teed_value):
            assert value[:8] not in text
            assert value[-8:] not in text
        assert not any(line in text for line in key_lines)
    for prompt in prompts:
        assert prompt.count("exit status 0.") >= len(contents)
    assert all("I completed the task." in attempt["prompt"] for attempt in _attempts(verifier.VERIFIER_DIR))


def test_credential_across_the_behavior_budget_cut_is_not_saved(tmp_path: Path) -> None:
    # Each write is under its own allowance, so none is masked or cut by
    # itself. Together they are over the behavior budget, which cuts the file
    # changes and the tool history a second time, and that cut can start in
    # the middle of a name or a value. Both sections must be masked before it.
    verifier = _stage_verifier(tmp_path)
    steps: list[dict[str, Any]] = []
    for index in range(30):
        rows = [f"DB_PASSWORD_{index:02d}_{row:02d}=pass-{index:02d}{row:02d}-" + "Qm8" * 10 for row in range(20)]
        arguments = {"file_path": f"/workspace/output/env-{index}.txt", "content": "\n".join(rows)}
        call = {"tool_call_id": f"write-{index}", "function_name": "Write", "arguments": arguments}
        observation = {"results": [{"source_call_id": f"write-{index}", "content": "File written."}]}
        steps.append({"source": "agent", "tool_calls": [call], "observation": observation})
    steps.append({"source": "agent", "message": "I completed the task."})
    verifier.ATIF_PATH.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    prompts: list[str] = []
    route = _routed(prompts, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    saved_text = (verifier.VERIFIER_DIR / "judge_attempts.json").read_text(encoding="utf-8")
    behavior_prompt = next(prompt for prompt in prompts if "EXPECTED BEHAVIORS" in prompt)
    assert "...[truncated]..." in behavior_prompt
    assert "DB_PASSWORD_00_00=<redacted>" in behavior_prompt
    for text in (saved_text, behavior_prompt):
        assert "Qm8Qm8" not in text
    assert all("I completed the task." in attempt["prompt"] for attempt in _attempts(verifier.VERIFIER_DIR))


def test_credentials_are_not_saved_in_the_evidence_refs(tmp_path: Path) -> None:
    # skill_evaluator_reward.json keeps a label and a short excerpt of the
    # final response, the tool calls and the tool results. An excerpt is the
    # beginning and the end of its text, so a value at the kept end can stand
    # there without the name that marks it, and the host cannot mask it when
    # it collects the file. Each text must be masked while it is whole.
    verifier = _stage_verifier(tmp_path)
    password, final_value = "pass-" + "Qm8" * 12, "final-" + "Zx9" * 12
    flag_value, argument = "flag-" + "Rb6" * 12, "argv-" + "Hn5" * 12
    tail = 300 - len("\n...[truncated]...\n") - _cut_point(300)

    def ends_with(name: str, value: str) -> str:
        # The kept end starts with the value, right after its name.
        outcome = "\n" + "c" * (tail - len(value) - 15) + "exit status 0."
        return "log line\n" * 60 + f"{name}={value}" + outcome

    command = f"mysql --user app --password {flag_value} -e 'select 1'"
    query = {"tool_call_id": "query-0", "function_name": "bash", "arguments": {"command": command}}
    put = {"tool_call_id": "put-0", "function_name": "store_put", "arguments": {"api_key": argument}}
    steps = [
        {
            "source": "agent",
            "tool_calls": [query],
            "observation": {"results": [{"source_call_id": "query-0", "content": ends_with("DB_PASSWORD", password)}]},
        },
        {
            "source": "agent",
            "tool_calls": [put],
            "observation": {"results": [{"source_call_id": "put-0", "content": "stored"}]},
        },
        {"source": "agent", "message": ends_with("API_TOKEN", final_value)},
    ]
    verifier.ATIF_PATH.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    prompts: list[str] = []
    route = _routed(prompts, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    saved_text = verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8")
    for value in (password, final_value, flag_value, argument):
        assert value[:8] not in saved_text
        assert value[-8:] not in saved_text
    details = json.loads(saved_text)["details"]
    refs = [ref for metric in ("accuracy", "goal_accuracy", "behavior_check") for ref in details[metric]["evidence_refs"]]
    assert {ref["kind"] for ref in refs} >= {"final_response", "tool_call", "tool_observation", "expected_behavior"}
    # The end of a long text is still shown.
    shown = {ref["kind"] for ref in refs if ref.get("excerpt", "").endswith("exit status 0.")}
    assert shown == {"tool_observation", "final_response"}


def test_judge_evidence_write_failure_never_changes_the_score(tmp_path: Path, monkeypatch) -> None:
    verifier = _stage_verifier(tmp_path)
    calls: list[str] = []
    route = _routed(calls, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})
    verifier.JUDGE_ATTEMPTS_FILE_NAME = "missing-directory/judge_attempts.json"
    (verifier.VERIFIER_DIR / "missing-directory").write_text("a file, not a directory", encoding="utf-8")

    verifier.main()

    numeric = json.loads(verifier.REWARD_JSON.read_text(encoding="utf-8"))
    assert numeric["accuracy"] == 0.6
    assert numeric["behavior_check"] == 0.5


def test_judge_deadline_is_not_swallowed_by_the_evidence_writer(tmp_path: Path) -> None:
    verifier = _stage_verifier(tmp_path)

    class _DeadlineDuringWrite:
        def __truediv__(self, _name: str):
            raise TimeoutError("LLM judge time budget exhausted")

    verifier._verifier_output_dir = _DeadlineDuringWrite
    token = verifier._ACTIVE_JUDGE_EVIDENCE.set([])
    try:
        with pytest.raises(TimeoutError):
            verifier._record_judge_attempt("accuracy", 1, prompt="p", reply="r", problem=None)
    finally:
        verifier._ACTIVE_JUDGE_EVIDENCE.reset(token)


def test_judges_outside_the_verifier_run_save_no_evidence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(eval_template, "VERIFIER_DIR", tmp_path)
    monkeypatch.setattr(eval_template, "SKILL_EVALUATOR_REWARD_JSON", tmp_path / "skill_evaluator_reward.json")
    monkeypatch.setattr(eval_template, "REWARD_JSON", tmp_path / "reward.json")
    monkeypatch.setattr(eval_template, "call_public_llm", _script([(_ACCURACY_RESPONSE, None)], []))

    assert eval_template.judge_accuracy("question", "ground truth", "agent evidence")["score"] == 0.6
    assert not (tmp_path / "judge_attempts.json").exists()


@pytest.mark.parametrize("ragas_score", [0.5, float("nan")])
def test_non_binary_ragas_score_falls_back_to_the_prompt_judge(tmp_path: Path, ragas_score: float) -> None:
    verifier = _stage_verifier(tmp_path)
    verifier._ragas_goal_accuracy_enabled = lambda: True

    def ragas(*_args: Any, **_kwargs: Any):
        return {"score": ragas_score, "method": "ragas", "model": "ragas-model"}

    calls: list[str] = []
    route = _routed(calls, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier._judge_goal_accuracy_ragas = ragas
    verifier.call_public_llm = route
    verifier._call_public_llm_with_provenance = lambda prompt, **kwargs: (*route(prompt, **kwargs), {})

    verifier.main()

    rich = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    assert rich["goal_accuracy"] == 1.0
    assert rich["details"]["goal_accuracy"]["method"] == "custom"
    goal_attempts = [attempt for attempt in _attempts(verifier.VERIFIER_DIR) if attempt["metric"] == "goal_accuracy"]
    assert [(attempt["method"], attempt["status"]) for attempt in goal_attempts] == [
        ("ragas", "error"),
        ("llm", "accepted"),
    ]
    assert "non-binary" in goal_attempts[0]["problem"]


def test_binary_ragas_score_is_saved_as_an_accepted_attempt(tmp_path: Path) -> None:
    verifier = _stage_verifier(tmp_path)
    verifier._ragas_goal_accuracy_enabled = lambda: True
    verifier._judge_goal_accuracy_ragas = lambda *_args, **_kwargs: {
        "score": 0.0,
        "achieved": False,
        "method": "ragas",
        "model": "ragas-model",
    }
    calls: list[str] = []
    route = _routed(calls, accuracy=_ACCURACY_RESPONSE, goal=_GOAL_RESPONSE, behavior=_BEHAVIOR_RESPONSE)
    verifier.call_public_llm = route

    verifier.main()

    rich = json.loads(verifier.SKILL_EVALUATOR_REWARD_JSON.read_text(encoding="utf-8"))
    assert rich["goal_accuracy"] == 0.0
    (attempt,) = [attempt for attempt in _attempts(verifier.VERIFIER_DIR) if attempt["metric"] == "goal_accuracy"]
    assert attempt == {
        "metric": "goal_accuracy",
        "attempt": 1,
        "method": "ragas",
        "model": "ragas-model",
        "status": "accepted",
        "problem": None,
        "score": 0.0,
    }


def test_judge_contract_is_reserved_reward_metadata() -> None:
    assert "judge_contract" in RESERVED_METRIC_NAMES


@pytest.mark.parametrize(
    "text",
    [
        '{"headers": {"Authorization": "Bearer pa\\"CANARY_JUDGE_SUFFIX"}}',
        'headers["Authorization"] = "Bearer pa\\"CANARY_JUDGE_SUFFIX"',
        'headers["Authorization"] = f"Bearer pa\\"CANARY_JUDGE_SUFFIX"',
        '{"headers": {"X-API-Key": "pa\\"CANARY_JUDGE_SUFFIX"}}',
        'headers["X-API-Key"] = "pa\\"CANARY_JUDGE_SUFFIX"',
        'curl -H \'Authorization: Bearer "pa\\"CANARY_JUDGE_SUFFIX"\' https://x',
    ],
)
def test_judge_header_format_preservation_masks_escaped_secret_suffixes(text: str) -> None:
    evidence = eval_template._redact_judge_evidence(text)
    assert "CANARY_JUDGE_SUFFIX" not in evidence
    assert "<redacted>" in evidence


_GATE_FACTS = [
    {"claim": "report.py", "observed": True, "file_steps": {"change": 0}},
    {"claim": "summary.md", "observed": True, "file_steps": {"change": 1}},
]


@pytest.mark.parametrize(
    ("expected_behavior", "verified", "why"),
    [
        (["writes `report.py`"], True, "a single observed artifact settles the expectation"),
        (
            ["writes `report.py`, `summary.md`"],
            True,
            "several observed artifacts in one clause still settle it",
        ),
        (["explains the trade-offs"], False, "plain prose names nothing checkable"),
        (["writes `missing.py`"], False, "an unobserved artifact settles nothing"),
        (
            ["writes `report.py` and explains why each column was dropped"],
            False,
            "the prose half needs the final response the limits cut",
        ),
        (["writes `report.py` then explains the result"], False, "clause joined by 'then'"),
        (["writes `report.py`; explains why"], False, "clause joined by a semicolon"),
        (["writes `report.py`. Explains why."], False, "a second sentence"),
        (["writes `report.py`", "explains why"], False, "a prose expectation beside an artifact one"),
    ],
)
def test_expected_behaviors_verified_requires_every_clause_to_be_checkable(
    expected_behavior: list[str], verified: bool, why: str
) -> None:
    # The gate exists to stop a score being withheld when the deterministic
    # facts already settle the expectation. Naming an observed artifact is not
    # enough on its own: an expectation that also asks for prose is settled
    # only in its artifact half, and the other half is exactly what the cut
    # final response would have answered. Keeping the gate withholds a score;
    # lifting it wrongly keeps a score the evidence does not support, so an
    # unrecognized clause shape must fall on the withholding side.
    assert atif_helpers._expected_behaviors_verified(expected_behavior, _GATE_FACTS) is verified, why


def test_expected_behaviors_verified_mixed_clause_does_not_lift_the_evidence_gate() -> None:
    # End-to-end through behavior_evidence_gap: the mixed expectation must
    # leave the gap in place, so behavior_check still withholds its score.
    omitted = {
        "required_complete": False,
        "required_missing": ["final response"],
        "reason": "final response truncated",
        "expected_behaviors_verified": atif_helpers._expected_behaviors_verified(
            ["writes `report.py` and explains why each column was dropped"], _GATE_FACTS
        ),
    }
    assert omitted["expected_behaviors_verified"] is False
    assert atif_helpers.behavior_evidence_gap(omitted) != ""

    omitted["expected_behaviors_verified"] = atif_helpers._expected_behaviors_verified(
        ["writes `report.py`"], _GATE_FACTS
    )
    assert omitted["expected_behaviors_verified"] is True
    assert atif_helpers.behavior_evidence_gap(omitted) == ""
