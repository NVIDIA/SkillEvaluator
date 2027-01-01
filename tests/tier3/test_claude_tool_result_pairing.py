# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Claude result lookup must preserve chronological pairing and evidence ordering."""

import json

import pytest

from skillevaluator.tier3.eval_core.atif_helpers import build_metric_evidence_bundles, extract_tool_calls_as_dicts
from skillevaluator.tier3.eval_core.checks import check_error_recovery
from skillevaluator.tier3.eval_core.declarative_checks import evaluate_declarative_checks
from skillevaluator.tier3.eval_core.log_converters import synthetic_trajectory_from_claude_stream_jsonl


def _message(role, content):
    return {"type": role, "message": {"content": content}}


def _call(call_id, path="file.md"):
    return {"type": "tool_use", "id": call_id, "name": "Read", "input": {"file_path": path}}


def _result(call_id, content, **extra):
    return {"type": "tool_result", "tool_use_id": call_id, "content": content, **extra}


def _trajectory(*events):
    return synthetic_trajectory_from_claude_stream_jsonl("\n".join(json.dumps(event) for event in events))


@pytest.mark.parametrize(
    ("background", "receipt", "passed"),
    [
        (True, "Command running in background with ID: b123. Output is being written to: /tmp/tasks/b123.output", None),
        (
            False,
            "Command running in background with ID: b123. Output is being written to: /tmp/tasks/b123.output",
            None,
        ),
        (False, 'Command running in background with ID: b1.\n\n[metadata] {"backgroundTaskId": "b1"}', None),
        (
            False,
            "step 1\nCommand did not complete within its 120s timeout and was moved to the background (ID: b1).",
            None,
        ),
        (False, "Command was manually backgrounded by user with ID: b1. Output is being written to: /tmp/b1", None),
        (
            False,
            "Command running in background with ID: b1. You will be notified.\nSession cwd remains /w; no change.",
            None,
        ),
        (
            False,
            "Command was manually backgrounded by user with ID: b1.\n\n[stdout]\nstep 1\n"
            '[metadata] {"interrupted": false, "backgroundTaskId": "b1"}',
            None,
        ),
        (False, "Command running in background with ID: b1.\nShell cwd was reset to /w", None),
        (False, "Command finished with ID: b1\nRan Command in the background with ID: b1", True),
        # A finished command printed a file that holds the notice.
        (False, "Command running in background with ID: b1.\nread it with cat", True),
        (False, 'Command running in background with ID: b1.\n\n[metadata] {"noOutputExpected": false}', True),
        (False, 'see\n[metadata] {"backgroundTaskId": "b1"}\n\n[metadata] {"noOutputExpected": false}', True),
        (True, "Exit code: 7", False),
        (True, "Exit code: 0", True),
        (False, "calculation complete", True),
    ],
)
def test_command_success_requires_a_process_exit(background, receipt, passed):
    script = "scripts/calc.py"
    call = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "Bash",
        "input": {"command": f"python {script}", "run_in_background": background},
    }
    trajectory = _trajectory(
        _message("assistant", [call]), _message("user", [_result("toolu_1", receipt, is_error=False)])
    )
    (check,) = evaluate_declarative_checks(
        [{"type": "command_succeeded", "script": script}],
        tool_calls=extract_tool_calls_as_dicts(trajectory),
        final_response="",
        workspace_roots=[],
    )
    assert check["passed"] is passed
    failed = {"action": "Bash", "action_input": {"command": f"python {script}"}, "observation": "Exit code: 7"}
    recovery = check_error_recovery([failed, *extract_tool_calls_as_dicts(trajectory)], script)
    assert recovery["failures"][0]["recovered"] is (passed is True)


@pytest.mark.parametrize(
    ("text", "verified"),
    [
        ("Command running in background with ID: b123. Output is being written to: /tmp/tasks/b123.output", False),
        ("Exit code: 7\nError from the previous run.", True),
    ],
)
def test_cat_output_is_not_process_metadata(monkeypatch, text, verified):
    monkeypatch.setenv("SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT", "500")
    path = "/workspace/output/report.txt"
    call = {"type": "tool_use", "id": "r", "name": "Bash", "input": {"command": f"cat {path}"}}
    trajectory = _trajectory(
        _message("assistant", [call]),
        _message("user", [_result("r", text, is_error=False)]),
        {"type": "result", "result": "A" * 3000 + "MISSING_MIDDLE" + "B" * 3000},
    )
    omitted = build_metric_evidence_bundles(trajectory, "Check the file", expected_behavior=[f"Read {path}"])[
        "behavior_check"
    ]["omitted"]
    assert omitted["required_missing"] == ["final response"]
    assert omitted["expected_behaviors_verified"] is verified


def test_delayed_out_of_order_and_repeated_results_keep_their_steps():
    trajectory = _trajectory(
        _message("assistant", [_call("a"), _call("b")]),
        _message("assistant", "progress update"),
        _message("assistant", [_call("c")]),
        _message(
            "user",
            [
                _result("b", "failed", is_error=True),
                _result("c", [{"type": "text", "text": "third"}]),
                _result("a", "first"),
                _result("b", "retry result"),
            ],
        ),
        {"type": "result", "result": "finished"},
    )

    steps = trajectory["steps"]
    assert len(steps) == 4
    assert steps[0]["observation"]["results"] == [
        {"source_call_id": "b", "content": "failed", "extra": {"tool_result_is_error": True}},
        {"source_call_id": "a", "content": "first"},
        {"source_call_id": "b", "content": "retry result"},
    ]
    assert steps[1]["message"] == "progress update"
    assert steps[1]["observation"]["results"] == []
    assert steps[2]["observation"]["results"] == [{"source_call_id": "c", "content": "third"}]
    assert steps[3]["message"] == "finished"
    assert steps[3]["observation"]["results"] == []


def test_reused_ids_attach_once_to_the_latest_preceding_step():
    trajectory = _trajectory(
        _message("user", [_result("same", "too early")]),
        _message("assistant", [_call("same", "old.md"), _call("same", "duplicate.md")]),
        _message("user", [_result("same", "old result")]),
        _message("assistant", [_call("same", "new.md"), _call("")]),
        _message("user", [_result("same", "new result"), _result("unknown", "orphan"), _result("", "empty")]),
    )

    first, second = trajectory["steps"]
    assert len(first["tool_calls"]) == 2
    assert first["observation"]["results"] == [{"source_call_id": "same", "content": "old result"}]
    assert second["tool_calls"][0]["arguments"]["path"] == "new.md"
    assert second["observation"]["results"] == [{"source_call_id": "same", "content": "new result"}]


@pytest.mark.parametrize("reverse", [False, True])
def test_batched_calls_keep_result_order(reverse):
    ids = [f"call-{index}" for index in range(256)]
    result_ids = list(reversed(ids)) if reverse else ids
    trajectory = _trajectory(
        _message("assistant", [_call(call_id) for call_id in ids]),
        _message("user", [_result(call_id, f"result {call_id}") for call_id in result_ids]),
    )

    assert trajectory["steps"][0]["observation"]["results"] == [
        {"source_call_id": call_id, "content": f"result {call_id}"} for call_id in result_ids
    ]
