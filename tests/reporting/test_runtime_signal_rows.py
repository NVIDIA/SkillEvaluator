# SPDX-License-Identifier: Apache-2.0
"""The behavior signals view shows tool-selection precision, recall, decoy calls and the arguments that failed most."""

from __future__ import annotations

import pytest
from test_private_runtime_projection import api, sample, sections

from skillevaluator.reporting.plugin_runtime_io import runtime_report_from_payload
from skillevaluator.tier3.eval_core.plugin_signals import (
    STATUS_SCORED,
    summarize_plugin_signals,
    top_argument_failures,
)


def _trial(*, precision: float = 1.0, recall: float = 1.0, decoy_calls: int = 0, failures: tuple = ()) -> dict:
    """One trial's persisted signals, in the shape the observer stores them."""
    selection = {
        "status": STATUS_SCORED,
        "precision": precision,
        "recall": recall,
        "f1": 0.5,
        "decoy_calls": decoy_calls,
    }
    arguments = {"status": STATUS_SCORED, "checked": 2, "passed": 2 - len(failures), "failures": list(failures)}
    return {"tool_selection": selection, "arguments": arguments}


def _failure(tool: str, arg: str, detail: str = "missing") -> dict:
    return {"tool": tool, "arg": arg, "rule": "required", "detail": detail}


def _with_signals(trials: list[dict]) -> dict:
    result = sample()
    summary = summarize_plugin_signals(trials)
    # What the observer stores next to the summary: the exact top failures.
    if failures := top_argument_failures(trials):
        summary["arguments"]["top_failures"] = failures
    result["agents"]["claude-code"]["plugin_signals_summary"]["with_skill"].update(
        tool_selection=summary["tool_selection"], arguments=summary["arguments"]
    )
    return result


def _payload(result: dict) -> dict:
    return api().project_plugin_runtime(result, provenance={"plugin": "fixture", "complete": True}).payload()


def _signals(result: dict, prefix: str = "") -> list[list]:
    return [row for row in sections(_payload(result))["signals"]["rows"] if row[2].startswith(prefix)]


def test_the_view_lists_precision_recall_and_decoy_calls_beside_the_f1_row():
    trials = [_trial(recall=0.5, decoy_calls=2), _trial(precision=0.5, recall=0.5, decoy_calls=1)]

    assert _signals(_with_signals(trials), "tool_selection") == [
        ["claude-code", "with_skill", "tool_selection", "scored", 2, None, 0.5],
        ["claude-code", "with_skill", "tool_selection precision", "scored", 2, None, 0.75],
        ["claude-code", "with_skill", "tool_selection recall", "scored", 2, None, 0.5],
        ["claude-code", "with_skill", "tool_selection decoy calls", "scored", 2, None, 3],
    ]


def test_an_arm_with_no_scored_selection_gets_no_extra_rows():
    rows = _signals(sample())

    assert not [row for row in rows if "precision" in row[2] or "recall" in row[2] or "decoy" in row[2]]
    assert not [row for row in rows if row[2].startswith("argument failure")]


def test_the_view_lists_at_most_five_argument_failures_most_frequent_first():
    # Seven distinct failures: the first appears in seven trials, the second in six, and so on.
    names = [("Bash", f"arg-{index}") for index in range(7)]
    trials = [
        _trial(failures=tuple(_failure(tool, arg, f"{arg} was absent") for tool, arg in names[: 7 - n]))
        for n in range(7)
    ]

    rows = _signals(_with_signals(trials), "argument failure")

    assert [row[2] for row in rows] == [f"argument failure: Bash arg-{index}" for index in range(5)]
    assert [row[4] for row in rows] == [7, 6, 5, 4, 3]
    assert rows[0] == [
        "claude-code",
        "with_skill",
        "argument failure: Bash arg-0",
        "required",
        7,
        None,
        "arg-0 was absent",
    ]


def test_failure_text_from_a_trial_is_cleaned_before_it_is_shown():
    failure = _failure("Bash\x1b[31m", "command", "token sk-ant-api03-" + "A" * 40)

    (row,) = _signals(_with_signals([_trial(failures=(failure,))]), "argument failure")

    assert "\x1b" not in row[2] and "A" * 40 not in str(row)


@pytest.mark.parametrize("value", [None, "x", {"tool": "Bash"}, [None, 3, "x"]])
def test_a_malformed_failure_list_adds_no_rows_and_does_not_fail(value):
    result = _with_signals([_trial()])
    result["agents"]["claude-code"]["plugin_signals_summary"]["with_skill"]["arguments"]["top_failures"] = value

    assert not _signals(result, "argument failure")


def test_the_new_rows_survive_the_saved_snapshot():
    payload = _payload(_with_signals([_trial(decoy_calls=1, failures=(_failure("Bash", "command"),))]))

    assert runtime_report_from_payload(payload).payload() == payload
    labels = [row[2] for row in sections(payload)["signals"]["rows"]]
    assert "tool_selection decoy calls" in labels and "argument failure: Bash command" in labels
