# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Antigravity CLI transcript conversion for ``tier3 import-traces``.

The records follow the layout Antigravity CLI 1.0.16 writes to
``.system_generated/logs/transcript.jsonl``: a ``<USER_REQUEST>`` envelope,
tool calls without ids whose ``args`` values are each JSON-encoded, and
``CODE_ACTION`` / ``RUN_COMMAND`` result rows between planner steps.
"""

from __future__ import annotations

import json

import pytest

from skillevaluator.tier3.antigravity_trace import synthetic_trajectory_from_antigravity_jsonl


def record(step_index: int, source: str, kind: str, **fields: object) -> dict:
    return {
        "step_index": step_index,
        "source": source,
        "type": kind,
        "status": "DONE",
        "created_at": "2026-07-05T09:14:21Z",
        **fields,
    }


def encoded(**values: object) -> dict[str, str]:
    """Encode each argument value on its own, as the CLI does."""
    return {key: json.dumps(value) for key, value in values.items()}


def envelope(request: str) -> str:
    return (
        f"<USER_REQUEST>\n{request}\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nThe current local time is: 2026-07-05T11:14:21+02:00.\n</ADDITIONAL_METADATA>\n"
        "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection`.\n</USER_SETTINGS_CHANGE>"
    )


def jsonl(*records: object) -> str:
    return "".join((r if isinstance(r, str) else json.dumps(r, separators=(",", ":"))) + "\n" for r in records)


def tool_using_transcript() -> str:
    return jsonl(
        record(
            0, "USER_EXPLICIT", "USER_INPUT", content=envelope("Write the Q3 summary to reports/q3.md, then show it.")
        ),
        record(1, "SYSTEM", "CONVERSATION_HISTORY"),
        record(
            2,
            "MODEL",
            "PLANNER_RESPONSE",
            tool_calls=[
                {
                    "name": "write_to_file",
                    "args": encoded(
                        CodeContent="# Q3\n",
                        Description="Create the summary",
                        Overwrite=True,
                        TargetFile="/workspace/reports/q3.md",
                    ),
                }
            ],
        ),
        record(
            3,
            "MODEL",
            "CODE_ACTION",
            content="Created At: 2026-07-05T11:14:22+02:00\nCreated file file:///workspace/reports/q3.md.",
        ),
        record(4, "SYSTEM", "CHECKPOINT", content="{{ CHECKPOINT 0 }}\n# User Requests\n1. Write the Q3 summary"),
        record(
            5,
            "MODEL",
            "PLANNER_RESPONSE",
            tool_calls=[
                {
                    "name": "run_command",
                    "args": encoded(CommandLine="cat reports/q3.md", Cwd="/workspace", WaitMsBeforeAsync=5000),
                }
            ],
        ),
        record(6, "MODEL", "RUN_COMMAND", content="The command completed successfully.\nOutput:\n# Q3\r\n"),
        record(7, "MODEL", "PLANNER_RESPONSE", content="Wrote reports/q3.md and printed it."),
    )


def test_tool_using_transcript_converts_request_calls_and_answer():
    trajectory = synthetic_trajectory_from_antigravity_jsonl(tool_using_transcript())

    assert trajectory == {
        "schema_version": "ATIF-v1.2-synthetic-antigravity-log",
        "steps": [
            {"source": "user", "message": "Write the Q3 summary to reports/q3.md, then show it.", "tool_calls": []},
            {
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {
                        "tool_call_id": "antigravity-step-2-call-0",
                        "function_name": "write",
                        "arguments": {
                            "path": "/workspace/reports/q3.md",
                            "CodeContent": "# Q3\n",
                            "Description": "Create the summary",
                            "Overwrite": "true",
                            "TargetFile": "/workspace/reports/q3.md",
                        },
                    }
                ],
            },
            {
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {
                        "tool_call_id": "antigravity-step-5-call-0",
                        "function_name": "bash",
                        "arguments": {
                            "command": "cat reports/q3.md",
                            "CommandLine": "cat reports/q3.md",
                            "Cwd": "/workspace",
                            "WaitMsBeforeAsync": "5000",
                        },
                    }
                ],
            },
            {"source": "agent", "message": "Wrote reports/q3.md and printed it.", "tool_calls": []},
        ],
        "final_metrics": {},
    }
    assert [next(iter(s["tool_calls"][0]["arguments"])) for s in trajectory["steps"] if s["tool_calls"]] == [
        "path",
        "command",
    ]


@pytest.mark.parametrize(
    ("name", "native_key", "function_name", "canonical_key"),
    [
        ("view_file", "AbsolutePath", "read", "path"),
        ("run_command", "CommandLine", "bash", "command"),
        ("write_to_file", "TargetFile", "write", "path"),
        ("replace_file_content", "TargetFile", "edit", "path"),
        ("multi_replace_file_content", "TargetFile", "edit", "path"),
    ],
)
def test_native_tool_gets_canonical_name_and_its_key_first(name, native_key, function_name, canonical_key):
    body = "x" * 300
    log = jsonl(
        record(
            0, "MODEL", "PLANNER_RESPONSE", tool_calls=[{"name": name, "args": encoded(Body=body, **{native_key: "t"})}]
        )
    )

    call = synthetic_trajectory_from_antigravity_jsonl(log)["steps"][0]["tool_calls"][0]

    assert call["function_name"] == function_name
    assert call["arguments"] == {canonical_key: "t", "Body": body, native_key: "t"}
    assert next(iter(call["arguments"])) == canonical_key


def test_other_tools_keep_their_name_and_decoded_arguments():
    log = jsonl(
        record(
            3,
            "MODEL",
            "PLANNER_RESPONSE",
            tool_calls=[
                "not a call",
                {},
                {"args": encoded(DirectoryPath="/workspace")},
                {"name": " list_dir ", "args": encoded(DirectoryPath="/workspace")},
                {"name": "view_file", "args": "not an object"},
            ],
        )
    )

    calls = synthetic_trajectory_from_antigravity_jsonl(log)["steps"][0]["tool_calls"]

    assert calls == [
        {
            "tool_call_id": "antigravity-step-3-call-2",
            "function_name": "unknown",
            "arguments": {"DirectoryPath": "/workspace"},
        },
        {
            "tool_call_id": "antigravity-step-3-call-3",
            "function_name": "list_dir",
            "arguments": {"DirectoryPath": "/workspace"},
        },
        {"tool_call_id": "antigravity-step-3-call-4", "function_name": "read", "arguments": {}},
    ]


def test_already_decoded_argument_values_are_kept_as_written():
    log = jsonl(
        {
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"name": "view_file", "args": {"AbsolutePath": "inputs/a.csv", "StartLine": 3}},
                {
                    "name": "run_command",
                    "args": {"CommandLine": "true", "Note": '"unterminated', "Quote": '"', "Bad": '"a"b"'},
                },
                {"name": "view_file", "args": {"path": "kept.csv", "AbsolutePath": '"other.csv"'}},
                {"name": "run_command", "args": {"CommandLine": '"caf\\u00e9"'}},
            ],
        }
    )

    calls = synthetic_trajectory_from_antigravity_jsonl(log)["steps"][0]["tool_calls"]

    assert [c["arguments"] for c in calls] == [
        {"path": "inputs/a.csv", "AbsolutePath": "inputs/a.csv", "StartLine": 3},
        {"command": "true", "CommandLine": "true", "Note": '"unterminated', "Quote": '"', "Bad": '"a"b"'},
        {"path": "kept.csv", "AbsolutePath": "other.csv"},
        {"command": "caf\u00e9", "CommandLine": "caf\u00e9"},
    ]
    # Records without step_index are numbered by their line.
    assert calls[0]["tool_call_id"] == "antigravity-step-0-call-0"


@pytest.mark.parametrize(
    ("content", "prompt"),
    [
        (envelope("Summarise the CSV"), "Summarise the CSV"),
        ("  Summarise the CSV  ", "Summarise the CSV"),
        (envelope("Explain the </USER_REQUEST> tag"), "Explain the </USER_REQUEST> tag"),
        ("<USER_REQUEST>\nCut off before the closing tag", "Cut off before the closing tag"),
        (
            [{"type": "text", "text": "Describe this"}, {"type": "image", "source": {"data": "QUJDRA=="}}],
            "Describe this\n[image]",
        ),
        ({"type": "text", "text": envelope("From one block")}, "From one block"),
    ],
)
def test_user_request_is_unwrapped_and_keeps_text_parts_only(content, prompt):
    log = jsonl(
        record(0, "USER_EXPLICIT", "USER_INPUT", content=content), record(1, "MODEL", "PLANNER_RESPONSE", content=".")
    )

    steps = synthetic_trajectory_from_antigravity_jsonl(log)["steps"]
    assert steps[0] == {"source": "user", "message": prompt, "tool_calls": []}


def test_empty_request_and_non_text_answer_blocks_add_no_text():
    log = jsonl(
        record(0, "USER_EXPLICIT", "USER_INPUT", content=envelope("")),
        record(1, "USER_EXPLICIT", "USER_INPUT", content=7),
        record(
            2,
            "MODEL",
            "PLANNER_RESPONSE",
            content=[
                {"type": "text", "text": "Done."},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            ],
        ),
        record(3, "MODEL", "PLANNER_RESPONSE", content={"type": "tool_use", "input": {"command": "ls"}}),
    )

    assert synthetic_trajectory_from_antigravity_jsonl(log)["steps"] == [
        {"source": "agent", "message": "Done.", "tool_calls": []}
    ]


def test_errored_planner_record_keeps_its_calls_but_not_the_last_answer():
    log = jsonl(
        record(0, "USER_EXPLICIT", "USER_INPUT", content=envelope("Summarise the CSV")),
        record(1, "MODEL", "PLANNER_RESPONSE", content="The CSV has 2 rows."),
        record(
            2,
            "MODEL",
            "PLANNER_RESPONSE",
            status="ERROR",
            thinking="Check the row count again.",
            content="Created At: 2026-07-05T11:14:22+02:00\nEncountered error in step execution: HTTP 503",
            tool_calls=[{"name": "run_command", "args": encoded(CommandLine="wc -l data.csv")}],
        ),
        record(3, "MODEL", "PLANNER_RESPONSE", status="error", thinking="Only thinking."),
        record(4, "SYSTEM", "ERROR_MESSAGE", content="HTTP 503"),
    )

    steps = synthetic_trajectory_from_antigravity_jsonl(log)["steps"]

    assert steps[1:] == [
        {"source": "agent", "message": "The CSV has 2 rows.", "tool_calls": []},
        {
            "source": "system",
            "message": "",
            "tool_calls": [
                {
                    "tool_call_id": "antigravity-step-2-call-0",
                    "function_name": "bash",
                    "arguments": {"command": "wc -l data.csv", "CommandLine": "wc -l data.csv"},
                }
            ],
        },
    ]
    assert [s["message"] for s in steps if s["source"] == "agent"][-1] == "The CSV has 2 rows."


def test_leading_byte_order_mark_is_ignored():
    log = tool_using_transcript()
    expected = synthetic_trajectory_from_antigravity_jsonl(log)

    assert synthetic_trajectory_from_antigravity_jsonl("\ufeff" + log) == expected


@pytest.mark.parametrize(
    "log",
    [
        "",
        "   \n",
        "not valid jsonl\n",
        jsonl(
            record(0, "USER_EXPLICIT", "USER_INPUT", content=envelope("Summarise the CSV")),
            record(1, "SYSTEM", "CONVERSATION_HISTORY"),
        ),
        jsonl(record(0, "USER_EXPLICIT", "USER_INPUT", content=envelope("Summarise the CSV")))
        + '{"step_index":2,"source":"MODEL","type":"PLANNER_RESPONSE","tool_calls":[{"name":"run_command"\n',
        jsonl(
            {"type": "user", "message": {"content": "Summarise the CSV"}},
            {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash"}]}},
        ),
        jsonl(
            record(0, "USER_EXPLICIT", "USER_INPUT", content=envelope("Summarise the CSV")),
            record(1, "MODEL", "PLANNER_RESPONSE", status="ERROR", tool_calls=[{"name": "run_command", "args": {}}]),
            record(2, "SYSTEM", "ERROR_MESSAGE", content="HTTP 503"),
        ),
        jsonl(
            record(0, "USER_EXPLICIT", "USER_INPUT", content=envelope("Summarise the CSV")),
            record(1, "MODEL", "PLANNER_RESPONSE", thinking="Read the CSV first.", content=" ", tool_calls=[]),
        ),
    ],
    ids=["empty", "blank", "not-json", "no-planner", "cut-off-planner", "claude-code-log", "errored", "no-text"],
)
def test_log_without_a_completed_planner_step_is_not_converted(log):
    assert synthetic_trajectory_from_antigravity_jsonl(log) is None
