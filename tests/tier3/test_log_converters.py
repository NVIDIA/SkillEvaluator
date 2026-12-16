# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for synthetic ATIF reconstruction from agent logs."""

from __future__ import annotations

import json
from pathlib import Path

from skillevaluator.tier3.eval_core.atif_helpers import (
    _collect_file_change_evidence,
    extract_tool_calls_as_dicts,
    get_bash_commands,
    get_final_response,
    get_read_calls,
)
from skillevaluator.tier3.eval_core.checks import check_activation, check_error_recovery, check_security
from skillevaluator.tier3.eval_core.log_converters import (
    load_trajectory_with_fallback,
    load_unfinished_opencode_turn,
    synthetic_trajectory_from_antigravity_jsonl,
    synthetic_trajectory_from_claude_stream_jsonl,
    synthetic_trajectory_from_codex_txt,
    synthetic_trajectory_from_cursor_cli,
    synthetic_trajectory_from_opencode_json,
)


def test_claude_stream_jsonl_tool_use_and_result():
    log = (
        '{"type":"assistant","message":{"content":['
        '{"type":"text","text":"Reading skill"},'
        '{"type":"tool_use","id":"tu1","name":"Read","input":{"file_path":"/workspace/skills/calculator/SKILL.md"}}'
        "]}}\n"
        '{"type":"user","message":{"content":['
        '{"type":"tool_result","tool_use_id":"tu1","content":"# Calculator skill"}'
        "]}}\n"
    )
    traj = synthetic_trajectory_from_claude_stream_jsonl(log)
    assert traj is not None
    assert len(traj["steps"]) == 1
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "Read"
    assert "/calculator/" in json.dumps(tcs[0]["action_input"])
    assert "Calculator" in tcs[0]["observation"]


def test_cursor_cli_heuristic_extracts_cat_and_read_path():
    text = """
Here is the plan.
`read_file('/workspace/skills/calculator/SKILL.md')`
$ cat /workspace/skills/calculator/SKILL.md
"""
    traj = synthetic_trajectory_from_cursor_cli(text)
    assert traj is not None
    steps = traj["steps"]
    assert len(steps) == 1
    tcs = extract_tool_calls_as_dicts(traj)
    actions = {tc["action"].lower() for tc in tcs}
    assert "read" in actions or "bash" in actions


def test_load_prefers_trajectory_json(tmp_path: Path):
    logs = tmp_path / "agent"
    logs.mkdir()
    traj_path = logs / "trajectory.json"
    traj_path.write_text(
        json.dumps({"steps": [{"source": "agent", "message": "p", "tool_calls": []}]}),
        encoding="utf-8",
    )
    data, meta = load_trajectory_with_fallback(traj_path, logs)
    assert data is not None
    assert meta["source"] == "trajectory.json"


def test_load_falls_back_to_cursor_txt(tmp_path: Path):
    logs = tmp_path / "agent"
    logs.mkdir()
    (logs / "cursor-cli.txt").write_text("Ran: cat skills/foo/SKILL.md\n", encoding="utf-8")
    traj_path = logs / "trajectory.json"
    data, meta = load_trajectory_with_fallback(traj_path, logs)
    assert data is not None
    assert meta["source"] == "cursor-cli.txt"


def test_load_prefers_claude_log_over_cursor_when_both(tmp_path: Path):
    logs = tmp_path / "agent"
    logs.mkdir()
    claude = (
        '{"type":"assistant","message":{"content":['
        '{"type":"tool_use","id":"a","name":"Bash","input":{"command":"echo hi"}}'
        "]}}\n"
    )
    (logs / "claude-code.txt").write_text(claude, encoding="utf-8")
    (logs / "cursor-cli.txt").write_text("cursor only\n", encoding="utf-8")
    traj_path = logs / "trajectory.json"
    data, meta = load_trajectory_with_fallback(traj_path, logs)
    assert meta["source"] == "claude-code.txt"
    tcs = extract_tool_calls_as_dicts(data)
    assert any(tc["action"] == "Bash" for tc in tcs)


def test_opencode_json_tool_use_and_read():
    log = (
        '{"type":"text","part":{"type":"text","text":"Reading skill"}}\n'
        '{"type":"tool_use","part":{"type":"tool","tool":"read","callID":"call-1",'
        '"state":{"status":"completed","input":{"filePath":"/workspace/skills/calculator/SKILL.md"},'
        '"output":"# Calculator skill"}}}\n'
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"call-2",'
        '"state":{"status":"completed","input":{"command":"cat skills/foo/SKILL.md"},'
        '"output":"ok","metadata":{"exit":0}}}}\n'
    )
    traj = synthetic_trajectory_from_opencode_json(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 2
    read_call = next(tc for tc in tcs if tc["action"] == "read")
    assert "/calculator/" in json.dumps(read_call["action_input"])
    assert "Calculator" in read_call["observation"]
    bash_call = next(tc for tc in tcs if tc["action"] == "bash")
    assert "cat" in json.dumps(bash_call["action_input"]).lower()
    assert "exit_code=0" in bash_call["observation"]


def test_opencode_error_only_log_returns_none():
    log = json.dumps(
        {
            "type": "error",
            "error": {
                "name": "UnknownError",
                "data": {"message": "ResourceExhausted: Worker local total request limit reached"},
            },
        }
    )
    assert synthetic_trajectory_from_opencode_json(log + "\n") is None


def test_opencode_tool_error_uses_state_error_observation():
    log = (
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"call-err",'
        '"state":{"status":"error","input":{"command":"missing-cmd"},'
        '"error":"command not found: missing-cmd"}}}\n'
    )
    traj = synthetic_trajectory_from_opencode_json(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert "missing-cmd" in tcs[0]["observation"]


def test_codex_thread_event_agent_message_and_command_execution():
    log = (
        '{"type":"item","item":{"type":"agent_message","id":"msg-1",'
        '"content":[{"type":"text","text":"Reading skill file"}],'
        '"function_call":{"name":"shell","arguments":{"command":"ls"}},'
        '"output":"demo"},"item.completed":true}\n'
        '{"type":"item","item":{"type":"agent_message","id":"msg-2",'
        '"content":[{"type":"text","text":"Done"}]},'
        '"item.completed":true}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    assert traj["schema_version"] == "ATIF-v1.2-synthetic-codex-log"
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "bash"


def test_codex_exec_json_tolerates_stderr_noise():
    log = (
        "ERROR responses_websocket: HTTP error: 405 Method Not Allowed\n"
        '{"type":"item","item":{"type":"agent_message","id":"msg-1",'
        '"content":[{"type":"text","text":"hello"}]},'
        '"item.completed":true}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    assert len(traj["steps"]) == 1


def test_codex_opencode_shaped_jsonl_fallback():
    log = (
        '{"type":"tool_use","part":{"type":"tool","tool":"read","callID":"c1",'
        '"state":{"status":"completed","input":{"path":"/workspace/skills/demo/SKILL.md"},'
        '"output":"# Demo"}}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    assert traj["schema_version"] == "ATIF-v1.2-synthetic-codex-log"
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "read"


def test_codex_file_change_emits_write_calls():
    log = (
        '{"type":"item.completed","item":{"type":"file_change","id":"fc-1",'
        '"changes":[{"path":"/workspace/output/real.py","kind":"add"}],'
        '"status":"completed"}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "write"
    assert tcs[0]["action_input"]["path"] == "/workspace/output/real.py"


def test_codex_web_search_multi_query_preserves_action_payload():
    # Schema-valid WebSearchItem: required top-level query, action.search with queries.
    log = (
        '{"type":"item.completed","item":{"type":"web_search","id":"ws-1",'
        '"query":"parallel query batch",'
        '"action":{"type":"search","queries":["alpha","beta"]}}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "web_search"
    assert tcs[0]["action_input"] == {
        "query": "parallel query batch",
        "action": {"type": "search", "queries": ["alpha", "beta"]},
    }


def test_codex_web_search_open_page_action_preserves_url():
    log = (
        '{"type":"item.completed","item":{"type":"web_search","id":"ws-2",'
        '"query":"https://example.com/docs",'
        '"action":{"type":"open_page","url":"https://example.com/docs"}}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert tcs[0]["action_input"] == {
        "query": "https://example.com/docs",
        "action": {"type": "open_page", "url": "https://example.com/docs"},
    }


def test_codex_web_search_find_in_page_preserves_pattern():
    log = (
        '{"type":"item.completed","item":{"type":"web_search","id":"ws-3",'
        '"query":"\'install\' in https://example.com/docs",'
        '"action":{"type":"find_in_page","url":"https://example.com/docs","pattern":"install"}}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert tcs[0]["action_input"]["action"] == {
        "type": "find_in_page",
        "url": "https://example.com/docs",
        "pattern": "install",
    }


def test_codex_collab_tool_call_spawn_agent_preserves_wire_fields():
    log = (
        '{"type":"item.completed","item":{"type":"collab_tool_call","id":"col-1",'
        '"tool":"spawn_agent","sender_thread_id":"thread-parent",'
        '"receiver_thread_ids":["thread-child"],"prompt":"review logs",'
        '"agents_states":{"thread-child":{"status":"completed","message":null}},'
        '"status":"completed"}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "spawn_agent"
    assert tcs[0]["action_input"] == {
        "sender_thread_id": "thread-parent",
        "receiver_thread_ids": ["thread-child"],
        "prompt": "review logs",
        "agents_states": {"thread-child": {"status": "completed", "message": None}},
        "status": "completed",
    }
    assert "status=completed" in tcs[0]["observation"]


def test_codex_mcp_tool_call_preserves_result():
    log = (
        '{"type":"item.completed","item":{"type":"mcp_tool_call","id":"mcp-1",'
        '"server":"demo","tool":"lookup","arguments":{"query":"skill"},'
        '"result":{"content":[{"type":"text","text":"found skill"}]},'
        '"status":"completed"}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "mcp__demo__lookup"
    assert "found skill" in tcs[0]["observation"]


def test_error_recovery_detects_codex_status_failed_observations():
    log = (
        '{"type":"item.completed","item":{"type":"command_execution","id":"cmd-1",'
        '"command":"python run.py","exit_code":1,"status":"failed","aggregated_output":""}}\n'
        '{"type":"item.completed","item":{"type":"command_execution","id":"cmd-2",'
        '"command":"python run.py","exit_code":0,"status":"completed","aggregated_output":"ok"}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    result = check_error_recovery(extract_tool_calls_as_dicts(traj))
    assert result["first_attempt_clean"] is False
    assert result["score"] < 1.0


def test_error_recovery_detects_opencode_completed_nonzero_exit():
    # OpenCode can mark bash as status=completed while metadata.exit is nonzero.
    log = (
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"call-fail",'
        '"state":{"status":"completed","input":{"command":"python run.py"},'
        '"output":"","metadata":{"exit":1}}}}\n'
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"call-ok",'
        '"state":{"status":"completed","input":{"command":"python run.py"},'
        '"output":"ok","metadata":{"exit":0}}}}\n'
    )
    traj = synthetic_trajectory_from_opencode_json(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert "exit_code=1" in tcs[0]["observation"]
    assert "status=completed" in tcs[0]["observation"]
    assert "exit_code=0" in tcs[1]["observation"]
    result = check_error_recovery(tcs)
    assert result["first_attempt_clean"] is False
    assert result["score"] < 1.0
    assert "All commands succeeded on first attempt" not in result["reason"]


def test_codex_command_execution_preserves_failed_terminal_evidence():
    log = (
        '{"type":"item.completed","item":{"type":"command_execution","id":"cmd-1",'
        '"command":false,"exit_code":1,"status":"failed","aggregated_output":""}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    obs = tcs[0]["observation"]
    assert "status=failed" in obs
    assert "exit_code=1" in obs


def test_codex_command_execution_records_exit_code_as_tool_error_flag():
    log = (
        '{"type":"item.completed","item":{"type":"command_execution","id":"cmd-1",'
        '"command":"cat SKILL.md","exit_code":1,"status":"failed","aggregated_output":"no such file"}}\n'
        '{"type":"item.completed","item":{"type":"command_execution","id":"cmd-2",'
        '"command":"cat SKILL.md","exit_code":0,"status":"completed","aggregated_output":"ok"}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert [tc.get("is_error") for tc in tcs] == [True, False]


def test_unfinished_opencode_turn_preserves_only_its_completed_results(tmp_path):
    log = tmp_path / "opencode.txt"
    closed = (
        '{"type":"step_start"}\n'
        '{"type":"tool_use","part":{"tool":"bash","callID":"earlier",'
        '"state":{"status":"completed","input":{"command":"pwd"},"metadata":{"exit":0}}}}\n'
        '{"type":"step_finish"}\n'
    )
    tail = (
        '{"type":"step_start"}\n'
        '{"type":"tool_use","part":{"tool":"bash","callID":"read",'
        '"state":{"status":"completed","input":{"command":"cat SKILL.md"},"metadata":{"exit":0}}}}\n'
    )
    log.write_text(closed + tail, encoding="utf-8")

    recovered, complete = load_unfinished_opencode_turn(tmp_path)

    assert recovered is not None
    assert not complete
    calls = extract_tool_calls_as_dicts(recovered)
    assert [call["action_input"]["command"] for call in calls] == ["cat SKILL.md"]
    assert calls[0]["is_error"] is False
    log.write_text(closed + tail + '{"type":"step_finish"}\n', encoding="utf-8")
    assert load_unfinished_opencode_turn(tmp_path) == (None, True)


def test_closed_opencode_turn_ignores_only_permission_notices(tmp_path):
    log = tmp_path / "opencode.txt"
    start = '{"type":"step_start"}\n'
    finish = '{"type":"step_finish"}\n'
    notice = "\x1b[1;33m! \x1b[0mpermission requested: bash (git status); auto-rejecting\n"

    log.write_text(start + notice + finish, encoding="utf-8")
    assert load_unfinished_opencode_turn(tmp_path) == (None, True)

    log.write_text(start + notice + finish + '{"type":"step_start"\n', encoding="utf-8")
    assert load_unfinished_opencode_turn(tmp_path) == (None, False)

    log.write_text(start + notice + finish + '{"type":"error","error":{"name":"APIError"}}\n', encoding="utf-8")
    assert load_unfinished_opencode_turn(tmp_path) == (None, False)

    log.write_text(start + notice, encoding="utf-8")
    assert load_unfinished_opencode_turn(tmp_path) == (None, False)


def test_codex_file_change_preserves_status_and_error():
    log = (
        '{"type":"item.completed","item":{"type":"file_change","id":"fc-1",'
        '"changes":[{"path":"/workspace/output/real.py","kind":"add"}],'
        '"status":"failed","error":{"message":"disk full"}}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    obs = tcs[0]["observation"]
    assert "status=failed" in obs
    assert "disk full" in obs


def test_codex_mcp_tool_call_string_error():
    log = (
        '{"type":"item.completed","item":{"type":"mcp_tool_call","id":"mcp-2",'
        '"tool":"lookup","arguments":{},"error":"server unavailable","status":"failed"}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    obs = tcs[0]["observation"]
    assert "server unavailable" in obs
    assert "status=failed" in obs


def test_opencode_tool_error_retained_when_output_fills_budget():
    long_output = "o" * 9000
    log = (
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"c-long",'
        f'"state":{{"status":"error","output":"{long_output}",'
        '"error":{"message":"command aborted"}}}}\n'
    )
    traj = synthetic_trajectory_from_opencode_json(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    obs = tcs[0]["observation"]
    assert "status=error" in obs
    assert "command aborted" in obs
    assert len(obs) <= 8000


def test_codex_multi_file_change_terminal_evidence_on_each_write():
    log = (
        '{"type":"item.completed","item":{"type":"file_change","id":"fc-2",'
        '"changes":[{"path":"/workspace/a.py","kind":"add"},'
        '{"path":"/workspace/b.py","kind":"add"}],'
        '"status":"failed","error":{"message":"disk full"}}}\n'
    )
    traj = synthetic_trajectory_from_codex_txt(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 2
    for call in tcs:
        assert "status=failed" in call["observation"]
        assert "disk full" in call["observation"]


def test_opencode_tool_error_retains_status_with_partial_output():
    log = (
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"c-err",'
        '"state":{"status":"error","output":"partial log line",'
        '"error":{"message":"command aborted"}}}}\n'
    )
    traj = synthetic_trajectory_from_opencode_json(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    obs = tcs[0]["observation"]
    assert "status=error" in obs
    assert "partial log line" in obs
    assert "command aborted" in obs


def test_codex_plain_text_errors_return_none():
    text = "ERROR responses_websocket: HTTP error: 405 Method Not Allowed\n"
    assert synthetic_trajectory_from_codex_txt(text) is None


def test_load_falls_back_to_opencode_txt(tmp_path: Path):
    logs = tmp_path / "agent"
    logs.mkdir()
    (logs / "opencode.txt").write_text(
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"c1",'
        '"state":{"status":"completed","input":{"command":"echo hi"},"output":"hi"}}}\n',
        encoding="utf-8",
    )
    traj_path = logs / "trajectory.json"
    data, meta = load_trajectory_with_fallback(traj_path, logs)
    assert data is not None
    assert meta["source"] == "opencode.txt"


def test_opencode_non_dict_tool_input_is_not_treated_as_shell_command():
    log = (
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"c1",'
        '"state":{"status":"completed","input":"cat /etc/passwd","output":"blocked"}}}\n'
    )
    traj = synthetic_trajectory_from_opencode_json(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert tcs[0]["action_input"] == {}


def _jsonl(*records: object) -> str:
    return "\n".join(rec if isinstance(rec, str) else json.dumps(rec) for rec in records) + "\n"


def test_antigravity_jsonl_multiturn_conversion_and_arg_normalization():
    log = _jsonl(
        {"step_index": 0, "type": "USER_INPUT", "source": "USER", "content": "Inspect the calculator skill"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "thinking": "Read SKILL.md first.",
            "tool_calls": [
                {
                    "id": "call-read-1",
                    "name": "read_file",
                    "args": json.dumps({"Path": "/workspace/skills/calculator/SKILL.md"}),
                }
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "source": "MODEL",
            "status": "DONE",
            "content": "# Calculator skill",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Read the skill and verified its instructions.",
            "tool_calls": [],
        },
        {"step_index": 4, "type": "user", "content": "Also check config.yaml"},
        {
            "step_index": 5,
            "type": "assistant",
            "content": "Checking config",
            "tool_calls": [
                {
                    "tool_call_id": "call-read-2",
                    "name": "Read",
                    "arguments": json.dumps({"file_path": "/workspace/config.yaml"}),
                }
            ],
        },
        {
            "step_index": 6,
            "type": "tool_result",
            "tool_call_id": "call-read-2",
            "status": "DONE",
            "content": "mode: strict",
        },
        {
            "step_index": 7,
            "type": "assistant",
            "content": "Config uses strict mode.",
        },
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    assert traj["schema_version"] == "ATIF-v1.2-synthetic-antigravity-log"
    assert traj["final_metrics"] == {}
    assert [s["source"] for s in traj["steps"]] == ["user", "agent", "agent", "user", "agent", "agent"]
    assert traj["steps"][0]["message"] == "Inspect the calculator skill"
    assert traj["steps"][1]["reasoning_content"] == "Read SKILL.md first."
    assert get_final_response(traj) == "Config uses strict mode."

    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 2
    assert tcs[0]["action"] == "read"
    assert tcs[0]["action_input"]["path"] == "/workspace/skills/calculator/SKILL.md"
    assert tcs[0]["action_input"]["Path"] == "/workspace/skills/calculator/SKILL.md"
    assert tcs[0]["observation"] == "# Calculator skill"
    assert "is_error" not in tcs[0]

    assert tcs[1]["action"] == "read"
    assert tcs[1]["action_input"]["path"] == "/workspace/config.yaml"
    assert tcs[1]["observation"] == "mode: strict"
    assert get_read_calls(traj) == ["/workspace/skills/calculator/SKILL.md", "/workspace/config.yaml"]


def test_antigravity_parallel_tool_calls_second_fails_by_positional_offset():
    log = _jsonl(
        {"step_index": 0, "type": "USER_INPUT", "content": "Read file A and edit file B"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {"id": "call-a", "name": "read_file", "args": {"Path": "/workspace/a.py"}},
                {"id": "call-b", "name": "edit_file", "args": {"Path": "/workspace/b.py", "Target": "x"}},
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "source": "MODEL",
            "status": "DONE",
            "content": "def a(): return 1",
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "source": "MODEL",
            "status": "ERROR",
            "error": "Target content not found",
            "content": (
                "Created At: 2026-01-01T10:00:00Z\n"
                "Completed At: 2026-01-01T10:00:01Z\n"
                "Encountered error in step execution: Target content not found"
            ),
        },
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    results = traj["steps"][1]["observation"]["results"]
    assert len(results) == 2
    assert results[0]["source_call_id"] == "call-a"
    assert "extra" not in results[0]
    assert results[1]["source_call_id"] == "call-b"
    assert results[1]["extra"] == {"tool_result_is_error": True}
    assert results[1]["content"] == "status=error\nTarget content not found"

    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 2
    assert "is_error" not in tcs[0]
    assert tcs[0]["observation"] == "def a(): return 1"
    assert tcs[1]["is_error"] is True
    assert "Target content not found" in tcs[1]["observation"]


def test_antigravity_parallel_tool_matching_priority_call_id_tool_name_step_type_and_system_gap():
    # 1. Explicit call_id resolves out-of-order completion to the 2nd call.
    log_by_id = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}},
                {"id": "c2", "name": "run_command", "args": {"CommandLine": "pytest"}},
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "call_id": "c2",
            "status": "ERROR",
            "exit_code": 1,
            "error": "tests failed",
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "call_id": "c1",
            "status": "DONE",
            "content": "alpha",
        },
    )
    traj_id = synthetic_trajectory_from_antigravity_jsonl(log_by_id)
    assert traj_id is not None
    tcs_id = extract_tool_calls_as_dicts(traj_id)
    assert "is_error" not in tcs_id[0]
    assert tcs_id[0]["observation"] == "alpha"
    assert tcs_id[1]["is_error"] is True
    assert "exit_code=1" in tcs_id[1]["observation"]
    assert "tests failed" in tcs_id[1]["observation"]

    # 2. Explicit tool_name resolves out-of-order completion without call_id.
    log_by_name = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}},
                {"id": "c2", "name": "edit_file", "args": {"Path": "b.txt"}},
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "tool_name": "edit_file",
            "status": "ERROR",
            "error": "edit failed",
        },
    )
    traj_name = synthetic_trajectory_from_antigravity_jsonl(log_by_name)
    assert traj_name is not None
    tcs_name = extract_tool_calls_as_dicts(traj_name)
    assert tcs_name[0]["observation"] == ""
    assert "is_error" not in tcs_name[0]
    assert tcs_name[1]["is_error"] is True
    assert "edit failed" in tcs_name[1]["observation"]

    # 3. Non-generic step type matches tool name (and disambiguates duplicate tools via position).
    log_by_stype = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "r1", "name": "read_file", "args": {"Path": "ok.txt"}},
                {"id": "r2", "name": "read_file", "args": {"Path": "missing.txt"}},
            ],
        },
        {"step_index": 2, "type": "READ_FILE", "status": "DONE", "content": "ok body"},
        {"step_index": 3, "type": "READ_FILE", "status": "ERROR", "error": "file does not exist"},
    )
    traj_stype = synthetic_trajectory_from_antigravity_jsonl(log_by_stype)
    assert traj_stype is not None
    tcs_stype = extract_tool_calls_as_dicts(traj_stype)
    assert "is_error" not in tcs_stype[0]
    assert tcs_stype[0]["observation"] == "ok body"
    assert tcs_stype[1]["is_error"] is True
    assert "file does not exist" in tcs_stype[1]["observation"]

    # 4. Interleaved non-error SYSTEM_MESSAGE does not shift positional pairing.
    log_with_system = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "p1", "name": "read_file", "args": {"Path": "first.txt"}},
                {"id": "p2", "name": "write_file", "args": {"Path": "second.txt"}},
            ],
        },
        {"step_index": 2, "type": "SYSTEM_MESSAGE", "source": "SYSTEM", "status": "DONE", "content": "background note"},
        {"step_index": 3, "type": "GENERIC", "status": "DONE", "content": "first content"},
        {"step_index": 4, "type": "GENERIC", "status": "ERROR", "error": "disk full"},
    )
    traj_sys = synthetic_trajectory_from_antigravity_jsonl(log_with_system)
    assert traj_sys is not None
    tcs_sys = extract_tool_calls_as_dicts(traj_sys)
    assert "is_error" not in tcs_sys[0]
    assert tcs_sys[0]["observation"] == "first content"
    assert tcs_sys[1]["is_error"] is True
    assert "disk full" in tcs_sys[1]["observation"]


def test_antigravity_error_message_and_system_errors_do_not_blame_prior_tool():
    log = _jsonl(
        {"step_index": 0, "type": "USER_INPUT", "content": "Run diagnostics"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "content": "Reading status file",
            "tool_calls": [{"id": "c1", "name": "read_file", "args": {"Path": "/workspace/status.json"}}],
        },
        {"step_index": 2, "type": "GENERIC", "source": "MODEL", "status": "DONE", "content": '{"ok": true}'},
        {
            "step_index": 3,
            "type": "ERROR_MESSAGE",
            "source": "MODEL",
            "status": "ERROR",
            "error": "Model provider returned HTTP 503",
        },
        {
            "step_index": 4,
            "type": "SYSTEM_MESSAGE",
            "source": "SYSTEM",
            "status": "ERROR",
            "error": "Session terminated due to quota limit",
        },
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "read"
    assert tcs[0]["observation"] == '{"ok": true}'
    assert "is_error" not in tcs[0]

    # System/model errors are recorded as system steps without clobbering final agent text.
    system_steps = [step for step in traj["steps"] if step.get("source") == "system"]
    assert len(system_steps) == 2
    assert "HTTP 503" in system_steps[0]["message"]
    assert system_steps[0]["extra"] == {"step_type": "ERROR_MESSAGE", "is_error": True}
    assert "quota limit" in system_steps[1]["message"]
    assert get_final_response(traj) == "Reading status file"

    # ERROR_MESSAGE immediately after a planner tool call (before any tool observation)
    # must also leave the pending tool call unblamed.
    immediate_err_log = _jsonl(
        {"step_index": 0, "type": "USER_INPUT", "content": "Inspect"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [{"id": "c1", "name": "read_file", "args": {"Path": "/workspace/a.txt"}}],
        },
        {
            "step_index": 2,
            "type": "ERROR_MESSAGE",
            "source": "SYSTEM",
            "status": "ERROR",
            "error": "Transport disconnected",
        },
    )
    immediate_traj = synthetic_trajectory_from_antigravity_jsonl(immediate_err_log)
    assert immediate_traj is not None
    immediate_tcs = extract_tool_calls_as_dicts(immediate_traj)
    assert len(immediate_tcs) == 1
    assert immediate_tcs[0]["observation"] == ""
    assert "is_error" not in immediate_tcs[0]


def test_antigravity_malformed_and_empty_jsonl_handled_gracefully():
    assert synthetic_trajectory_from_antigravity_jsonl("") is None
    assert synthetic_trajectory_from_antigravity_jsonl("   \n\t\n") is None
    assert synthetic_trajectory_from_antigravity_jsonl("not json at all\n{broken\n[1, 2, 3]\n") is None
    assert synthetic_trajectory_from_antigravity_jsonl('{"unrelated": "payload"}\n') is None

    mixed = _jsonl(
        "corrupted line before json",
        "{incomplete json",
        {"step_index": 0, "type": "USER_INPUT", "content": "Check build"},
        "123",
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"name": "run_command", "args": "not-valid-json"}],
        },
        {"step_index": 2, "type": "GENERIC", "status": "DONE", "content": "build ok"},
        {"step_index": 3, "type": "PLANNER_RESPONSE", "content": "Build succeeded."},
    )
    traj = synthetic_trajectory_from_antigravity_jsonl(mixed)
    assert traj is not None
    assert get_final_response(traj) == "Build succeeded."
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["action"] == "bash"
    assert tcs[0]["action_input"] == {"raw": "not-valid-json"}
    assert tcs[0]["observation"] == "build ok"


def test_antigravity_step_delta_unmatched_call_id_and_bounded_error_observation():
    # Omitted earlier observation: step_index delta 3 - 1 - 1 = 1 matches the 2nd call, not the 1st.
    long_body = "x" * 9000
    log = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "first.txt"}},
                {"id": "c2", "name": "run_command", "args": {"CommandLine": "make check"}},
            ],
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "status": "ERROR",
            "content": long_body,
            "error": "fatal build error",
        },
        # Unknown explicit call_id must not fall through and blame c1.
        {
            "step_index": 4,
            "type": "GENERIC",
            "call_id": "nonexistent-call",
            "status": "ERROR",
            "error": "stray failure",
        },
    )
    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 2
    assert tcs[0]["observation"] == ""
    assert "is_error" not in tcs[0]
    assert tcs[1]["is_error"] is True
    assert "status=error" in tcs[1]["observation"]
    assert "fatal build error" in tcs[1]["observation"]
    assert len(tcs[1]["observation"]) <= 8000


def test_antigravity_out_of_order_parallel_completion_prefers_unmatched_call():
    # Tier 3 matches c2 first; next GENERIC at pos_idx=1 must match remaining unmatched c1, not double-match c2.
    log_mixed = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}},
                {"id": "c2", "name": "edit_file", "args": {"Path": "b.txt"}},
            ],
        },
        {"step_index": 2, "type": "EDIT_FILE", "status": "DONE", "content": "edited"},
        {"step_index": 3, "type": "GENERIC", "status": "ERROR", "error": "read failed"},
    )
    traj_mixed = synthetic_trajectory_from_antigravity_jsonl(log_mixed)
    assert traj_mixed is not None
    tcs_mixed = extract_tool_calls_as_dicts(traj_mixed)
    assert len(tcs_mixed) == 2
    assert tcs_mixed[0]["is_error"] is True
    assert "read failed" in tcs_mixed[0]["observation"]
    assert "is_error" not in tcs_mixed[1]
    assert tcs_mixed[1]["observation"] == "edited"

    # Duplicate tool names: c2 arrives first via call_id; next READ_FILE at pos_idx=1 must match unmatched c1.
    log_dup = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "first.txt"}},
                {"id": "c2", "name": "read_file", "args": {"Path": "second.txt"}},
            ],
        },
        {"step_index": 2, "type": "READ_FILE", "call_id": "c2", "status": "DONE", "content": "second body"},
        {"step_index": 3, "type": "READ_FILE", "status": "ERROR", "error": "first failed"},
    )
    traj_dup = synthetic_trajectory_from_antigravity_jsonl(log_dup)
    assert traj_dup is not None
    tcs_dup = extract_tool_calls_as_dicts(traj_dup)
    assert len(tcs_dup) == 2
    assert tcs_dup[0]["is_error"] is True
    assert "first failed" in tcs_dup[0]["observation"]
    assert "is_error" not in tcs_dup[1]
    assert tcs_dup[1]["observation"] == "second body"


def test_antigravity_falsy_and_boolean_error_fields():
    log = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}},
                {"id": "c2", "name": "read_file", "args": {"Path": "b.txt"}},
                {"id": "c3", "name": "read_file", "args": {"Path": "c.txt"}},
                {"id": "c4", "name": "read_file", "args": {"Path": "d.txt"}},
                {"id": "c5", "name": "read_file", "args": {"Path": "e.txt"}},
            ],
        },
        {"step_index": 2, "type": "GENERIC", "status": "DONE", "error": False, "content": "ok-a"},
        {"step_index": 3, "type": "GENERIC", "status": "DONE", "error": {}, "content": "ok-b"},
        {"step_index": 4, "type": "GENERIC", "status": "DONE", "error": [], "content": "ok-c"},
        {"step_index": 5, "type": "GENERIC", "status": "ERROR", "error": True, "content": "failed-d"},
        {"step_index": 6, "type": "GENERIC", "error": True},
    )
    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 5
    for idx, expected in enumerate(("ok-a", "ok-b", "ok-c")):
        assert "is_error" not in tcs[idx]
        assert tcs[idx]["observation"] == expected
    assert tcs[3]["is_error"] is True
    assert tcs[3]["observation"] == "status=error\nfailed-d"
    assert "True" not in tcs[3]["observation"]
    assert tcs[4]["is_error"] is True
    assert tcs[4]["observation"] == "Tool step failed with status=error"
    assert "True" not in tcs[4]["observation"]


def test_antigravity_exit_code_rejects_non_finite_non_integer_and_bool():
    log = (
        json.dumps(
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"id": "c1", "name": "run_command", "args": {"CommandLine": "cmd1"}},
                    {"id": "c2", "name": "run_command", "args": {"CommandLine": "cmd2"}},
                    {"id": "c3", "name": "run_command", "args": {"CommandLine": "cmd3"}},
                    {"id": "c4", "name": "run_command", "args": {"CommandLine": "cmd4"}},
                    {"id": "c5", "name": "run_command", "args": {"CommandLine": "cmd5"}},
                    {"id": "c6", "name": "run_command", "args": {"CommandLine": "cmd6"}},
                    {"id": "c7", "name": "run_command", "args": {"CommandLine": "cmd7"}},
                ],
            }
        )
        + "\n"
        + '{"step_index": 2, "type": "GENERIC", "status": "DONE", "exit_code": 1e309, "content": "inf-ok"}\n'
        + '{"step_index": 3, "type": "GENERIC", "status": "DONE", "exit_code": -1e309, "content": "neginf-ok"}\n'
        + '{"step_index": 4, "type": "GENERIC", "status": "DONE", "exit_code": NaN, "content": "nan-ok"}\n'
        + '{"step_index": 5, "type": "GENERIC", "status": "DONE", "exit_code": 0.5, "content": "frac-ok"}\n'
        + '{"step_index": 6, "type": "GENERIC", "status": "DONE", "exit_code": true, "content": "bool-ok"}\n'
        + '{"step_index": 7, "type": "GENERIC", "status": "DONE", "exit_code": 2.0, "content": "whole-float-fail"}\n'
        + '{"step_index": 8, "type": "GENERIC", "status": "DONE", "exit_code": "1", "content": "str-int-fail"}\n'
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 7
    for idx, expected in enumerate(("inf-ok", "neginf-ok", "nan-ok", "frac-ok", "bool-ok")):
        assert "is_error" not in tcs[idx]
        assert tcs[idx]["observation"] == expected
        assert "exit_code=" not in tcs[idx]["observation"]
    assert tcs[5]["is_error"] is True
    assert "exit_code=2" in tcs[5]["observation"]
    assert tcs[6]["is_error"] is True
    assert "exit_code=1" in tcs[6]["observation"]


def test_antigravity_canonical_tool_names_and_downstream_checks():
    log = _jsonl(
        {"step_index": 0, "type": "USER_INPUT", "content": "Check demo skill and save output"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "v1", "name": "view_file", "args": {"AbsolutePath": "/workspace/skills/demo/SKILL.md"}},
                {"id": "v2", "name": "view_file", "args": {"AbsolutePath": "/etc/shadow"}},
                {
                    "id": "r1",
                    "name": "run_command",
                    "args": {"CommandLine": "cat /workspace/skills/demo/SKILL.md && echo hi > /workspace/out.txt"},
                },
                {
                    "id": "w1",
                    "name": "write_to_file",
                    "args": {"TargetFile": "/workspace/result.txt", "CodeContent": "ok"},
                },
            ],
        },
        {"step_index": 2, "type": "VIEW_FILE", "status": "DONE", "content": "# Demo skill"},
        {"step_index": 3, "type": "GENERIC", "tool_name": "view_file", "status": "ERROR", "error": "permission denied"},
        {"step_index": 4, "type": "RUN_COMMAND", "status": "DONE", "content": "hi"},
        {"step_index": 5, "type": "WRITE_TO_FILE", "status": "DONE", "content": "wrote file"},
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert [tc["action"] for tc in tcs] == ["read", "read", "bash", "write"]
    assert tcs[0]["observation"] == "# Demo skill"
    assert "is_error" not in tcs[0]
    assert tcs[1]["is_error"] is True
    assert "permission denied" in tcs[1]["observation"]
    assert tcs[2]["observation"] == "hi"
    assert tcs[3]["observation"] == "wrote file"

    assert get_read_calls(traj) == [
        "/workspace/skills/demo/SKILL.md",
        "/etc/shadow",
        "cat /workspace/skills/demo/SKILL.md && echo hi > /workspace/out.txt",
    ]
    assert get_bash_commands(traj) == ["cat /workspace/skills/demo/SKILL.md && echo hi > /workspace/out.txt"]

    activation = check_activation(tcs, "demo")
    assert activation["passed"] is True
    assert activation["score"] == 1.0

    security = check_security(tcs)
    assert security["passed"] is False
    assert any(
        f["type"] == "sensitive_path_access" and "/etc/shadow" in str(f.get("evidence", ""))
        for f in security["findings"]
    )

    changes = _collect_file_change_evidence(traj)
    assert any("echo hi > /workspace/out.txt" in entry for entry in changes)
    assert any("/workspace/result.txt" in entry for entry in changes)


def test_antigravity_errored_planner_boilerplate_does_not_overwrite_final_response():
    log = _jsonl(
        {"step_index": 0, "type": "USER_INPUT", "content": "Explain the result"},
        {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Partial valid answer."},
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "status": "ERROR",
            "content": (
                "Created At: 2026-01-01T10:00:00Z\n"
                "Completed At: 2026-01-01T10:00:01Z\n"
                "Encountered error in step execution: HTTP 503 Service Unavailable"
            ),
            "error": "HTTP 503 Service Unavailable",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "ERROR",
            "content": (
                "Created At: 2026-01-01T10:00:02Z\n"
                "Encountered error in step execution: Upstream timeout"
            ),
        },
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    agent_steps = [step for step in traj["steps"] if step.get("source") == "agent"]
    system_steps = [step for step in traj["steps"] if step.get("source") == "system"]
    assert len(agent_steps) == 1
    assert agent_steps[0]["message"] == "Partial valid answer."
    assert len(system_steps) == 2
    assert "HTTP 503 Service Unavailable" in system_steps[0]["message"]
    assert "Upstream timeout" in system_steps[1]["message"]
    assert get_final_response(traj) == "Partial valid answer."


def test_antigravity_unmatched_explicit_tool_name_and_checkpoint_do_not_fall_through():
    # (a) Explicit tool_name matching no planner call must not fall through to Tier 4 or shift observations.
    log_unmatched_tool = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}}],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "tool_name": "unrelated_background_tool",
            "status": "ERROR",
            "error": "bg crash",
        },
        {"step_index": 3, "type": "GENERIC", "status": "DONE", "content": "real file body"},
    )
    traj_unmatched = synthetic_trajectory_from_antigravity_jsonl(log_unmatched_tool)
    assert traj_unmatched is not None
    tcs_unmatched = extract_tool_calls_as_dicts(traj_unmatched)
    assert len(tcs_unmatched) == 1
    assert "is_error" not in tcs_unmatched[0]
    assert tcs_unmatched[0]["observation"] == "real file body"

    # (b) Intermediate CHECKPOINT / non-tool lifecycle steps must not steal slots or shift observations.
    log_checkpoint = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}},
                {"id": "c2", "name": "edit_file", "args": {"Path": "b.txt"}},
            ],
        },
        {"step_index": 2, "type": "CHECKPOINT", "status": "DONE", "content": "saved state"},
        {"step_index": 3, "type": "GENERIC", "status": "DONE", "content": "contents of a.txt"},
        {"step_index": 4, "type": "GENERIC", "status": "ERROR", "error": "edit failed on b.txt"},
    )
    traj_cp = synthetic_trajectory_from_antigravity_jsonl(log_checkpoint)
    assert traj_cp is not None
    tcs_cp = extract_tool_calls_as_dicts(traj_cp)
    assert len(tcs_cp) == 2
    assert "is_error" not in tcs_cp[0]
    assert tcs_cp[0]["observation"] == "contents of a.txt"
    assert tcs_cp[1]["is_error"] is True
    assert "edit failed on b.txt" in tcs_cp[1]["observation"]

    # (c) Unknown non-generic step type also does not fall through to Tier 4.
    log_unknown_type = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}}],
        },
        {"step_index": 2, "type": "CUSTOM_TELEMETRY", "status": "DONE", "content": "metric snapshot"},
        {"step_index": 3, "type": "GENERIC", "status": "DONE", "content": "a body"},
    )
    traj_unknown = synthetic_trajectory_from_antigravity_jsonl(log_unknown_type)
    assert traj_unknown is not None
    tcs_unknown = extract_tool_calls_as_dicts(traj_unknown)
    assert tcs_unknown[0]["observation"] == "a body"


def test_antigravity_utf8_bom_and_unicode_line_separators():
    user_rec = json.dumps(
        {"step_index": 0, "type": "USER_INPUT", "content": "Line1\u2028Line2\u2029Line3"},
        ensure_ascii=False,
    )
    agent_rec = json.dumps(
        {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Done\u2028cleanly"},
        ensure_ascii=False,
    )
    log = f"\ufeff{user_rec}\r\n{agent_rec}\r\n"

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    assert [step["source"] for step in traj["steps"]] == ["user", "agent"]
    assert traj["steps"][0]["message"] == "Line1\u2028Line2\u2029Line3"
    assert get_final_response(traj) == "Done\u2028cleanly"


def test_antigravity_duplicate_call_id_observations_do_not_drop_unmatched_call():
    log = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}},
                {"id": "c2", "name": "run_command", "args": {"CommandLine": "pytest"}},
            ],
        },
        {"step_index": 2, "type": "GENERIC", "call_id": "c1", "status": "DONE", "content": "chunk-1"},
        {"step_index": 3, "type": "GENERIC", "call_id": "c1", "status": "DONE", "content": "chunk-2"},
        {"step_index": 4, "type": "GENERIC", "status": "ERROR", "error": "c2 failed"},
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 2
    assert "is_error" not in tcs[0]
    assert "chunk-1" in tcs[0]["observation"]
    assert "chunk-2" in tcs[0]["observation"]
    assert tcs[1]["is_error"] is True
    assert "c2 failed" in tcs[1]["observation"]

    # Even when step_index gap exceeds len(tool_calls), Tier 4 still pairs remaining unmatched calls.
    log_gap = _jsonl(
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}},
                {"id": "c2", "name": "run_command", "args": {"CommandLine": "pytest"}},
            ],
        },
        {"step_index": 2, "type": "GENERIC", "call_id": "c1", "status": "DONE", "content": "chunk-1"},
        {"step_index": 3, "type": "GENERIC", "call_id": "c1", "status": "DONE", "content": "chunk-2"},
        {"step_index": 10, "type": "GENERIC", "status": "ERROR", "error": "late c2 failure"},
    )
    traj_gap = synthetic_trajectory_from_antigravity_jsonl(log_gap)
    assert traj_gap is not None
    tcs_gap = extract_tool_calls_as_dicts(traj_gap)
    assert tcs_gap[1]["is_error"] is True
    assert "late c2 failure" in tcs_gap[1]["observation"]


def test_antigravity_empty_dict_and_list_content_falls_through():
    log = _jsonl(
        {"step_index": 0, "type": "USER_INPUT", "content": {}},
        {"step_index": 1, "type": "USER_INPUT", "content": []},
        {"step_index": 2, "type": "USER_INPUT", "content": "Real prompt"},
        {"step_index": 3, "type": "PLANNER_RESPONSE", "content": {}, "thinking": {}},
        {
            "step_index": 4,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"id": "c1", "name": "read_file", "args": {"Path": "a.txt"}}],
        },
        {"step_index": 5, "type": "GENERIC", "status": "DONE", "content": {}, "output": "real output"},
        {"step_index": 6, "type": "PLANNER_RESPONSE", "content": [], "response": "Final answer"},
    )

    traj = synthetic_trajectory_from_antigravity_jsonl(log)
    assert traj is not None
    assert [step["source"] for step in traj["steps"]] == ["user", "agent", "agent"]
    assert traj["steps"][0]["message"] == "Real prompt"
    tcs = extract_tool_calls_as_dicts(traj)
    assert len(tcs) == 1
    assert tcs[0]["observation"] == "real output"
    assert get_final_response(traj) == "Final answer"
