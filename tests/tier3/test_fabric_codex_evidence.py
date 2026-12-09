# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from skillevaluator.tier3 import plugin_trace_artifacts as artifacts

TOKEN = "b" * 32
WRAPPER = "skillevaluator.tier3.harbor.fabric_native_agents:NativeFabricCodex"


def _call(call_id):
    return {"tool_call_id": call_id, "function_name": "lookup", "arguments": {"x": 1}}


def _event(call_id, server, **kwargs):
    return {
        "type": "mcpToolCall",
        "id": call_id,
        "server": server,
        "tool": "lookup",
        "arguments": {"x": 1},
        "status": "completed",
        "result": {"content": [{"type": "text", "text": "OK"}]},
        **kwargs,
    }


def _logs(root, events):
    logs = root / "agent"
    logs.mkdir()
    (root / "config.json").write_text(json.dumps({"agent": {"import_path": WRAPPER}}))
    spec = {"config": {"harness": {"adapter_id": "nvidia.fabric.codex"}}}
    (logs / f"fabric-run-{TOKEN}.json").write_text(json.dumps(spec))
    output = {"harness": "codex", "adapter": "sdk", "mode": "codex_sdk_runtime", "events": events}
    (logs / f"fabric-result-{TOKEN}.json").write_text(json.dumps({"output": output}))
    return logs


def test_server_attribution_requires_unique_matching_id_tool_and_arguments(tmp_path):
    ids = ["one", "two", "sdkdup", "atifdup", "atifdup", "differentargs", "differenttool", "unfinished", "missing"]
    events = [
        _event("one", "first"),
        _event("two", "second", result={"isError": True}),
        _event("sdkdup", "first"),
        _event("sdkdup", "second"),
        _event("atifdup", "first"),
        _event("differentargs", "first", arguments={"x": 2}),
        _event("differenttool", "first", tool="other"),
        _event("unfinished", "first", status="inProgress", result=None),
        _event("missing", "other", result=None),
        _event("unused", "first"),
    ]
    logs = _logs(tmp_path, events)
    trajectory = {"steps": [{"tool_calls": [_call(key) for key in ids]}]}
    assert artifacts._fabric_codex_mcp_calls(logs, trajectory) == (
        {"one": "first", "two": "second", "missing": "other"},
        {"one": "completed", "two": "failed", "missing": "unknown"},
    )


@pytest.mark.parametrize("case", ["current", "other-spec", "orphan", "linked", "ambiguous", "failed"])
def test_only_matching_fabric_result_can_mark_a_missing_observation(tmp_path, monkeypatch, case):
    logs = _logs(tmp_path, [_event("key", "myserver", status="failed", result=None)])
    spec, result = logs / f"fabric-run-{TOKEN}.json", logs / f"fabric-result-{TOKEN}.json"
    if case == "current":
        (tmp_path / "config.json").write_text(json.dumps({"agent": {"name": "codex"}}))
    elif case == "other-spec":
        spec.write_text(json.dumps({"config": {"harness": {"adapter_id": "nvidia.fabric.claude"}}}))
    elif case == "orphan":
        spec.rename(logs / f"fabric-run-{'a' * 32}.json")
    elif case == "linked":
        target = tmp_path / "outside.json"
        result.rename(target)
        result.symlink_to(target)
    elif case == "ambiguous":
        (logs / f"fabric-result-{'a' * 32}.json").write_bytes(result.read_bytes())
    trajectory = {"steps": [{"tool_calls": [_call("key")]}]}
    monkeypatch.setattr(artifacts, "_plugin_signal_trajectory", lambda _root: trajectory)
    observed = artifacts.TrialTraceArtifacts().trace(tmp_path)
    assert observed.call_servers == ({"key": "myserver"} if case == "failed" else {})
    if case == "failed":
        result = observed.trajectory["steps"][0]["observation"]["results"][0]
        assert result["source_call_id"] == "key" and result["extra"]["harness_status"] == "error"
    assert "observation" not in trajectory["steps"][0]
