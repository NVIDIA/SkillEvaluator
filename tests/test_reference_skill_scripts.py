# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for bundled Tier 3 reference scripts."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from email.message import Message
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import ClassVar
from urllib.error import HTTPError

import pytest

REFERENCE_SKILLS = Path(__file__).parents[1] / "src/skillevaluator/tier3/reference_skills"
SCRIPTS = {
    "call_api": REFERENCE_SKILLS / "api-caller/scripts/call_api.py",
    "parse_openapi": REFERENCE_SKILLS / "api-caller/scripts/parse_openapi.py",
    "tasks": REFERENCE_SKILLS / "task-list/scripts/tasks.py",
}


class _SuccessfulResponse:
    """Minimal context-managed response used by request-body tests."""

    status = 200
    headers: ClassVar[Message] = Message()

    def __enter__(self):
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    @staticmethod
    def read() -> bytes:
        return b"{}"


def _run_script(name: str, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    return subprocess.run(
        [sys.executable, str(SCRIPTS[name]), *args],
        check=False,
        capture_output=True,
        text=True,
        env=process_env,
    )


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"reference_script_{name}", SCRIPTS[name])
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    scripts_dir = str(SCRIPTS[name].parent)
    sys.path.insert(0, scripts_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(scripts_dir)
    return module


def test_task_content_containing_error_label_remains_successful(tmp_path: Path) -> None:
    result = _run_script(
        "tasks",
        "add",
        "--content",
        "Investigate Error: logs",
        env={"TASK_LIST_STATE_PATH": str(tmp_path / "todo.md")},
    )

    assert result.returncode == 0
    assert result.stdout == "Added [task_1]: Investigate Error: logs\n"
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("content", "operation", "status", "checkbox"),
    [
        ("Investigate (pending) labels after merge", None, "pending", " "),
        ("Investigate (in_progress) labels after merge", None, "pending", " "),
        ("Investigate (completed) labels after merge", None, "pending", " "),
        ("Investigate (cancelled) labels after merge", None, "pending", " "),
        ("Check (completed)", "complete", "completed", "x"),
        ("Check (completed)", "cancel", "cancelled", "~"),
    ],
)
def test_task_status_words_survive_persistence(
    content: str, operation: str | None, status: str, checkbox: str, tmp_path: Path
) -> None:
    state_path = tmp_path / "todo.md"
    env = {"TASK_LIST_STATE_PATH": str(state_path)}

    added = _run_script("tasks", "add", "--content", content, env=env)
    if operation:
        updated = _run_script("tasks", operation, "--task_id", "task_1", env=env)
        assert updated.returncode == 0
        assert updated.stderr == ""
    listed = _run_script("tasks", "list", env=env)
    state, error = _load_script("tasks")._load_state(state_path)

    assert added.returncode == listed.returncode == 0
    assert added.stderr == listed.stderr == ""
    assert error is None
    assert state["tasks"]["task_1"] == {
        "id": "task_1",
        "content": content,
        "status": status,
    }
    assert content in listed.stdout
    assert f"- [{checkbox}] task_1: {content} ({status})" in state_path.read_text(encoding="utf-8")


def test_task_list_shows_cancelled_tasks(tmp_path: Path) -> None:
    env = {"TASK_LIST_STATE_PATH": str(tmp_path / "todo.md")}

    added = _run_script("tasks", "add_multiple", "--content", "Write docs; Ship; Announce", env=env)
    completed = _run_script("tasks", "complete", "--task_id", "task_2", env=env)
    cancelled = _run_script("tasks", "cancel", "--task_id", "task_3", env=env)
    listed = _run_script("tasks", "list", env=env)

    assert added.returncode == completed.returncode == cancelled.returncode == listed.returncode == 0
    assert listed.stderr == ""
    assert listed.stdout == (
        "Task List (1/3 completed)\n"
        "\nPending:\n  - [task_1] Write docs\n"
        "\nCompleted:\n  - [task_2] Ship\n"
        "\nCancelled:\n  - [task_3] Announce\n"
    )


@pytest.mark.parametrize("operation", ["list", "next"])
def test_task_list_queries_do_not_write_state(operation: str, tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "todo.md"
    absent = _run_script("tasks", operation, env={"TASK_LIST_STATE_PATH": str(missing)})

    state_path = tmp_path / "todo.md"
    original = "# Tasks\n\n## Pending\n- [ ] task_1: hello (pending)\n\nremember the milk\n"
    state_path.write_text(original, encoding="utf-8")
    before = state_path.stat().st_mtime_ns
    queried = _run_script("tasks", operation, env={"TASK_LIST_STATE_PATH": str(state_path)})

    assert absent.returncode == queried.returncode == 0
    assert absent.stderr == queried.stderr == ""
    assert not missing.exists()
    assert not missing.parent.exists()
    assert state_path.read_text(encoding="utf-8") == original
    assert state_path.stat().st_mtime_ns == before
    assert "hello" in queried.stdout


def test_task_list_with_only_cancelled_tasks_shows_them(tmp_path: Path) -> None:
    env = {"TASK_LIST_STATE_PATH": str(tmp_path / "todo.md")}

    _run_script("tasks", "add", "--content", "Write docs", env=env)
    _run_script("tasks", "cancel", "--task_id", "task_1", env=env)
    listed = _run_script("tasks", "list", env=env)

    assert listed.returncode == 0
    assert listed.stdout == "Task List (0/1 completed)\n\nCancelled:\n  - [task_1] Write docs\n"


@pytest.mark.parametrize(
    ("operation", "content", "expected"),
    [
        ("add", "Write the report\nand send it", ["Write the report and send it"]),
        ("add", "Fix\r\nlogin  flow\t", ["Fix login flow"]),
        ("add_multiple", "Draft\rreview; Ship", ["Draft review", "Ship"]),
    ],
)
def test_task_line_breaks_survive_persistence(
    operation: str, content: str, expected: list[str], tmp_path: Path
) -> None:
    state_path = tmp_path / "todo.md"
    env = {"TASK_LIST_STATE_PATH": str(state_path)}

    added = _run_script("tasks", operation, "--content", content, env=env)
    started = _run_script("tasks", "start", "--task_id", "task_1", env=env)
    state, error = _load_script("tasks")._load_state(state_path)

    assert added.returncode == started.returncode == 0
    assert added.stderr == started.stderr == ""
    assert error is None
    assert {task_id: task["content"] for task_id, task in state["tasks"].items()} == {
        f"task_{number}": text for number, text in enumerate(expected, start=1)
    }
    assert state["tasks"]["task_1"]["status"] == "in_progress"


def test_task_start_keeps_exactly_one_task_in_progress(tmp_path: Path) -> None:
    env = {"TASK_LIST_STATE_PATH": str(tmp_path / "todo.md")}

    added = _run_script("tasks", "add_multiple", "--content", "Draft; Review", env=env)
    first = _run_script("tasks", "start", "--task_id", "task_1", env=env)
    second = _run_script("tasks", "start", "--task_id", "task_2", env=env)
    listed = _run_script("tasks", "list", env=env)

    assert added.returncode == first.returncode == listed.returncode == 0
    assert second.returncode == 1
    assert second.stderr == "Error: Task 'task_1' is already in progress. Complete or cancel it first.\n"
    assert second.stdout == ""
    assert listed.stdout == (
        "Task List (0/2 completed)\n\nIn Progress:\n  - [task_1] Draft\n\nPending:\n  - [task_2] Review\n"
    )

    restarted = _run_script("tasks", "start", "--task_id", "task_1", env=env)
    completed = _run_script("tasks", "complete", "--task_id", "task_1", env=env)
    next_started = _run_script("tasks", "start", "--task_id", "task_2", env=env)
    assert restarted.returncode == completed.returncode == next_started.returncode == 0


@pytest.mark.parametrize(
    ("name", "args", "expected_error"),
    [
        ("call_api", ("--url", "https://example.invalid", "--headers", "not-json"), "Invalid input"),
        ("call_api", (), "No URL provided"),
        ("call_api", ("--url", "http://[::1/items", "--params", '{"limit": 5}'), "Invalid input: Invalid IPv6 URL"),
        ("call_api", ("--url", "http://[::1/items", "--params", '{"limit": null}'), "Invalid input: Invalid IPv6 URL"),
        ("call_api", ("--url", "http://[not-an-ip]/items", "--params", '{"limit": 5}'), "Invalid input"),
        ("parse_openapi", (), "Usage:"),
        ("tasks", ("add",), "Error: Content is required"),
        ("tasks", ("add", "--content", " \n "), "Error: Content is required"),
    ],
)
def test_handled_input_failures_write_only_to_stderr(
    name: str, args: tuple[str, ...], expected_error: str, tmp_path: Path
) -> None:
    env = {"TASK_LIST_STATE_PATH": str(tmp_path / "todo.md")} if name == "tasks" else None

    result = _run_script(name, *args, env=env)

    assert result.returncode == 1
    assert result.stdout == ""
    assert expected_error in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("body", "encoded"),
    [
        ({}, b"{}"),
        ([], b"[]"),
        (0, b"0"),
        (False, b"false"),
        ("", b'""'),
        (None, b"null"),
    ],
)
def test_call_api_preserves_explicit_falsey_json_bodies(
    body: object,
    encoded: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script("call_api")
    requests: list[object] = []

    def fake_urlopen(request: object, *, timeout: int):
        assert timeout == 30
        requests.append(request)
        return _SuccessfulResponse()

    monkeypatch.setattr(module, "urlopen", fake_urlopen)

    result = module.make_request("https://example.invalid", method="POST", data=body)

    assert result["success"] is True
    assert len(requests) == 1
    assert requests[0].data == encoded


@pytest.mark.parametrize(
    ("content_type", "raw", "expected"),
    [
        ("text/plain; charset=ISO-8859-1", "caf\u00e9".encode("latin-1"), "caf\u00e9"),
        ("application/json; charset=utf-16", '{"name": "caf\u00e9"}'.encode("utf-16"), {"name": "caf\u00e9"}),
        ("text/plain", "caf\u00e9".encode(), "caf\u00e9"),
        ("text/plain; charset=x-unknown", "caf\u00e9".encode(), "caf\u00e9"),
        ("application/json; charset=us-ascii", '{"name": "caf\u00e9"}'.encode(), {"name": "caf\u00e9"}),
        ("application/json; charset=ISO-8859-1", '{"name": "caf\u00e9"}'.encode(), {"name": "caf\u00e9"}),
        ("text/plain; charset=undefined", "caf\u00e9".encode(), "caf\u00e9"),
        ("application/json; charset=utf-7", b'{"expr": "1+1-0"}', {"expr": "1+1-0"}),
        ("application/json", b"\xef\xbb\xbf" + '{"name": "caf\u00e9"}'.encode(), {"name": "caf\u00e9"}),
        ("text/plain", "caf\u00e9".encode("utf-8-sig"), "caf\u00e9"),
    ],
    ids=[
        "latin-1",
        "utf-16-json",
        "no-charset",
        "unknown-charset",
        "utf-8-labelled-us-ascii",
        "utf-8-labelled-latin-1",
        "utf-8-labelled-undefined",
        "ascii-labelled-utf-7",
        "utf-8-bom-json",
        "utf-8-bom-text",
    ],
)
@pytest.mark.parametrize("status", [200, 404])
def test_call_api_decodes_bodies_with_their_declared_charset(
    content_type: str, raw: bytes, expected: object, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script("call_api")
    headers = Message()
    headers["Content-Type"] = content_type

    def fake_urlopen(request: object, *, timeout: int):
        if status != 200:
            raise HTTPError(request.full_url, status, "Not Found", headers, BytesIO(raw))
        response = _SuccessfulResponse()
        response.headers = headers
        response.read = lambda: raw
        return response

    monkeypatch.setattr(module, "urlopen", fake_urlopen)

    result = module.make_request("https://example.invalid")

    assert result["success"] is (status == 200)
    assert result["status_code"] == status
    assert result["data"] == expected


@pytest.mark.parametrize(("name", "fetch"), [("call_api", "fetch_openapi_spec"), ("parse_openapi", "fetch_spec")])
def test_openapi_specs_with_a_utf8_byte_order_mark_are_fetched(
    name: str, fetch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script(name)
    spec = {"openapi": "3.0.3", "info": {"title": "Caf\u00e9"}, "paths": {}}

    def fake_urlopen(request: object, *, timeout: int):
        response = _SuccessfulResponse()
        response.url = request.full_url
        response.read = lambda: b"\xef\xbb\xbf" + json.dumps(spec, ensure_ascii=False).encode("utf-8")
        return response

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(module, "urlopen", fake_urlopen, raising=False)

    assert getattr(module, fetch)("https://example.invalid/openapi.json") == (
        spec,
        "https://example.invalid/openapi.json",
    )


def test_call_api_omits_body_only_when_data_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script("call_api")
    requests: list[object] = []

    def fake_urlopen(request: object, *, timeout: int):
        requests.append(request)
        return _SuccessfulResponse()

    monkeypatch.setattr(module, "urlopen", fake_urlopen)

    result = module.make_request("https://example.invalid")

    assert result["success"] is True
    assert len(requests) == 1
    assert requests[0].data is None


@pytest.mark.parametrize(
    ("headers", "content_type"),
    [
        (None, "application/json"),
        ({"Authorization": "Bearer TOKEN"}, "application/json"),
        ({"Content-Type": "application/merge-patch+json"}, "application/merge-patch+json"),
        ({"content-type": "application/vnd.api+json"}, "application/vnd.api+json"),
    ],
    ids=["default", "other-headers", "custom", "lowercase-name"],
)
def test_call_api_keeps_caller_content_type_for_json_bodies(
    headers: dict[str, str] | None,
    content_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script("call_api")
    requests: list[object] = []

    def fake_urlopen(request: object, *, timeout: int):
        requests.append(request)
        return _SuccessfulResponse()

    monkeypatch.setattr(module, "urlopen", fake_urlopen)

    result = module.make_request("https://example.invalid", method="PATCH", data={"name": "test"}, headers=headers)

    assert result["success"] is True
    assert len(requests) == 1
    assert requests[0].get_header("Content-type") == content_type
    assert requests[0].data == b'{"name": "test"}'


@pytest.mark.parametrize(
    ("params", "query"),
    [
        ({"q": "red blue", "limit": 2}, "q=red+blue&limit=2"),
        ({"active": True, "archived": False}, "active=true&archived=false"),
        ({"tags": ["a", "b"], "ids": [1, 2]}, "tags=a&tags=b&ids=1&ids=2"),
        ({"cursor": None, "empty": [], "flags": [None, True]}, "flags=true"),
        ({"empty": []}, ""),
    ],
    ids=["scalars", "booleans", "lists", "nulls-dropped", "nothing-to-encode"],
)
@pytest.mark.parametrize(
    ("existing_query", "fragment"),
    [("", ""), ("page=1", ""), ("", "#top"), ("page=1", "#top"), ("", "#a?b")],
    ids=[
        "bare-url",
        "url-with-query",
        "url-with-fragment",
        "url-with-query-and-fragment",
        "url-with-question-mark-in-fragment",
    ],
)
def test_call_api_encodes_json_query_values(
    params: dict[str, object],
    query: str,
    existing_query: str,
    fragment: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script("call_api")
    spec = {"servers": [{"url": "https://example.invalid/v1"}]}
    requests: list[object] = []

    def fake_urlopen(request: object, *, timeout: int):
        requests.append(request)
        return _SuccessfulResponse()

    base = "https://example.invalid/v1/items"
    url = base + (f"?{existing_query}" if existing_query else "") + fragment
    full_query = "&".join(part for part in (existing_query, query) if part)

    monkeypatch.setattr(module, "urlopen", fake_urlopen)
    monkeypatch.setattr(sys, "argv", ["call_api.py", "--url", url, "--params", json.dumps(params)])

    with pytest.raises(SystemExit, match="0"):
        module.main()

    assert module.build_url_from_spec(spec, "/items", params) == base + (f"?{query}" if query else "")
    assert len(requests) == 1
    assert requests[0].full_url == base + (f"?{full_query}" if full_query else "") + fragment
    assert requests[0].selector == "/v1/items" + (f"?{full_query}" if full_query else "")
