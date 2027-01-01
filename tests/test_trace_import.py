# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Production trace export import and human review regression tests."""

import json
from time import perf_counter

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.tier3.dataset_utils import load_dataset_entries_with_format
from skillevaluator.tier3.harbor.adapter import _entry_file_refs, _resolve_entry_file_ref
from skillevaluator.tier3.trace_import import (
    _pii_patterns,
    accept_traces,
    build_candidates,
    import_traces,
    parse_export,
    redact,
)


@pytest.fixture
def workspace(tmp_path):
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: sample\ndescription: Example\n---\nInstructions\n")
    return skill, tmp_path / "export.jsonl", tmp_path / "review"


def session(**kwargs):
    return {"session_id": "session-one", "prompt": "Analyze the input", **kwargs}


def write_export(path, sessions):
    path.write_text("\n".join(json.dumps(s) for s in sessions))


def reviewed(workspace, decision="accept", **kwargs):
    skill, export, review = workspace
    write_export(export, [session(**kwargs)])
    doc = import_traces(skill, export, review)
    doc["candidates"][0]["review"].update(decision=decision, expected_output="Independent expectation")
    save_review(review, doc)
    return doc


def save_review(review, doc):
    (review / "candidates.json").write_text(json.dumps(doc))


def test_parse_jsonl_and_wrapper():
    records = [session(), session(session_id="two")]
    assert [s for _, s in parse_export("\n".join(map(json.dumps, records)).encode())] == records
    assert [
        s
        for _, s in parse_export(
            json.dumps({"format": "skillevaluator.trace-export", "version": 1, "sessions": records}).encode()
        )
    ] == records
    bom_jsonl = b"\xef\xbb\xbf" + (json.dumps(records[0]) + "\n").encode()
    assert [s for _, s in parse_export(bom_jsonl)] == [records[0]]
    versioned_session = {"session_id": "v", "prompt": "Do it", "version": "2.1.0"}
    assert [s for _, s in parse_export((json.dumps(versioned_session) + "\n").encode())] == [versioned_session]
    unicode_separators = {
        "session_id": "unicode",
        "prompt": "first\u2028second\u2029third\u0085fourth",
    }
    assert [s for _, s in parse_export((json.dumps(unicode_separators, ensure_ascii=False) + "\n").encode())] == [
        unicode_separators
    ]


@pytest.mark.parametrize(
    ("fmt", "version"), [("other", 1), ("skillevaluator.trace-export", 2), ("skillevaluator.trace-export", True)]
)
def test_invalid_contract(fmt, version):
    with pytest.raises(ValueError, match="version 1"):
        parse_export(json.dumps({"format": fmt, "version": version, "sessions": []}).encode())


def test_classifications_and_warnings():
    records = [
        session(extra="ignored", files=[{"path": "../escape", "content": "x"}]),
        session(session_id="duplicate", prompt=" Analyze   the input "),
        {"prompt": "Missing identity"},
        session(session_id="missing", prompt=""),
        session(outcome="invalid"),
        session(skill="different"),
        4,
    ]
    raw = ("\n".join(map(json.dumps, records)) + "\ninvalid json").encode()
    doc, fixtures = build_candidates(raw, "export.jsonl", "sample")
    assert len(doc["candidates"]) == 1
    assert not fixtures
    assert [s["reason"] for s in doc["skipped"]] == [
        "duplicate",
        "incomplete",
        "incomplete",
        "unsupported",
        "other skill",
        "unsupported",
        "unsupported",
    ]
    assert doc["skipped"][0]["duplicate_of"] == doc["candidates"][0]["id"]
    assert doc["skipped"][-1]["record"] == 8
    assert "unsupported field: extra" in doc["candidates"][0]["warnings"]
    assert any("incomplete" in w for w in doc["candidates"][0]["warnings"])


def test_skill_filter_accepts_directory_name(tmp_path):
    skill = tmp_path / "pdf-tools-v2"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: pdf-tools\ndescription: Example\n---\nInstructions\n")
    doc, _ = build_candidates(
        json.dumps(session(skill="pdf-tools-v2")).encode(),
        "export",
        "pdf-tools",
        skill_path=skill,
        skill_directory_name=skill.name,
    )
    assert len(doc["candidates"]) == 1


def test_redaction_every_written_file(workspace):
    skill, export, review = workspace
    sensitive = "sk-abcdefghijklmno person@real-domain.com /home/privateperson/input"
    write_export(
        export,
        [
            session(
                prompt=sensitive,
                final_output=sensitive,
                source=sensitive,
                files=[{"path": "input.txt", "content": sensitive}],
                trajectory={
                    "steps": [{"tool_calls": [{"function_name": "shell", "arguments": {"command": sensitive}}]}]
                },
            )
        ],
    )
    doc = import_traces(skill, export, review)
    for path in review.rglob("*"):
        if path.is_file():
            content = path.read_text()
            for raw in ("sk-abcdefghijklmno", "person@real-domain.com", "privateperson"):
                assert raw not in content
    counts = doc["candidates"][0]["redactions"]
    assert counts["secrets"] >= 4
    assert counts["pii"] >= 8
    assert "/home/<user>/" in doc["candidates"][0]["prompt"]
    assert redact(doc)[0] == doc


@pytest.mark.parametrize(
    "path", ["/absolute", "../escape", "nested/../../escape", "C:\\Users\\someone\\file", "ok\x00bad"]
)
def test_bad_fixture_paths(path):
    doc, fixtures = build_candidates(
        json.dumps(session(files=[{"path": path, "content": "text"}])).encode(), "export", "sample"
    )
    assert not fixtures
    assert "incomplete" in doc["candidates"][0]["warnings"][0]


def test_reconstruct_log_and_unknown_agent():
    log = json.dumps(
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Finished"},
                    {"type": "tool_use", "id": "call", "name": "Read", "input": {"file_path": "SKILL.md"}},
                ]
            },
        }
    )
    doc, _ = build_candidates(json.dumps(session(agent="claude-code", agent_log=log)).encode(), "export", "sample")
    c = doc["candidates"][0]
    assert c["observed"]["trajectory_source"] == "claude-code log"
    assert c["observed"]["final_output"] == "Finished"
    assert c["review"]["suggested_assertions"]
    assert not c["review"]["assertions"]
    doc, _ = build_candidates(json.dumps(session(agent="unrecognized", agent_log="raw")).encode(), "export", "sample")
    assert "unsupported agent log format" in doc["candidates"][0]["warnings"]
    assert doc["candidates"][0]["observed"]["tool_calls"] == []


@pytest.mark.parametrize(
    ("server", "label"),
    [("docs", "mcp__docs__lookup"), ("project__docs", "mcp__project__docs__lookup")],
)
def test_codex_mcp_candidates_use_qualified_tool_labels(server, label):
    event = {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "id": "mcp-1",
            "server": server,
            "tool": "lookup",
            "arguments": {"query": "requirements"},
            "result": {"content": [{"type": "text", "text": "recorded result"}]},
            "status": "completed",
        },
    }
    doc, _ = build_candidates(
        json.dumps(session(agent="codex", agent_log=json.dumps(event))).encode(), "export", "sample"
    )

    observed = doc["candidates"][0]["observed"]
    assert observed["trajectory_source"] == "codex log"
    assert observed["tool_calls"] == [f'{label}: {{"query": "requirements"}}']


@pytest.mark.parametrize("server_length", [234, 235, 243, 1024])
def test_codex_mcp_candidate_output_keeps_tools_visible_with_long_servers(workspace, server_length):
    skill, export, review = workspace
    server = "project__" + "x" * (server_length - len("project__"))
    tools = ["lookup", "summarize"]
    events = [
        {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "id": f"mcp-{index}",
                "server": server,
                "tool": tool,
                "arguments": {"query": "requirements"},
                "result": {"content": [{"type": "text", "text": "recorded result"}]},
                "status": "completed",
            },
        }
        for index, tool in enumerate(tools)
    ]
    write_export(export, [session(agent="codex", agent_log="\n".join(map(json.dumps, events)))])

    result = CliRunner().invoke(cli, ["tier3", "import-traces", str(skill), str(export), "-o", str(review)])

    assert result.exit_code == 0, result.output
    observed = json.loads((review / "candidates.json").read_text())["candidates"][0]["observed"]
    assert observed["trajectory_source"] == "codex log"
    summaries = observed["tool_calls"]
    assert len(summaries) == len(set(summaries)) == 2
    for tool, summary in zip(tools, summaries, strict=True):
        assert len(summary) <= 250
        assert summary.startswith("mcp__")
        assert summary.split(": ", 1)[0].endswith(f"__{tool}")


def test_prompt_recovered_from_trajectory():
    doc, _ = build_candidates(
        json.dumps(
            {
                "session_id": "recovered",
                "trajectory": {
                    "steps": [
                        {"source": "user", "message": "Original request"},
                        {"source": "agent", "message": "Response"},
                    ]
                },
            }
        ).encode(),
        "export",
        "sample",
    )
    assert doc["candidates"][0]["prompt"] == "Original request"


def test_output_refusal_force_and_dry_run(workspace):
    skill, export, review = workspace
    write_export(export, [session()])
    with pytest.raises(ValueError, match="outside"):
        import_traces(skill, export, skill / "review")
    import_traces(skill, export, review, dry_run=True)
    assert not review.exists()
    import_traces(skill, export, review)
    with pytest.raises(ValueError, match="already exists"):
        import_traces(skill, export, review)
    import_traces(skill, export, review, force=True)


@pytest.mark.parametrize("decision", ["pending", "reject"])
def test_pending_and_reject(workspace, decision):
    reviewed(workspace, decision)
    result = accept_traces(workspace[0], workspace[2])
    assert len(result["skipped"]) == 1
    assert not (workspace[0] / "evals").exists()


@pytest.mark.parametrize("decision", ["accept", "not-a-decision"])
def test_invalid_review(workspace, decision):
    doc = reviewed(workspace, decision)
    doc["candidates"][0]["review"]["expected_output"] = ""
    save_review(workspace[2], doc)
    with pytest.raises(ValueError, match=doc["candidates"][0]["id"]):
        accept_traces(workspace[0], workspace[2])
    assert not (workspace[0] / "evals").exists()


@pytest.mark.parametrize("outcome", ["failure", "unknown"])
def test_refuse_observed_failure(workspace, outcome):
    reviewed(workspace, "accept_observed", outcome=outcome, final_output="Observed response")
    with pytest.raises(ValueError, match="independent expectation"):
        accept_traces(workspace[0], workspace[2])


def test_allow_observed_success(workspace):
    reviewed(workspace, "accept_observed", outcome="success", final_output="Observed response")
    result = accept_traces(workspace[0], workspace[2])
    assert result["added"]
    entry = json.loads((workspace[0] / "evals/evals.json").read_text())["evals"][0]
    assert entry["expected_output"] == "Observed response"
    assert entry["files"] == []


@pytest.mark.parametrize("field", ["expected_output", "assertions"])
def test_reviewer_pasted_secret(workspace, field):
    doc = reviewed(workspace)
    value = "sk-abcdefghijklmno"
    doc["candidates"][0]["review"][field] = [value] if field == "assertions" else value
    save_review(workspace[2], doc)
    with pytest.raises(ValueError, match="redaction required"):
        accept_traces(workspace[0], workspace[2])
    assert not (workspace[0] / "evals").exists()


@pytest.mark.parametrize("surface", ["prompt", "fixture", "expected_output"])
def test_reviewer_pasted_pii(workspace, surface):
    skill, _, review = workspace
    doc = reviewed(workspace, files=[{"path": "input.txt", "content": "Safe fixture"}])
    candidate = doc["candidates"][0]
    pasted = "Contact person@real-domain.com at /home/privateperson/input"
    if surface == "prompt":
        candidate["prompt"] = pasted
    elif surface == "fixture":
        (review / candidate["files"][0]).write_text(pasted)
    else:
        candidate["review"]["expected_output"] = pasted
    save_review(review, doc)
    with pytest.raises(ValueError, match=candidate["id"]):
        accept_traces(skill, review)
    assert not (skill / "evals").exists()


def test_errors_abort_all_candidates_before_copying(workspace):
    skill, export, review = workspace
    write_export(
        export,
        [
            session(files=[{"path": "input.txt", "content": "Safe fixture"}]),
            session(session_id="second", prompt="Another request"),
        ],
    )
    doc = import_traces(skill, export, review)
    first, second = doc["candidates"]
    first["review"].update(decision="accept", expected_output="Independent expectation")
    second["review"]["decision"] = "accept"
    save_review(review, doc)
    with pytest.raises(ValueError, match=second["id"]):
        accept_traces(skill, review)
    assert not (skill / "evals").exists()


def test_invalid_fixture_content_dropped():
    doc, fixtures = build_candidates(
        json.dumps(session(files=[{"path": "input.txt", "content": 123}])).encode(), "export", "sample"
    )
    assert not fixtures
    assert "incomplete" in doc["candidates"][0]["warnings"][0]


def test_append_fixtures_validation_adapter_and_idempotency(workspace):
    skill, _, review = workspace
    reviewed(workspace, files=[{"path": "nested/input.txt", "content": "Replay\r\nfixture\r\n"}])
    (skill / "evals").mkdir()
    target = skill / "evals/evals.json"
    original = {"id": "original", "prompt": "Original", "expected_output": "Expected"}
    target.write_text(json.dumps({"skill_name": "sample", "evals": [original]}))
    assert accept_traces(skill, review, dry_run=True)["added"]
    assert not (skill / "evals/files").exists()
    result = accept_traces(skill, review)
    assert result["added"]
    assert all(c.status != "error" for c in result["validation"])
    assert (skill / "evals/trace-files").is_dir()
    assert not (skill / "evals/files").exists()
    entries, fmt = load_dataset_entries_with_format(target)
    assert fmt == "agentskills"
    assert json.loads(target.read_text())["evals"][0] == original
    entry = entries[1]
    assert entry["trace_source"]["session_id"] == "session-one"
    refs = _entry_file_refs(entry)
    assert refs == [f"trace-files/{entry['id']}/nested/input.txt"]
    source, staged_path = _resolve_entry_file_ref(
        refs[0], skill_path=skill, evals_dir=skill / "evals", input_files_dir=skill / "evals/files"
    )
    assert staged_path.as_posix() == refs[0]
    assert source.read_bytes() == b"Replay\r\nfixture\r\n"
    assert accept_traces(skill, review)["already present"] == [entry["id"]]
    assert len(json.loads(target.read_text())["evals"]) == 2
    entries[1]["trace_source"]["session_id"] = "different"
    target.write_text(json.dumps({"skill_name": "sample", "evals": entries}))
    with pytest.raises(ValueError, match="collision"):
        accept_traces(skill, review)


@pytest.mark.parametrize("invalid", ["blank prompt", "invalid existing case", "unparsable existing case"])
def test_accept_writes_nothing_when_validation_fails(workspace, invalid):
    skill, _, review = workspace
    doc = reviewed(workspace, files=[{"path": "input.txt", "content": "Safe fixture"}])
    target = skill / "evals/evals.json"
    if invalid == "blank prompt":
        doc["candidates"][0]["prompt"] = " "
        save_review(review, doc)
    else:
        target.parent.mkdir()
        case = {"assertions": "x"} if invalid == "invalid existing case" else {"expected_script": 5}
        target.write_text(json.dumps({"skill_name": "sample", "evals": [{"id": "a", "prompt": "Q", **case}]}))
    before = target.read_bytes() if target.exists() else None
    for args in ([], [], ["--dry-run"]):  # an identical retry fails the same way
        result = CliRunner().invoke(cli, ["tier3", "accept-traces", str(skill), str(review), *args])
        assert result.exit_code == 1, result.output
        assert "no files were written" in result.output
        if invalid == "unparsable existing case":  # the parse error names the user's file, not the staging copy
            assert f"path={str(target)!r}, status='error', message='Cannot parse dataset" in result.output
    assert not (skill / "evals/trace-files").exists()
    assert (target.read_bytes() if target.exists() else None) == before


def test_accept_retry_reports_an_accepted_case_that_fails_validation(workspace):
    skill, _, review = workspace
    doc = reviewed(workspace)
    (skill / "scripts").mkdir()
    (skill / "scripts/check_manifest.py").write_text("")
    doc["candidates"][0]["review"]["assertions"] = ["The agent ran check_manifest.py"]
    save_review(review, doc)
    accept = ["tier3", "accept-traces", str(skill), str(review)]
    result = CliRunner().invoke(cli, accept)
    assert result.exit_code == 0, result.output
    assert "ran check_manifest.py" in result.output  # validated against the skill's scripts/, not the staging folder
    target = skill / "evals/evals.json"
    dataset = json.loads(target.read_text())
    dataset["evals"][0]["prompt"] = " "
    target.write_text(json.dumps(dataset))
    result = CliRunner().invoke(cli, accept)
    assert result.exit_code == 1, result.output
    assert "already present: 1" in result.output
    assert "prompt must be a non-empty string." in result.output
    doc["candidates"][0]["review"]["decision"] = "reject"
    save_review(review, doc)
    assert CliRunner().invoke(cli, accept).exit_code == 0  # a run that only skips stays quiet


def test_accept_traces_reads_a_dataset_that_starts_with_a_utf8_bom(workspace):
    skill, _, review = workspace
    reviewed(workspace)
    (skill / "evals").mkdir()
    target = skill / "evals/evals.json"
    original = {"id": "original", "prompt": "Original", "expected_output": "Expected"}
    dataset = {"skill_name": "sample", "evals": [original]}
    target.write_bytes(b"\xef\xbb\xbf" + json.dumps(dataset).encode("utf-8"))

    assert accept_traces(skill, review)["added"]
    assert json.loads(target.read_text(encoding="utf-8"))["evals"][0] == original


@pytest.mark.parametrize("extension", ["json", "yaml"])
def test_legacy_dataset_refused(workspace, extension):
    skill, _, review = workspace
    reviewed(workspace)
    (skill / "evals").mkdir()
    (skill / "evals" / f"evals.{extension}").write_text("[]")
    with pytest.raises(ValueError, match=r"agentskills|extension"):
        accept_traces(skill, review)


def test_cli_smoke(workspace):
    skill, export, review = workspace
    write_export(export, [session()])
    runner = CliRunner()
    result = runner.invoke(cli, ["tier3", "import-traces", str(skill), str(export), "-o", str(review)])
    assert result.exit_code == 0, result.output
    assert "candidate: 1" in result.output
    assert "accept-traces" in result.output
    result = runner.invoke(cli, ["tier3", "accept-traces", str(skill), str(review), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "would add: 0" in result.output


def test_empty_export_and_bad_review_contract(workspace):
    skill, export, review = workspace
    export.write_text("")
    assert import_traces(skill, export, review)["candidates"] == []
    save_review(review, {"format": "wrong", "version": 1})
    with pytest.raises(ValueError, match="trace-candidates"):
        accept_traces(skill, review)


def test_accepting_into_native_harbor_requires_explicit_flag(workspace):
    skill, _, review = workspace
    reviewed(workspace)
    (skill / "evals/harbor/task-a").mkdir(parents=True)
    with pytest.raises(ValueError, match="allow-native-harbor"):
        accept_traces(skill, review)
    assert accept_traces(skill, review, allow_native_harbor=True)["added"]


def test_accept_traces_preserves_directory_named_dataset_skill(workspace, tmp_path):
    _, _, review = workspace
    skill = tmp_path / "pdf-tools"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: pdf\ndescription: Example\n---\nInstructions\n")
    write_export(workspace[1], [session()])
    doc = import_traces(skill, workspace[1], review)
    doc["candidates"][0]["review"].update(decision="accept", expected_output="Independent expectation")
    save_review(review, doc)
    (skill / "evals").mkdir()
    target = skill / "evals/evals.json"
    target.write_text(json.dumps({"skill_name": "pdf-tools", "evals": []}))

    accept_traces(skill, review)

    entry = json.loads(target.read_text())["evals"][0]
    assert entry["expected_skill"] == "pdf-tools"


def test_trace_fingerprints_use_redacted_prompt_and_fixtures():
    records = [
        session(
            prompt="Summarize /Users/alice/q3/report.csv", files=[{"path": "report.txt", "content": "alice@corp.io"}]
        ),
        session(
            session_id="other",
            prompt="Summarize /Users/bob/q3/report.csv",
            files=[{"path": "report.txt", "content": "bob@corp.io"}],
        ),
    ]
    doc, _ = build_candidates(("\n".join(json.dumps(item) for item in records)).encode(), "export", "sample")
    assert len(doc["candidates"]) == 1
    assert doc["skipped"][0]["reason"] == "duplicate"


def _trace_record(name, ids=("a", "b"), refs=("a", "b")):
    calls = [{"tool_call_id": key, "function_name": "lookup", "arguments": {"q": i}} for i, key in enumerate(ids)]
    results = [{"source_call_id": key, "content": f"value-{i}"} for i, key in enumerate(refs)]
    step = {"source": "agent", "tool_calls": calls, "observation": {"results": results}}
    final = {"source": "agent", "message": "14"}
    return session(session_id=name, outcome="success", trajectory={"steps": [step, final]})


def test_duplicate_trace_keeps_intermediate_binding_change_on_return(workspace):
    skill, export, review = workspace
    records = [
        _trace_record("initial"),
        _trace_record("swapped", refs=("b", "a")),
        _trace_record("restored", ids=("b", "a"), refs=("b", "a")),
    ]
    records[-1]["trajectory"]["steps"][-1]["tool_calls"] = None
    write_export(export, records)
    doc = import_traces(skill, export, review)
    assert doc == json.loads((review / "candidates.json").read_text())
    assert len(doc["candidates"]) == 1
    assert [row["duplicate_of"] for row in doc["skipped"]] == [doc["candidates"][0]["id"]] * 2
    same = dict.fromkeys(("outcome", "final_output", "tool_calls", "result_bindings", "result_payloads"), "same")
    assert [row["comparison"] for row in doc["skipped"]] == [dict(same, result_bindings="different"), same]
    assert "value-0" not in json.dumps(doc)


def test_deep_duplicate_result_leaves_only_payload_unknown(workspace):
    skill, export, review = workspace
    other = _trace_record("deep")
    nested = "private-result"
    for _ in range(600):
        nested = [nested]
    other["trajectory"]["steps"][0]["observation"]["results"][0]["content"] = nested
    write_export(export, [_trace_record("first"), other, _trace_record("last")])
    doc = import_traces(skill, export, review)
    assert len(doc["candidates"]) == 1
    deep, last = [row["comparison"] for row in doc["skipped"]]
    assert set(last.values()) == {"same"}
    assert deep == dict(last, result_payloads="unknown")
    assert "private-result" not in json.dumps(doc)


def test_duplicate_result_redaction_reused_only_within_import(monkeypatch):
    from skillevaluator.tier3 import trace_import

    records = [_trace_record(str(i)) for i in range(6)]
    for i, record in enumerate(records):
        result = record["trajectory"]["steps"][0]["observation"]["results"][0]
        pairs = [("a@corp.io", 1), ("b@corp.io", 2)]
        result["content"] = dict(pairs if i % 2 == 0 else reversed(pairs))
    raw = "\n".join(map(json.dumps, records)).encode()
    calls = 0

    def counted(value, **kwargs):
        nonlocal calls
        if isinstance(value, list) and "a@corp.io" in json.dumps(value):
            calls += 1
        return redact(value, **kwargs)

    monkeypatch.setattr(trace_import, "redact", counted)
    for run in (1, 2):
        doc, _ = build_candidates(raw, "export", "sample")
        assert [s["comparison"]["result_payloads"] for s in doc["skipped"]] == ["different", "same"] * 2 + ["different"]
        assert calls == 2 * run


def test_duplicate_trace_compares_full_redacted_calls_and_results(workspace):
    skill, export, review = workspace
    first, other, changed = (_trace_record(name) for name in ("first", "other", "changed"))
    for record in (first, other, changed):
        args = record["trajectory"]["steps"][0]["tool_calls"][0]["arguments"]
        args.update(long="a" * 300, password=record["session_id"], suffix="x")
    step = changed["trajectory"]["steps"][0]
    step["tool_calls"][0]["arguments"]["suffix"] = "private-argument"
    step["observation"]["results"][0]["content"] = "private-result"
    changed.update(outcome="failure", final_output="private-output")
    write_export(export, [first, other, changed])
    result = CliRunner().invoke(
        cli, ["tier3", "import-traces", str(skill), str(export), "-o", str(review), "--dry-run"]
    )
    assert result.exit_code == 0
    assert not review.exists()
    assert "private-" not in result.output
    comparable, different = [
        json.loads(line)["comparison"] for line in result.output.splitlines() if line.startswith("{")
    ]
    assert set(comparable.values()) == {"same"}
    assert different == {
        "outcome": "different",
        "final_output": "different",
        "tool_calls": "different",
        "result_bindings": "same",
        "result_payloads": "different",
    }


@pytest.mark.parametrize(
    "other",
    [
        session(session_id="no-trajectory"),
        _trace_record("duplicate-id", ids=("a", "a")),
        _trace_record("dangling", refs=("a", "missing")),
        _trace_record("incomplete", refs=("a",)),
        _trace_record("invalid", refs=("a", [])),
        session(session_id="bad", trajectory={"steps": [None]}),
    ],
)
def test_duplicate_trace_abstains_on_missing_or_ambiguous_bindings(other):
    raw = "\n".join(map(json.dumps, [_trace_record("first"), other])).encode()
    doc, _ = build_candidates(raw, "export.jsonl", "sample")
    comparison = doc["skipped"][0]["comparison"]
    assert comparison["result_bindings"] == "unknown"
    if "outcome" not in other:
        assert set(comparison.values()) == {"unknown"}


def test_duplicate_trace_distinguishes_batches_and_missing_payloads():
    initial, split, missing = (_trace_record(name) for name in ("first", "split", "missing"))
    steps = split["trajectory"]["steps"]
    batch = steps.pop(0)
    for i in (0, 1):
        steps.insert(
            i,
            {
                "source": "agent",
                "tool_calls": [batch["tool_calls"][i]],
                "observation": {"results": [batch["observation"]["results"][i]]},
            },
        )
    del missing["trajectory"]["steps"][0]["observation"]["results"][1]["content"]
    raw = "\n".join(map(json.dumps, [initial, split, missing])).encode()
    doc, _ = build_candidates(raw, "export.jsonl", "sample")
    changed, partial = [row["comparison"] for row in doc["skipped"]]
    assert changed["tool_calls"] == changed["result_bindings"] == "different"
    assert partial["result_bindings"] == "same"
    assert partial["result_payloads"] == "unknown"


def test_surrogate_records_are_skipped_before_artifacts_are_written(workspace):
    skill, export, review = workspace
    write_export(
        export,
        [
            session(files=[{"path": "good.txt", "content": "good"}]),
            session(session_id="broken", prompt="broken \ud83d", files=[{"path": "bad.txt", "content": "bad"}]),
        ],
    )

    doc = import_traces(skill, export, review)

    assert len(doc["candidates"]) == 1
    assert doc["skipped"][0]["reason"] == "unsupported"
    assert (review / "fixtures" / doc["candidates"][0]["id"] / "good.txt").read_bytes() == b"good"
    assert json.loads((review / "candidates.json").read_bytes())["candidates"]


def test_pii_categories_and_stability():
    original = (
        "email: real@domain.io /Users/someone/file C:\\Users\\someone\\file /home/root/file 212-345-6789 123-45-6789"
    )
    clean, counts = redact(original)
    assert counts["pii"] == 6
    assert "someone" not in clean and "/home/root/" not in clean
    assert redact(clean)[0] == clean
    assert redact("user@example.com /Users/{id}/")[0] == "user@example.com /Users/{id}/"
    assert redact("git clone git@github.com:acme/repo.git")[0] == "git clone git@github.com:acme/repo.git"
    service_account = "--member=serviceAccount:ci@my-project.iam.gserviceaccount.com"
    assert redact(f"{service_account} jane@company.com")[0] == f"{service_account} [redacted-pii]"
    trailer = "Co-Authored-By: Claude <noreply@anthropic.com>"
    assert redact(f"{trailer} jane@company.com")[0] == f"{trailer} [redacted-pii]"
    placeholders = "/Users/<name>/file C:\\Users\\%USERNAME%\\file `C:\\Users\\%USERNAME%`"
    assert redact(f"{placeholders} /Users/jane/file")[0] == f"{placeholders} /Users/<user>/file"
    joined = "/Users/<first>+doe/file C:\\Users\\%USERNAME%+doe\\file C:\\Users\\%USERNAME%`doe\\file"
    assert redact(joined)[0] == "/Users/<user>/file C:\\Users\\<user>\\file C:\\Users\\<user>\\file"
    quoted = "``C:\\Users\\%USERNAME%`doe\\file`` 'C:\\Users\\%USERNAME%''doe\\file' /Users/<first>\\.doe/file"
    assert redact(quoted)[0] == "``C:\\Users\\<user>\\file`` 'C:\\Users\\<user>\\file' /Users/<user>/file"


def test_bare_home_paths_are_redacted_idempotently():
    clean, counts = redact("cwd /home/jdoe and /Users/jdoe")
    assert clean == "cwd /home/<user> and /Users/<user>"
    assert counts["pii"] == 2
    assert redact(clean)[0] == clean


def test_numeric_phone_patterns_do_not_change_literals_or_csv_rows():
    text = "1.000000e+01 2.500000e+00 delta +15.25 pts, +1700 (100% increase), U+2014 (8212 decimal), U+2028/2029 at 2026-11-07T10:00:00+0000\nid,score\n1,+12.5\n2,-3.0"
    clean, counts = redact(text)
    assert clean == text
    assert counts["pii"] == 0
    assert redact("fax +683 4002 (100% free)")[0] == "fax [redacted-pii] (100% free)"
    assert redact("Tel.: +49 30/1234567, +49 (0)30/12345678")[0] == "Tel.: [redacted-pii], [redacted-pii]"
    assert redact("Mobile: +33 (0)6 12 34 56 78")[0] == "Mobile: [redacted-pii] 56 78"
    assert redact("Tel.: +4930/1234567, +4930 - 1234567")[0] == "Tel.: +4930/1234567, +4930 - 1234567"


def test_redaction_disambiguates_fixture_keys_after_pii_replacement():
    doc, fixtures = build_candidates(
        json.dumps(
            session(
                files=[
                    {"path": "exports/alice@corp.com.csv", "content": "alice rows"},
                    {"path": "exports/bob@corp.com.csv", "content": "bob rows"},
                ]
            )
        ).encode(),
        "export",
        "sample",
    )
    candidate = doc["candidates"][0]
    assert len(fixtures) == 2
    assert len(candidate["files"]) == 2
    assert set(fixtures.values()) == {"alice rows", "bob rows"}


def test_structured_tool_and_provenance_secrets():
    raw = json.dumps(
        session(
            source={"password": "opaque-value"},
            trajectory={
                "steps": [
                    {"tool_calls": [{"function_name": "request", "arguments": {"password": "another-opaque-value"}}]}
                ]
            },
        )
    ).encode()
    doc, _ = build_candidates(raw, "export", "sample")
    assert "opaque-value" not in json.dumps(doc)
    assert doc["candidates"][0]["redactions"]["secrets"] >= 2


def test_large_text_redaction_is_fast():
    chunk = "Observed tool output with ordinary words and whitespace. "
    text = (
        chunk * (2 * 1024 * 1024 // len(chunk)) + " sk-abcdefghijklmno person@real-domain.com /home/privateperson/input"
    )
    start = perf_counter()
    clean, counts = redact(text)
    elapsed = perf_counter() - start
    assert elapsed < 30, f"Redacting 2 MiB took {elapsed:.2f}s"
    assert "sk-abcdefghijklmno" not in clean
    assert "person@real-domain.com" not in clean
    assert "privateperson" not in clean
    assert counts == {"secrets": 1, "pii": 2}


def test_pii_patterns_are_cached():
    assert _pii_patterns() is _pii_patterns()
    assert all(hasattr(pattern, "sub") for _, pattern, *_ in _pii_patterns())


def test_marker_counts_ignore_existing_markers():
    assert redact("<redacted> sk-abcdefghijklmno")[1]["secrets"] == 1
    assert redact({"password": "opaque", "message": "<redacted>"}, structured=True)[1]["secrets"] == 1


def test_missing_replay_inputs_redacted_deduplicated_and_capped(workspace):
    skill, _, _ = workspace
    paths = [
        "input.txt",
        "/workspace/input/input.txt",
        "/workspace/skills/sample/SKILL.md",
        "/home/alice/.claude/skills/sample/references/guide.md",
        "/workspace/skills/other/SKILL.md",
        "SKILL.md",
        "scripts/run.py",
        "references/guide.md",
        str(skill / "SKILL.md"),
        "missing.csv",
        "missing.csv",
        "/home/privateperson/report.csv",
    ]
    paths += [f"missing-{i}.csv" for i in range(30)]
    calls = [{"function_name": "Read", "arguments": {"file_path": path}} for path in paths]
    doc, _ = build_candidates(
        json.dumps(
            session(files=[{"path": "input.txt", "content": "fixture"}], trajectory={"steps": [{"tool_calls": calls}]})
        ).encode(),
        "export",
        "sample",
        skill_path=skill,
    )
    warnings = doc["candidates"][0]["warnings"]
    assert len(warnings) == 20
    assert warnings.count("missing replay input: missing.csv") == 1
    assert "missing replay input: /workspace/input/input.txt" in warnings
    assert "missing replay input: /workspace/skills/other/SKILL.md" in warnings
    assert "missing replay input: /home/<user>/report.csv" in warnings
    assert "privateperson" not in json.dumps(doc)
    assert "missing replay input: /workspace/skills/sample/SKILL.md" not in warnings
    assert "missing replay input: /home/<user>/.claude/skills/sample/references/guide.md" not in warnings
    assert "missing replay input: SKILL.md" not in warnings
    assert "missing replay input: scripts/run.py" not in warnings
    assert "missing replay input: references/guide.md" not in warnings


@pytest.mark.parametrize("tool", ["read", "read_file", "open", "open_file"])
def test_read_and_open_tools_report_missing_inputs(tool):
    doc, _ = build_candidates(
        json.dumps(
            session(
                trajectory={"steps": [{"tool_calls": [{"function_name": tool, "arguments": {"path": "missing.txt"}}]}]}
            )
        ).encode(),
        "export",
        "sample",
    )
    assert "missing replay input: missing.txt" in doc["candidates"][0]["warnings"]


def antigravity_record(step_index, kind, **fields):
    """One ``transcript.jsonl`` row in the Antigravity CLI 1.0.16 layout."""
    source = {"USER_INPUT": "USER_EXPLICIT", "CONVERSATION_HISTORY": "SYSTEM", "SYSTEM_MESSAGE": "SYSTEM"}.get(
        kind, "MODEL"
    )
    return {"step_index": step_index, "source": source, "type": kind, "status": "DONE", **fields}


def antigravity_request(text):
    return (
        f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nThe current local time is: 2026-07-05T11:14:21+02:00.\n</ADDITIONAL_METADATA>"
    )


def antigravity_call(name, **args):
    """A tool call as the CLI writes it: no id, and each argument value JSON-encoded."""
    return {"name": name, "args": {key: json.dumps(value) for key, value in args.items()}}


def antigravity_log(*records):
    return "".join(json.dumps(r) + "\n" for r in records)


def antigravity_candidate(log, **fields):
    doc, _ = build_candidates(
        json.dumps(session(prompt="", agent="antigravity", agent_log=log, **fields)).encode(), "export", "sample"
    )
    return doc["candidates"][0]


def test_antigravity_agent_log_end_to_end_redaction_and_cli(workspace):
    skill, export, review = workspace
    leaked = "sk-abcdefghijklmno"
    sensitive = f"{leaked} person@real-domain.com /home/privateperson/report.csv"
    log = antigravity_log(
        antigravity_record(0, "USER_INPUT", content=antigravity_request(f"Summarize {sensitive}")),
        antigravity_record(1, "CONVERSATION_HISTORY"),
        antigravity_record(
            2,
            "PLANNER_RESPONSE",
            tool_calls=[
                antigravity_call("view_file", AbsolutePath="SKILL.md"),
                antigravity_call("view_file", AbsolutePath="/home/privateperson/report.csv"),
                antigravity_call("run_command", CommandLine=f"curl -H 'X-Api-Key: {leaked}' example.test"),
            ],
        ),
        antigravity_record(3, "RUN_COMMAND", content=f"Output:\n{sensitive}"),
        antigravity_record(4, "PLANNER_RESPONSE", content=f"Summary for {sensitive}"),
    )
    write_export(
        export,
        [
            {
                "session_id": "antigravity-session-1",
                "skill": "sample",
                "agent": "antigravity",
                "outcome": "success",
                "agent_log": log,
                "files": [{"path": "input.txt", "content": f"Payload {sensitive}"}],
            }
        ],
    )

    result = CliRunner().invoke(cli, ["tier3", "import-traces", str(skill), str(export), "-o", str(review)])
    assert result.exit_code == 0, result.output
    assert "candidate: 1" in result.output

    for written in review.rglob("*"):
        if written.is_file():
            content = written.read_text(encoding="utf-8")
            for raw in ("sk-abcdefghijklmno", "person@real-domain.com", "privateperson"):
                assert raw not in content

    doc = json.loads((review / "candidates.json").read_text(encoding="utf-8"))
    candidate = doc["candidates"][0]
    assert candidate["observed"]["trajectory_source"] == "antigravity log"
    assert candidate["prompt"].startswith("Summarize ")
    assert "/home/<user>/report.csv" in candidate["prompt"]
    assert "USER_REQUEST" not in candidate["prompt"]
    assert "ADDITIONAL_METADATA" not in candidate["prompt"]
    assert candidate["observed"]["final_output"].startswith("Summary for ")
    tool_calls = candidate["observed"]["tool_calls"]
    assert tool_calls[0].startswith('read: {"path": "SKILL.md"')
    assert tool_calls[1].startswith('read: {"path": "/home/<user>/report.csv"')
    assert tool_calls[2].startswith('bash: {"command": "curl -H ')
    assert any("SKILL.md" in item for item in candidate["review"]["suggested_assertions"])
    assert "missing replay input: /home/<user>/report.csv" in candidate["warnings"]
    assert not any(w.startswith("missing replay input: SKILL.md") for w in candidate["warnings"])
    assert candidate["redactions"]["secrets"] >= 4
    assert candidate["redactions"]["pii"] >= 6
    assert redact(doc)[0] == doc

    candidate["review"].update(decision="accept", expected_output="Redacted summary verified")
    save_review(review, doc)
    accepted = accept_traces(skill, review)
    assert accepted["added"] == [candidate["id"]]


@pytest.mark.parametrize("supplied", [True, False])
def test_antigravity_encoded_read_path_matches_the_supplied_input(supplied):
    log = antigravity_log(
        antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise the inventory")),
        antigravity_record(
            1, "PLANNER_RESPONSE", tool_calls=[antigravity_call("view_file", AbsolutePath="inputs/inventory.csv")]
        ),
        antigravity_record(2, "PLANNER_RESPONSE", content="Two items."),
    )
    files = [{"path": "inputs/inventory.csv", "content": "item,count\n"}] if supplied else []

    candidate = antigravity_candidate(log, files=files)

    missing = [w for w in candidate["warnings"] if w.startswith("missing replay input")]
    assert missing == ([] if supplied else ["missing replay input: inputs/inventory.csv"])
    assert candidate["observed"]["tool_calls"] == [
        'read: {"path": "inputs/inventory.csv", "AbsolutePath": "inputs/inventory.csv"}'
    ]


@pytest.mark.parametrize(
    ("log", "trajectory_source"),
    [
        (
            antigravity_log(
                antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise the CSV")),
                antigravity_record(1, "PLANNER_RESPONSE", content="The CSV has 2 rows."),
            ),
            "antigravity log",
        ),
        ("not valid jsonl\n", None),
        (
            antigravity_log(
                antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise the CSV")),
                antigravity_record(1, "CONVERSATION_HISTORY"),
            ),
            None,
        ),
        (
            antigravity_log(antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise the CSV")))
            + '{"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "tool_calls": [{"name": "run_c\n',
            None,
        ),
        (
            antigravity_log(
                {"type": "user", "message": {"content": [{"type": "tool_result", "content": "secret output"}]}},
                {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash"}]}},
            ),
            None,
        ),
        (
            antigravity_log(
                antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise the CSV")),
                antigravity_record(1, "PLANNER_RESPONSE", status="ERROR", tool_calls=[antigravity_call("run_command")]),
                antigravity_record(2, "ERROR_MESSAGE", content="HTTP 503"),
            ),
            None,
        ),
        (
            antigravity_log(
                antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise the CSV")),
                antigravity_record(1, "PLANNER_RESPONSE", thinking="Read the CSV first."),
            ),
            None,
        ),
    ],
    ids=[
        "transcript",
        "not-json",
        "no-planner-record",
        "cut-off-planner-record",
        "claude-code-log",
        "errored-planner-record-only",
        "no-text-planner-record-only",
    ],
)
def test_antigravity_log_needs_a_planner_record(log, trajectory_source):
    doc, _ = build_candidates(json.dumps(session(agent="antigravity", agent_log=log)).encode(), "export", "sample")
    candidate = doc["candidates"][0]

    assert candidate["observed"]["trajectory_source"] == trajectory_source
    assert candidate["prompt"] == "Analyze the input"
    if trajectory_source is None:
        assert candidate["warnings"] == ["unsupported agent log format"]
        assert candidate["observed"]["tool_calls"] == []
        assert candidate["observed"]["final_output"] == ""
        doc, _ = build_candidates(json.dumps(session(prompt="", agent="antigravity", agent_log=log)).encode(), "x", "y")
        assert (doc["candidates"], [s["reason"] for s in doc["skipped"]]) == ([], ["incomplete"])
    else:
        assert candidate["warnings"] == []
        assert candidate["observed"]["final_output"] == "The CSV has 2 rows."


def test_antigravity_resumed_conversation_warns_that_turns_may_not_match():
    log = antigravity_log(
        antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise data.csv")),
        antigravity_record(1, "CONVERSATION_HISTORY"),
        antigravity_record(2, "PLANNER_RESPONSE", tool_calls=[antigravity_call("view_file", AbsolutePath="data.csv")]),
        antigravity_record(3, "PLANNER_RESPONSE", content="data.csv has 2 rows."),
        antigravity_record(4, "USER_INPUT", content=antigravity_request("Now delete tmp/")),
        antigravity_record(
            5, "SYSTEM_MESSAGE", content="<SYSTEM_MESSAGE>\nBackground tasks stopped.\n</SYSTEM_MESSAGE>"
        ),
        antigravity_record(
            6, "PLANNER_RESPONSE", tool_calls=[antigravity_call("run_command", CommandLine="rm -r tmp")]
        ),
        antigravity_record(7, "PLANNER_RESPONSE", content="Removed tmp/."),
    )

    candidate = antigravity_candidate(log, files=[{"path": "data.csv", "content": "a\n1\n2\n"}])

    assert candidate["prompt"] == "Summarise data.csv"
    assert candidate["observed"]["final_output"] == "Removed tmp/."
    assert [c.split(":")[0] for c in candidate["observed"]["tool_calls"]] == ["read", "bash"]
    assert candidate["warnings"] == [
        "multi-turn agent log (2 user turns): prompt and final_output may come from different turns"
    ]


def test_antigravity_single_turn_and_supplied_trajectory_do_not_warn_about_turns():
    single = antigravity_log(
        antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise data.csv")),
        antigravity_record(1, "PLANNER_RESPONSE", content="data.csv has 2 rows."),
    )
    two_turn_trajectory = {
        "steps": [
            {"source": "user", "message": "first"},
            {"source": "agent", "message": "one"},
            {"source": "user", "message": "second"},
            {"source": "agent", "message": "two"},
        ]
    }

    assert antigravity_candidate(single)["warnings"] == []
    doc, _ = build_candidates(json.dumps(session(trajectory=two_turn_trajectory)).encode(), "export", "sample")
    assert doc["candidates"][0]["warnings"] == []


def test_antigravity_write_summary_keeps_the_target_path():
    body = "\n".join(["line of file content"] * 30)
    log = antigravity_log(
        antigravity_record(0, "USER_INPUT", content=antigravity_request("Write the Q3 report")),
        antigravity_record(
            1,
            "PLANNER_RESPONSE",
            tool_calls=[
                antigravity_call("write_to_file", CodeContent=body, TargetFile="reports/q3.md"),
                antigravity_call("replace_file_content", ReplacementContent=body, TargetFile="reports/q2.md"),
            ],
        ),
    )

    tool_calls = antigravity_candidate(log)["observed"]["tool_calls"]

    assert all(len(summary) == 250 for summary in tool_calls)
    assert tool_calls[0].startswith('write: {"path": "reports/q3.md", "CodeContent": "line of file content')
    assert tool_calls[1].startswith('edit: {"path": "reports/q2.md", "ReplacementContent": ')


def test_antigravity_structured_content_keeps_text_parts_only():
    log = antigravity_log(
        antigravity_record(
            0,
            "USER_INPUT",
            content=[
                {"type": "text", "text": "Describe this chart for person@real-domain.com"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJDRA=="}},
            ],
        ),
        antigravity_record(
            1,
            "PLANNER_RESPONSE",
            content=[
                {"type": "text", "text": "A bar chart."},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "cat sk-abcdefghijklmno"}},
            ],
        ),
    )

    candidate = antigravity_candidate(log)

    assert candidate["prompt"] == "Describe this chart for [redacted-pii]\n[image]"
    assert candidate["observed"]["final_output"] == "A bar chart."
    serialized = json.dumps(candidate)
    for raw in ("QUJDRA==", "base64", "tool_use", "sk-abcdefghijklmno", "person@real-domain.com"):
        assert raw not in serialized


def test_antigravity_errored_planner_keeps_the_observed_answer_for_accept_observed(workspace):
    skill, export, review = workspace
    log = "\ufeff" + antigravity_log(
        antigravity_record(0, "USER_INPUT", content=antigravity_request("Summarise data.csv")),
        antigravity_record(1, "PLANNER_RESPONSE", content="data.csv has 2 rows."),
        antigravity_record(
            2,
            "PLANNER_RESPONSE",
            status="ERROR",
            thinking="Count the rows again.",
            content="Created At: 2026-07-05T11:14:22+02:00\nEncountered error in step execution: HTTP 503",
            tool_calls=[antigravity_call("run_command", CommandLine="wc -l data.csv")],
        ),
        antigravity_record(3, "ERROR_MESSAGE", content="HTTP 503"),
    )
    write_export(
        export,
        [{"session_id": "antigravity-errored", "agent": "antigravity", "outcome": "success", "agent_log": log}],
    )

    result = CliRunner().invoke(cli, ["tier3", "import-traces", str(skill), str(export), "-o", str(review)])
    assert result.exit_code == 0, result.output
    doc = json.loads((review / "candidates.json").read_text(encoding="utf-8"))
    candidate = doc["candidates"][0]
    assert candidate["prompt"] == "Summarise data.csv"
    assert candidate["observed"]["final_output"] == "data.csv has 2 rows."
    assert candidate["observed"]["tool_calls"] == [
        'bash: {"command": "wc -l data.csv", "CommandLine": "wc -l data.csv"}'
    ]
    assert candidate["warnings"] == []

    candidate["review"]["decision"] = "accept_observed"
    save_review(review, doc)
    assert accept_traces(skill, review)["added"] == [candidate["id"]]
    dataset = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))
    assert dataset["evals"][0]["prompt"] == "Summarise data.csv"
    assert dataset["evals"][0]["expected_output"] == "data.csv has 2 rows."
