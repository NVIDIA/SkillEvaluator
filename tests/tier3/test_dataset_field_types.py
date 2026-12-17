# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``tier3 validate`` rejects dataset fields that scoring would silently misread."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.tier3.evals_spec import validate_skillevaluators

_LEAKED = "private-marker-value"


def _agentskills_case(**fields: Any) -> dict[str, Any]:
    return {"id": "case-1", "prompt": "Summarize notes.txt", "expected_output": "A three line summary", **fields}


def _legacy_case(**fields: Any) -> dict[str, Any]:
    return {"id": "case-1", "question": "Summarize notes.txt", "ground_truth": "A three line summary", **fields}


def _write_skill(tmp_path: Path, shape: str, **fields: Any) -> Path:
    skill = tmp_path / "summarizer"
    (skill / "evals").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: summarizer\ndescription: Summarize notes\n---\n", encoding="utf-8")
    if shape == "agentskills":
        payload: Any = {"skill_name": "summarizer", "evals": [_agentskills_case(**fields)]}
    else:
        payload = [_legacy_case(**fields)]
    (skill / "evals" / "evals.json").write_text(json.dumps(payload), encoding="utf-8")
    return skill


def _errors(skill: Path) -> list[str]:
    return [item.message for item in validate_skillevaluators(skill) if item.status == "error"]


SHAPES = pytest.mark.parametrize("shape", ["agentskills", "legacy"])


@SHAPES
@pytest.mark.parametrize(
    ("value", "type_name"),
    [(7, "int"), (["summarizer"], "list"), ({"name": "summarizer"}, "dict"), (True, "bool"), (1.5, "float")],
)
def test_validate_rejects_an_expected_skill_that_is_not_a_string_or_null(
    tmp_path: Path, shape: str, value: object, type_name: str
) -> None:
    errors = _errors(_write_skill(tmp_path, shape, expected_skill=value))

    assert len(errors) == 1
    assert errors[0].startswith(f"expected_skill must be a skill name string or null, got {type_name}")


@SHAPES
@pytest.mark.parametrize(
    ("value", "type_name"), [("false", "str"), ("true", "str"), (0, "int"), (1, "int"), (["no"], "list")]
)
def test_validate_rejects_a_should_trigger_that_is_not_a_boolean(
    tmp_path: Path, shape: str, value: object, type_name: str
) -> None:
    errors = _errors(_write_skill(tmp_path, shape, expected_skill=None, should_trigger=value))

    assert errors == [f"should_trigger must be true or false, got {type_name}."]


@SHAPES
@pytest.mark.parametrize("value", ["  ", "\t\n"])
def test_validate_rejects_a_whitespace_only_expected_skill(tmp_path: Path, shape: str, value: str) -> None:
    errors = _errors(_write_skill(tmp_path, shape, expected_skill=value))

    assert len(errors) == 1
    assert errors[0].startswith("expected_skill contains only whitespace")


@SHAPES
@pytest.mark.parametrize(
    ("value", "got"),
    [
        ("", ""),
        ("  ", ""),
        ("\t\n", ""),
        ("\u00a0", ""),
        (5, ", got int"),
        (True, ", got bool"),
        (None, ", got NoneType"),
        (["Summarize notes.txt"], ", got list"),
    ],
)
def test_validate_rejects_a_blank_prompt(tmp_path: Path, shape: str, value: object, got: str) -> None:
    field = "prompt" if shape == "agentskills" else "question"

    assert _errors(_write_skill(tmp_path, shape, **{field: value})) == [f"{field} must be a non-empty string{got}."]


@SHAPES
@pytest.mark.parametrize("field", ["assertions", "expected_behavior"])
@pytest.mark.parametrize(
    ("value", "message"),
    [
        (_LEAKED, "must be a list of strings, got str."),
        ({"step": _LEAKED}, "must be a list of strings, got dict."),
        (5, "must be a list of strings, got int."),
        ([3], "must contain only strings; found int."),
        ([["x"], 3, {"k": _LEAKED}], "must contain only strings; found dict, int, list."),
        (["", "n/a", 0, False, None, {}, []], "must contain only strings; found NoneType, bool, dict, int, list."),
    ],
)
def test_validate_rejects_behaviors_that_are_not_a_list_of_strings(
    tmp_path: Path, shape: str, field: str, value: object, message: str
) -> None:
    errors = _errors(_write_skill(tmp_path, shape, **{field: value}))

    assert errors == [f"{field} {message}"]


@SHAPES
@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"expected_skill": None},
        {"expected_skill": ""},
        {"should_trigger": False},
        {"should_trigger": True, "expected_skill": "summarizer"},
        {"should_trigger": None},
        {"expected_behavior": []},
        {"assertions": []},
        {"assertions": None, "expected_behavior": None},
        {"assertions": ["Lists the three key points"], "expected_skill": "summarizer"},
        {"expected_behavior": ["Lists the three key points", "", "n/a"]},
    ],
    ids=str,
)
def test_validate_accepts_omitted_null_empty_and_well_formed_fields(
    tmp_path: Path, shape: str, fields: dict[str, Any]
) -> None:
    assert _errors(_write_skill(tmp_path, shape, **fields)) == []


def test_validate_reports_both_behavior_fields_as_authored(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "agentskills", assertions=[0], expected_behavior=[False])

    assert _errors(skill) == [
        "assertions must contain only strings; found int.",
        "expected_behavior must contain only strings; found bool.",
        "conflicting assertions and expected_behavior; choose one authored value. The run uses expected_behavior.",
    ]


def _conflict(authored: str, runtime: str) -> str:
    return f"conflicting {authored} and {runtime}; choose one authored value. The run uses {runtime}."


def _nested(leaf: object) -> dict[str, Any]:
    """Nest ``leaf`` deeper than Python's recursion limit, which ``json.loads`` allows."""
    value: Any = leaf
    for _ in range(1500):
        value = {"a": value}
    return value


@SHAPES
@pytest.mark.parametrize(
    ("authored", "runtime", "value", "other", "conflict"),
    [
        ("prompt", "question", "Summarize notes.md", "Summarize notes.txt", True),
        ("prompt", "question", "Summarize notes.txt", "Summarize notes.txt", False),
        ("expected_output", "ground_truth", _LEAKED, "A three line summary", True),
        ("expected_output", "ground_truth", True, 1, True),
        ("expected_output", "ground_truth", {"lines": True}, {"lines": 1}, True),
        ("expected_output", "ground_truth", -0.0, 0.0, True),
        ("expected_output", "ground_truth", {"score": -0.0}, {"score": 0.0}, True),
        ("expected_output", "ground_truth", "A three line summary", "A three line summary", False),
        pytest.param("expected_output", "ground_truth", _nested("x"), _nested("x"), False, id="deep-same"),
        pytest.param("expected_output", "ground_truth", _nested(True), _nested(1), True, id="deep-true-1"),
        ("assertions", "expected_behavior", ["Lists the key points"], ["Names the file"], True),
        ("assertions", "expected_behavior", ["Lists the key points"], ["Lists the key points", "n/a"], True),
        ("assertions", "expected_behavior", ["Lists the key points"], ["Lists the key points"], False),
    ],
    ids=str,
)
def test_validate_compares_both_names_of_a_field(
    tmp_path: Path, shape: str, authored: str, runtime: str, value: object, other: object, conflict: bool
) -> None:
    errors = _errors(_write_skill(tmp_path, shape, **{authored: value, runtime: other}))

    assert errors == ([_conflict(authored, runtime)] if conflict else [])


@SHAPES
@pytest.mark.parametrize(
    ("prompt", "question"),
    [("", "Summarize notes.txt"), (5, "Summarize notes.txt"), (None, "Summarize notes.txt"), (True, 1)],
)
def test_validate_reports_a_conflict_next_to_an_invalid_prompt(
    tmp_path: Path, shape: str, prompt: object, question: object
) -> None:
    # The prompt's own field check may report these values as well.
    assert _conflict("prompt", "question") in _errors(_write_skill(tmp_path, shape, prompt=prompt, question=question))


@pytest.mark.parametrize(
    ("expected_output", "ground_truth", "conflict"),
    [
        ("{1: one, lines: 2}", "{1: one, lines: 3}", True),
        ("{1: one, lines: true}", "{1: one, lines: 1}", True),
        ("{1: one, lines: true}", "{lines: true, 1: one}", False),
        ("{1: one}", "{true: one}", True),
        ("{1: one, lines: .nan}", "{1: one, lines: .nan}", False),
        (".nan", "1.5", True),
        ("{a: 1}", "{b: 1}", True),
        ("{-0.0: one}", "{0.0: one}", True),
        ("2026-01-01T00:00:00Z", "2026-01-01T01:00:00+01:00", True),
        ("!!omap [lines: true]", "!!omap [lines: 1]", True),
        ("!!pairs [lines: true]", "!!pairs [lines: 1]", True),
        ("!!set {true}", "!!set {1}", True),
        ("!!set {notes}", "!!set {summary}", True),
        ("!!set {-0.0}", "!!set {0.0}", True),
        ("!!set {notes}", "{notes: null}", True),
        ("{a: !!set {true}}", "{a: !!set {1}}", True),
        ("!!set {notes, 1}", "!!set {1, notes}", False),
    ],
)
def test_validate_compares_yaml_mappings_with_mixed_key_types(
    tmp_path: Path, expected_output: str, ground_truth: str, conflict: bool
) -> None:
    skill = _write_skill(tmp_path, "agentskills")
    (skill / "evals" / "evals.json").unlink()
    (skill / "evals" / "evals.yaml").write_text(
        "skill_name: summarizer\nevals:\n  - id: case-1\n    prompt: Summarize notes.txt\n"
        f"    expected_output: {expected_output}\n    ground_truth: {ground_truth}\n",
        encoding="utf-8",
    )

    assert _errors(skill) == ([_conflict("expected_output", "ground_truth")] if conflict else [])


def test_validate_error_names_the_entry_and_never_echoes_the_value(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "agentskills", assertions=_LEAKED, expected_skill={"name": _LEAKED})

    findings = [item for item in validate_skillevaluators(skill) if item.status == "error"]

    assert [item.message.split()[0] for item in findings] == ["expected_skill", "assertions"]
    assert {item.path for item in findings} == {"entry case-1"}
    assert all(_LEAKED not in item.message for item in findings)


def test_tier3_validate_cli_exits_nonzero_for_a_malformed_case(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "agentskills", expected_skill=7)

    result = CliRunner().invoke(cli, ["tier3", "validate", str(skill), "--json"])

    assert result.exit_code == 1, result.output
    payload = json.loads(result.output)
    assert [(item["path"], item["status"]) for item in payload if item["status"] == "error"] == [
        ("entry case-1", "error")
    ]


@SHAPES
@pytest.mark.parametrize(
    ("fields", "warns"),
    [
        ({"extra": {"expected_skill": None}}, True),
        ({"expected_skill": None, "extra": {"expected_skill": _LEAKED}}, True),
        ({"expected_skill": "summarizer", "extra": {"expected_skill": "other"}}, True),
        ({"should_trigger": True, "extra": {"should_trigger": False}}, True),
        ({"expected_skill": "summarizer", "extra": {"expected_skill": "summarizer"}}, False),
        ({"expected_skill": "summarizer", "extra": {"expected_skill": "  SUMMARIZER  "}}, False),
        (
            {"should_trigger": True, "expected_skill": None, "extra": {"should_trigger": True, "expected_skill": ""}},
            False,
        ),
        ({"expected_skill": None, "extra": {"should_trigger": False}}, False),
        ({"expected_skill": "summarizer", "should_trigger": False, "extra": {"expected_skill": "summarizer"}}, False),
        ({"expected_skill": "summarizer", "should_trigger": False, "extra": {"should_trigger": True}}, True),
        ({"extra": {"details": {"expected_skill": None}}}, False),
        ({"expected_output": {"expected_skill": None}, "ground_truth": {"expected_skill": None}}, False),
    ],
)
def test_nested_routing_warning_compares_the_effective_route(tmp_path, shape, fields, warns):
    skill = _write_skill(tmp_path, shape, **fields)
    warnings = [r for r in validate_skillevaluators(skill) if "Nested routing" in r.message]
    assert [(r.status, r.path) for r in warnings] == ([("warning", "entry case-1")] if warns else [])
    assert all(_LEAKED not in r.message for r in warnings)


def test_nested_routing_is_advisory_and_preserves_the_default(tmp_path):
    skill = _write_skill(
        tmp_path, "agentskills", should_trigger=True, extra={"expected_skill": None, "should_trigger": False}
    )
    for flags, exit_code in [([], 0), (["--strict"], 1)]:
        result = CliRunner().invoke(cli, ["tier3", "validate", str(skill), "--json", *flags])
        assert result.exit_code == exit_code, result.output
        assert result.output.count("Nested routing") == 1
        assert "An explicit should_trigger overrides expected_skill" in result.output
        assert "Use should_trigger: false, or omit should_trigger and set expected_skill: null" in result.output


def test_strict_validation_accepts_redundant_skill_on_negative_case(tmp_path):
    skill = _write_skill(
        tmp_path,
        "agentskills",
        expected_skill="summarizer",
        should_trigger=False,
        extra={"expected_skill": "summarizer"},
    )
    result = CliRunner().invoke(cli, ["tier3", "validate", str(skill), "--json", "--strict"])
    assert result.exit_code == 0, result.output
    assert "Nested routing" not in result.output
