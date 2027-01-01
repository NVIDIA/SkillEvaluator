# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for check_error_recovery unrecovered-failure scoring (issue #149).

An observed command failure that is never followed by a successful similar
command must NOT be scored as first-attempt clean.
"""

from __future__ import annotations

import pytest
import yaml
from tests.tier3.test_security_finding_evidence import _grows_linearly, _masking_seconds

from skillevaluator.tier3.eval_core.atif_helpers import extract_tool_calls_as_dicts
from skillevaluator.tier3.eval_core.checks import check_error_recovery, score_skill_execution
from skillevaluator.tier3.harbor.report import _collect_fail_reasons
from skillevaluator.tier3.harbor.templates import eval as eval_template


@pytest.fixture(params=[check_error_recovery, eval_template.check_error_recovery], ids=["host", "harbor-verifier"])
def checker(request):
    def check(*args, **kwargs):
        result = request.param(*args, **kwargs)
        peer = eval_template.check_error_recovery if request.param is check_error_recovery else check_error_recovery
        assert result == peer(*args, **kwargs)
        return result

    return check


def _call(cmd: str, observation: str) -> dict:
    return {"action": "bash", "action_input": {"command": cmd}, "observation": observation}


def _codex_output(exit_code: int, output: str = "") -> str:
    return (
        "Chunk ID: a1b2c3\n"
        "Wall time: 0.125 seconds\n"
        f"Process exited with code {exit_code}\n"
        f"Original token count: {len(output.split())}\n"
        f"Output:\n{output}"
    )


@pytest.mark.parametrize(
    "diagnostic,missing,kind",
    [
        ("bash: jq: command not found", "jq", "executable"),
        ("bash: line 1: jq: command not found", "jq", "executable"),
        ("sh: 1: jq: not found", "jq", "executable"),
        ("/bin/sh: jq: not found", "jq", "executable"),
        ("zsh: command not found: jq", "jq", "executable"),
        ("env: 'jq': No such file or directory", "jq", "executable"),
        ('exec: "jq": executable file not found in $PATH', "jq", "executable"),
        ("ModuleNotFoundError: No module named 'Some_Package.sub'", "Some_Package", "python_module"),
        ("ImportError: No module named Some_Package", "Some_Package", "python_module"),
    ],
)
@pytest.mark.parametrize("source", ["declared", "skill_text", "script", "agent"])
@pytest.mark.parametrize("recovered", [True, False])
def test_dependency_attribution(checker, diagnostic, missing, kind, source, recovered):
    context = {"apt": ["JQ=1.0"], "pip": ["some-package[extra]>=1"]} if source == "declared" else {}
    if source == "skill_text":
        context["skill_text"] = f"Run {missing} to finish"
    calls = [_call("python scripts/task.py", diagnostic)]
    if recovered:
        calls.append(_call("python scripts/task.py", "exit code 0"))
    result = checker(
        calls, expected_script="scripts/task.py" if source == "script" else None, dependency_context=context
    )
    failure = result["failures"][0]
    assert failure["missing"] == missing
    assert failure["missing_kind"] == kind
    assert failure["recovered"] is recovered
    if source == "agent":
        assert failure["fault_kind"] == "agent_tool_choice"
        assert result["agent_faults"] == 1
        assert result["score"] == (0.9 if recovered else 0.0)
    else:
        assert failure["fault"] == "environment"
        assert failure["fault_kind"] == (
            "declared_dependency_unavailable" if source == "declared" else "undeclared_dependency"
        )
        assert result["environment_faults"] == 1
        assert result["skill_faults"] == result["agent_faults"] == 0
        assert result["score"] == 1.0
        assert result["passed"] is (True if recovered else None)
        assert (result.get("status") == "environment_invalid") is not recovered
        assert "evals/environment/Dockerfile" in failure["guidance"]


def test_skill_path_and_non_skill_file(checker):
    context = {"skill_dirs": ["/workspace/skills/demo"]}
    for path, fault in [("/workspace/skills/demo/scripts/run.py", "skill"), ("/input/missing.csv", "agent")]:
        result = checker(
            [_call("python run.py", f"FileNotFoundError: [Errno 2] No such file or directory: '{path}'")],
            dependency_context=context,
        )
        assert result["failures"][0]["fault"] == fault
        assert result["failures"][0]["fault_kind"] == ("missing_skill_file" if fault == "skill" else "command_error")
        assert result["score"] == 0.0


def test_environment_does_not_hide_real_failure(checker):
    result = checker(
        [_call("jq", "bash: jq: command not found"), _call("python task.py", "ValueError: invalid input")],
        dependency_context={"apt": ["jq"]},
    )
    assert result["status"] == "environment_invalid"
    assert result["score"] == 0.0
    assert result["agent_faults"] == 1


@pytest.mark.parametrize(
    "diagnostic",
    [
        "scripts/extract.sh: line 3: pdftotext: command not found",
        "/root/.claude/skills/demo/scripts/extract.sh: 3: pdftotext: not found",
    ],
)
def test_skill_script_missing_executable_is_environment_failure(checker, diagnostic):
    result = checker(
        [_call("bash scripts/extract.sh", diagnostic)],
        expected_script="scripts/extract.sh",
        dependency_context={"skill_text": "Use pdftotext", "skill_dirs": ["/workspace/skills/demo"]},
    )
    assert result["environment_faults"] == 1
    assert result["failures"][0]["missing"] == "pdftotext"


def test_subprocess_file_not_found_is_missing_executable_but_open_is_not(checker):
    context = {"skill_text": "Use pdftotext", "skill_dirs": ["/workspace/skills/demo"]}
    result = checker(
        [
            _call(
                "python scripts/extract.py",
                'Traceback: File ".../subprocess.py", line 1950, in _execute_child\n'
                "FileNotFoundError: [Errno 2] No such file or directory: 'pdftotext'",
            )
        ],
        expected_script="scripts/extract.py",
        dependency_context=context,
    )
    assert result["failures"][0]["missing"] == "pdftotext"
    assert result["failures"][0]["missing_kind"] == "executable"
    open_result = checker([_call("python scripts/extract.py", "FileNotFoundError: 'input.json'")])
    assert open_result["failures"][0]["fault_kind"] == "command_error"


def test_skill_path_as_tool_argument_does_not_mean_skill_uses_tool(checker):
    result = checker(
        [_call("tree /workspace/skills/demo/", "bash: line 1: tree: command not found")],
        dependency_context={"skill_dirs": ["/workspace/skills/demo"], "skill_text": "Run scripts/run.py"},
    )
    assert result["failures"][0]["fault_kind"] == "agent_tool_choice"


def test_skill_modules_and_package_aliases_are_classified(checker):
    module = checker(
        [
            _call(
                "python /workspace/skills/demo/scripts/run.py", "ModuleNotFoundError: No module named 'scripts.helpers'"
            )
        ],
        expected_script="scripts/run.py",
        dependency_context={"skill_modules": ["scripts", "helpers"]},
    )
    assert module["failures"][0]["fault_kind"] == "missing_skill_file"
    alias = checker(
        [_call("python scripts/run.py", "ModuleNotFoundError: No module named 'yaml'")],
        dependency_context={"pip": ["PyYAML>=6"]},
    )
    assert alias["failures"][0]["fault_kind"] == "declared_dependency_unavailable"
    imported = checker(
        [_call("python scripts/run.py", "ModuleNotFoundError: No module named 'rasterio'")],
        dependency_context={"script_imports": ["rasterio"]},
    )
    assert "Install the package that provides rasterio" in imported["failures"][0]["guidance"]


def test_dependency_context_records_modules_provided_by_skill(tmp_path):
    skill = tmp_path / "demo"
    scripts = skill / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "__init__.py").write_text("")
    (scripts / "helpers.py").write_text("def summarize(): pass\n")
    (scripts / "run.py").write_text("from rasterio import open\n")
    context = eval_template._dependency_context("demo", skills_root=tmp_path)
    assert {"scripts", "helpers"} <= set(context["skill_modules"])
    assert "rasterio" in context["script_imports"]


def _skill_named_text_analyzer(tmp_path, apt: str | None = None, frontmatter: str | None = None) -> dict:
    skill = tmp_path / "text-analyzer"
    (skill / "scripts").mkdir(parents=True)
    if frontmatter is None:
        frontmatter = "name: text-analyzer\ndescription: Count words. Use when a request names text-analyzer.\n"
    (skill / "SKILL.md").write_bytes(
        f"---\n{frontmatter}---\nRun scripts/analyze_text.py; pipe the result to jq if needed.\n".encode()
    )
    if apt is not None:
        (skill / "scripts" / "apt-packages.txt").write_text(apt)
    context = eval_template._dependency_context("text-analyzer", skills_root=tmp_path)
    assert context["skill_name"] == "text-analyzer"
    return context


def test_missing_command_named_after_the_skill_is_agent_tool_choice(checker, tmp_path):
    result = checker(
        [_call("text-analyzer input.txt", "bash: line 1: text-analyzer: command not found")],
        dependency_context=_skill_named_text_analyzer(tmp_path),
    )
    assert result["failures"][0]["fault"] == "agent"
    assert result["failures"][0]["fault_kind"] == "agent_tool_choice"
    assert result["environment_faults"] == 0


# Every spelling below is the same skill name to yaml.safe_load, which the schema validator uses.
_DESCRIPTION = "description: Count words. Use when a request names text-analyzer.\n"
_QUOTED_DESCRIPTION = 'description: Counts "words" in a file.\n'
# A nested `name` must not be read as the skill name, whether it comes before or after the root `name`.
# Anchors, tags and aliases belong to the node after them, so a quote right after one still opens a string.
_NESTED_NAME_FRAGMENTS = {
    "anchored-quoted-flow-value": 'metadata: {k: &value "closing } inside",\nname: other\n}\n',
    "anchor-before-quoted-flow-value": 'meta: {k: &a "x}",\nname: other\n}\n',
    "tag-before-quoted-flow-value": 'meta: {k: !!str "x}",\nname: other\n}\n',
    "tag-then-anchor-before-quoted-value": 'meta: {k: !!str &a "x}",\nname: other\n}\n',
    "anchor-then-tag-before-quoted-value": 'meta: {k: &a !!str "x}",\nname: other\n}\n',
    "verbatim-tag-before-quoted-value": 'meta: {k: !<tag:yaml.org,2002:str> "x}",\nname: other\n}\n',
    "single-quoted-value-with-tag-and-anchor": "meta: {k: !!str &a 'x}',\nname: other\n}\n",
    "properties-before-quoted-sequence-items": 'tags: [&a "x]", !!str "y]",\nname: other]\n',
    "anchored-quoted-flow-key": 'meta: {&a "k}": v,\nname: other\n}\n',
    "tagged-quoted-flow-key": 'meta: {!!str "k}": v,\nname: other\n}\n',
    "explicit-anchored-quoted-flow-key": 'meta: {? &a "k}": v,\nname: other\n}\n',
    "explicit-quoted-key-in-flow-sequence": 'tags: [? "k]": v,\nname: other]\n',
    "anchor-before-flow-mapping-with-quoted-brace": 'meta: {k: &a {x: "}"},\nname: other\n}\n',
    "tag-before-flow-sequence-with-quoted-bracket": 'tags: [!!seq ["]"],\nname: other]\n',
    "properties-before-top-level-flow-mapping": 'meta: &m !!map {k: "}",\nname: other\n}\n',
    "anchored-empty-flow-value": "meta: {k: &x ,\nname: other\n}\n",
    "anchor-then-newline-then-quoted-flow-value": 'meta: {k: &a\n"x}",\nname: other\n}\n',
    "properties-before-block-literal": 'description: !!str |\n  {[" name: nope\n',
    "properties-before-block-folded": "description: &d !!str >-\n  text {\n",
    "properties-before-block-sequence-literal": "tags:\n- !!str |\n  { unclosed\n- b\n",
    "anchored-multiline-double-quoted": 'description: &a "multi\nname: nope"\n',
    "tagged-multiline-single-quoted": "description: !!str 'multi\nname: nope'\n",
    "anchored-multiline-quoted-sequence-item": 'tags:\n- &a "x\nname: nope"\n',
    "anchored-key-with-flow-value": '&a "k": {x: 1,\nname: other}\n',
    "tagged-key-with-quoted-flow-value": "!!str k: {x: '}',\nname: other}\n",
    "explicit-key-with-flow-value": "? meta\n: {x: 1,\nname: other}\n",
}
_TEXT_ANALYZER_FRONTMATTERS = {
    "double-quoted-value": f'name: "text-analyzer"\n{_DESCRIPTION}',
    "single-quoted-value": f"name: 'text-analyzer'\n{_DESCRIPTION}",
    "double-quoted-key": f'"name": text-analyzer\n{_DESCRIPTION}',
    "single-quoted-key-and-value": f"'name': 'text-analyzer'\n{_DESCRIPTION}",
    "space-before-colon": f"name : text-analyzer\n{_DESCRIPTION}",
    "folded-block-scalar": f"name: >-\n  text-analyzer\n{_DESCRIPTION}",
    "literal-block-scalar": f"name: |\n  text-analyzer\n{_DESCRIPTION}",
    "value-on-next-line": f"name:\n  text-analyzer\n{_DESCRIPTION}",
    "plain-trailing-comment": f"name: text-analyzer # shown in listings\n{_DESCRIPTION}",
    "quoted-trailing-comment": f'name: "text-analyzer" # shown in listings\n{_DESCRIPTION}',
    "name-after-block-description": "description: |\n  Count words.\n  name: not-this-one\nname: text-analyzer\n",
    "nested-name-is-ignored": f"metadata:\n  name: not-this-one\nname: text-analyzer\n{_DESCRIPTION}",
    "name-inside-multiline-quoted-text": 'description: "Count words.\nname: not-this-one"\nname: text-analyzer\n',
    # Keys named `name` below the top level never replace the skill name, wherever they sit.
    "nested-block-mapping-after-name": f"name: text-analyzer\nmetadata:\n  name: other\n{_DESCRIPTION}",
    "nested-block-mapping-last": f"{_DESCRIPTION}name: text-analyzer\nmetadata:\n  version: 1\n  name: other\n",
    "single-line-flow-mapping-after-name": f"name: text-analyzer\nmetadata: {{name: other}}\n{_DESCRIPTION}",
    "single-line-flow-mapping-before-name": f"metadata: {{name: other}}\nname: text-analyzer\n{_DESCRIPTION}",
    "multiline-flow-mapping-after-name": f"name: text-analyzer\n{_DESCRIPTION}metadata: {{\nname: other\n}}\n",
    "multiline-flow-mapping-before-name": f"metadata: {{\nname: other\n}}\nname: text-analyzer\n{_DESCRIPTION}",
    "multiline-flow-sequence-with-name-entry": "name: text-analyzer\ntags: [x,\nname: other\n]\n",
    "multiline-flow-mapping-in-block-mapping": "name: text-analyzer\nmeta:\n  k: {x: 1,\nname: other}\n",
    "multiline-flow-mapping-in-block-sequence": "name: text-analyzer\ntags:\n- {x: 1,\nname: other}\n",
    "multiline-flow-mapping-on-next-line": "name: text-analyzer\nmeta:\n  {x: 1,\nname: other}\n",
    "multiline-flow-mapping-with-anchor": "name: text-analyzer\nbase: &base {\nname: other\n}\n",
    "nested-flow-collections": "name: text-analyzer\nmeta: {a: [1, 2],\nname: other,\nb: {c: d}\n}\n",
    "flow-with-quoted-bracket-and-comment": 'name: text-analyzer\nmeta: {"}": 1, # }\nname: other\n}\n',
    "flow-with-apostrophe-in-plain-value": "name: text-analyzer\nmeta: {x: it's,\nname: other\n}\n",
    "multiline-quoted-in-block-sequence": 'name: text-analyzer\ntags:\n- "x\nname: other"\n',
    "block-sequence-of-mappings": "name: text-analyzer\nitems:\n- name: other\n- name: another\n",
    "name-after-multiline-flow-mapping": f"metadata: {{a: 1,\nb: 2}}\nname: text-analyzer\n{_DESCRIPTION}",
    # A quote starts a string only where a node starts, never inside a plain scalar.
    "inch-mark-in-flow-mapping": f'metadata: {{size: 5 "}}\nname: text-analyzer\n{_QUOTED_DESCRIPTION}',
    "adjacent-inch-mark-in-flow-mapping": f'metadata: {{size: 5"}}\nname: text-analyzer\n{_QUOTED_DESCRIPTION}',
    "quote-inside-flow-sequence-item": f'tags: [a "b]\nname: text-analyzer\n{_QUOTED_DESCRIPTION}',
    "apostrophe-in-flow-mapping-value": f"meta: {{k: it's}}\nname: text-analyzer\n{_QUOTED_DESCRIPTION}",
    "spaced-apostrophe-in-flow-mapping": "meta: {k: rock 'n roll}\nname: text-analyzer\nnote: 'quoted'\n",
    "inch-mark-in-multiline-flow-mapping": f'meta: {{size: 5 ",\nname: other\n}}\nname: text-analyzer\n{_QUOTED_DESCRIPTION}',
    "inch-mark-before-multiline-flow-close": f'meta: {{a: 1 "\n,\nname: other\n}}\nname: text-analyzer\n{_QUOTED_DESCRIPTION}',
    "quoted-string-hides-brace-in-flow-mapping": "meta: {k: \"closing } inside\",\nname: other,\nj: 'it''s ]'\n}\nname: text-analyzer\n",
    "quoted-strings-in-multiline-flow-sequence": "tags: [\"a, b\",\n'c' ,\nname: other]\nname: text-analyzer\n",
    "json-style-flow-mapping": 'meta: {"a":"b",\n"name":"other"\n}\nname: text-analyzer\n',
    "quoted-key-and-value-in-flow-mapping": "meta: {\"name\": \"other\",\n'k': 'v'}\nname: text-analyzer\n",
    "quote-in-block-plain-text": "description: 5\" pipe and 'it' fine\nname: text-analyzer\n",
    # Anchors, tags and aliases belong to the node that follows them, so a quote right after
    # them still opens a string and its brackets stay inside it.
    "anchored-name-key": "&a name: text-analyzer\n",
    "tagged-name-key": "!!str name: text-analyzer\n",
    "tagged-and-anchored-quoted-name-key": "!!str &a 'name': text-analyzer\n",
    "tagged-name-value": 'name: !!str "text-analyzer"\n',
    "anchored-name-value": "name: &n text-analyzer\n",
    "tagged-name-on-next-line": "name: !!str\n  text-analyzer\n",
    "tag-and-anchor-quoted-name-value": "name: !!str &n 'text-analyzer'\n",
    "anchored-block-scalar-name": "name: &n >-\n  text-analyzer\n",
    # Brackets and quotes inside plain text or block scalars do not open anything.
    "unbalanced-brackets-in-plain-text": "description: Edits {file or [path, it's # not a comment\nname: text-analyzer\n",
    "brackets-in-block-scalar": "description: |\n  {[\"' # x\nname: text-analyzer\n",
    "plain-continuation-starting-with-bracket": 'description: Count words.\n  [optional] "Use when" asked.\nname: text-analyzer\n',
}
_TEXT_ANALYZER_FRONTMATTERS |= {
    f"{case}-before-name": f"{fragment}name: text-analyzer\n" for case, fragment in _NESTED_NAME_FRAGMENTS.items()
} | {f"{case}-after-name": f"name: text-analyzer\n{fragment}" for case, fragment in _NESTED_NAME_FRAGMENTS.items()}
# The whole frontmatter can be one flow mapping.
_TEXT_ANALYZER_FRONTMATTERS |= {
    "root-flow-mapping": "{name: text-analyzer, description: Count words.}\n",
    "root-flow-mapping-quoted": '{"name": \'text-analyzer\', description: "x}"}\n',
    "root-flow-mapping-multiline": '{description: Count "words",\nname: text-analyzer,\nmetadata: {name: other}\n}\n',
    "root-flow-mapping-nested-name-last": "{name: text-analyzer,\nmetadata: {name: other},\nlist: [name]}\n",
    "root-flow-mapping-with-properties": "!!map &m {name: !!str &n 'text-analyzer', k: &a \"}\"}\n",
}
_TEXT_ANALYZER_FRONTMATTERS["alias-in-flow-mapping"] = (
    'name: text-analyzer\nbase: &a "x}"\nmeta: {k: *a,\nname: other\n}\n'
)


@pytest.mark.parametrize("frontmatter", _TEXT_ANALYZER_FRONTMATTERS.values(), ids=_TEXT_ANALYZER_FRONTMATTERS.keys())
def test_skill_name_is_read_from_any_yaml_spelling_of_the_name(checker, tmp_path, frontmatter):
    """A missing command named after the skill is the agent's choice however the manifest spells the name."""
    context = _skill_named_text_analyzer(tmp_path, frontmatter=frontmatter)
    result = checker(
        [_call("text-analyzer input.txt", "bash: line 1: text-analyzer: command not found")],
        dependency_context=context,
    )
    assert result["failures"][0]["fault_kind"] == "agent_tool_choice"
    assert result["environment_faults"] == 0
    other = checker([_call("jq . out.json", "bash: line 1: jq: command not found")], dependency_context=context)
    assert other["failures"][0]["fault_kind"] == "undeclared_dependency"


@pytest.mark.parametrize("frontmatter", _TEXT_ANALYZER_FRONTMATTERS.values(), ids=_TEXT_ANALYZER_FRONTMATTERS.keys())
def test_skill_name_matches_yaml_safe_load(frontmatter):
    """The verifier's reader agrees with the parser the schema validator uses."""
    expected = yaml.safe_load(frontmatter)["name"].strip()
    assert expected == "text-analyzer"
    assert eval_template._frontmatter_skill_name(f"---\n{frontmatter}---\nBody\n") == expected


def test_crlf_frontmatter_name_is_read(tmp_path):
    skill = tmp_path / "text-analyzer"
    skill.mkdir()
    (skill / "SKILL.md").write_bytes(
        b"---\r\nname: 'text-analyzer'\r\ndescription: Count words.\r\n---\r\nRun scripts/run.py\r\n"
    )
    context = eval_template._dependency_context("text-analyzer", skills_root=tmp_path)
    assert context["skill_name"] == "text-analyzer"


def test_bom_prefixed_frontmatter_name_is_read(tmp_path):
    skill = tmp_path / "text-analyzer"
    skill.mkdir()
    (skill / "SKILL.md").write_bytes(b"\xef\xbb\xbf---\nname: text-analyzer\ndescription: Count words.\n---\nBody\n")
    assert eval_template._dependency_context("text-analyzer", skills_root=tmp_path)["skill_name"] == "text-analyzer"


@pytest.mark.parametrize(
    "frontmatter",
    ["description: Count words.\n", "name:\ndescription: x\n", "name: ''\n"],
    ids=["missing", "empty-value", "empty-string"],
)
def test_skill_without_a_readable_name_records_no_name(tmp_path, frontmatter):
    skill = tmp_path / "demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text(f"---\n{frontmatter}---\nBody\n")
    assert eval_template._dependency_context("demo", skills_root=tmp_path)["skill_name"] == ""


def test_declared_tool_named_after_the_skill_stays_environment_fault(checker, tmp_path):
    result = checker(
        [_call("text-analyzer input.txt", "bash: line 1: text-analyzer: command not found")],
        dependency_context=_skill_named_text_analyzer(tmp_path, apt="text-analyzer\n"),
    )
    assert result["failures"][0]["fault_kind"] == "declared_dependency_unavailable"
    assert result["environment_faults"] == 1


def test_other_command_mentioned_by_the_skill_stays_undeclared_dependency(checker, tmp_path):
    result = checker(
        [_call("jq . out.json", "bash: line 1: jq: command not found")],
        dependency_context=_skill_named_text_analyzer(tmp_path),
    )
    assert result["failures"][0]["fault_kind"] == "undeclared_dependency"
    assert result["environment_faults"] == 1


def test_environment_failure_reason_retains_agent_failure(checker):
    result = checker(
        [
            _call("jq --version", "bash: jq: command not found"),
            _call("python task.py", "ValueError: invalid input"),
        ],
        dependency_context={"apt": ["jq"]},
    )
    assert result["status"] == "environment_invalid"
    assert "python task.py" in result["reason"]


def test_skill_fault_overrides_environment_in_score(checker):
    calls = [
        _call("jq --version", "bash: jq: command not found"),
        _call(
            "python /workspace/skills/demo/scripts/run.py",
            "FileNotFoundError: can't open file '/workspace/skills/demo/scripts/run.py'",
        ),
    ]
    recovery = checker(
        calls, expected_script="/workspace/skills/demo/scripts/run.py", dependency_context={"apt": ["jq"]}
    )
    scored = score_skill_execution(
        calls,
        "demo",
        expected_script="/workspace/skills/demo/scripts/run.py",
        skill_tool_names=["demo"],
        dependency_context={"apt": ["jq"], "skill_dirs": ["/workspace/skills/demo"]},
    )
    assert recovery["skill_faults"] == 1
    assert recovery.get("status") != "environment_invalid"
    assert scored["score"] is not None


# Codex and Claude Code return early from a command that still runs; its output so far may hold any text.
_CODEX_STILL_RUNS = {
    "action": "exec_command",
    "action_input": {"cmd": "python3 run.py"},
    "observation": "Process running with session ID 7\nOutput:\nexit code 0",
}
_CLAUDE_STILL_RUNS = {
    "action": "Bash",
    "action_input": {"command": "python3 run.py"},
    "observation": "Command running in background with ID: b1. Output is being written to: /tmp/b1.output\n\n"
    '[metadata] {"noOutputExpected": false, "backgroundTaskId": "b1", "assistantAutoBackgrounded": false}',
    "is_error": False,
}


@pytest.mark.parametrize(
    "missing,failed,later,recovered",
    [
        ("python", "python3 --version; python scripts/run.py", "python3 scripts/run.py", True),
        ("python", "python run.py", "cd /app && PYTHONPATH=. timeout 60 /usr/bin/python3.11 ./run.py 2>&1", True),
        ("python3", "python3 run.py", "python run.py", True),
        ("python", "python run.py", "ln -s /usr/bin/python3 ~/bin/python && python run.py", True),
        ("python", "python -m pytest -q", "set -e\npython3 --version && python3 -m pytest tests && ls | sort", True),
        ("python", "python -c 'print(1)'", "python3 - <<'PY'\nprint(1)\nPY", True),
        ("python", "python <<'PY'\nprint(1)\nPY", "python3 -c 'print(1)'", True),
        ("python", "python -m pip install demo", "python3 -m pip install demo 2>&1", True),
        ("python", "python a.py; python b.py", ["python3 a.py", "python3 b.py"], True),
        ("python", "python run.py", [_call("python3 run.py", "exit code 1"), "python3 run.py"], True),
        ("python", "python run.py --help", "python3 run.py --help", True),
        ("python", "python run.py", "python3 run.py &&\n  # done\n  ls", True),
        ("python python", "python -c 'print(1)'; python -c 'print(2)'", "python3 -c 'print(1, 2)'", True),
        # Other work, or a job that is not clear.
        ("python", "python run.py", ["python3 run.py --help", "python3 run.py -h"], False),
        ("python", "python -m pytest -q", ["python3 -m pytest --version", "python3 -m pytest -V"], False),
        ("python", "python a.py; python b.py | head", "python3 a.py", False),
        ("python", "python run.py", "python3 other.py", False),
        ("python", "python run.py", "python3 -c 'print(1)'", False),
        ("python", "python -m pytest -q", "python3 -m json.tool a.json", False),
        ("python", "python -m pip install demo", "python3 -m pip list", False),
        ("python", "python --version", "python3 --version", False),
        ("python", "python $SCRIPT --help", "python3 $SCRIPT --help", False),
        ("python", "bash run.sh", "python3 run.py", False),
        ("python", "python < run.py", "python3 -c 'print(1)'", False),
        ("python", "cat run.py | python -", "python3 -c 'print(1)'", False),
        ("python", "python run.py", "python2 run.py", False),
        ("python3.13", "python3.13 run.py", "python3 run.py", False),
        # Something else was missing or failed too, or the text does not show every job.
        ("python python", "bash all.sh; python a.py", "python3 a.py", False),
        (
            "python",
            _call(
                "find . -exec python {} +; python a.py",
                "find: 'python': No such file or directory\nbash: python: command not found\nexit code 127",
            ),
            "python3 a.py",
            False,
        ),
        ("python", "python a/main.py && python b/main.py", "python3 a/main.py", False),
        ("python docker", "python a.py && python b.py; docker info", "python3 a.py && python3 b.py", False),
        (
            "python python-config",
            "python a.py && python b.py; python-config --libs",
            "python3 a.py && python3 b.py",
            False,
        ),
        (
            "python",
            _call(
                "python a.py && python b.py; bash python/setup.sh",
                "bash: python: command not found\npython/setup.sh: line 1: docker: command not found\nexit code 127",
            ),
            "python3 a.py && python3 b.py",
            False,
        ),
        ("python ipython", "python a.py && python b.py; ipython c.py", "python3 a.py && python3 b.py", False),
        ("python python3", "python a.py && python b.py; python3 c.py", "python3.11 a.py && python3.11 b.py", False),
        (
            "python",
            _call("python run.py; make", "bash: python: command not found\nexit code 2"),
            "python3 run.py",
            False,
        ),
        # The same job, without proof that it ran and succeeded.
        ("python", "python run.py", [_call("python3 run.py", "done")], False),
        (
            "python",
            "python a.py; python b.py",
            [{**_call("python3 a.py", "done\nexit code 0"), "process_state": "completed"}, "python3 b.py"],
            False,
        ),
        ("python", "python run.py", [_CODEX_STILL_RUNS], False),
        ("python", "python run.py", [_CLAUDE_STILL_RUNS], False),
        ("python", "python run.py", "python3 run.py | tail -1", False),
        ("python", "python run.py", "python3 run.py |& tail -1", False),
        ("python", "python run.py", "python3 run.py; echo EXIT=$?", False),
        ("python", "python run.py", "python3 run.py & sleep 1", False),
        ("python", "python run.py", "python3 run.py &", False),
        ("python", "python run.py", "python3 run.py 2>/dev/null || true", False),
        ("python", "python run.py", "ls || python3 run.py", False),
        ("python", "python run.py", "[ -f out.json ] ||\n  # make it\n  python3 run.py", False),
        ("python", "python run.py", "ls || cat a |&\n  python3 run.py", False),
        ("python", "python run.py", "! python3 run.py", False),
        ("python", "python run.py", "ls || { cat a; cat b; } | python3 run.py", False),
        ("python", "python run.py", "[ -d .venv ] || exit 0; python3 run.py", False),
        ("python", "python run.py", "exec ls; python3 run.py", False),
        ("python", "python run.py", "trap 'exit 0' EXIT; python3 run.py", False),
        ("python", "python run.py", "echo $(cd /app; python3 run.py)", False),
        ("python", "python run.py", "echo `cd /app; python3 run.py && ls`", False),
        ("python", "python run.py", "ls # ; python3 run.py", False),
        ("python", "python run.py", "cat > n.md <<'EOF'\npython3 run.py\nEOF", False),
    ],
)
def test_python_and_python3_stand_in_for_each_other(checker, missing, failed, later, recovered):
    if isinstance(failed, str):
        diagnostic = "\n".join(f"bash: line 1: {name}: command not found" for name in missing.split())
        failed = _call(failed, f"{diagnostic}\nexit code 127")
    later = later if isinstance(later, list) else [later]
    # Five unrelated commands first, so the looser rule for nearby commands cannot match.
    calls = [failed, *[_call("ls /tmp", "exit code 0")] * 5]
    calls += [_call(call, "done\nexit code 0") if isinstance(call, str) else call for call in later]
    result = checker(calls, dependency_context={"skill_text": "Needs docker and python, python3 or python3.13."})
    assert result["failures"][0]["recovered"] is recovered
    assert (result.get("status") == "environment_invalid") is not recovered
    # Without a mention in the skill, a missing python is still the agent's own unrecovered failure.
    assert checker(calls, dependency_context={})["score"] == 0.0


def test_nearby_python3_call_needs_no_proof(checker):
    calls = [_call("python run.py", "bash: python: command not found\nexit code 127")]
    calls.append(_call("python3 run.py | tail -1", "done"))
    result = checker(calls, dependency_context={"skill_text": "python run.py"})
    assert result["failures"][0]["recovered"] is True


_LONG_COMMANDS = {
    "commands": lambda length: "ls a; " * (length // 6),
    "parentheses": lambda length: "(( " * (length // 3),
    "heredocs": lambda length: "cat <<E\nit's\nE\n" * (length // 15),
    "missing-names": lambda length: "\n".join(f"word{index}" for index in range(length // 10)),
}


@pytest.mark.parametrize("make_command", _LONG_COMMANDS.values(), ids=_LONG_COMMANDS.keys())
def test_stand_in_search_reads_a_long_command_in_linear_time(make_command):
    def score(command: str) -> None:
        missing = ["python", *(word for word in command.split() if word.startswith("word"))]
        output = "\n".join(f"bash: {name}: command not found" for name in missing)
        calls = [_call(f"{command}\npython run.py", f"{output}\nexit code 127")]
        calls += [*[_call("true", "exit code 0")] * 5, _call(f"{command}\npython3 other.py", "exit code 0")]
        result = check_error_recovery(calls, "scripts/run.py", dependency_context={"skill_text": "python run.py"})
        assert result["status"] == "environment_invalid"

    in_pieces, whole = _masking_seconds(score, make_command, 2_000, 20_000)
    assert _grows_linearly(in_pieces, whole), (in_pieces, whole)


def test_failure_with_no_retry_is_not_first_attempt_clean(checker):
    """A failure that is never retried must not score 1.0 / passed-clean."""
    result = checker([_call("pytest tests/test_api.py -x", "ERROR: test_create_user failed\nexit code 1")])
    assert result["first_attempt_clean"] is False
    assert result["score"] == 0.0
    assert len(result["unrecovered_failures"]) == 1
    assert result["unrecovered_failures"][0]["failed_cmd"] == "pytest tests/test_api.py -x"
    assert result["unrecovered_failures"][0]["recovered"] is False
    assert "1 unrecovered failure" in result["reason"]
    assert "pytest tests/test_api.py -x" in result["reason"]


def test_failed_retries_are_not_first_attempt_clean(checker):
    """Repeated failures of a similar command are all recorded as unrecovered."""
    result = checker(
        [
            _call("pytest tests/test_api.py -x", "ERROR: test_create_user failed\nexit code 1"),
            _call("pytest tests/test_api.py -x -v", "ERROR: test_create_user failed\nexit code 1"),
        ]
    )
    assert result["first_attempt_clean"] is False
    assert result["score"] == 0.0
    assert len(result["failures"]) == 2
    assert len(result["unrecovered_failures"]) == 2
    assert result["corrections"] == []


def test_recovered_failure_behavior_unchanged(checker):
    """A failure followed by a successful similar command keeps the old scoring."""
    result = checker(
        [
            _call("pytest tests/test_api.py", "pytest: error: unrecognized arguments: --bogus\nexit code 2"),
            _call("pytest tests/test_api.py -q", "12 passed"),
        ]
    )
    assert result["first_attempt_clean"] is False
    assert result["unrecovered_failures"] == []
    assert len(result["corrections"]) == 1
    assert result["corrections"][0]["failed_cmd"] == "pytest tests/test_api.py"
    assert result["corrections"][0]["retry_cmd"] == "pytest tests/test_api.py -q"
    # Unchanged pre-existing scoring: one corrected agent fault -> 0.9, passed.
    assert result["score"] == 0.9
    assert result["passed"] is True


def test_unrecovered_failure_after_earlier_success(checker):
    """An unrecovered failure later in the log still breaks first_attempt_clean."""
    result = checker(
        [
            _call("ls -la", "total 4\ndrwxr-xr-x  2 root root 4096 ."),
            _call("make build", "gcc: error: missing.c: No such file or directory"),
        ]
    )
    assert result["first_attempt_clean"] is False
    assert result["score"] == 0.0
    assert len(result["failures"]) == 1
    assert len(result["unrecovered_failures"]) == 1
    assert result["unrecovered_failures"][0]["fault"] == "agent"
    assert "make build" in result["reason"]


def test_unrecovered_failure_after_earlier_recovery(checker):
    result = checker(
        [
            _call("pytest tests/test_api.py", "pytest: error: unrecognized arguments: --bogus\nexit code 2"),
            _call("pytest tests/test_api.py -q", "12 passed"),
            _call("make build", "gcc: error: missing.c: No such file or directory"),
        ]
    )
    assert len(result["corrections"]) == 1
    assert result["first_attempt_clean"] is False
    assert [f["failed_cmd"] for f in result["unrecovered_failures"]] == ["make build"]
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert result["skill_faults"] == 0
    assert result["agent_faults"] == 2


@pytest.mark.parametrize(
    "observation",
    [
        _codex_output(0, "0 errors"),
        "exit_code=0\nERROR: example diagnostic",
        "exit code: 0\nTraceback (most recent call last):",
        "0 errors",
        "No errors found",
        "error handling example",
        "timeout configured to 30 seconds",
        "try:\n    open(p)\nexcept FileNotFoundError:\n    pass",
        "server:\n  timeout: 30",
    ],
)
def test_successful_output_is_not_failure(checker, observation):
    result = checker([_call("make build", observation)])
    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["failures"] == []


@pytest.mark.parametrize(
    "observation",
    [
        _codex_output(7, "All done"),
        "exit_code=127",
        "exit code: 42",
        "exit code -9",
        "Timeout: command exceeded 30 seconds",
        "TimeoutError",
        "FileNotFoundError",
        "bash: foo: not found",
        "ConnectionRefused",
        "timeout",
        "ValueError: invalid value",
        "Traceback (most recent call last):",
        "status=failed",
        "command not found",
    ],
)
def test_failure_detection_agrees(checker, observation):
    result = checker([_call("run.py", observation)])
    assert result["score"] == 0.0
    assert result["first_attempt_clean"] is False
    assert len(result["unrecovered_failures"]) == 1
    assert result["skill_faults"] + result["agent_faults"] == 1


def test_unrecovered_skill_fault_report_reason(checker):
    result = checker(
        [_call("make build", "gcc: error: missing.c: No such file or directory")], expected_script="missing.c"
    )
    assert result["passed"] is False
    assert result["skill_faults"] == 1
    assert result["agent_faults"] == 0
    reasons = _collect_fail_reasons("skill_execution", [{"detail": {"error_recovery": result}}])
    assert result["reason"] in reasons
    assert "make build" in result["reason"]


def test_recovered_skill_fault_counted_once(checker):
    result = checker(
        [
            _call("make build", "missing.c: No such file or directory"),
            _call("make build", "done"),
        ],
        expected_script="missing.c",
    )
    assert result["skill_faults"] == 1
    assert result["score"] == 0.75
    assert result["passed"] is False
    assert result["unrecovered_failures"] == []


@pytest.mark.parametrize(
    "observation",
    [
        "ERROR: test failed\nexit code 1",
        "Traceback (most recent call last):\nValueError: bad input",
    ],
)
def test_unrecovered_agent_fault_report_reason(checker, observation):
    result = checker([_call("pytest", observation)])
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert result["agent_faults"] == 1
    assert result["skill_faults"] == 0
    reasons = _collect_fail_reasons("skill_execution", [{"detail": {"error_recovery": result}}])
    assert result["reason"] in reasons


@pytest.mark.parametrize(
    "observation",
    [
        "def failure(stage, message, exit_code=1):",
        "    translate unexpected failures to exit code 2",
        "try:\n    open(p)\nexcept Exception:\n    pass",
        'print("Error: expected <spec_url>")',
        'f"{self.prog}: error: {message}"',
    ],
)
def test_displayed_source_is_not_execution_failure(checker, observation):
    result = checker([_call("cat loader.py", observation)])
    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["failures"] == []


@pytest.mark.parametrize("inspections", [4, 5, 6, 8])
def test_recovery_after_intervening_inspections(checker, inspections):
    calls = [_call("pytest -q", _codex_output(1, "ERROR: test failed"))]
    calls.extend(_call(f"sed -n '1,20p' file{i}.py", _codex_output(0, "source")) for i in range(inspections))
    calls.append({"action": "apply_patch", "action_input": {}, "observation": "Done"})
    calls.append(_call("pytest -q", _codex_output(0, "12 passed")))
    result = checker(calls)
    assert result["passed"] is True
    assert result["score"] == 0.9
    assert len(result["corrections"]) == 1
    assert result["corrections"][0]["steps_to_fix"] == inspections + 2
    assert result["unrecovered_failures"] == []


@pytest.mark.parametrize(
    "command",
    [
        "rg TODO src",
        "grep needle file.txt",
        "test -f out.json",
        "[ -e out.json ]",
        "diff -q a b",
        "cmp -s a b",
        "/usr/bin/grep needle file.txt",
    ],
)
@pytest.mark.parametrize("observation", ["Exit code 1", "status=completed\nexit_code=1", _codex_output(1)])
def test_quiet_negative_probe_is_not_failure(checker, command, observation):
    result = checker([_call(command, observation)])
    assert result["passed"] is True
    assert result["score"] == 1.0
    assert result["failures"] == []


@pytest.mark.parametrize(
    "command,observation",
    [
        ("pytest -q", "Exit code 1"),
        ("python run.py", "Exit code 1"),
        ("rg TODO src", "Exit code 2"),
        ("rg TODO src", "Exit code 1\nrg: src: Permission denied"),
        ("test -f out.json", "Exit code 1\ntest: invalid argument"),
        ("rg TODO src; python run.py", "Exit code 1"),
        ("rg TODO src && python run.py", "Exit code 1"),
        ("rg TODO src\npython run.py", "Exit code 1"),
        ("rg TODO src | python run.py", "Exit code 1"),
        ("git status", "Exit code 128\nfatal: not a git repository"),
    ],
)
def test_quiet_probe_exception_does_not_hide_real_failures(checker, command, observation):
    result = checker([_call(command, observation)])
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert len(result["unrecovered_failures"]) == 1


@pytest.mark.parametrize(
    "status", ["Exit code 2", "exit_code=2", "[exit_code=2]", "[exit_code] 2", "Process exited with code 2"]
)
def test_whole_status_lines_remain_failures(checker, status):
    result = checker([_call("python run.py", status)])
    assert result["passed"] is False
    assert result["score"] == 0.0


def test_negative_probe_is_not_successful_recovery(checker):
    result = checker([_call("rg TODO src", "Exit code 2\nrg: Permission denied"), _call("rg TODO src", "Exit code 1")])
    assert result["passed"] is False
    assert result["corrections"] == []
    assert len(result["failures"]) == 1
    assert len(result["unrecovered_failures"]) == 1


@pytest.mark.parametrize(
    "command,retry,inspections,observation",
    [
        ("pytest -q", "test -f report.json", 6, "Exit code 1"),
        ("pytest tests/test_tools.py", "ls -la", 6, "Exit code 1"),
        ("pytest -q", "cat pytest.ini", 8, "Exit code 1"),
        (
            "python scripts/convert.py in.pdf out.json",
            'python3 -c "print(1)"',
            6,
            "Traceback (most recent call last):\nValueError: bad input",
        ),
        ("python scripts/convert.py in.pdf out.json", 'python -c "print(1)"', 6, "Exit code 1"),
        ("pytest tests/test_api.py", "pytest tests/test_other.py", 6, "Exit code 1"),
    ],
)
def test_unrelated_distant_success_does_not_recover(checker, command, retry, inspections, observation):
    calls = [_call(command, observation)]
    calls.extend(_call(f"head -n 5 source{i}.py", _codex_output(0, "source")) for i in range(inspections))
    calls.append(_call(retry, _codex_output(0)))
    result = checker(calls)
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert result["corrections"] == []
    assert [failure["failed_cmd"] for failure in result["unrecovered_failures"]] == [command]


@pytest.mark.parametrize("command", ["pytest -q", "python scripts/convert.py in.pdf out.json"])
def test_same_command_recovers_after_distant_edit(checker, command):
    calls = [_call(command, _codex_output(1, "ValueError: bad input"))]
    calls.extend(_call(f"head -n 5 source{i}.py", _codex_output(0, "source")) for i in range(8))
    calls.append({"action": "apply_patch", "action_input": {}, "observation": "Done"})
    calls.append(_call(command, _codex_output(0, "done")))
    result = checker(calls)
    assert result["score"] == 0.9
    assert result["passed"] is True
    assert result["corrections"][0]["steps_to_fix"] == 10
    assert result["unrecovered_failures"] == []


@pytest.mark.parametrize("command", ["rg TODO src", "test -f out.json"])
@pytest.mark.parametrize("line_ending", ["\n", "\r\n"])
def test_codex_quiet_probe_header_is_not_diagnostic(checker, command, line_ending):
    result = checker([_call(command, _codex_output(1).replace("\n", line_ending))])
    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["failures"] == []


@pytest.mark.parametrize(
    "output",
    [
        "Permission denied",
        "status=failed",
        "exit_code=2",
        "Output:",
        "Chunk ID: a1b2c3",
        "Wall time: 0.125 seconds",
        "Original token count: 0",
    ],
)
def test_codex_probe_output_is_never_stripped_as_metadata(checker, output):
    result = checker([_call("rg TODO src", _codex_output(1, output))])
    assert result["score"] == 0.0
    assert result["passed"] is False


@pytest.mark.parametrize(
    "command,exit_code,output",
    [
        ("rg TODO src; python run.py", 1, ""),
        ("rg TODO src | python run.py", 1, ""),
        ('rg "$(python run.py)" src', 1, ""),
        ("rg TODO src", 2, ""),
        ("python run.py", 1, ""),
        ("test -f out.json", 1, "test: invalid argument"),
    ],
)
def test_codex_probe_header_does_not_hide_real_failures(checker, command, exit_code, output):
    result = checker([_call(command, _codex_output(exit_code, output))])
    assert result["score"] == 0.0
    assert result["passed"] is False


def test_codex_quiet_probe_is_not_successful_retry(checker):
    result = checker(
        [_call("rg TODO src", _codex_output(2, "Permission denied")), _call("rg TODO src", _codex_output(1))]
    )
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert len(result["failures"]) == 1
    assert result["corrections"] == []
    assert len(result["unrecovered_failures"]) == 1


@pytest.mark.parametrize("command,retry", [("pytest  -q", "pytest -q"), ("pytest\t-q", "pytest -q")])
def test_distant_retry_ignores_only_whitespace(checker, command, retry):
    calls = [_call(command, "Exit code 1")]
    calls.extend(_call(f"head -n 5 source{i}.py", _codex_output(0, "source")) for i in range(6))
    calls.append(_call(retry, _codex_output(0, "passed")))
    result = checker(calls)
    assert result["score"] == 0.9
    assert result["passed"] is True
    assert result["corrections"][0]["steps_to_fix"] == 7
    assert result["unrecovered_failures"] == []


@pytest.mark.parametrize(
    "command,retry",
    [
        ("pytest tests/test_app.py -x", "pytest tests/test_app.py"),
        ("cd /app && pytest -q", "pytest -q"),
        ("pytest -q 2>&1 | tail -20", "pytest -q 2>&1 | tail -50"),
        ("", ""),
        ("", " \t "),
    ],
)
def test_distant_retry_keeps_tokens_strict_and_nonempty(checker, command, retry):
    calls = [_call(command, "Exit code 1")]
    calls.extend(_call(f"head -n 5 source{i}.py", _codex_output(0, "source")) for i in range(6))
    calls.append(_call(retry, _codex_output(0)))
    result = checker(calls)
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert result["corrections"] == []
    assert len(result["unrecovered_failures"]) == 1


@pytest.mark.parametrize("has_chunk_id,has_token_count", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("line_ending", ["\n", "\r\n"])
@pytest.mark.parametrize("output", ["", "Permission denied", "status=failed", "Original token count: 0"])
def test_codex_optional_headers_preserve_output(checker, has_chunk_id, has_token_count, line_ending, output):
    observation = _codex_output(1, output)
    if not has_chunk_id:
        observation = observation.replace("Chunk ID: a1b2c3\n", "", 1)
    if not has_token_count:
        observation = observation.replace(f"Original token count: {len(output.split())}\n", "", 1)
    observation = observation.replace("\n", line_ending)
    result = checker([_call("rg TODO src", observation)])
    assert result["passed"] is (not output)
    assert result["score"] == (0.0 if output else 1.0)
    assert len(result["failures"]) == (1 if output else 0)


@pytest.fixture(scope="module")
def claude_error_observation():
    from harbor.agents.installed.claude_code import ClaudeCode

    observation, metadata = ClaudeCode._format_tool_result(
        {"type": "tool_result", "content": "Exit code 1", "is_error": True},
        "Error: Exit code 1",
    )
    assert observation == "Exit code 1\n\n[error] tool reported failure"
    assert metadata["is_error"] is True
    return observation


@pytest.mark.parametrize(
    "command", ["rg TODO src", "grep needle file.txt", "test -f out.json", "[ -e out.json ]", "diff a b", "cmp -s a b"]
)
@pytest.mark.parametrize("line_ending", ["\n", "\r\n"])
def test_claude_error_marker_allows_quiet_negative_probe(checker, claude_error_observation, command, line_ending):
    observation = claude_error_observation.replace("\n", line_ending)
    result = checker([_call(command, observation)])
    assert result["passed"] is True
    assert result["score"] == 1.0
    assert result["failures"] == []


@pytest.mark.parametrize(
    "command,exit_code,extra",
    [
        ("rg TODO src", 1, "rg: src: Permission denied"),
        ("rg TODO src", 1, "[error] tool reported failure\nrg: src: Permission denied"),
        ("rg TODO src", 1, "[stderr] Permission denied"),
        ("rg TODO src", 1, '[metadata] {"interrupted": true}'),
        ("rg TODO src", 1, "[error] tool reported failure: interrupted"),
        ("rg TODO src", 1, "[ERROR] tool reported failure"),
        ("rg TODO src", 1, " [error] tool reported failure"),
        ("rg TODO src", 2, ""),
        ("python run.py", 1, ""),
        ("rg TODO src; python run.py", 1, ""),
        ("rg TODO src && python run.py", 1, ""),
        ("rg TODO src | python run.py", 1, ""),
        ('rg "$(python run.py)" src', 1, ""),
        ("rg `python run.py` src", 1, ""),
    ],
)
@pytest.mark.parametrize("line_ending", ["\n", "\r\n"])
def test_claude_error_marker_does_not_hide_failure(
    checker, claude_error_observation, command, exit_code, extra, line_ending
):
    observation = claude_error_observation.replace("Exit code 1", f"Exit code {exit_code}", 1)
    if extra:
        observation += "\n" + extra
    result = checker([_call(command, observation.replace("\n", line_ending))])
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert len(result["unrecovered_failures"]) == 1


def test_claude_quiet_negative_probe_is_not_successful_retry(checker, claude_error_observation):
    result = checker(
        [
            _call("rg TODO src", claude_error_observation.replace("Exit code 1", "Exit code 2", 1)),
            _call("rg TODO src", claude_error_observation),
        ]
    )
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert result["corrections"] == []
    assert len(result["failures"]) == 1
    assert len(result["unrecovered_failures"]) == 1


def test_codex_output_does_not_strip_claude_marker(checker):
    result = checker([_call("rg TODO src", _codex_output(1, "[error] tool reported failure"))])
    assert result["passed"] is False
    assert result["score"] == 0.0


@pytest.fixture(
    params=[
        (extract_tool_calls_as_dicts, check_error_recovery),
        (eval_template.extract_tool_calls_as_dicts, eval_template.check_error_recovery),
    ],
    ids=["host", "harbor-verifier"],
)
def trajectory_checker(request):
    """Extract tool calls from an ATIF trajectory and score them with one implementation."""
    extract, check = request.param

    def run(trajectory: dict) -> dict:
        return check(extract(trajectory))

    run.extract = extract
    return run


def _claude_code_trajectory(*commands: tuple[str, str, int]) -> dict:
    """Build Harbor Claude Code ATIF steps for (command, output, exit code) tuples."""
    from harbor.agents.installed.claude_code import ClaudeCode

    steps = []
    for index, (command, output, exit_code) in enumerate(commands):
        if exit_code:
            content = f"Exit code {exit_code}\n{output}".rstrip()
            block = {"type": "tool_result", "content": content, "is_error": True}
            observation, metadata = ClaudeCode._format_tool_result(block, f"Error: {content}")
        else:
            block = {"type": "tool_result", "content": output, "is_error": False}
            tool_use_result = {"stdout": output, "stderr": "", "interrupted": False, "isImage": False}
            observation, metadata = ClaudeCode._format_tool_result(block, tool_use_result)
        call_id = f"toolu_{index}"
        steps.append(
            {
                "step_id": index + 1,
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": call_id, "function_name": "Bash", "arguments": {"command": command}}],
                "observation": {
                    "results": [
                        {
                            "source_call_id": call_id,
                            "content": observation,
                            # Harbor stores the result's is_error flag here.
                            "extra": {"tool_result_metadata": metadata, "tool_result_is_error": block["is_error"]},
                        }
                    ]
                },
            }
        )
    return {"schema_version": "ATIF-v1.7", "agent": {"name": "claude-code"}, "steps": steps}


@pytest.mark.parametrize(
    "command,output",
    [
        (
            'python3 -m py_compile repository.py && echo OK; python3 -c "import sqlalchemy" 2>&1 | tail -1',
            "OK\nModuleNotFoundError: No module named 'sqlalchemy'",
        ),
        ("python scripts/fetch.py --url https://example.com/missing", '{"error": "HTTP 404: Not Found"}'),
        ("cat scripts/call_api.py", 'result["error"] = f"Request timed out after {timeout} seconds"'),
        ("cat scripts/parse.py", "    Raises:\n        ValueError: If the spec is malformed."),
        ("ls missing; ls skills", "ls: missing: No such file or directory\nreport-builder"),
        ("cat build.log", "step 3\nexit code 1\nretrying"),
    ],
)
def test_claude_code_success_flag_skips_text_check(trajectory_checker, command, output):
    trajectory = _claude_code_trajectory((command, output, 0))
    assert trajectory_checker.extract(trajectory)[0]["is_error"] is False
    result = trajectory_checker(trajectory)
    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["failures"] == []


def test_claude_code_success_flag_counts_as_recovery(trajectory_checker):
    trajectory = _claude_code_trajectory(
        ("python scripts/build.py", "Traceback (most recent call last):\nKeyError: 'x'", 1),
        ("python scripts/build.py --in data.csv", "lint step failed, skipped\nexit code 1\nwrote report.html", 0),
    )
    result = trajectory_checker(trajectory)
    assert result["score"] == 0.9
    assert result["passed"] is True
    assert len(result["corrections"]) == 1
    assert result["unrecovered_failures"] == []


@pytest.mark.parametrize(
    "command,output,exit_code",
    [
        ("pytest -q", "F.\nFAILED tests/test_a.py::test_a - assert 1 == 2\n1 failed, 1 passed", 1),
        ("python run.py", "Traceback (most recent call last):\nKeyError: 'x'", 1),
        ("npx tsc --noEmit", "src/a.ts(3,7): error TS2322: Type 'string' is not assignable to type 'number'.", 2),
        ("python run.py", "", 1),
    ],
)
def test_claude_code_error_flag_still_fails(trajectory_checker, command, output, exit_code):
    trajectory = _claude_code_trajectory((command, output, exit_code))
    assert trajectory_checker.extract(trajectory)[0]["is_error"] is True
    result = trajectory_checker(trajectory)
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert len(result["unrecovered_failures"]) == 1


@pytest.mark.parametrize(
    "content,score",
    [
        ("Command timed out after 2m 0.0s", 0.0),
        ("Permission to use Bash with command rm -rf build has been denied.", 1.0),
    ],
)
def test_claude_code_error_flag_without_exit_status_uses_text(trajectory_checker, content, score):
    trajectory = _claude_code_trajectory(("rm -rf build", "", 0))
    result_entry = trajectory["steps"][0]["observation"]["results"][0]
    result_entry["content"] = f"{content}\n\n[error] tool reported failure"
    result_entry["extra"] = {"tool_result_is_error": True}
    assert trajectory_checker.extract(trajectory)[0]["is_error"] is True
    assert trajectory_checker(trajectory)["score"] == score


def test_unflagged_result_keeps_text_check(trajectory_checker):
    trajectory = _claude_code_trajectory(("python run.py", "", 0))
    result_entry = trajectory["steps"][0]["observation"]["results"][0]
    result_entry["content"] = "Traceback (most recent call last):\nKeyError: 'x'"
    del result_entry["extra"]
    assert "is_error" not in trajectory_checker.extract(trajectory)[0]
    result = trajectory_checker(trajectory)
    assert result["score"] == 0.0
    assert result["passed"] is False


def _opencode_trajectory(tmp_path, *commands: tuple[str, str, int | None]) -> dict:
    """Convert OpenCode bash events with Harbor's converter, which keeps only the output."""
    from harbor.agents.installed.opencode import OpenCode

    events = []
    for index, (command, output, exit_code) in enumerate(commands):
        state = {
            "status": "completed",
            "input": {"command": command, "description": "run"},
            "output": output,
            "metadata": {"exit": exit_code, "output": output, "description": "run"},
        }
        events.extend(
            [
                {"type": "step_start", "timestamp": 1000 + index, "sessionID": "s1", "part": {}},
                {
                    "type": "tool_use",
                    "timestamp": 1000 + index,
                    "sessionID": "s1",
                    "part": {"type": "tool", "tool": "bash", "callID": f"call_{index}", "state": state},
                },
                {
                    "type": "step_finish",
                    "timestamp": 1000 + index,
                    "sessionID": "s1",
                    "part": {"tokens": {}, "cost": 0},
                },
            ]
        )
    agent = OpenCode(logs_dir=tmp_path, model_name="openai/gpt-5")
    return agent._convert_events_to_trajectory(events).to_json_dict()


OPENCODE_PYTEST_FAIL = (
    "F.\n=================================== FAILURES ===================================\n"
    "___ test_total ___\n\n    def test_total():\n>       assert total([1, 2]) == 4\nE       assert 3 == 4\n\n"
    "tests/test_calc.py:4: AssertionError\n"
    "=========================== short test summary info ============================\n"
    "FAILED tests/test_calc.py::test_total - assert 3 == 4\n1 failed, 1 passed in 0.03s\n"
)
OPENCODE_FAILURES = {
    "pytest": ("pytest -q", OPENCODE_PYTEST_FAIL, 1),
    "pytest-collection": (
        "pytest -q",
        "==== short test summary info ====\nERROR tests/test_calc.py\n!!! Interrupted: 1 error during collection !!!\n",
        2,
    ),
    "unittest": ("python -m unittest", "F\n----\nRan 1 test in 0.001s\n\nFAILED (failures=1)\n", 1),
    "tsc": (
        "npx tsc --noEmit",
        "src/a.ts(3,7): error TS2322: Type 'string' is not assignable to type 'number'.\n\nFound 1 error in src/a.ts:3\n",
        2,
    ),
    "jest": (
        "npm test",
        "> demo@1.0.0 test\n> jest\n\n FAIL  src/sum.test.js\n  x adds 1 + 2 to equal 3 (3 ms)\n\nTests:       1 failed, 1 total\n",
        1,
    ),
    "npm-err": ("npm install", "npm ERR! code E404\nnpm ERR! 404 Not Found - GET https://registry.npmjs.org/nope\n", 1),
    "npm-error": ("npm run build", "npm error Lifecycle script `build` failed with error:\nnpm error code 1\n", 1),
    "go-test": (
        "go test ./...",
        "--- FAIL: TestTotal (0.00s)\n    calc_test.go:8: got 3, want 4\nFAIL\nFAIL\tdemo\t0.01s\n",
        1,
    ),
    "timeout": (
        "python long_job.py",
        "partial output\n\n<bash_metadata>\nbash tool terminated command after exceeding timeout 120000 ms\n</bash_metadata>",
        None,
    ),
}


@pytest.mark.parametrize("name", sorted(OPENCODE_FAILURES))
def test_opencode_unrecovered_test_and_build_failures(trajectory_checker, tmp_path, name):
    trajectory = _opencode_trajectory(tmp_path, OPENCODE_FAILURES[name])
    assert "is_error" not in trajectory_checker.extract(trajectory)[0]
    result = trajectory_checker(trajectory)
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert result["first_attempt_clean"] is False
    assert len(result["unrecovered_failures"]) == 1


@pytest.mark.parametrize("name", ["pytest", "tsc"])
def test_opencode_recovered_test_and_build_failures(trajectory_checker, tmp_path, name):
    failure = OPENCODE_FAILURES[name]
    trajectory = _opencode_trajectory(tmp_path, failure, (failure[0], "..\n2 passed in 0.02s\n", 0))
    result = trajectory_checker(trajectory)
    assert result["score"] == 0.9
    assert result["passed"] is True
    assert result["first_attempt_clean"] is False
    assert len(result["corrections"]) == 1


@pytest.mark.parametrize(
    "output",
    [
        "..\n2 passed in 0.02s\n",
        "Tests:       0 failed, 4 passed, 4 total\n",
        "test result: ok. 3 passed; 0 failed; 0 ignored\n",
        "FAIL_FAST = True\nFAILED = 'failed'\nERROR = 2\n",
        "2 passed, 1 xfailed in 0.04s\n",
    ],
)
def test_opencode_passing_test_output_is_not_failure(trajectory_checker, tmp_path, output):
    result = trajectory_checker(_opencode_trajectory(tmp_path, ("pytest -q", output, 0)))
    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["failures"] == []


@pytest.mark.parametrize(
    "observation",
    [
        'def call_api(url: str, method: str = "GET", timeout: int = 30) -> dict:',
        "    Args:\n        --timeout: Request timeout in seconds.",
        "class Settings(BaseModel):\n    retries: int = 3\n    timeout: float = 30.0",
        "@dataclass\nclass Result:\n    ok: bool\n    error: str | None = None",
        "export interface Result {\n  ok: boolean;\n  error: string | null;\n}",
        "def run(\n    cmd: list[str],\n    timeout: int,\n    last_error: Optional[str] = None,\n):",
    ],
)
def test_displayed_annotations_without_status_are_not_failures(checker, observation):
    result = checker([_call("cat scripts/call_api.py", observation)])
    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["failures"] == []


@pytest.mark.parametrize(
    "observation",
    [
        "timeout: invalid time interval 'abc'",
        "error: externally-managed-environment",
        "error: unrecognized arguments: --bogus",
        "RuntimeError: boom",
        "ValueError: invalid literal for int() with base 10: 'x'",
        "requests.exceptions.Timeout: HTTPSConnectionPool(host='api.example.com', port=443)",
        "Error: Cannot find module 'jest'",
    ],
)
def test_diagnostics_without_status_still_fail(checker, observation):
    result = checker([_call("python run.py", observation)])
    assert result["score"] == 0.0
    assert result["passed"] is False


def _exit_one_observations(output: str, exit_code: int = 1) -> list[str]:
    """The same failed command as a plain status line, a Harbor Claude Code result and a Codex result."""
    from harbor.agents.installed.claude_code import ClaudeCode

    content = f"Exit code {exit_code}\n{output}".rstrip()
    claude_code, _ = ClaudeCode._format_tool_result(
        {"type": "tool_result", "content": content, "is_error": True}, f"Error: {content}"
    )
    return [content, claude_code, _codex_output(exit_code, output)]


@pytest.mark.parametrize(
    "command,output",
    [
        ("grep -c TODO a.py", "0"),
        ("grep -rc TODO src", "src/a.py:0\nsrc/b.py:0"),
        ("rg --count TODO src", ""),
        ("grep -rn TODO src 2>/dev/null", ""),
        ("grep -q foo a.txt >/dev/null 2>&1", ""),
        ("rg TODO src &>/dev/null", ""),
        ("cd /app && grep -rn TODO src", ""),
        ('cd "my app"; rg TODO', ""),
        ("pwd && rg --files -g AGENTS.md .", "/workspace"),
        ("cd /app && pwd; grep -rn TODO src", "/app"),
        ("LC_ALL=C grep -q foo a.txt", ""),
        ("ls | grep foo", ""),
        ("ls src | grep -c test_", "0"),
        ("test -f out.json && echo exists", ""),
        ("[[ -f out.json ]]", ""),
        ("command -v jq", ""),
        ("which jq", ""),
        ("git diff --quiet", ""),
        ("git diff --quiet -- src/app.py", ""),
    ],
)
def test_quiet_probe_variants_are_not_failures(checker, command, output):
    for observation in _exit_one_observations(output):
        result = checker([_call(command, observation)])
        assert result["score"] == 1.0, observation
        assert result["passed"] is True
        assert result["failures"] == []


@pytest.mark.parametrize(
    "command,output,exit_code",
    [
        ("grep TODO a.py", "0", 1),
        ("grep -c TODO a.py", "0\ngrep: b.py: Permission denied", 1),
        ("grep -c TODO a.py", "3", 1),
        ("grep -rn TODO src 2>/dev/null", "", 2),
        ("cd /app && rg TODO src", "rg: src: No such file or directory", 1),
        ("cd /app && python run.py", "", 1),
        ("cd /app && grep -rn TODO src; python run.py", "", 1),
        ("pwd && rg --files -g AGENTS.md .", "/workspace\nrg: ./private: Permission denied", 1),
        ("pwd; python run.py", "/workspace", 1),
        ("ls | python run.py", "", 1),
        ("test -f out.json && python run.py", "", 1),
        ("pytest -q 2>/dev/null", "", 1),
        ("command jq", "", 1),
        ("which jq", "which: no jq in (/usr/bin:/bin)", 1),
        ("git diff", "", 1),
        ("git diff --exit-code", "diff --git a/app.py b/app.py", 1),
        ("git status --short", "fatal: not a git repository (or any of the parent directories): .git", 128),
    ],
)
def test_quiet_probe_variants_keep_real_failures(checker, command, output, exit_code):
    for observation in _exit_one_observations(output, exit_code):
        result = checker([_call(command, observation)])
        assert result["score"] == 0.0, observation
        assert result["passed"] is False
        assert len(result["unrecovered_failures"]) == 1


@pytest.mark.parametrize(
    "command,retry",
    [
        ("python skills/report-builder/scripts/build.py --in data.csv", "ls /tmp"),
        ("cd /app && pytest -q", "cd /app && git status --short"),
        ("cd /app; python run.py", "cd /app; ls"),
        ("pytest tests/test_api.py", "cat pytest.ini"),
    ],
)
def test_unrelated_command_in_window_does_not_recover(checker, command, retry):
    calls = [
        _call(command, "Traceback (most recent call last):\nKeyError: 'x'\nexit code 1"),
        _call(retry, _codex_output(0, "skills")),
    ]
    result = checker(calls)
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert result["corrections"] == []
    assert [failure["failed_cmd"] for failure in result["unrecovered_failures"]] == [command]


@pytest.mark.parametrize(
    "command,retry",
    [
        ("cd /app && pytest -q", "pytest -q tests/test_api.py"),
        ("pytest -q", "cd /app && pytest -q"),
        ("python run.py", "python3 run.py --verbose"),
        ("/usr/bin/python3 run.py", "python run.py"),
        ("pytest -q", "python -m pytest -q"),
        ("bash scripts/build.sh", "scripts/build.sh --clean"),
    ],
)
def test_related_command_in_window_recovers(checker, command, retry):
    result = checker([_call(command, "exit code 1"), _call(retry, _codex_output(0, "done"))])
    assert result["score"] == 0.9
    assert result["passed"] is True
    assert len(result["corrections"]) == 1
    assert result["unrecovered_failures"] == []
