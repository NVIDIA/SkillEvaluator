# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ScriptLintValidator -- AST-based advisory lint checks."""

import ast
from pathlib import Path

import pytest

from skillevaluator.models.result import Severity, ValidationResult
from skillevaluator.validators.script_lint import ScriptLintValidator, _calculate_nesting_depth


@pytest.fixture
def skill_with_scripts(tmp_path: Path) -> Path:
    """Skill with scripts/ directory containing test Python files."""
    skill_dir = tmp_path / "scripted-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: scripted-skill\ndescription: test\n---\n\n# Test\n")
    scripts_dir = skill_dir / "scripts"
    scripts_dir.mkdir()
    return skill_dir


class TestScriptLintValidator:
    @pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf"], ids=["plain", "utf8-bom"])
    def test_utf8_bom_scripts_receive_ast_lint_findings(self, skill_with_scripts, prefix):
        script = skill_with_scripts / "scripts" / "example.py"
        script.write_bytes(prefix + b"import sys\nprint(sys.argv)\n")

        result = ScriptLintValidator().validate(skill_with_scripts)

        assert {finding.check_name for finding in result.findings} == {
            "flat_script",
            "missing_shebang",
            "no_input_validation",
        }
        assert result.passed
        assert not any("passed lint checks" in detail.message for detail in result.success_details)

    def test_utf8_bom_keeps_raw_shebang_check(self, skill_with_scripts):
        script = skill_with_scripts / "scripts" / "example.py"
        script.write_bytes(b"\xef\xbb\xbf#!/usr/bin/env python3\nprint('hello')\n")

        result = ScriptLintValidator().validate(skill_with_scripts)

        checks = {finding.check_name for finding in result.findings}
        assert "flat_script" in checks
        assert "missing_shebang" in checks
        shebang_finding = next(finding for finding in result.findings if finding.check_name == "missing_shebang")
        assert shebang_finding.message == "example.py shebang is preceded by a UTF-8 BOM and will be ignored"
        assert shebang_finding.suggestion == "Save the file as UTF-8 without a BOM"

    def test_no_scripts_dir(self, tmp_path):
        skill_dir = tmp_path / "no-scripts"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: no-scripts\ndescription: test\n---\n")
        v = ScriptLintValidator()
        result = v.validate(skill_dir)
        assert result.passed
        assert not result.findings

    def test_node_scripts_reported_as_not_linted(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "a.mjs").write_text("console.log('a')\n")
        (scripts / "b.js").write_text("console.log('b')\n")
        result = ScriptLintValidator().validate(skill_with_scripts)
        assert result.passed
        assert not result.findings
        messages = [d.message for d in result.success_details]
        assert any("2 Node script(s) not linted" in m for m in messages), messages

    def test_node_scripts_reported_alongside_python_lint_findings(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "flat.py").write_text("#!/usr/bin/env python3\nimport sys\nprint(sys.argv)\n")
        (scripts / "a.js").write_text("console.log('a')\n")
        result = ScriptLintValidator().validate(skill_with_scripts)
        checks = [f.check_name for f in result.findings]
        assert "flat_script" in checks
        (note,) = [f for f in result.findings if f.check_name == "node_scripts_not_linted"]
        assert note.severity == Severity.INFO
        assert "1 Node script(s) not linted" in note.message

    def test_node_note_survives_folder_aggregation(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "flat.py").write_text("#!/usr/bin/env python3\nimport sys\nprint(sys.argv)\n")
        (scripts / "a.js").write_text("console.log('a')\n")
        single = ScriptLintValidator().validate(skill_with_scripts)
        folder = ValidationResult()
        folder.merge_with_prefix(single, "skill-a")
        assert any(
            f.check_name == "node_scripts_not_linted" and f.file_path.startswith("[skill-a]") for f in folder.findings
        )

    def test_node_scripts_do_not_add_a_second_completed_check(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "a.mjs").write_text("console.log('a')\n")
        with_node = ScriptLintValidator().validate(skill_with_scripts)
        (scripts / "a.mjs").unlink()
        without_node = ScriptLintValidator().validate(skill_with_scripts)
        assert with_node.summary.checks_performed == without_node.summary.checks_performed
        assert len(with_node.success_details) == len(without_node.success_details)

    def test_node_scripts_in_tools_dir_and_clean_python_are_both_reported(self, tmp_path):
        skill_dir = tmp_path / "tools-skill"
        tools = skill_dir / "tools"
        tools.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: tools-skill\ndescription: test\n---\n\n# Test\n")
        (tools / "ok.py").write_text(
            "#!/usr/bin/env python3\n"
            "import argparse\n\n"
            "def main():\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('input')\n"
            "    args = parser.parse_args()\n"
            "    print(args.input)\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        (tools / "a.mjs").write_text("export {}\n")
        (tools / "b.cjs").write_text("module.exports = {}\n")
        result = ScriptLintValidator().validate(skill_dir)
        messages = [d.message for d in result.success_details]
        assert any("passed lint checks" in m for m in messages), messages
        assert any("2 Node script(s) not linted" in m for m in messages), messages

    def test_flat_script_finding(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "flat.py").write_text("#!/usr/bin/env python3\nimport sys\nprint(sys.argv)\n")
        v = ScriptLintValidator()
        result = v.validate(skill_with_scripts)
        checks = [f.check_name for f in result.findings]
        assert "flat_script" in checks

    def test_flat_script_finding_in_tools_dir(self, tmp_path):
        skill_dir = tmp_path / "tools-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: tools-skill\ndescription: test\n---\n\n# Test\n")
        tools = skill_dir / "tools"
        tools.mkdir()
        (tools / "flat.py").write_text("#!/usr/bin/env python3\nimport sys\nprint(sys.argv)\n")
        v = ScriptLintValidator()
        result = v.validate(skill_dir)
        checks = [f.check_name for f in result.findings]
        assert "flat_script" in checks

    def test_deep_nesting_finding(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        nested_code = (
            "#!/usr/bin/env python3\n"
            "import argparse\n"
            "def main():\n"
            "    for i in range(10):\n"
            "        for j in range(10):\n"
            "            for k in range(10):\n"
            "                if i > 0:\n"
            "                    if j > 0:\n"
            "                        if k > 0:\n"
            "                            while True:\n"
            "                                print(i, j, k)\n"
            "                                break\n"
        )
        (scripts / "nested.py").write_text(nested_code)
        v = ScriptLintValidator()
        result = v.validate(skill_with_scripts)
        checks = [f.check_name for f in result.findings]
        assert "deep_nesting" in checks

    def test_magic_numbers_finding(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "magic.py").write_text(
            "#!/usr/bin/env python3\nimport argparse\ndef main():\n    x = 42\n    y = 3.14159\n"
        )
        v = ScriptLintValidator()
        result = v.validate(skill_with_scripts)
        checks = [f.check_name for f in result.findings]
        assert "magic_numbers" in checks

    @pytest.mark.parametrize(
        ("source", "flagged"),
        [
            ("TIMEOUT = 30\nRATIO: float = -0.75\nclass Config:\n    RETRIES = 5\n", False),
            ("TIMEOUT = 30\ndef main():\n    return TIMEOUT * 60\n", True),
            ("timeout = 30\n", True),
            ("TIMEOUT, retries = 30, 5\n", True),
            ("if __debug__:\n    TIMEOUT = 30\nelse:\n    TIMEOUT = 60\n", False),
            ("class Config:\n    if __debug__:\n        RETRIES = 5\n", False),
            ("try:\n    import fast\n    LIMIT = 100\nexcept ImportError:\n    LIMIT = 10\n", False),
            ("def setup():\n    TIMEOUT = 30\n    return TIMEOUT\n", True),
            ("class Config:\n    def load(self):\n        if __debug__:\n            RETRIES = 5\n", True),
            ("SECONDS_PER_DAY = 24 * 60 * 60\nHALF: float = -(1 / 2)\n", False),
            ("RETRY_DELAYS = (1, 2, 4)\nLIMITS = {'small': 10, 'large': [100, 1000]}\n", False),
            ("WIDTH, HEIGHT = 800, 600\n[LOW, HIGH] = [10, 20]\n", False),
            ("TIMEOUT = 30\nDEADLINE = TIMEOUT * 60\n", True),
            ("BUFFER = bytearray(4096)\n", True),
            ("LIMITS = {'small': 10}\nsizes = [3, 4]\n", True),
        ],
        ids=[
            "named-constants",
            "raw-use",
            "lowercase-name",
            "tuple-assignment",
            "module-if-guard",
            "class-if-guard",
            "module-try-except",
            "function-local-constant",
            "method-local-guarded-constant",
            "arithmetic-constant",
            "container-constant",
            "unpacked-upper-names",
            "expression-using-a-name",
            "call-argument",
            "lowercase-container",
        ],
    )
    def test_magic_numbers_skip_named_constants(self, skill_with_scripts, source, flagged):
        (skill_with_scripts / "scripts" / "consts.py").write_text(
            "#!/usr/bin/env python3\nimport argparse\n" + source + "def run():\n    pass\n"
        )
        result = ScriptLintValidator().validate(skill_with_scripts)
        checks = {f.check_name for f in result.findings}
        assert ("magic_numbers" in checks) is flagged

    def test_missing_shebang_finding(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "noshebang.py").write_text("import argparse\ndef main():\n    pass\n")
        v = ScriptLintValidator()
        result = v.validate(skill_with_scripts)
        checks = [f.check_name for f in result.findings]
        assert "missing_shebang" in checks

    def test_no_input_validation_finding(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "noval.py").write_text("#!/usr/bin/env python3\ndef main():\n    print('hi')\n")
        v = ScriptLintValidator()
        result = v.validate(skill_with_scripts)
        checks = [f.check_name for f in result.findings]
        assert "no_input_validation" in checks

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("", set()),
            ("from .report import build\n", set()),
            ("def wait(seconds=45):\n    pass\n", {"magic_numbers"}),
        ],
        ids=["empty", "re-export", "code"],
    )
    def test_package_init_gets_no_command_line_findings(self, skill_with_scripts, source, expected):
        (skill_with_scripts / "scripts" / "__init__.py").write_text(source)
        result = ScriptLintValidator().validate(skill_with_scripts)
        assert {f.check_name for f in result.findings} == expected

    @pytest.mark.parametrize(
        "statement",
        [
            "import storage",
            "from storage import LIMIT",
            "from . import storage",
            "from .storage import LIMIT",
            "from scripts import storage",
            "from scripts.storage import LIMIT",
        ],
    )
    def test_imported_helper_gets_no_command_line_findings(self, skill_with_scripts, statement):
        scripts = skill_with_scripts / "scripts"
        (scripts / "run.py").write_text(f"#!/usr/bin/env python3\nimport argparse\n{statement}\ndef main(): ...\n")
        # A use of __name__ that is not a main guard does not make the helper a script.
        (scripts / "storage.py").write_text(
            "import logging\nLIMITS = dict(a=45)\nif logging.getLogger(__name__).isEnabledFor(10): ...\n"
        )
        result = ScriptLintValidator().validate(skill_with_scripts)
        assert {(Path(f.file_path).name, f.check_name) for f in result.findings} == {("storage.py", "magic_numbers")}

    @pytest.mark.parametrize(
        ("statement", "source"),
        [
            ("import json", "print(1)\n"),
            ("from google.cloud import storage", "print(1)\n"),
            ("from .. import storage", "print(1)\n"),
            ("import storage", "if __name__ == '__main__':\n    print(1)\n"),
            (
                "import storage",
                "try:\n    if __name__ == '__main__':\n        print(1)\nexcept KeyboardInterrupt: ...\n",
            ),
        ],
        ids=["not-imported", "other-package", "parent-package", "main-guard", "main-guard-in-try"],
    )
    def test_script_that_can_be_run_keeps_command_line_findings(self, skill_with_scripts, statement, source):
        scripts = skill_with_scripts / "scripts"
        (scripts / "run.py").write_text(f"#!/usr/bin/env python3\nimport argparse\n{statement}\ndef main(): ...\n")
        (scripts / "storage.py").write_text(source)
        result = ScriptLintValidator().validate(skill_with_scripts)
        assert {(Path(f.file_path).name, f.check_name) for f in result.findings} == {
            ("storage.py", "flat_script"),
            ("storage.py", "missing_shebang"),
            ("storage.py", "no_input_validation"),
        }

    def test_clean_script_no_findings(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "clean.py").write_text(
            "#!/usr/bin/env python3\n"
            "import argparse\n\n"
            "def main():\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('input')\n"
            "    args = parser.parse_args()\n"
            "    print(args.input)\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        v = ScriptLintValidator()
        result = v.validate(skill_with_scripts)
        assert not result.findings
        assert result.success_details[0].message == "All 1 script(s) passed lint checks"

        (scripts / "broken.py").write_text("def broken(:\n    pass\n")
        for target in (skill_with_scripts, skill_with_scripts.parent):
            result = v.validate(target)
            assert result.passed
            assert not result.findings
            assert (
                result.success_details[0].message
                == "Checked 1 script(s); skipped 1 due to syntax errors: scripts/broken.py"
            )

    @pytest.mark.parametrize(
        "source",
        [
            "def broken(:\n    pass\n",
            "\ufeff\ufeffprint(1)\n",
            "\n\ufeffprint(1)\n",
        ],
        ids=["syntax-error", "double-leading-bom", "non-leading-bom"],
    )
    def test_syntax_error_skipped(self, skill_with_scripts, source):
        scripts = skill_with_scripts / "scripts"
        (scripts / "broken.py").write_text(source, encoding="utf-8")
        result = ScriptLintValidator().validate(skill_with_scripts)

        assert result.findings == []
        assert result.passed
        assert (
            result.success_details[0].message
            == "Checked 0 script(s); skipped 1 due to syntax errors: scripts/broken.py"
        )

    def test_syntax_error_reported_alongside_lint_findings(self, skill_with_scripts):
        scripts = skill_with_scripts / "scripts"
        (scripts / "broken.py").write_text("def broken(:\n    pass\n")
        (scripts / "flat.py").write_text("print(42)\n")
        (scripts / "unreadable.py").write_bytes(b"\xff")
        tools = skill_with_scripts / "tools"
        tools.mkdir()
        (tools / "broken.py").write_text("def broken(:\n    pass\n")

        for target in (skill_with_scripts, skill_with_scripts.parent):
            result = ScriptLintValidator().validate(target)
            assert result.passed
            assert not result.success_details
            assert {"flat_script", "read_error"} <= {f.check_name for f in result.findings}
            (note,) = [f for f in result.findings if f.check_name == "python_scripts_not_parsed"]
            assert note.severity == Severity.INFO
            assert note.message == (
                "2 Python script(s) not linted due to syntax errors: scripts/broken.py, tools/broken.py"
            )

    def test_validator_name(self):
        v = ScriptLintValidator()
        assert "Lint" in v.name
        assert "Advisory" in v.name


@pytest.mark.parametrize("directory", ["scripts", "tools"])
@pytest.mark.parametrize(
    "expression",
    [" + ".join(["value"] * 1500), "value" + ".next" * 1500],
    ids=["binary-expression", "attribute-chain"],
)
def test_deep_expression_does_not_abort_other_script_checks(tmp_path, directory, expression):
    (tmp_path / "SKILL.md").write_text("# Example\n", encoding="utf-8")
    scripts = tmp_path / directory
    scripts.mkdir()
    (scripts / "first.py").write_text(
        "#!/usr/bin/env python3\nimport argparse\ndef calculate(value):\n    if value:\n        return "
        + expression
        + "\n    return 42\n",
        encoding="utf-8",
    )
    (scripts / "second.py").write_text("print('example')\n", encoding="utf-8")

    result = ScriptLintValidator().validate(tmp_path)

    findings = {(Path(f.file_path).name, f.check_name) for f in result.findings}
    assert ("first.py", "magic_numbers") in findings
    assert ("second.py", "flat_script") in findings
    assert ("second.py", "missing_shebang") in findings
    assert not any(f.check_name == "deep_nesting" for f in result.findings)
    assert result.passed


def test_deep_expression_keeps_actual_control_flow_depth():
    source = "def calculate(value):\n"
    for depth in range(1, 8):
        source += "    " * depth + "if value:\n"
    source += "    " * 8 + "return " + " + ".join(["value"] * 1500) + "\n"

    assert _calculate_nesting_depth(ast.parse(source), source) == 7


@pytest.mark.parametrize("directory", ["scripts", "tools"])
@pytest.mark.parametrize(
    "expression",
    [" + ".join(["value"] * 10_000), "value" + ".next" * 10_000],
    ids=["binary-expression", "attribute-chain"],
)
def test_parser_limit_keeps_findings_for_healthy_scripts(tmp_path, directory, expression):
    (tmp_path / "SKILL.md").write_text("# Example\n", encoding="utf-8")
    scripts = tmp_path / directory
    scripts.mkdir()
    source = "def calculate(value):\n    return " + expression + "\n"
    for name, content in [("a.py", "print(42)\n"), ("b.py", source), ("c.py", "print(42)\n")]:
        (scripts / name).write_text(content, encoding="utf-8")
    try:
        ast.parse(source)
    except RecursionError:
        parser_limited = True
    else:
        parser_limited = False

    result = ScriptLintValidator().validate(tmp_path)

    for name in ["a.py", "c.py"]:
        checks = {f.check_name for f in result.findings if Path(f.file_path).name == name}
        assert {"flat_script", "missing_shebang"} <= checks
    limited = [f for f in result.findings if f.check_name == "parser_limit"]
    assert len(limited) == int(parser_limited)
    if parser_limited:
        assert limited[0].file_path == str(scripts / "b.py")
        assert limited[0].severity == Severity.MEDIUM
        assert limited[0].message == "Cannot lint file: Python parser recursion limit exceeded"
    else:
        assert any(f.check_name == "missing_shebang" and Path(f.file_path).name == "b.py" for f in result.findings)
    assert result.passed
    assert not result.success_details


@pytest.mark.parametrize("folder", [False, True], ids=["skill", "folder"])
def test_parser_recursion_is_isolated_to_one_file(skill_with_scripts, monkeypatch, folder):
    scripts = skill_with_scripts / "scripts"
    for name in ["a.py", "b.py", "c.py"]:
        (scripts / name).write_text("print(42)\n", encoding="utf-8")
    original_parse = ast.parse
    attempted = []

    def parse_script(source, filename="<unknown>", *args, **kwargs):
        if filename in {"a.py", "b.py", "c.py"}:
            attempted.append(filename)
        if filename == "b.py":
            raise RecursionError("parser recursion ceiling")
        return original_parse(source, filename, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", parse_script)

    result = ScriptLintValidator().validate(skill_with_scripts.parent if folder else skill_with_scripts)

    assert attempted == ["a.py", "b.py", "c.py"]
    assert not any(f.check_name == "python_scripts_not_parsed" for f in result.findings)
    limited = [f for f in result.findings if f.check_name == "parser_limit"]
    assert len(limited) == 1
    assert limited[0].severity == Severity.MEDIUM
    assert limited[0].message == "Cannot lint file: Python parser recursion limit exceeded"
    assert limited[0].file_path == ("[scripted-skill] " if folder else "") + str(scripts / "b.py")
    assert {Path(f.file_path).name for f in result.findings if f.check_name == "flat_script"} == {"a.py", "c.py"}
    assert result.passed
    assert not result.success_details


def test_unexpected_parser_failure_is_not_hidden(skill_with_scripts, monkeypatch):
    (skill_with_scripts / "scripts" / "example.py").write_text("print(42)\n", encoding="utf-8")
    original_parse = ast.parse

    def broken_parser(source, filename="<unknown>", *args, **kwargs):
        if filename == "example.py":
            raise RuntimeError("unexpected parser failure")
        return original_parse(source, filename, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", broken_parser)
    with pytest.raises(RuntimeError, match="unexpected parser failure"):
        ScriptLintValidator().validate(skill_with_scripts)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("value = 42\n", 0),
        ("if first:\n    if second:\n        pass\nif third:\n    pass\n", 2),
        ("try:\n    with context():\n        pass\nexcept Exception:\n    while condition:\n        pass\n", 2),
        ("async def work():\n    async for item in items:\n        async with item:\n            pass\n", 2),
        ("if a:\n    pass\nelif b:\n    pass\nelif c:\n    pass\nelif d:\n    pass\nelse:\n    pass\n", 1),
        ("if a:\n    pass\nelif b:\n    if c:\n        pass\n", 2),
        ("if a:\n    pass\nelse:\n    if b:\n        pass\n", 2),
        # An indentation-only line continuation moves the next keyword to column 0.
        ("if a: pass\nelse:\n    \\\nif b:\n        pass\n", 2),
        ("if a:\n    pass\n\\\nelif b:\n    pass\n", 1),
        ("match value:\n    case 1:\n        if a:\n            pass\n    case _:\n        pass\n", 2),
        ("try:\n    pass\nexcept* ValueError:\n    if a:\n        pass\n", 2),
    ],
    ids=[
        "flat",
        "siblings",
        "try-branches",
        "async",
        "elif-ladder",
        "nested-in-elif",
        "if-inside-else",
        "if-inside-else-after-continuation",
        "elif-after-continuation",
        "match-cases",
        "except-star",
    ],
)
def test_control_flow_depth_keeps_existing_branch_semantics(source, expected):
    assert _calculate_nesting_depth(ast.parse(source), source) == expected
