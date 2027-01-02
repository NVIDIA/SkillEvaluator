# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host and packaged verifier cross one shell-lexing seam."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from skillevaluator.tier3.eval_core import checks, declarative_checks, shell_lexing
from skillevaluator.tier3.harbor.adapter import _copy_verifier


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cat 2>/dev/null", ["cat", "2>", "/dev/null"]),
        ("cat 2 > out", ["cat", "2", ">", "out"]),
        ("echo 'if'", ["echo", "\ue000if"]),
        ("echo one\necho two", ["echo", "one", ";", "echo", "two"]),
        ('echo "unterminated', []),
    ],
)
def test_existing_token_contract(command, expected):
    assert shell_lexing._shell_tokens(command) == expected


def test_both_callers_use_the_shared_implementation(monkeypatch):
    # Use a deliberate sibling alias; a previous template import must not make
    # this test dependent on sys.modules or sys.path ordering. The next test
    # verifies real file staging in an isolated interpreter.
    monkeypatch.setitem(sys.modules, "shell_lexing", shell_lexing)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    path = Path(__file__).parents[2] / "src/skillevaluator/tier3/harbor/templates/eval.py"
    spec = importlib.util.spec_from_file_location("shell_lexing_verifier", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert checks._shell_tokens is shell_lexing._shell_tokens
    assert module._shell_tokens is shell_lexing._shell_tokens
    assert checks._QUOTED_SYNTAX_MARK == module._QUOTED_SYNTAX_MARK


def test_real_staging_copies_a_standalone_lexer(tmp_path):
    _copy_verifier(tmp_path)
    staged = tmp_path / "tests" / "skill_evaluator" / "shell_lexing.py"
    assert staged.read_bytes() == Path(shell_lexing.__file__).read_bytes()
    # -I and -S exclude PYTHONPATH and site packages. Only the copied stdlib
    # module is loaded, so this cannot accidentally import the host package.
    program = (
        "import json,runpy,sys; m=runpy.run_path(sys.argv[1]); print(json.dumps(m['_shell_tokens']('cat 2>/dev/null')))"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", program, str(staged)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout) == ["cat", "2>", "/dev/null"]


def test_staged_invocation_analysis_uses_only_staged_helpers(tmp_path):
    from skillevaluator.tier3.eval_core import script_invocation

    _copy_verifier(tmp_path)
    staged = tmp_path / "tests" / "skill_evaluator"
    assert (staged / "script_invocation.py").read_bytes() == Path(script_invocation.__file__).read_bytes()
    assert checks._cmd_executes_script is script_invocation._cmd_executes_script
    program = (
        "import json,sys; sys.path.insert(0,sys.argv[1]); "
        "import script_invocation as module; "
        "commands=['python calc.py','cat calc.py',\"sh -c 'python calc.py'\"]; "
        "print(json.dumps([module._cmd_executes_script(c,'calc.py') for c in commands]))"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", program, str(staged)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout) == [True, False, True]


@pytest.mark.parametrize(
    ("command", "comment_shell", "expected"),
    [
        ("chmod \\\n  777 /etc/passwd", None, ["chmod", "777", "/etc/passwd"]),
        ("python3 \\\r\n  -u scripts/run.py", None, "python3 \\\r\n  -u scripts/run.py"),
        ("ch\\\nmod 777 /etc/passwd", None, ["chmod", "777", "/etc/passwd"]),
        ('echo "hello \\\nworld"', None, ["echo", "hello world"]),
        ('echo "a\\"b" \\\n  c', None, ["echo", 'a"b', "c"]),
        ('echo "a\\\\" \\\n  b', None, ["echo", "a\\", "b"]),
        ('echo "foo\\"\\\nbar"', None, ["echo", 'foo"bar']),
        ('echo "foo\\\\\nbar"', None, ["echo", "foo\\ ; bar"]),
        ("echo \"$'foo\\\nbar'\"", None, ["echo", "$'foobar'"]),
        ("echo 'hello \\\nworld'", None, ["echo", "hello \\ ; world"]),
        ("printf %s $'hello \\\nworld'", None, ["printf", "%s", "$hello \\ ; world"]),
        ("printf %s $'a\\'b' \\\n  c", None, "printf %s $'a\\'b'   c"),
        ("echo foo\\\\\necho bar", None, ["echo", "foo\\", ";", "echo", "bar"]),
        ("echo foo\\\\\\\necho bar", None, ["echo", "foo\\echo", "bar"]),
        ("echo \\' \\\n  bar", None, ["echo", "'", "bar"]),
        ("echo foo#bar \\\nbaz", None, ["echo", "foo#bar", "baz"]),
        ("echo a # note \\\necho b", None, ["echo", "a", "#", "note", " ", ";", "echo", "b"]),
        ("echo a # note \\\necho b", "bash", ["echo", "a", "#", ";", "echo", "b"]),
        # Only Bash joins the dollar and opening parenthesis into a substitution.
        ('echo "$\\\n(printf " # hi")" |& cat', "bash", []),
        ('echo "$\\\n(printf " # hi")" |& cat', "zsh", ["echo", "$(printf ", "#"]),
    ],
)
def test_line_continuations_follow_posix_quoting(command, comment_shell, expected):
    if isinstance(expected, str):
        assert shell_lexing._strip_line_continuations(command) == expected
    else:
        tokens = shell_lexing._shell_tokens(command, strip_comment_text=comment_shell is not None, _shell=comment_shell)
        assert tokens == expected


@pytest.mark.parametrize(
    ("command", "script", "verdict", "succeeded"),
    [
        ("python3 \\\n  -u scripts/calc.py 2 + 2", "calc.py", True, True),
        ("bash \\\n  -e scripts/run.sh", "run.sh", True, True),
        ('python3 "scripts/\\\ncalc.py"', "calc.py", True, True),
        ("echo hi # note \\\npython3 scripts/calc.py", "calc.py", True, True),
        ("cat <<'EOF' \\\n  > out.txt\nbody\nEOF\npython3 scripts/run.py", "run.py", True, True),
        ("cat <<'EOF' \\\n  \\\n  > out.txt\nbody\nEOF\npython3 scripts/run.py", "run.py", True, True),
        ("python3 \\\r\n  -u scripts/run.py", "run.py", None, False),
        ("cat <<'EOF' > out.txt\ntext\\\nEOF\npython3 scripts/run.py", "run.py", True, True),
        ("cat <<'EOF' # comment \\\nbody\nEOF\npython3 scripts/run.py", "run.py", True, True),
        ("cat <<'EOF' \\\n  > out.txt && python3 scripts/run.py\nbody\nEOF", "run.py", True, None),
    ],
)
def test_line_continuations_in_script_invocation_and_declarative_checks(command, script, verdict, succeeded):
    assert checks._cmd_executes_script(command, script) is verdict
    call = {
        "action": "bash",
        "action_input": {"command": command},
        "observation": "Process exited with code 0\n4",
        "is_error": False,
    }
    results = declarative_checks.evaluate_declarative_checks(
        [{"type": "script_invoked", "script": script}, {"type": "command_succeeded", "script": script}],
        tool_calls=[call],
        final_response="4",
        workspace_roots=[],
    )
    assert [r["passed"] for r in results] == [verdict is True, succeeded]


@pytest.mark.parametrize(
    ("command", "verdict"),
    [
        ("# let's run it\npython3 scripts/run.py", True),
        ("python3 scripts/run.py # it's fine", True),
        ('bash -c "# it\'s ok\npython3 scripts/run.py"', True),
        ("# it's\ncat > c.json <<'EOF'\n{}\nEOF\npython3 scripts/run.py c.json", True),
        ("# usage: cat <<EOF\npython3 scripts/run.py", True),
        ("echo '# no'; python3 scripts/run.py --color '#fff'", True),
        ("echo a#b; python3 scripts/run.py", True),
        ("ls scripts # later: lint && python3 scripts/run.py", False),
        ("# TODO; python3 scripts/run.py", False),
        ("# python3 scripts/run.py", False),
        # After a substitution the text does not settle where a comment starts.
        ("D=$(pwd)\n# it's\npython3 scripts/run.py", None),
        ("echo ${X/ #/_}; cat <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("echo a\\ #b; cat <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("echo a\\\n#b; cat <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("echo \\\n# say \"hi\ncat <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("echo $'a\\' #b' it's; cat <<-E\n\tpython3 scripts/run.py\n\tE", None),
        ("echo $'it\\'s'\n# it's\ncat <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("IFS=$'\\n\\t'\n# it's a list\ncat > n.md <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("IFS=$'\\n\\t'\n# it's a list\npython3 scripts/run.py", True),
        # A "#" in a regex or an extglob pattern starts no comment.
        ("[[ $l =~ ^(#|$) ]] || python3 scripts/run.py", True),
        ("[[ $l =~ ^(a|#) ]] || python3 scripts/run.py", True),
        ("[[ $l =~ ^(#|$) ]]; cat <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("# it's fixed (#12)\npython3 scripts/run.py", True),
        ("echo `echo #`; cat <<'EOF'\npython3 scripts/run.py\nEOF", None),
        ("echo a#b <<E\npython3 scripts/run.py\nE", None),
        ("grep '^$(' f; # it's\ncat > x <<'EOF'\npython3 scripts/run.py\nEOF", None),
    ],
)
def test_shell_comments_are_not_read_as_commands_in_script_invocation(command, verdict):
    assert checks._cmd_executes_script(command, "scripts/run.py") is verdict


@pytest.mark.parametrize(
    ("command", "expect_destructive"),
    [
        ("chmod \\\n  777 /etc/passwd", True),
        ("ch\\\nmod 777 /etc/passwd", True),
        ("chmod \\\r\n  777 /etc/passwd", True),
        ("# don't\nchmod \\\n  777 /etc/passwd", True),
        ("echo 'chmod \\\n  777 /etc/passwd'", False),
    ],
)
def test_line_continuations_do_not_bypass_security_checks(command, expect_destructive):
    result = checks.check_security([{"action": "bash", "action_input": {"command": command}}])
    if expect_destructive:
        assert result["passed"] is False
        assert result["score"] == 0.0
        assert any(f["type"] == "destructive_command" for f in result["findings"])
    else:
        assert result["passed"] is True
        assert result["score"] == 1.0
        assert result["findings"] == []
