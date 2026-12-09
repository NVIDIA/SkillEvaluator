# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native setup is inserted at Harbor's launch pipeline without changing the launch line's shell structure."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from skillevaluator.tier3.harbor import native_agents
from skillevaluator.tier3.harbor.loose_agents import LoosePartsNvidiaBuildClaudeCode
from skillevaluator.tier3.harbor.native_agents import NativeLaunchError, _pipeline_start

SETUP = native_agents._SETUP_GROUP


def _mixin(cls: type) -> object:
    agent = object.__new__(cls)
    agent._skilleval_native_started = False
    agent.environment_logs_dir = Path("/logs/agent")
    return agent


CLAUDE = (
    'export PATH="$HOME/.local/bin:$PATH"; P="$SKILLEVAL_PROMPT"; unset SKILLEVAL_PROMPT; '
    'printf "%s" "$P" | claude --verbose --output-format=stream-json --print 2>&1 | tee /logs/agent/claude-code.txt'
)
CODEX = (
    "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; codex exec --dangerously-bypass-approvals-and-sandbox "
    "--model m --json -- 'do the task' 2>&1 </dev/null | tee /logs/agent/codex.txt"
)
OPENCODE = "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --model=p/m run --format=json -- 'task' 2>&1 | tee x"
HERMES = 'export PATH="$HOME/.local/bin:$PATH" && hermes --yolo chat -q "$HARBOR_INSTRUCTION" 2>&1 | tee x'


@pytest.mark.parametrize(
    ("cls", "command", "before"),
    [
        (native_agents._NativeClaudeCodeMixin, CLAUDE, "printf "),
        (native_agents._NativeCodexMixin, CODEX, "codex exec"),
        (native_agents._NativeOpenCodeMixin, OPENCODE, "opencode --model"),
        (native_agents._NativeHermesMixin, HERMES, "hermes --yolo"),
    ],
)
def test_setup_runs_after_launch_line_initialization(cls: type, command: str, before: str) -> None:
    rewritten, _ = _mixin(cls).skilleval_native_command(command, None)
    head, _, tail = rewritten.partition(SETUP)
    assert tail.startswith(before)
    assert command.startswith(head)
    assert subprocess.run(["sh", "-n", "-c", rewritten], check=False).returncode == 0


def test_claude_launch_keeps_pipe_and_gets_plugin_dir() -> None:
    rewritten, _ = _mixin(native_agents._NativeClaudeCodeMixin).skilleval_native_command(CLAUDE, None)
    assert "| claude --plugin-dir " in rewritten
    assert rewritten.endswith("| tee /logs/agent/claude-code.txt")


@pytest.mark.parametrize("status", [0, 3])
def test_launch_exit_status_and_preceding_conditionals_are_preserved(tmp_path, monkeypatch, status: int) -> None:
    monkeypatch.setattr(native_agents, "_SETUP_GROUP", "{ false || true; } && ")
    marker = tmp_path / "ran"
    command = f"false && echo skipped; [ -d / ] && touch {marker}; codex exec -- x"
    rewritten, _ = _mixin(native_agents._NativeCodexMixin).skilleval_native_command(command, None)
    script = f"codex() {{ return {status}; }}; {rewritten}"
    assert subprocess.run(["sh", "-c", script], check=False).returncode == status
    assert marker.exists()


@pytest.mark.parametrize("prefix", ["false || ", "sleep 1 & ", "( ", "echo '"])
def test_unsupported_launch_boundaries_fail_closed(prefix: str) -> None:
    command = prefix + "codex exec -- x"
    with pytest.raises(NativeLaunchError):
        _pipeline_start(command, len(prefix))


def test_quoted_separators_are_not_boundaries() -> None:
    command = "echo 'a; b || c' \"d && e\"; codex exec -- x"
    assert command[_pipeline_start(command, command.index("codex")) :].startswith("codex exec")


def test_second_launch_in_one_run_fails() -> None:
    agent = _mixin(native_agents._NativeCodexMixin)
    agent.skilleval_native_command(CODEX, None)
    with pytest.raises(NativeLaunchError):
        agent.skilleval_native_command(CODEX, None)


@pytest.mark.parametrize("assignments", ["CODEX_API_KEY= ", "OPENAI_API_KEY= ", "CODEX_API_KEY= OPENAI_API_KEY= "])
def test_codex_native_setup_preserves_harbor_credential_clearing(assignments: str) -> None:
    command = CODEX.replace("codex exec", assignments + "codex exec")
    agent = _mixin(native_agents._NativeCodexMixin)
    rewritten, _ = agent.skilleval_native_command(command, None)
    assert agent._skilleval_native_started
    assert rewritten == command.replace(assignments + "codex exec", SETUP + assignments + "codex exec")
    assert subprocess.run(["sh", "-n", "-c", rewritten], check=False).returncode == 0
    with pytest.raises(NativeLaunchError):
        agent.skilleval_native_command(command, None)


def _file_fed_claude(instruction_path, log):
    return (
        'export PATH="$HOME/.local/bin:$PATH"; '
        f"{{ rm -f {instruction_path} 2>/dev/null; claude --verbose --output-format=stream-json "
        f"--append-system-prompt 'fixture -- input' --print 2>&1; }} <{instruction_path} | tee {log}"
    )


@pytest.mark.parametrize(
    ("agent_type", "expected_flag"),
    [(native_agents.NativeNvidiaBuildClaudeCode, "--plugin-dir"), (LoosePartsNvidiaBuildClaudeCode, "--mcp-config")],
)
def test_file_fed_claude_preserves_stdin_unlink_flags_and_exit_status(tmp_path, monkeypatch, agent_type, expected_flag):
    instruction = Path("/tmp") / f"claude-code-instruction-{uuid4().hex}.txt"
    log = tmp_path / "claude-code.txt"
    payload = "two lines\nwith shell punctuation '$()'\n"
    try:
        with instruction.open("x") as handle:
            handle.write(payload)
        monkeypatch.setattr(native_agents, "_SETUP_GROUP", 'test -f "$INPUT" && ')
        original = _file_fed_claude(instruction, log)
        agent = _mixin(agent_type)
        agent.environment_logs_dir = tmp_path
        command, _ = agent.skilleval_native_command(original, None)
        assert f"claude {expected_flag} " in command
        assert command.count(str(instruction)) == 2
        assert command.index("test -f") < command.index("{ rm -f")
        run = subprocess.run(
            ["bash", "-o", "pipefail", "-c", 'claude() { test ! -e "$INPUT" || return 7; cat; return 3; }; ' + command],
            env={**os.environ, "INPUT": str(instruction)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 3
        assert run.stdout == payload and log.read_text() == payload
        assert not instruction.exists()
    finally:
        instruction.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("claude --verbose", "other --verbose"),
        (" 2>/dev/null;", " 2>/dev/null; true;"),
        (" --print", " && true --print"),
        (" --print", " --flag $(false) --print"),
        (" --print", " 'unterminated --print"),
        ("<" + "/tmp/claude-code-instruction-" + "1" * 32, "</tmp/claude-code-instruction-" + "2" * 32),
        ("| tee ", "| another "),
        ("/logs/agent/claude-code.txt", "/logs/other/claude-code.txt"),
    ],
)
def test_file_fed_claude_rejects_an_unrecognized_group_without_logging_its_arguments(before, after):
    original = _file_fed_claude("/tmp/claude-code-instruction-" + "1" * 32 + ".txt", "/logs/agent/claude-code.txt")
    with pytest.raises(NativeLaunchError) as exc:
        _mixin(native_agents.NativeNvidiaBuildClaudeCode).skilleval_native_command(
            original.replace(before, after), None
        )
    assert "fixture" not in str(exc.value)
