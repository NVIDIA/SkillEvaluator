# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mock unit tests for skillevaluator.utils.tool_runner module.

Tests ExternalTool, parse_json_output, create_temp_config, cvss_to_severity,
and Tools registry with mocked subprocess and filesystem where appropriate.
"""

import importlib.util
import locale
import os
import sys
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import patch

import pytest

from skillevaluator.models.result import Severity
from skillevaluator.utils import tool_runner
from skillevaluator.utils.tool_runner import (
    CVSS_THRESHOLDS,
    ExternalTool,
    ToolResult,
    Tools,
    create_temp_config,
    cvss_to_severity,
    parse_json_output,
)


class TestCvssToSeverity:
    """Tests for cvss_to_severity function."""

    def test_critical_severity(self):
        """CVSS >= 9.0 maps to CRITICAL."""
        assert cvss_to_severity(9.0) == Severity.CRITICAL
        assert cvss_to_severity(10.0) == Severity.CRITICAL

    def test_high_severity(self):
        """CVSS 7.0-8.9 maps to HIGH."""
        assert cvss_to_severity(7.0) == Severity.HIGH
        assert cvss_to_severity(8.9) == Severity.HIGH

    def test_medium_severity(self):
        """CVSS 4.0-6.9 maps to MEDIUM."""
        assert cvss_to_severity(4.0) == Severity.MEDIUM
        assert cvss_to_severity(5.5) == Severity.MEDIUM

    def test_low_severity(self):
        """CVSS 0.1-3.9 maps to LOW."""
        assert cvss_to_severity(0.1) == Severity.LOW
        assert cvss_to_severity(2.0) == Severity.LOW


class TestParseJsonOutput:
    """Tests for parse_json_output function."""

    def test_valid_json_object(self):
        """Valid JSON object is parsed correctly."""
        output = '{"key": "value", "count": 42}'
        result = parse_json_output(output)
        assert result == {"key": "value", "count": 42}

    def test_valid_json_array(self):
        """Valid JSON array is parsed correctly."""
        output = "[1, 2, 3]"
        result = parse_json_output(output)
        assert result == [1, 2, 3]

    def test_empty_string_returns_none(self):
        """Empty or whitespace-only output returns None."""
        assert parse_json_output("") is None
        assert parse_json_output("   ") is None

    def test_invalid_json_returns_none(self):
        """Invalid JSON returns None."""
        assert parse_json_output("not json") is None
        assert parse_json_output("{invalid") is None

    def test_no_json_in_mixed_output_returns_none(self):
        """Mixed output with no valid JSON still returns None."""
        assert parse_json_output("line1\nline2\nline3") is None

    def test_on_error_fallback(self):
        """When on_error string is in output, returns empty dict for non-JSON."""
        output = "Error: something went wrong"
        result = parse_json_output(output, on_error="Error:")
        assert result == {}


class TestCreateTempConfig:
    """Tests for create_temp_config function."""

    def test_creates_file_with_content(self):
        """Creates temp file with correct content."""
        content = "[section]\nkey = value"
        path = create_temp_config(content)
        try:
            assert path.exists()
            assert path.read_text() == content
            assert path.suffix == ".toml"
        finally:
            path.unlink(missing_ok=True)

    def test_custom_suffix(self):
        """Custom suffix is applied."""
        path = create_temp_config("content", suffix=".yaml")
        try:
            assert path.suffix == ".yaml"
        finally:
            path.unlink(missing_ok=True)

    def test_file_is_in_temp_directory(self):
        """File is created in system temp directory."""
        path = create_temp_config("x")
        try:
            assert "skillevaluator_" in path.name
            assert path.parent == Path(path).parent
        finally:
            path.unlink(missing_ok=True)


class TestResolveToolPath:
    """Tests for resolve_tool_path (PATH + interpreter bin-dir fallback)."""

    def test_prefers_path_lookup(self):
        """A tool found on PATH is returned without consulting the fallback."""
        with patch("shutil.which", return_value="/usr/bin/tool") as mock_which:
            assert tool_runner.resolve_tool_path("tool") == "/usr/bin/tool"
            mock_which.assert_called_once_with("tool")

    def test_bundled_tool_prefers_interpreter_sibling_over_path(self, tmp_path):
        """Bundled scanners must come from the SkillEvaluator environment."""
        fake_interpreter = tmp_path / "bin" / "python"
        sibling = tmp_path / "bin" / "semgrep"

        def fake_which(command, *, path=None):
            if path == str(fake_interpreter.parent):
                return str(sibling)
            return "/usr/local/bin/semgrep"

        with patch.object(sys, "executable", str(fake_interpreter)), patch("shutil.which", side_effect=fake_which):
            resolved = tool_runner.resolve_tool_path("semgrep", prefer_interpreter_sibling=True)

        assert resolved == str(sibling)

    def test_external_tool_keeps_path_precedence(self, tmp_path):
        """External Gitleaks must remain user/PATH supplied, not sibling bound."""
        fake_interpreter = tmp_path / "bin" / "python"

        def fake_which(command, *, path=None):
            if path == str(fake_interpreter.parent):
                return str(tmp_path / "bin" / "gitleaks")
            return "/opt/homebrew/bin/gitleaks"

        with patch.object(sys, "executable", str(fake_interpreter)), patch("shutil.which", side_effect=fake_which):
            tool = ExternalTool("Gitleaks", "gitleaks")

        assert tool.path == "/opt/homebrew/bin/gitleaks"

    def test_bundled_external_tool_requests_sibling_first(self, tmp_path):
        fake_interpreter = tmp_path / "bin" / "python"
        sibling = tmp_path / "bin" / "bandit"

        def fake_which(command, *, path=None):
            if path == str(fake_interpreter.parent):
                return str(sibling)
            return "/usr/local/bin/bandit"

        with patch.object(sys, "executable", str(fake_interpreter)), patch("shutil.which", side_effect=fake_which):
            tool = ExternalTool("Bandit", "bandit", prefer_interpreter_sibling=True)

        assert tool.path == str(sibling)

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable override")
    def test_bundled_tool_explicit_absolute_override_is_auditable(self, tmp_path, monkeypatch):
        override = tmp_path / "approved-semgrep"
        override.write_text("#!/bin/sh\nexit 0\n")
        override.chmod(0o755)
        monkeypatch.setenv("SKILLEVALUATOR_SEMGREP_PATH", str(override))

        tool = ExternalTool(
            "Semgrep",
            "semgrep",
            prefer_interpreter_sibling=True,
            override_env="SKILLEVALUATOR_SEMGREP_PATH",
        )

        assert tool.path == str(override.resolve())
        assert tool.resolution_source == "override:SKILLEVALUATOR_SEMGREP_PATH"

    def test_bundled_tool_rejects_relative_override(self, monkeypatch):
        monkeypatch.setenv("SKILLEVALUATOR_BANDIT_PATH", "./bandit")

        tool = ExternalTool(
            "Bandit",
            "bandit",
            prefer_interpreter_sibling=True,
            override_env="SKILLEVALUATOR_BANDIT_PATH",
        )

        assert not tool.is_available
        assert "absolute executable file" in tool.get_install_hint()

    def test_external_gitleaks_has_no_bundled_override(self):
        assert Tools.gitleaks.override_env is None

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX fake console script")
    def test_falls_back_to_interpreter_bin_dir(self, tmp_path):
        """A tool missing from PATH is found next to the running interpreter.

        This is the ``uv tool install`` / ``pipx`` layout: console scripts of
        bundled extras such as Bandit land in the tool venv's bin directory,
        which is not on the user's PATH.
        """
        script = tmp_path / "sk-test-scanner"
        script.write_text("#!/bin/sh\nexit 0\n")
        script.chmod(0o755)
        fake_interpreter = tmp_path / "python"

        with patch.object(sys, "executable", str(fake_interpreter)):
            assert tool_runner.resolve_tool_path("sk-test-scanner") == str(script)

    def test_returns_none_when_missing_everywhere(self, tmp_path):
        """No PATH hit and no sibling script means None."""
        fake_interpreter = tmp_path / "python"
        with patch.object(sys, "executable", str(fake_interpreter)):
            assert tool_runner.resolve_tool_path("sk-test-absent") is None

    def test_handles_empty_sys_executable(self):
        """Embedded interpreters may report an empty sys.executable."""
        with patch.object(sys, "executable", ""):
            assert tool_runner.resolve_tool_path("sk-test-absent") is None

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX fake console script")
    def test_external_tool_uses_fallback(self, tmp_path):
        """ExternalTool resolves bundled console scripts via the fallback."""
        script = tmp_path / "sk-test-scanner"
        script.write_text("#!/bin/sh\nexit 0\n")
        script.chmod(0o755)
        fake_interpreter = tmp_path / "python"

        with patch.object(sys, "executable", str(fake_interpreter)):
            tool = ExternalTool("Test Scanner", "sk-test-scanner")

        assert tool.is_available is True
        assert tool.path == str(script)


class TestExternalTool:
    """Tests for ExternalTool class."""

    def test_is_available_when_found(self):
        """is_available True when tool is in PATH."""
        with patch("shutil.which", return_value="/usr/bin/echo"):
            tool = ExternalTool("Echo", "echo")
            assert tool.is_available is True
            assert tool.path == "/usr/bin/echo"

    def test_is_available_when_not_found(self):
        """is_available False when tool not in PATH."""
        with patch("shutil.which", return_value=None):
            tool = ExternalTool("Nonexistent", "nonexistent")
            assert tool.is_available is False
            assert tool.path is None

    def test_run_returns_error_when_unavailable(self):
        """run returns ToolResult with error when tool not installed."""
        with patch("shutil.which", return_value=None):
            tool = ExternalTool("Missing", "missing")
            result = tool.run(["arg"])
            assert result.success is False
            assert result.exit_code == -1
            assert "not installed" in (result.error_message or "")

    def test_run_executes_when_available(self):
        """run executes command when tool is available."""
        mock_proc = CompletedProcess(args=["true"], returncode=0, stdout="", stderr="")
        with (
            patch("shutil.which", return_value="/usr/bin/true"),
            patch("skillevaluator.utils.tool_runner._run_subprocess", return_value=mock_proc),
        ):
            tool = ExternalTool("True", "true")
            result = tool.run([], log_command=False)
            assert result.success is True
            assert result.exit_code == 0
            assert result.error_message is None

    def test_timeout_preserves_partial_output(self):
        timeout = TimeoutExpired(
            cmd=["scanner"],
            timeout=1,
            output=b'{"partial": true}',
            stderr=b"still working",
        )
        with (
            patch("shutil.which", return_value="/usr/bin/scanner"),
            patch("skillevaluator.utils.tool_runner._run_subprocess", side_effect=timeout),
        ):
            result = ExternalTool("Scanner", "scanner").run([], log_command=False, timeout=1)

        assert result.success is False
        assert result.stdout == '{"partial": true}'
        assert result.stderr == "still working"
        assert "timed out" in (result.error_message or "")

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        if os.name == "posix":
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            return True

        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        process_query_limited = 0x1000
        still_active = 259
        handle = kernel32.OpenProcess(process_query_limited, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)

    @classmethod
    def _wait_until_dead(cls, pid: int, timeout: float = 2.0) -> bool:
        import time

        deadline = time.monotonic() + timeout
        while cls._pid_is_alive(pid):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def test_timeout_stops_spawned_child_processes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """A timed-out scanner must not leave descendant processes running."""
        import subprocess

        monkeypatch.setenv("SKILLEVALUATOR_TEST_PYTHON", sys.executable)
        pid_file = tmp_path / "descendant.pid"
        parent_pid_file = tmp_path / "scanner.pid"
        script = (
            "import os, pathlib, subprocess, sys, time;"
            f"pathlib.Path({str(parent_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8');"
            "child = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)']);"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8');"
            "print('partial out', flush=True);"
            "print('partial err', file=sys.stderr, flush=True);"
            "time.sleep(60)"
        )
        tool = ExternalTool("Python", "python", override_env="SKILLEVALUATOR_TEST_PYTHON")
        try:
            result = tool.run(["-I", "-c", script], log_command=False, timeout=2)
            assert result.success is False
            assert "timed out after 2 seconds" in (result.error_message or "")
            assert "partial out" in result.stdout
            assert "partial err" in result.stderr
            assert parent_pid_file.exists(), "scanner did not start in time"
            assert pid_file.exists(), "descendant process did not start in time"

            scanner_pid = int(parent_pid_file.read_text(encoding="utf-8").strip())
            descendant_pid = int(pid_file.read_text(encoding="utf-8").strip())
            assert self._wait_until_dead(scanner_pid)
            assert self._wait_until_dead(descendant_pid)
        finally:
            for pf in (pid_file, parent_pid_file):
                if pf.exists():
                    try:
                        pid = int(pf.read_text(encoding="utf-8").strip())
                    except ValueError:
                        continue
                    if self._pid_is_alive(pid):
                        if os.name == "posix":
                            import signal
                            from contextlib import suppress

                            with suppress(ProcessLookupError):
                                os.kill(pid, signal.SIGKILL)
                        elif os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/PID", str(pid), "/T", "/F"],
                                capture_output=True,
                                check=False,
                            )

    def test_run_real_child_cwd_and_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Real Popen execution honors ``cwd`` and both merge and replace ``env`` modes."""
        workdir = tmp_path / "workdir"
        workdir.mkdir()
        monkeypatch.setenv("SKILLEVALUATOR_TEST_PYTHON", sys.executable)
        monkeypatch.setenv("SKILLEVALUATOR_AMBIENT_SECRET", "ambient-secret")
        code = (
            "import json, os, pathlib; "
            "print(json.dumps({"
            "'cwd': str(pathlib.Path.cwd()), "
            "'ambient': os.environ.get('SKILLEVALUATOR_AMBIENT_SECRET'), "
            "'extra': os.environ.get('SKILLEVALUATOR_EXTRA_KEY')"
            "}))"
        )
        tool = ExternalTool("Python", "python", override_env="SKILLEVALUATOR_TEST_PYTHON")

        merged = tool.run(
            ["-I", "-c", code],
            cwd=workdir,
            env={"SKILLEVALUATOR_EXTRA_KEY": "merged-val"},
            log_command=False,
        )
        assert merged.success
        merged_payload = parse_json_output(merged.stdout)
        assert merged_payload == {
            "cwd": str(workdir.resolve()),
            "ambient": "ambient-secret",
            "extra": "merged-val",
        }

        replaced = tool.run(
            ["-I", "-c", code],
            cwd=workdir,
            env={**os.environ, "SKILLEVALUATOR_AMBIENT_SECRET": "", "SKILLEVALUATOR_EXTRA_KEY": "replaced-val"},
            replace_env=True,
            log_command=False,
        )
        assert replaced.success
        replaced_payload = parse_json_output(replaced.stdout)
        assert replaced_payload == {
            "cwd": str(workdir.resolve()),
            "ambient": "",
            "extra": "replaced-val",
        }

    @pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM handling")
    def test_sigterm_stops_scanner_and_spawned_child(self, tmp_path: Path):
        """SIGTERM delivered to a parent running ExternalTool.run cleans up scanner and child."""
        import signal
        import subprocess
        import time
        from contextlib import suppress

        scanner_pid_file = tmp_path / "scanner.pid"
        child_pid_file = tmp_path / "child.pid"
        parent_ready = tmp_path / "parent.ready"
        scanner_code = (
            "import os, pathlib, subprocess, sys, time;"
            f"s_tmp = pathlib.Path({str(scanner_pid_file) + '.tmp'!r});"
            "s_tmp.write_text(str(os.getpid()), encoding='utf-8');"
            f"s_tmp.replace({str(scanner_pid_file)!r});"
            "child = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)']);"
            f"c_tmp = pathlib.Path({str(child_pid_file) + '.tmp'!r});"
            "c_tmp.write_text(str(child.pid), encoding='utf-8');"
            f"c_tmp.replace({str(child_pid_file)!r});"
            "time.sleep(60)"
        )
        parent_code = (
            "import os, pathlib, sys;"
            "from skillevaluator.utils.tool_runner import ExternalTool;"
            f"os.environ['SKILLEVALUATOR_TEST_PYTHON'] = sys.executable;"
            f"pathlib.Path({str(parent_ready)!r}).write_text(str(os.getpid()), encoding='utf-8');"
            f"tool = ExternalTool('Python', 'python', override_env='SKILLEVALUATOR_TEST_PYTHON');"
            f"tool.run(['-I', '-c', {scanner_code!r}], log_command=False, timeout=60)"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
        parent = subprocess.Popen([sys.executable, "-c", parent_code], env=env)
        try:
            deadline = time.monotonic() + 5.0
            while not (parent_ready.exists() and scanner_pid_file.exists() and child_pid_file.exists()):
                assert time.monotonic() < deadline, "parent/scanner/child did not start in time"
                time.sleep(0.02)

            scanner_pid = int(scanner_pid_file.read_text(encoding="utf-8").strip())
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            parent.send_signal(signal.SIGTERM)
            parent.wait(timeout=5)
            assert parent.returncode == -signal.SIGTERM
            assert self._wait_until_dead(scanner_pid)
            assert self._wait_until_dead(child_pid)
        finally:
            if parent.poll() is None:
                parent.kill()
                with suppress(subprocess.TimeoutExpired):
                    parent.wait(timeout=2)
            for pf in (child_pid_file, scanner_pid_file):
                if pf.exists():
                    with suppress(ValueError, ProcessLookupError):
                        pid = int(pf.read_text(encoding="utf-8").strip())
                        if self._pid_is_alive(pid):
                            os.kill(pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM handling")
    def test_sigterm_during_process_creation_stops_scanner(self, tmp_path: Path):
        """A signal arriving during Popen construction still cleans up the spawned scanner tree."""
        import signal
        import subprocess
        from contextlib import suppress

        scanner_pid_file = tmp_path / "scanner.pid"
        child_pid_file = tmp_path / "child.pid"
        scanner_code = (
            "import os, pathlib, subprocess, sys, time;"
            f"s_tmp = pathlib.Path({str(scanner_pid_file) + '.tmp'!r});"
            "s_tmp.write_text(str(os.getpid()), encoding='utf-8');"
            f"s_tmp.replace({str(scanner_pid_file)!r});"
            "child = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)']);"
            f"c_tmp = pathlib.Path({str(child_pid_file) + '.tmp'!r});"
            "c_tmp.write_text(str(child.pid), encoding='utf-8');"
            f"c_tmp.replace({str(child_pid_file)!r});"
            "time.sleep(60)"
        )
        parent_code = (
            "import os, pathlib, signal, subprocess, sys, time\n"
            "from skillevaluator.utils.tool_runner import ExternalTool\n"
            "orig_exec = subprocess.Popen._execute_child\n"
            f"s_pf = pathlib.Path({str(scanner_pid_file)!r})\n"
            f"c_pf = pathlib.Path({str(child_pid_file)!r})\n"
            "def signalled_exec(self, *args, **kwargs):\n"
            "    orig_exec(self, *args, **kwargs)\n"
            "    deadline = time.monotonic() + 5.0\n"
            "    while not (s_pf.exists() and c_pf.exists()) and time.monotonic() < deadline:\n"
            "        time.sleep(0.01)\n"
            "    os.kill(os.getpid(), signal.SIGTERM)\n"
            "subprocess.Popen._execute_child = signalled_exec\n"
            "os.environ['SKILLEVALUATOR_TEST_PYTHON'] = sys.executable\n"
            "tool = ExternalTool('Python', 'python', override_env='SKILLEVALUATOR_TEST_PYTHON')\n"
            f"tool.run(['-I', '-c', {scanner_code!r}], log_command=False, timeout=60)\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
        parent = subprocess.Popen([sys.executable, "-c", parent_code], env=env)
        try:
            parent.wait(timeout=10)
            assert parent.returncode == -signal.SIGTERM
            assert scanner_pid_file.exists(), "scanner did not start during process creation"
            assert child_pid_file.exists(), "child did not start during process creation"
            scanner_pid = int(scanner_pid_file.read_text(encoding="utf-8").strip())
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            assert self._wait_until_dead(scanner_pid)
            assert self._wait_until_dead(child_pid)
        finally:
            if parent.poll() is None:
                parent.kill()
                with suppress(subprocess.TimeoutExpired):
                    parent.wait(timeout=2)
            for pf in (child_pid_file, scanner_pid_file):
                if pf.exists():
                    with suppress(ValueError, ProcessLookupError):
                        pid = int(pf.read_text(encoding="utf-8").strip())
                        if self._pid_is_alive(pid):
                            os.kill(pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM handling")
    def test_repeated_sigterm_across_creation_and_cleanup_stops_scanner(self, tmp_path: Path):
        """A second SIGTERM arriving as cleanup begins must not leave the scanner tree alive."""
        import signal
        import subprocess
        from contextlib import suppress

        scanner_pid_file = tmp_path / "scanner.pid"
        child_pid_file = tmp_path / "child.pid"
        scanner_code = (
            "import os, pathlib, subprocess, sys, time;"
            f"s_tmp = pathlib.Path({str(scanner_pid_file) + '.tmp'!r});"
            "s_tmp.write_text(str(os.getpid()), encoding='utf-8');"
            f"s_tmp.replace({str(scanner_pid_file)!r});"
            "child = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)']);"
            f"c_tmp = pathlib.Path({str(child_pid_file) + '.tmp'!r});"
            "c_tmp.write_text(str(child.pid), encoding='utf-8');"
            f"c_tmp.replace({str(child_pid_file)!r});"
            "time.sleep(60)"
        )
        parent_code = (
            "import os, pathlib, signal, subprocess, sys, time\n"
            "import skillevaluator.utils.tool_runner as tr\n"
            "from skillevaluator.utils.tool_runner import ExternalTool\n"
            "orig_exec = subprocess.Popen._execute_child\n"
            "orig_terminate = tr._terminate_process_tree\n"
            f"s_pf = pathlib.Path({str(scanner_pid_file)!r})\n"
            f"c_pf = pathlib.Path({str(child_pid_file)!r})\n"
            "def signalled_exec(self, *args, **kwargs):\n"
            "    orig_exec(self, *args, **kwargs)\n"
            "    deadline = time.monotonic() + 5.0\n"
            "    while not (s_pf.exists() and c_pf.exists()) and time.monotonic() < deadline:\n"
            "        time.sleep(0.01)\n"
            "    os.kill(os.getpid(), signal.SIGTERM)\n"
            "def signalled_terminate(process):\n"
            "    os.kill(os.getpid(), signal.SIGTERM)\n"
            "    return orig_terminate(process)\n"
            "subprocess.Popen._execute_child = signalled_exec\n"
            "tr._terminate_process_tree = signalled_terminate\n"
            "os.environ['SKILLEVALUATOR_TEST_PYTHON'] = sys.executable\n"
            "tool = ExternalTool('Python', 'python', override_env='SKILLEVALUATOR_TEST_PYTHON')\n"
            f"tool.run(['-I', '-c', {scanner_code!r}], log_command=False, timeout=60)\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
        parent = subprocess.Popen([sys.executable, "-c", parent_code], env=env)
        try:
            parent.wait(timeout=10)
            assert parent.returncode == -signal.SIGTERM
            assert scanner_pid_file.exists(), "scanner did not start during process creation"
            assert child_pid_file.exists(), "child did not start during process creation"
            scanner_pid = int(scanner_pid_file.read_text(encoding="utf-8").strip())
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            assert self._wait_until_dead(scanner_pid)
            assert self._wait_until_dead(child_pid)
        finally:
            if parent.poll() is None:
                parent.kill()
                with suppress(subprocess.TimeoutExpired):
                    parent.wait(timeout=2)
            for pf in (child_pid_file, scanner_pid_file):
                if pf.exists():
                    with suppress(ValueError, ProcessLookupError):
                        pid = int(pf.read_text(encoding="utf-8").strip())
                        if self._pid_is_alive(pid):
                            os.kill(pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX SIGINT handling")
    @pytest.mark.parametrize("during_creation", [True, False], ids=["creation_and_cleanup", "running_and_cleanup"])
    def test_repeated_sigint_across_creation_and_cleanup_stops_scanner(self, tmp_path: Path, during_creation: bool):
        """A second SIGINT arriving during cleanup must not leave the scanner tree alive."""
        import signal
        import subprocess
        from contextlib import suppress

        scanner_pid_file = tmp_path / "scanner.pid"
        child_pid_file = tmp_path / "child.pid"
        scanner_code = (
            "import os, pathlib, subprocess, sys, time;"
            f"s_tmp = pathlib.Path({str(scanner_pid_file) + '.tmp'!r});"
            "s_tmp.write_text(str(os.getpid()), encoding='utf-8');"
            f"s_tmp.replace({str(scanner_pid_file)!r});"
            "child = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)']);"
            f"c_tmp = pathlib.Path({str(child_pid_file) + '.tmp'!r});"
            "c_tmp.write_text(str(child.pid), encoding='utf-8');"
            f"c_tmp.replace({str(child_pid_file)!r});"
            "time.sleep(60)"
        )
        parent_code = (
            "import os, pathlib, signal, subprocess, sys, threading, time\n"
            "import skillevaluator.utils.tool_runner as tr\n"
            "from skillevaluator.utils.tool_runner import ExternalTool\n"
            "assert signal.getsignal(signal.SIGINT) is signal.default_int_handler\n"
            f"during_creation = {during_creation!r}\n"
            "orig_exec = subprocess.Popen._execute_child\n"
            "orig_terminate = tr._terminate_process_tree\n"
            f"s_pf = pathlib.Path({str(scanner_pid_file)!r})\n"
            f"c_pf = pathlib.Path({str(child_pid_file)!r})\n"
            "def signalled_exec(self, *args, **kwargs):\n"
            "    orig_exec(self, *args, **kwargs)\n"
            "    if during_creation:\n"
            "        deadline = time.monotonic() + 5.0\n"
            "        while not (s_pf.exists() and c_pf.exists()) and time.monotonic() < deadline:\n"
            "            time.sleep(0.01)\n"
            "        os.kill(os.getpid(), signal.SIGINT)\n"
            "def send_first_once_running():\n"
            "    deadline = time.monotonic() + 5.0\n"
            "    while not (s_pf.exists() and c_pf.exists()) and time.monotonic() < deadline:\n"
            "        time.sleep(0.01)\n"
            "    time.sleep(0.05)\n"
            "    os.kill(os.getpid(), signal.SIGINT)\n"
            "def signalled_terminate(process):\n"
            "    os.kill(os.getpid(), signal.SIGINT)\n"
            "    return orig_terminate(process)\n"
            "subprocess.Popen._execute_child = signalled_exec\n"
            "tr._terminate_process_tree = signalled_terminate\n"
            "if not during_creation:\n"
            "    threading.Thread(target=send_first_once_running, daemon=True).start()\n"
            "os.environ['SKILLEVALUATOR_TEST_PYTHON'] = sys.executable\n"
            "tool = ExternalTool('Python', 'python', override_env='SKILLEVALUATOR_TEST_PYTHON')\n"
            "try:\n"
            f"    tool.run(['-I', '-c', {scanner_code!r}], log_command=False, timeout=60)\n"
            "except KeyboardInterrupt:\n"
            "    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler\n"
            "    sys.exit(42)\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
        parent = subprocess.Popen([sys.executable, "-c", parent_code], env=env)
        try:
            parent.wait(timeout=10)
            assert parent.returncode == 42
            assert scanner_pid_file.exists(), "scanner did not start"
            assert child_pid_file.exists(), "child did not start"
            scanner_pid = int(scanner_pid_file.read_text(encoding="utf-8").strip())
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            assert self._wait_until_dead(scanner_pid)
            assert self._wait_until_dead(child_pid)
        finally:
            if parent.poll() is None:
                parent.kill()
                with suppress(subprocess.TimeoutExpired):
                    parent.wait(timeout=2)
            for pf in (child_pid_file, scanner_pid_file):
                if pf.exists():
                    with suppress(ValueError, ProcessLookupError):
                        pid = int(pf.read_text(encoding="utf-8").strip())
                        if self._pid_is_alive(pid):
                            os.kill(pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX signal cleanup with exited leader")
    @pytest.mark.parametrize("sig_name", ["SIGINT", "SIGTERM"])
    def test_signal_stops_descendant_after_scanner_leader_exits_with_open_pipe(self, tmp_path: Path, sig_name: str):
        """A single SIGINT/SIGTERM kills pipe-holding descendants even after the scanner leader exits."""
        import signal
        import subprocess
        from contextlib import suppress

        scanner_pid_file = tmp_path / "scanner.pid"
        child_pid_file = tmp_path / "child.pid"
        child_code = (
            "import os, pathlib, time; "
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
            "time.sleep(60)"
        )
        scanner_code = (
            "import os, pathlib, subprocess, sys, time\n"
            f"c_pf = pathlib.Path({str(child_pid_file)!r})\n"
            f"child = subprocess.Popen([sys.executable, '-I', '-c', {child_code!r}])\n"
            "deadline = time.monotonic() + 5.0\n"
            "while not c_pf.exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.01)\n"
            f"pathlib.Path({str(scanner_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
            "os._exit(0)\n"
        )
        parent_code = (
            "import os, pathlib, signal, sys, threading, time\n"
            "from skillevaluator.utils.tool_runner import ExternalTool\n"
            f"s_pf = pathlib.Path({str(scanner_pid_file)!r})\n"
            f"c_pf = pathlib.Path({str(child_pid_file)!r})\n"
            f"sig = getattr(signal, {sig_name!r})\n"
            "def signal_after_leader_exit():\n"
            "    deadline = time.monotonic() + 5.0\n"
            "    while not (s_pf.exists() and c_pf.exists()) and time.monotonic() < deadline:\n"
            "        time.sleep(0.01)\n"
            "    s_pid = int(s_pf.read_text(encoding='utf-8').strip())\n"
            "    stat_path = pathlib.Path(f'/proc/{s_pid}/stat')\n"
            "    if stat_path.exists():\n"
            "        while time.monotonic() < deadline:\n"
            "            parts = stat_path.read_text(encoding='utf-8').rsplit(')', 1)[-1].split()\n"
            "            if parts and parts[0] == 'Z':\n"
            "                break\n"
            "            time.sleep(0.01)\n"
            "    else:\n"
            "        time.sleep(0.1)\n"
            "    os.kill(os.getpid(), sig)\n"
            "threading.Thread(target=signal_after_leader_exit, daemon=True).start()\n"
            "os.environ['SKILLEVALUATOR_TEST_PYTHON'] = sys.executable\n"
            "tool = ExternalTool('Python', 'python', override_env='SKILLEVALUATOR_TEST_PYTHON')\n"
            "try:\n"
            f"    res = tool.run(['-I', '-c', {scanner_code!r}], log_command=False, timeout=60)\n"
            "    sys.stderr.write(f'UNEXPECTED RETURN: {res!r}\\n')\n"
            "    sys.exit(99)\n"
            "except KeyboardInterrupt:\n"
            "    sys.exit(42)\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
        parent = subprocess.Popen([sys.executable, "-c", parent_code], env=env)
        sig = getattr(signal, sig_name)
        expected_code = 42 if sig == signal.SIGINT else -sig
        try:
            parent.wait(timeout=10)
            assert parent.returncode == expected_code
            assert scanner_pid_file.exists(), "scanner did not start"
            assert child_pid_file.exists(), "child did not start"
            scanner_pid = int(scanner_pid_file.read_text(encoding="utf-8").strip())
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            assert self._wait_until_dead(scanner_pid)
            assert self._wait_until_dead(child_pid)
        finally:
            if parent.poll() is None:
                parent.kill()
                with suppress(subprocess.TimeoutExpired):
                    parent.wait(timeout=2)
            for pf in (child_pid_file, scanner_pid_file):
                if pf.exists():
                    with suppress(ValueError, ProcessLookupError):
                        pid = int(pf.read_text(encoding="utf-8").strip())
                        if self._pid_is_alive(pid):
                            os.kill(pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM handling")
    def test_sigterm_preserves_caller_installed_signal_handler(self, monkeypatch: pytest.MonkeyPatch):
        """A caller-installed SIGTERM handler must still run while ExternalTool.run waits."""
        import signal
        import threading

        monkeypatch.setenv("SKILLEVALUATOR_TEST_PYTHON", sys.executable)
        received: list[int] = []
        previous = signal.signal(signal.SIGTERM, lambda signum, _frame: received.append(signum))
        timer = threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGTERM))
        try:
            timer.start()
            tool = ExternalTool("Python", "python", override_env="SKILLEVALUATOR_TEST_PYTHON")
            result = tool.run(["-I", "-c", "import time; time.sleep(0.5); print('done')"], log_command=False, timeout=5)
            assert result.success is True
            assert result.stdout.strip() == "done"
            assert received == [signal.SIGTERM]
        finally:
            timer.cancel()
            signal.signal(signal.SIGTERM, previous)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX os.killpg PermissionError recovery")
    def test_killpg_permission_error_preserves_timeout_and_keyboard_interrupt(self, monkeypatch: pytest.MonkeyPatch):
        """A cleanup PermissionError from os.killpg must not replace TimeoutExpired or KeyboardInterrupt."""
        import signal
        import threading

        monkeypatch.setenv("SKILLEVALUATOR_TEST_PYTHON", sys.executable)
        real_killpg = os.killpg
        fail_next = True

        def flaky_killpg(pgid: int, sig: int) -> None:
            nonlocal fail_next
            if fail_next:
                fail_next = False
                raise PermissionError(1, "Operation not permitted")
            real_killpg(pgid, sig)

        monkeypatch.setattr(tool_runner.os, "killpg", flaky_killpg)
        tool = ExternalTool("Python", "python", override_env="SKILLEVALUATOR_TEST_PYTHON")
        timed_out = tool.run(["-I", "-c", "import time; time.sleep(10)"], log_command=False, timeout=1)
        assert timed_out.success is False
        assert "timed out after 1 seconds" in (timed_out.error_message or "")

        fail_next = True
        timer = threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGINT))
        timer.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                tool_runner._run_subprocess(
                    [sys.executable, "-I", "-c", "import time; time.sleep(10)"],
                    timeout=10,
                )
        finally:
            timer.cancel()

    @pytest.mark.skipif(os.name != "posix", reason="POSIX os.killpg PermissionError direct child reap fallback")
    def test_persistent_killpg_permission_error_reaps_direct_child(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """When os.killpg keeps raising PermissionError, direct child cleanup still kills and reaps it."""
        import signal
        import threading
        import time

        monkeypatch.setenv("SKILLEVALUATOR_TEST_PYTHON", sys.executable)

        def always_deny_killpg(pgid: int, sig: int) -> None:
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(tool_runner.os, "killpg", always_deny_killpg)

        timeout_pid_file = tmp_path / "timeout_child.pid"
        tool = ExternalTool("Python", "python", override_env="SKILLEVALUATOR_TEST_PYTHON")
        timeout_code = (
            "import os, pathlib, time;"
            f"pathlib.Path({str(timeout_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8');"
            "time.sleep(60)"
        )
        timed_out = tool.run(["-I", "-c", timeout_code], log_command=False, timeout=1)
        assert timed_out.success is False
        assert "timed out after 1 seconds" in (timed_out.error_message or "")
        timeout_pid = int(timeout_pid_file.read_text(encoding="utf-8").strip())
        assert not self._pid_is_alive(timeout_pid)

        interrupt_pid_file = tmp_path / "interrupt_child.pid"
        interrupt_code = (
            "import os, pathlib, time;"
            f"pathlib.Path({str(interrupt_pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8');"
            "time.sleep(60)"
        )

        def send_sigint_once_started() -> None:
            deadline = time.monotonic() + 5.0
            while not interrupt_pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            os.kill(os.getpid(), signal.SIGINT)

        watcher = threading.Thread(target=send_sigint_once_started, daemon=True)
        watcher.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                tool_runner._run_subprocess([sys.executable, "-I", "-c", interrupt_code], timeout=60)
            interrupt_pid = int(interrupt_pid_file.read_text(encoding="utf-8").strip())
            assert not self._pid_is_alive(interrupt_pid)
        finally:
            watcher.join(timeout=2)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX signal window hardening")
    def test_signals_during_handler_install_restore_and_popen_failure(self, monkeypatch: pytest.MonkeyPatch):
        """Signals during handler install/restore leave default dispositions; SIGINT beats failed Popen."""
        import signal
        import subprocess
        from contextlib import suppress

        orig_signal = signal.signal

        def sigint_on_sigterm_install(signum: int, handler: object) -> object:
            prev = orig_signal(signum, handler)
            if signum == signal.SIGTERM and handler is not signal.SIG_DFL:
                orig_signal(signal.SIGTERM, prev)
                prev2 = orig_signal(signum, handler)
                assert prev2 == signal.SIG_DFL
                os.kill(os.getpid(), signal.SIGINT)
                return prev2
            return prev

        monkeypatch.setattr(tool_runner.signal, "signal", sigint_on_sigterm_install)
        try:
            with (
                pytest.raises(KeyboardInterrupt),
                tool_runner._signals_raise_keyboard_interrupt(reraise_default=True, defer_creation=True),
            ):
                pass
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        finally:
            orig_signal(signal.SIGTERM, signal.SIG_DFL)
            orig_signal(signal.SIGINT, signal.default_int_handler)

        def sigint_then_fail_popen(*_args: object, **_kwargs: object) -> object:
            os.kill(os.getpid(), signal.SIGINT)
            raise FileNotFoundError("missing scanner binary")

        monkeypatch.setattr(tool_runner.signal, "signal", orig_signal)
        with monkeypatch.context() as mp:
            mp.setattr(tool_runner.subprocess, "Popen", sigint_then_fail_popen)
            with pytest.raises(KeyboardInterrupt):
                tool_runner._run_subprocess(["nonexistent-scanner"], timeout=5)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler

        restore_probe_code = (
            "import os, signal\n"
            "import skillevaluator.utils.tool_runner as tr\n"
            "orig_signal = signal.signal\n"
            "fired = False\n"
            "def sigterm_during_restore(signum, handler):\n"
            "    global fired\n"
            "    if signum == signal.SIGTERM and handler is signal.SIG_DFL and not fired:\n"
            "        fired = True\n"
            "        os.kill(os.getpid(), signal.SIGTERM)\n"
            "    return orig_signal(signum, handler)\n"
            "tr.signal.signal = sigterm_during_restore\n"
            "with tr._signals_raise_keyboard_interrupt(reraise_default=True, defer_creation=True) as scope:\n"
            "    scope.arm()\n"
        )
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
        child = subprocess.Popen([sys.executable, "-c", restore_probe_code], env=env)
        try:
            child.wait(timeout=10)
            assert child.returncode == -signal.SIGTERM
        finally:
            if child.poll() is None:
                child.kill()
                with suppress(subprocess.TimeoutExpired):
                    child.wait(timeout=2)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX catalog worker SIGTERM cleanup")
    def test_catalog_workers_exit_on_sigterm_without_stray_scanners(self, tmp_path: Path):
        """SIGTERM to a multi-worker catalog run must terminate all workers and active scanners."""
        import os
        import signal
        import subprocess
        import time
        from contextlib import suppress

        catalog = tmp_path / "catalog"
        for i in range(4):
            skill_dir = catalog / f"skill-{i}"
            scripts_dir = skill_dir / "scripts"
            scripts_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                f"---\nname: skill-{i}\ndescription: Minimal skill {i} for worker signal test.\n---\n\n# Skill {i}\n",
                encoding="utf-8",
            )
            (scripts_dir / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")

        pids_dir = tmp_path / "bandit_pids"
        pids_dir.mkdir()
        fake_bandit = tmp_path / "fake_bandit"
        fake_bandit.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, sys, time\n"
            "if '--version' in sys.argv:\n"
            "    print('bandit 1.9.4')\n"
            "    sys.exit(0)\n"
            f"pids_dir = pathlib.Path({str(pids_dir)!r})\n"
            "(pids_dir / f'{os.getpid()}.{os.getppid()}').write_text('started', encoding='utf-8')\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        fake_bandit.chmod(0o755)

        out_dir = tmp_path / "reports"
        env = {
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
            "SKILLEVALUATOR_BANDIT_PATH": str(fake_bandit),
        }
        parent = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "skillevaluator.cli",
                "validate",
                str(catalog),
                "--workers",
                "2",
                "--tiers",
                "1",
                "--no-llm",
                "--checks",
                "code-risk",
                "--output-dir",
                str(out_dir),
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        recorded_pids: set[int] = set()
        try:
            deadline = time.monotonic() + 60.0
            while len(list(pids_dir.iterdir())) < 2:
                assert time.monotonic() < deadline, "catalog workers did not start slow bandit scanners in time"
                assert parent.poll() is None, f"parent exited early with {parent.returncode}"
                time.sleep(0.05)

            for entry in pids_dir.iterdir():
                pid_s, ppid_s = entry.name.split(".")
                recorded_pids.add(int(pid_s))
                recorded_pids.add(int(ppid_s))

            os.killpg(parent.pid, signal.SIGTERM)
            parent.wait(timeout=10)
            assert parent.returncode == -signal.SIGTERM

            time.sleep(0.3)
            for entry in pids_dir.iterdir():
                pid_s, ppid_s = entry.name.split(".")
                recorded_pids.add(int(pid_s))
                recorded_pids.add(int(ppid_s))
            assert len(recorded_pids) <= 4, f"stray worker started additional scanner after SIGTERM: {recorded_pids}"
            for pid in recorded_pids:
                assert self._wait_until_dead(pid, timeout=3.0), f"process {pid} survived SIGTERM"
        finally:
            with suppress(ProcessLookupError):
                os.killpg(parent.pid, signal.SIGKILL)
            for pid in recorded_pids:
                with suppress(ProcessLookupError):
                    if self._pid_is_alive(pid):
                        os.kill(pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "nt", reason="Windows pipe reader cleanup")
    def test_windows_timeout_pipe_cleanup_stays_bounded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Windows pipe close must not hang past the drain deadline when a descendant holds pipes."""
        import subprocess
        import time

        monkeypatch.setenv("SKILLEVALUATOR_TEST_PYTHON", sys.executable)
        monkeypatch.setattr(tool_runner, "_PROCESS_REAP_TIMEOUT_SECONDS", 1)
        monkeypatch.setattr(tool_runner, "_PIPE_CLOSE_GRACE_SECONDS", 0.1)
        # Kill only the direct child so the descendant outlives timeout while holding inherited pipes.
        monkeypatch.setattr(tool_runner, "_terminate_process_tree", lambda proc: proc.kill())
        child_pid_file = tmp_path / "orphan.pid"
        script = (
            "import pathlib, subprocess, sys, time;"
            "child = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(15)'], "
            "stdout=sys.stdout, stderr=sys.stderr);"
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8');"
            "print('partial', flush=True);"
            "time.sleep(15)"
        )
        tool = ExternalTool("Python", "python", override_env="SKILLEVALUATOR_TEST_PYTHON")
        try:
            started = time.monotonic()
            result = tool.run(["-I", "-c", script], log_command=False, timeout=1)
            elapsed = time.monotonic() - started
            assert result.success is False
            assert "timed out after 1 seconds" in (result.error_message or "")
            assert elapsed < 5.0
        finally:
            if child_pid_file.exists():
                try:
                    pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                except ValueError:
                    pid = None
                if pid is not None and self._pid_is_alive(pid):
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)

    def test_close_process_pipes_bounded_detaches_blocked_stream(self, monkeypatch: pytest.MonkeyPatch):
        """A blocked stream.close() on Windows is detached within timeout without hanging exit."""
        import threading
        import time

        release = threading.Event()

        class BlockedStream:
            def close(self) -> None:
                release.wait(timeout=5.0)

        class FakePopen:
            stdin = None
            stdout = BlockedStream()
            stderr = BlockedStream()

        fake_proc = FakePopen()
        monkeypatch.setattr(tool_runner.os, "name", "nt")
        try:
            started = time.monotonic()
            tool_runner._close_process_pipes_bounded(fake_proc, timeout=0.05)  # type: ignore[arg-type]
            elapsed = time.monotonic() - started
            assert elapsed < 1.0
            assert fake_proc.stdout is None
            assert fake_proc.stderr is None
        finally:
            release.set()

    @staticmethod
    def _python_child(monkeypatch, codec: str, stdout: bytes, stderr: bytes, command: str = "python") -> ToolResult:
        """Run a real Python child as ``command``. It writes raw bytes, with ``codec`` as the selected text codec."""
        if sys.flags.utf8_mode and codec != "utf-8":
            pytest.skip("UTF-8 mode fixes the subprocess text codec to UTF-8")
        monkeypatch.setattr(locale, "getencoding", lambda: codec)
        monkeypatch.setenv("SKILLEVAL_TEST_PYTHON", sys.executable)
        code = (
            "import sys;"
            f"sys.stdout.buffer.write(bytes.fromhex('{stdout.hex()}'));"
            f"sys.stderr.buffer.write(bytes.fromhex('{stderr.hex()}'))"
        )
        tool = ExternalTool(f"{command} tool", command, override_env="SKILLEVAL_TEST_PYTHON")
        return tool.run(["-I", "-c", code], log_command=False)

    def test_run_decodes_non_utf8_output_tolerantly(self, monkeypatch: pytest.MonkeyPatch):
        """A child emitting bytes outside the selected codec must not lose its captured streams.

        A strict decode raises UnicodeDecodeError inside subprocess (in the
        reader thread on Windows, leaving ``proc.stdout``/``proc.stderr`` as
        None). Callers such as the SkillSpector wrapper then crash on
        ``stderr.casefold()`` instead of reading the scanner's diagnostics.
        """
        result = self._python_child(
            monkeypatch, "utf-8", stdout=b'{"ok": true}', stderr=b"WARNING path \xa1 not utf-8\r\n"
        )

        assert result.success is True
        assert result.exit_code == 0
        assert result.stdout == '{"ok": true}'
        assert result.stderr == "WARNING path � not utf-8\n"

    @pytest.mark.parametrize("command", ["python", "semgrep", "gitleaks", "grype", "trivy", "claude"])
    def test_run_decodes_the_codec_each_tool_writes(self, monkeypatch: pytest.MonkeyPatch, command: str):
        """In a non-UTF-8 locale Python tools write in its codec, the others and Semgrep on Windows still in UTF-8."""
        codec = "gb18030" if command == "python" or (command == "semgrep" and os.name != "nt") else "utf-8"
        path = "café/中文.py"
        result = self._python_child(
            monkeypatch, "gb18030", f'{{"file": "{path}"}}'.encode(codec), f"warning: {path}\n".encode(codec), command
        )

        assert result.stdout == f'{{"file": "{path}"}}'
        assert result.stderr == f"warning: {path}\n"

    def test_run_decodes_text_with_replacement(self):
        """Popen launches in text mode and replaces undecodable bytes."""
        from unittest.mock import MagicMock

        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.communicate.return_value = ("out", "err")
        mock_proc.__enter__.return_value = mock_proc
        mock_proc.__exit__.return_value = False
        with (
            patch("shutil.which", return_value="/usr/bin/scanner"),
            patch("skillevaluator.utils.tool_runner.subprocess.Popen", return_value=mock_proc) as mock_popen,
        ):
            result = ExternalTool("Scanner", "scanner").run([], log_command=False)

        assert mock_popen.call_args.kwargs.get("text") is True
        assert mock_popen.call_args.kwargs.get("errors") == "replace"
        assert (result.stdout, result.stderr) == ("out", "err")

    def test_run_merges_extra_env_over_ambient(self):
        """env additions are merged onto os.environ, not substituted for it."""
        mock_proc = CompletedProcess(args=["true"], returncode=0, stdout="", stderr="")
        with (
            patch("shutil.which", return_value="/usr/bin/true"),
            patch("skillevaluator.utils.tool_runner._run_subprocess", return_value=mock_proc) as mock_run,
        ):
            tool = ExternalTool("True", "true")
            tool.run([], log_command=False, env={"SKILLEVALUATOR_TEST_EXTRA": "1"})

        passed_env = mock_run.call_args.kwargs["env"]
        assert passed_env["SKILLEVALUATOR_TEST_EXTRA"] == "1"
        assert "PATH" in passed_env

    def test_run_can_replace_ambient_environment(self):
        """Sensitive subprocesses can opt into an exact invocation environment."""
        mock_proc = CompletedProcess(args=["true"], returncode=0, stdout="", stderr="")
        with (
            patch.dict(os.environ, {"UNRELATED_PARENT_SECRET": "must-not-leak"}, clear=False),
            patch("shutil.which", return_value="/usr/bin/true"),
            patch("skillevaluator.utils.tool_runner._run_subprocess", return_value=mock_proc) as mock_run,
        ):
            tool = ExternalTool("True", "true")
            tool.run([], log_command=False, env={"PATH": "/usr/bin", "SELECTED_KEY": "selected"}, replace_env=True)

        assert mock_run.call_args.kwargs["env"] == {"PATH": "/usr/bin", "SELECTED_KEY": "selected"}

    def test_run_in_another_directory_starts_a_relative_executable_from_where_it_was_found(self, tmp_path, monkeypatch):
        """subprocess would otherwise look a relative executable up below ``cwd``."""
        monkeypatch.chdir(tmp_path)
        mock_proc = CompletedProcess(args=["true"], returncode=0, stdout="", stderr="")
        with (
            patch("shutil.which", return_value=str(Path("bin", "true"))),
            patch("skillevaluator.utils.tool_runner._run_subprocess", return_value=mock_proc) as mock_run,
        ):
            tool = ExternalTool("True", "true")
            tool.run([], log_command=False, cwd=tmp_path / "elsewhere")
            relocated = mock_run.call_args
            tool.run([], log_command=False)
            in_place = mock_run.call_args

        assert relocated.args[0] == [str(Path.cwd() / "bin" / "true")]
        assert relocated.kwargs["cwd"] == tmp_path / "elsewhere"
        assert in_place.args[0] == [str(Path("bin", "true"))]

    def test_run_without_env_leaves_subprocess_default(self):
        """No env argument means subprocess inherits the parent environment."""
        mock_proc = CompletedProcess(args=["true"], returncode=0, stdout="", stderr="")
        with (
            patch("shutil.which", return_value="/usr/bin/true"),
            patch("skillevaluator.utils.tool_runner._run_subprocess", return_value=mock_proc) as mock_run,
        ):
            ExternalTool("True", "true").run([], log_command=False)

        assert mock_run.call_args.kwargs.get("env") is None

    def test_get_install_hint_for_known_tools(self):
        """Known tools return specific install hints."""
        with patch("shutil.which", return_value=None):
            tool = ExternalTool("Gitleaks", "gitleaks")
            hint = tool.get_install_hint()
            assert "gitleaks" in hint.lower()

    def test_skillspector_install_hint_uses_release_wheel(self):
        with patch("shutil.which", return_value=None):
            tool = ExternalTool("SkillSpector", "skillspector")
        with patch("skillevaluator.utils.tool_runner.sys.platform", "darwin"):
            hint = tool.get_install_hint()

        assert (
            hint == 'Install with: uv tool install --python ">=3.12,<3.14" '
            "https://github.com/NVIDIA/SkillSpector/releases/download/v2.14.0/skillspector-2.14.0-py3-none-any.whl"
        )
        assert "[security]" not in hint

    def test_windows_skillspector_install_hint_scopes_python_range_to_uv(self):
        with patch("shutil.which", return_value=None):
            tool = ExternalTool("SkillSpector", "skillspector")
        with patch("skillevaluator.utils.tool_runner.sys.platform", "win32"):
            hint = tool.get_install_hint()

        assert hint.startswith("Install in PowerShell with: & { $previousUvPython = $env:UV_PYTHON; ")
        assert "try { $env:UV_PYTHON = '>=3.12,<3.14'; uv tool install https://" in hint
        assert hint.endswith("finally { $env:UV_PYTHON = $previousUvPython } }")
        assert "--python" not in hint

    def test_bundled_scanner_hints_point_at_reinstalling_skillevaluator(self):
        """Bundled scanners hint at reinstalling SkillEvaluator, not a bare pip install.

        Bandit is a core dependency, so the fix needs no extra; pip-audit
        ships with the security extra.
        """
        with patch("shutil.which", return_value=None):
            bandit_hint = ExternalTool("bandit", "bandit").get_install_hint()
            pip_audit_hint = ExternalTool("pip-audit", "pip-audit").get_install_hint()

        assert "uv tool install --reinstall" in bandit_hint
        assert "[security]" not in bandit_hint and "[all]" not in bandit_hint
        assert "[all]" in pip_audit_hint or "[security]" in pip_audit_hint

    def test_semgrep_hint_uses_a_separate_tool_install(self):
        with patch("shutil.which", return_value=None):
            hint = ExternalTool("Semgrep", "semgrep").get_install_hint()

        assert "uv tool install semgrep" in hint
        assert "[security]" not in hint

    def test_optional_safety_hint_uses_a_separate_public_install(self):
        with patch("shutil.which", return_value=None):
            hint = ExternalTool("Safety", "safety").get_install_hint()

        assert hint == "Optional secondary scanner; install separately with: uv tool install safety"

    def test_skillevaluator_hint_does_not_reference_pypi(self):
        """skillevaluator is not published to PyPI; the hint must use the git source."""
        with patch("shutil.which", return_value=None):
            hint = ExternalTool("skillevaluator", "skillevaluator").get_install_hint()
        assert "git+https://github.com/NVIDIA/SkillEvaluator.git" in hint

    def test_get_install_hint_for_unknown_tools(self):
        """Unknown tools return generic hint."""
        with patch("shutil.which", return_value=None):
            tool = ExternalTool("CustomTool", "custom-tool")
            hint = tool.get_install_hint()
            assert "Install" in hint
            assert "PATH" in hint


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fake console scripts")
class TestAutomaticSkillSpectorVersion:
    """Automatic resolution requires a verified version at or above the supported floor."""

    @pytest.fixture
    def scanner_bin(self, tmp_path, monkeypatch):
        bindir = tmp_path / "bin"
        bindir.mkdir()
        monkeypatch.setenv("PATH", str(bindir))
        monkeypatch.setenv("SKILLEVALUATOR_RUNTIME_DIR", str(tmp_path / "runtime"))
        monkeypatch.delenv("SKILLEVALUATOR_SKILLSPECTOR_PATH", raising=False)
        monkeypatch.setattr(sys, "executable", str(bindir / "python"))
        # Provisioning has its own checksum/download tests. Keep selection offline.
        monkeypatch.setattr(tool_runner, "ensure_skillspector_wheel", lambda: None)
        monkeypatch.setattr(tool_runner, "_packaged_uv", lambda: None)
        uv = bindir / "uv"
        uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        uv.chmod(0o755)
        return bindir

    @staticmethod
    def _scanner(bindir, version_output, version_exit=0):
        scanner = bindir / "skillspector"
        scanner.write_text(
            '#!/bin/sh\nif [ "$1" = "--version" ]; then\n'
            f"  printf '%s\\n' '{version_output}'\n  exit {version_exit}\n"
            "fi\nprintf 'direct scanner\\n'\n"
        )
        scanner.chmod(0o755)
        return scanner

    @pytest.mark.parametrize(
        ("version_output", "version_exit"),
        [
            ("SkillSpector v2.11.2", 0),
            ("SkillSpector v2.13.7", 0),
            ("SkillSpector v2.13.10", 0),
            ("SkillSpector v2.15.0rc1", 0),
            ("SkillSpector v2.14.0-invalid", 0),
            ("version unavailable", 0),
            ("SkillSpector v2.14.0", 2),
            ("SkillSpector v2.14.0rc1", 0),
            ("SkillSpector v2.14.0_rc1", 0),
            ("SkillSpector v2.14.0.post1", 0),
            ("SkillSpector v2.14.0+local", 0),
            ("Dependency foo 2.14.0 initialized; scanner version unavailable", 0),
            ("SkillSpector v2.14.0\nSkillSpector v2.11.2", 0),
        ],
    )
    def test_unsupported_or_unverified_version_runs_pinned_wheel(
        self, scanner_bin, version_output, version_exit, caplog, monkeypatch
    ):
        scanner = self._scanner(scanner_bin, version_output, version_exit)
        monkeypatch.setattr(tool_runner.logger, "propagate", True)

        tool = ExternalTool("SkillSpector", "skillspector", managed=True)
        result = tool.run(["scan", "target"], log_command=False)

        assert result.success
        assert result.exit_code == 0
        assert result.stdout.splitlines() == [
            "tool",
            "run",
            "--quiet",
            "--from",
            str(scanner_bin.parent / "runtime/skillspector/2.14.0/skillspector-2.14.0-py3-none-any.whl"),
            "skillspector",
            "scan",
            "target",
        ]
        assert tool.path == str(scanner_bin / "uv")
        assert tool.version == "2.14.0"
        assert tool.resolution_source == "uv tool run"
        assert str(scanner) in caplog.text
        assert "2.14.0" in caplog.text
        assert "plain X.Y.Z release" in caplog.text

    def test_constructor_refresh_and_path_lookup_do_not_launch_scanner(self, scanner_bin):
        scanner = self._scanner(scanner_bin, "SkillSpector v2.14.0")
        marker = scanner_bin / "launched"
        scanner.write_text(scanner.read_text().replace("#!/bin/sh\n", f"#!/bin/sh\n: > '{marker}'\n"))

        tool = ExternalTool("SkillSpector", "skillspector", managed=True)
        tool.refresh()

        assert tool.path == str(scanner)
        assert tool.is_available
        assert not marker.exists()
        assert tool.run(["scan", "target"], log_command=False).success
        assert marker.exists()

    def test_fresh_module_import_does_not_launch_scanner(self, scanner_bin, monkeypatch):
        scanner = self._scanner(scanner_bin, "SkillSpector v2.14.0")
        marker = scanner_bin / "import_launched"
        scanner.write_text(scanner.read_text().replace("#!/bin/sh\n", f"#!/bin/sh\n: > '{marker}'\n"))
        calls = []
        real_popen = tool_runner.subprocess.Popen

        def popen(argv, *args, **kwargs):
            calls.append(argv)
            return real_popen(argv, *args, **kwargs)

        monkeypatch.setattr(tool_runner.subprocess, "Popen", popen)
        name = "skillevaluator.utils._tool_runner_import_test"
        spec = importlib.util.spec_from_file_location(name, tool_runner.__file__)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)

        spec.loader.exec_module(module)

        assert module.Tools.skillspector.path == str(scanner_bin / "skillspector")
        assert calls == []
        assert not marker.exists()

    def test_lazy_probe_uses_sanitized_environment_and_caller_timeout(self, scanner_bin, monkeypatch):
        self._scanner(scanner_bin, "SkillSpector v2.14.0")
        monkeypatch.setenv("NVIDIA_API_KEY", "ambient-secret")
        real_run = tool_runner._run_subprocess
        calls = []

        def run(argv, **kwargs):
            calls.append((argv, kwargs))
            return real_run(argv, **kwargs)

        monkeypatch.setattr(tool_runner, "_run_subprocess", run)
        tool = ExternalTool("SkillSpector", "skillspector", managed=True)
        result = tool.run(
            ["scan", "target"],
            timeout=5,
            env={"PATH": str(scanner_bin), "NVIDIA_API_KEY": "requested-scan-secret"},
            replace_env=True,
            log_command=False,
        )

        assert result.success
        assert calls[0][0] == [str(scanner_bin / "skillspector"), "--version"]
        assert 0 < calls[0][1]["timeout"] <= 5
        assert calls[0][1]["env"] == {"PATH": str(scanner_bin)}
        assert calls[-1][1]["env"]["NVIDIA_API_KEY"] == "requested-scan-secret"

    @pytest.mark.parametrize("version", ["2.14.0", "2.14.10", "2.15.0"])
    def test_supported_version_uses_installed_scanner(self, scanner_bin, version):
        scanner = self._scanner(scanner_bin, f"SkillSpector v{version}")

        tool = ExternalTool("SkillSpector", "skillspector", managed=True)

        assert tool.run(["scan", "target"], log_command=False).stdout == "direct scanner\n"
        assert tool.path == str(scanner)
        assert tool.version == version
        assert tool.resolution_source == "automatic"

    def test_stale_scanner_falls_back_to_packaged_uv(self, scanner_bin, monkeypatch):
        self._scanner(scanner_bin, "SkillSpector v2.11.2")
        packaged_uv = scanner_bin / "packaged-uv"
        (scanner_bin / "uv").rename(packaged_uv)
        monkeypatch.setattr(tool_runner, "_packaged_uv", lambda: str(packaged_uv))

        tool = ExternalTool("SkillSpector", "skillspector", managed=True)
        result = tool.run(["scan", "target"], log_command=False)

        assert result.success
        assert result.exit_code == 0
        assert result.stdout.splitlines()[:4] == ["tool", "run", "--quiet", "--from"]
        assert result.stdout.splitlines()[4].endswith("/2.14.0/skillspector-2.14.0-py3-none-any.whl")
        assert tool.path == str(packaged_uv)
        assert tool.resolution_source == "uv tool run"

    def test_explicit_older_override_is_preserved(self, scanner_bin, monkeypatch):
        scanner = self._scanner(scanner_bin, "SkillSpector v2.11.2")
        monkeypatch.setenv("SKILLEVALUATOR_SKILLSPECTOR_PATH", str(scanner))

        tool = ExternalTool(
            "SkillSpector", "skillspector", override_env="SKILLEVALUATOR_SKILLSPECTOR_PATH", managed=True
        )

        assert tool.run(["scan", "target"], log_command=False).stdout == "direct scanner\n"
        assert tool.path == str(scanner.resolve())
        assert tool.version == "2.11.2"
        assert tool.resolution_source == "override:SKILLEVALUATOR_SKILLSPECTOR_PATH"

    @pytest.mark.parametrize("unavailable", ["uv", "runtime"])
    def test_unsupported_version_cannot_run_when_managed_runtime_unavailable(
        self, scanner_bin, monkeypatch, unavailable
    ):
        scanner = self._scanner(scanner_bin, "SkillSpector v2.11.2")
        if unavailable == "uv":
            (scanner_bin / "uv").unlink()
        else:
            monkeypatch.setattr(tool_runner, "managed_skillspector_wheel", lambda: None)

        tool = ExternalTool(
            "SkillSpector", "skillspector", override_env="SKILLEVALUATOR_SKILLSPECTOR_PATH", managed=True
        )
        result = tool.run(["scan", "target"], log_command=False)

        assert not tool.is_available
        assert not result.success
        assert result.exit_code == -1
        assert result.stdout == ""
        assert tool.configuration_error
        assert result.error_message == tool.configuration_error
        assert str(scanner) in tool.configuration_error
        assert "2.11.2" in tool.configuration_error
        assert "2.14.0" in tool.configuration_error
        assert "plain X.Y.Z release" in tool.configuration_error
        assert "uv" in tool.get_install_hint()
        assert "SKILLEVALUATOR_SKILLSPECTOR_PATH" in tool.get_install_hint()


class TestToolsRegistry:
    """Tests for Tools class (tool registry)."""

    def test_cvss_thresholds_match_severity_levels(self):
        """CVSS_THRESHOLDS contains all severity levels used by cvss_to_severity."""
        assert Severity.CRITICAL in CVSS_THRESHOLDS
        assert Severity.HIGH in CVSS_THRESHOLDS
        assert Severity.MEDIUM in CVSS_THRESHOLDS
        assert Severity.LOW in CVSS_THRESHOLDS


class TestToolResult:
    """Tests for ToolResult dataclass."""

    def test_success_result(self):
        """ToolResult captures successful execution."""
        result = ToolResult(
            success=True,
            stdout="output",
            stderr="",
            exit_code=0,
        )
        assert result.success is True
        assert result.stdout == "output"
        assert result.exit_code == 0
        assert result.error_message is None

    def test_failure_result_with_error_message(self):
        """ToolResult captures failed execution with error message."""
        result = ToolResult(
            success=False,
            stdout="",
            stderr="error",
            exit_code=1,
            error_message="Tool failed",
        )
        assert result.success is False
        assert result.error_message == "Tool failed"


def test_version_reports_pinned_release_for_managed_tools(tmp_path, monkeypatch):
    from skillevaluator.utils.scanner_install import GITLEAKS_VERSION
    from skillevaluator.utils.tool_runner import ExternalTool

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("SKILLEVALUATOR_RUNTIME_DIR", str(tmp_path / "rt"))
    assert ExternalTool("Gitleaks", "gitleaks", managed=True).version == GITLEAKS_VERSION


class TestPackagedUv:
    """SkillSpector provisioning after a plain ``pip install``: no uv on PATH."""

    @staticmethod
    def _skillspector() -> ExternalTool:
        return ExternalTool("skillspector", "skillspector", managed=True)

    def test_uv_dependency_ships_an_executable(self):
        """The ``uv`` base dependency installs a binary that the fallback resolves."""
        path = tool_runner._packaged_uv()

        assert path is not None
        assert Path(path).name in {"uv", "uv.exe"}
        assert os.access(path, os.X_OK)

    def test_missing_uv_package_or_binary_is_not_an_error(self, monkeypatch):
        import uv

        def not_found() -> str:
            raise uv._find_uv.UvNotFound("no uv binary")

        monkeypatch.setattr(uv, "find_uv_bin", not_found)
        assert tool_runner._packaged_uv() is None

        monkeypatch.setitem(sys.modules, "uv", None)
        assert tool_runner._packaged_uv() is None

    def test_skillspector_runs_through_packaged_uv_when_path_has_none(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SKILLEVALUATOR_RUNTIME_DIR", str(tmp_path / "rt"))
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.delenv("SKILLEVALUATOR_SKILLSPECTOR_PATH", raising=False)
        # The interpreter's own bin dir holds neither tool, as with ``pip install --user``.
        monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
        monkeypatch.setattr(tool_runner, "_packaged_uv", lambda: "/env/bin/uv")

        tool = self._skillspector()

        assert tool.is_available
        assert tool.path == "/env/bin/uv"
        assert tool.resolution_source == "uv tool run"
        assert tool._launch_args()[:2] == ("tool", "run")

    def test_uv_on_path_keeps_precedence_over_packaged_uv(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SKILLEVALUATOR_RUNTIME_DIR", str(tmp_path / "rt"))
        path_uv = tmp_path / "uv"
        path_uv.write_text("#!/bin/sh\n")
        path_uv.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
        monkeypatch.setattr(tool_runner, "_packaged_uv", lambda: "/env/bin/uv")

        assert self._skillspector().path == str(path_uv)

    def test_installed_skillspector_keeps_precedence_over_packaged_uv(self, tmp_path, monkeypatch):
        installed = tmp_path / "skillspector"
        installed.write_text("#!/bin/sh\n")
        installed.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
        monkeypatch.setattr(tool_runner, "_packaged_uv", lambda: "/env/bin/uv")

        tool = self._skillspector()

        assert tool.path == str(installed)
        assert tool.resolution_source == "automatic"

    def test_unavailable_when_no_uv_exists_anywhere(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
        monkeypatch.setattr(tool_runner, "_packaged_uv", lambda: None)

        tool = self._skillspector()

        assert not tool.is_available
        assert tool.get_install_hint().startswith("Install with: uv tool install ")


def test_version_parses_tool_output(tmp_path, monkeypatch):
    from skillevaluator.utils.tool_runner import ExternalTool

    tool = tmp_path / "bandit"
    tool.write_text("#!/bin/sh\necho 'bandit 1.9.4'\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert ExternalTool("Bandit", "bandit").version == "1.9.4"


@pytest.mark.parametrize(
    ("platform", "gitleaks", "semgrep"),
    [
        ("win32", "winget install Gitleaks.Gitleaks", "uv tool install semgrep"),
        ("darwin", "brew install gitleaks", "brew install semgrep"),
        ("linux", "go install github.com/zricethezav/gitleaks/v8@latest", "uv tool install semgrep"),
    ],
)
def test_scanner_install_hints_match_the_host_platform(monkeypatch, platform, gitleaks, semgrep):
    gitleaks_tool = ExternalTool("Gitleaks", "gitleaks")
    semgrep_tool = ExternalTool("Semgrep", "semgrep")
    monkeypatch.setattr(tool_runner.sys, "platform", platform)

    gitleaks_hint = gitleaks_tool.get_install_hint()
    semgrep_hint = semgrep_tool.get_install_hint()

    assert gitleaks in gitleaks_hint
    assert semgrep in semgrep_hint
    if platform != "darwin":
        assert "brew" not in gitleaks_hint + semgrep_hint
