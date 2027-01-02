# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External tool execution utilities.

Provides reusable patterns for running external CLI tools, parsing their
JSON output, and handling errors consistently.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packaging.version import Version

from skillevaluator.logging_config import get_logger
from skillevaluator.models.result import Severity
from skillevaluator.models.skill import SEMVER_RE
from skillevaluator.utils.scanner_install import (
    GITLEAKS_VERSION,
    SKILLSPECTOR_PYTHON,
    SKILLSPECTOR_UV_ENV,
    SKILLSPECTOR_VERSION,
    SKILLSPECTOR_WHEEL_URL,
    ensure_gitleaks,
    ensure_skillspector_wheel,
    gitleaks_platform,
    managed_gitleaks_path,
    managed_skillspector_wheel,
    skillspector_uv_run_args,
)

logger = get_logger(__name__)

# CVSSv3 score thresholds for CVE severity mapping
CVSS_THRESHOLDS: dict[Severity, float] = {
    Severity.CRITICAL: 9.0,
    Severity.HIGH: 7.0,
    Severity.MEDIUM: 4.0,
    Severity.LOW: 0.1,
}

# Gitleaks normally uses exit 1 for both findings and operational errors.
# Every invocation overrides the findings code so those states are distinct.
GITLEAKS_FINDINGS_EXIT_CODE = 10

# Gitleaks, Grype, Trivy and Claude Code write UTF-8 in every locale, Semgrep does on Windows.
_UTF8_OUTPUT_COMMANDS = {"gitleaks", "grype", "trivy", "claude"} | ({"semgrep"} if os.name == "nt" else set())

_MIN_SKILLSPECTOR_VERSION = Version(SKILLSPECTOR_VERSION)


def cvss_to_severity(score: float) -> Severity:
    """Convert CVSSv3 score to severity level."""
    if score >= CVSS_THRESHOLDS[Severity.CRITICAL]:
        return Severity.CRITICAL
    if score >= CVSS_THRESHOLDS[Severity.HIGH]:
        return Severity.HIGH
    if score >= CVSS_THRESHOLDS[Severity.MEDIUM]:
        return Severity.MEDIUM
    return Severity.LOW


def resolve_tool_path(command: str, *, prefer_interpreter_sibling: bool = False) -> str | None:
    """Resolve a tool binary from PATH and the interpreter's own bin dir.

    Isolated installs (``uv tool install``, ``pipx``) place the console
    scripts of bundled extras next to the interpreter, in a directory
    that is not on the user's PATH. Bundled scanners prefer that sibling
    location so an unrelated global executable cannot silently replace the
    version installed with SkillEvaluator. External tools such as Gitleaks
    retain normal PATH precedence.
    """
    if prefer_interpreter_sibling:
        if sys.executable:
            sibling = shutil.which(command, path=str(Path(sys.executable).parent))
            if sibling is not None:
                return sibling
        return shutil.which(command)

    path = shutil.which(command)
    if path is not None:
        return path
    if not sys.executable:
        return None
    return shutil.which(command, path=str(Path(sys.executable).parent))


def _packaged_uv() -> str | None:
    """Return the uv executable installed by SkillEvaluator's ``uv`` dependency.

    A ``pip install --user`` or ``--target`` layout puts it in a scripts
    directory that is neither on PATH nor next to the interpreter.
    """
    try:
        from uv import find_uv_bin

        return find_uv_bin()
    except (ImportError, OSError):
        return None


@dataclass
class ToolResult:
    """Result from running an external tool.

    ``success`` only means the process launched and ran to completion
    (no missing binary, timeout, or OS error) — NOT that the tool
    reported a clean scan. Callers must branch on ``exit_code`` to
    distinguish clean (usually 0) from findings (usually 1) from tool
    errors (anything else); treating an unexpected exit code as a clean
    result makes a crashed scanner indistinguishable from a passing one.
    """

    success: bool
    stdout: str
    stderr: str
    exit_code: int
    error_message: str | None = None
    managed_install_failed: bool = False


def _captured_text(value: str | bytes | None) -> str:
    """Normalize partial subprocess output without dropping undecodable bytes."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


_PROCESS_TREE_KILL_TIMEOUT_SECONDS = 10
_PROCESS_REAP_TIMEOUT_SECONDS = 5
_PIPE_CLOSE_GRACE_SECONDS = 0.25


def _windows_system_directory() -> Path:
    """Return the Windows system directory without consulting ambient environment."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_system_directory = kernel32.GetSystemDirectoryW
    get_system_directory.argtypes = [wintypes.LPWSTR, wintypes.UINT]
    get_system_directory.restype = wintypes.UINT
    buffer = ctypes.create_unicode_buffer(32768)
    length = get_system_directory(buffer, len(buffer))
    if length == 0:
        raise ctypes.WinError(ctypes.get_last_error())
    if length >= len(buffer):
        raise OSError("Windows system directory path exceeded the supported length")
    system_directory = Path(buffer.value)
    if not system_directory.is_absolute():
        raise OSError("Windows system directory was not absolute")
    return system_directory


def _verified_windows_taskkill_path(system_directory: Path | None = None) -> Path:
    """Resolve a regular, non-reparse taskkill executable inside System32."""
    if system_directory is None:
        system_directory = _windows_system_directory()
    if not system_directory.is_absolute():
        raise OSError("Windows system directory was not absolute")
    candidate = system_directory / "taskkill.exe"
    try:
        system_metadata = system_directory.lstat()
        candidate_metadata = candidate.lstat()
        resolved_system_directory = system_directory.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise OSError("Windows taskkill executable could not be verified") from exc

    reparse_attribute = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

    def is_reparse_point(metadata: os.stat_result) -> bool:
        return bool(getattr(metadata, "st_file_attributes", 0) & reparse_attribute)

    if (
        not stat.S_ISDIR(system_metadata.st_mode)
        or stat.S_ISLNK(system_metadata.st_mode)
        or is_reparse_point(system_metadata)
    ):
        raise OSError("Windows system directory could not be verified")
    if (
        not stat.S_ISREG(candidate_metadata.st_mode)
        or stat.S_ISLNK(candidate_metadata.st_mode)
        or is_reparse_point(candidate_metadata)
    ):
        raise OSError("Windows taskkill executable could not be verified")
    if resolved_candidate.parent != resolved_system_directory:
        raise OSError("Windows taskkill executable escaped the system directory")
    return resolved_candidate


class _SignalInterruptScope:
    """Coordinate signal deferral during process creation/cleanup and immediate PG kill on interrupt."""

    def __init__(self, on_consume: Any = None) -> None:
        self._defer = False
        self.pending = False
        self._on_consume = on_consume
        self._on_interrupt: Any = None

    def set_on_interrupt(self, on_interrupt: Any) -> None:
        self._on_interrupt = on_interrupt

    def notify_interrupt(self) -> None:
        if self._on_interrupt is not None:
            on_interrupt = self._on_interrupt
            self._on_interrupt = None
            on_interrupt()

    def defer(self) -> None:
        self._defer = True

    def _raise_deferred(self) -> Any:
        if self._on_consume is not None:
            self._on_consume()
        self.notify_interrupt()
        self._defer = False
        self.pending = False
        raise KeyboardInterrupt

    def arm(self) -> None:
        if self.pending:
            self._raise_deferred()
        self._defer = False
        if self.pending:
            self._raise_deferred()


@contextmanager
def _signals_raise_keyboard_interrupt(*, reraise_default: bool = False, defer_creation: bool = False) -> Any:
    """On main thread, turn default SIGTERM/SIGHUP into KeyboardInterrupt while a child runs."""
    names = [name for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)]
    if threading.current_thread() is not threading.main_thread() or not names:
        yield _SignalInterruptScope()
        return
    raised_signum: int | None = None
    raised_immediate = False
    sigint = getattr(signal, "SIGINT", None)
    previous: dict[int, Any] = {}
    previous_sigint: Any = None

    def _restore_sigint() -> None:
        nonlocal previous_sigint
        if sigint is not None and previous_sigint is not None:
            signal.signal(sigint, previous_sigint)
            previous_sigint = None

    def _mark_interrupt_raised() -> None:
        nonlocal raised_immediate
        raised_immediate = True

    scope = _SignalInterruptScope(on_consume=_mark_interrupt_raised)
    scope._defer = defer_creation

    def _handler(signum: int, _frame: object) -> None:
        nonlocal raised_signum, raised_immediate
        if raised_signum is None:
            raised_signum = signum
        if scope._defer:
            scope.pending = True
            return
        if not raised_immediate:
            raised_immediate = True
            scope.notify_interrupt()
            raise KeyboardInterrupt

    def _sigint_creation_handler(_signum: int, _frame: object) -> None:
        nonlocal raised_immediate
        if scope._defer:
            if not raised_immediate:
                scope.pending = True
            return
        if not raised_immediate:
            raised_immediate = True
            scope.notify_interrupt()
            raise KeyboardInterrupt

    try:
        for name in names:
            sig = getattr(signal, name)
            orig = signal.getsignal(sig)
            if orig is not signal.SIG_DFL:
                continue
            previous[sig] = orig
            signal.signal(sig, _handler)
        if defer_creation and sigint is not None and signal.getsignal(sigint) is signal.default_int_handler:
            previous_sigint = signal.default_int_handler
            signal.signal(sigint, _sigint_creation_handler)
        yield scope
    finally:
        scope._defer = True
        scope.set_on_interrupt(None)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        _restore_sigint()
        if reraise_default and raised_signum is not None:
            signal.raise_signal(raised_signum)
        elif scope.pending and not raised_immediate:
            raise KeyboardInterrupt


def _close_stream_quietly(stream: Any) -> None:
    with suppress(OSError, ValueError):
        stream.close()


def _close_process_pipes_bounded(process: subprocess.Popen[str], *, timeout: float) -> None:
    """Detach and close active pipes without waiting past the timeout on Windows readers."""
    deadline = time.monotonic() + max(0.0, timeout)
    for attr in ("stdin", "stdout", "stderr"):
        stream = getattr(process, attr, None)
        if stream is None:
            continue
        setattr(process, attr, None)
        if os.name != "nt":
            _close_stream_quietly(stream)
            continue
        closer = threading.Thread(target=_close_stream_quietly, args=(stream,), daemon=True)
        closer.start()
        remaining = deadline - time.monotonic()
        if remaining > 0:
            closer.join(timeout=remaining)


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    """Stop the child process and any descendants it spawned while un-reaped."""
    if process.returncode is not None:
        return

    if os.name == "posix":
        # Signal the entire process group led by the child while its PID is still
        # un-reaped, covering cases where the direct child exited but grandchildren remain.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.1)
            if process.returncode is not None:
                return
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except PermissionError:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                raise
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.kill()
        return

    if os.name == "nt":
        taskkill: subprocess.Popen[bytes] | None = None
        try:
            taskkill_path = _verified_windows_taskkill_path()
            taskkill = subprocess.Popen(
                [str(taskkill_path), "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            taskkill.wait(timeout=_PROCESS_TREE_KILL_TIMEOUT_SECONDS)
            if taskkill.returncode != 0:
                logger.warning(
                    "Windows taskkill exited with status %s for PID %s; falling back to direct child termination",
                    taskkill.returncode,
                    process.pid,
                )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning(
                "Windows taskkill failed for PID %s (%s); falling back to direct child termination",
                process.pid,
                exc,
            )
            if taskkill is not None and taskkill.poll() is None:
                taskkill.kill()
                with suppress(OSError, subprocess.SubprocessError):
                    taskkill.wait(timeout=_PROCESS_REAP_TIMEOUT_SECONDS)

    if process.poll() is None:
        process.kill()


def _run_subprocess(
    cmd: list[str],
    *,
    timeout: float,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    encoding: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` and clean up its process tree on timeouts or termination signals.

    On POSIX, runs the child in its own session (``start_new_session=True``)
    and converts ``SIGTERM``/``SIGHUP`` on the main thread into
    ``KeyboardInterrupt`` so the scanner process group is cleaned up. ``SIGQUIT``
    (Ctrl-\\) and descendants that leave the process group (``setsid``,
    ``setpgid``, double-fork) or detached/orphaned descendants on Windows are
    not stopped; ``SIGKILL`` to the caller's process group also does not reach
    the scanner or its descendants because the child runs in its own session.
    If any surviving process keeps ``stdout``/``stderr`` open, cleanup stops
    waiting after ``_PROCESS_REAP_TIMEOUT_SECONDS``.
    """
    launch_kwargs: dict[str, Any] = {}
    if os.name == "posix":
        launch_kwargs["start_new_session"] = True

    with (
        _signals_raise_keyboard_interrupt(reraise_default=True, defer_creation=True) as signal_scope,
        subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding=encoding,
            errors="replace",
            cwd=cwd,
            env=env,
            **launch_kwargs,
        ) as process,
    ):

        def _kill_active_process_group() -> None:
            if os.name == "posix" and process.returncode is None:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)

        try:
            signal_scope.set_on_interrupt(_kill_active_process_group)
            signal_scope.arm()
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            signal_scope.defer()
            try:
                _terminate_process_tree(process)
            except OSError as cleanup_exc:
                logger.warning(
                    "Failed to terminate timed-out scanner process tree for PID %s: %s",
                    process.pid,
                    cleanup_exc,
                )
            drain_deadline = time.monotonic() + _PROCESS_REAP_TIMEOUT_SECONDS
            try:
                drained_out, drained_err = process.communicate(timeout=max(0.0, drain_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                if process.poll() is None:
                    process.kill()
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=max(0.05, drain_deadline - time.monotonic()))
                _close_process_pipes_bounded(
                    process,
                    timeout=min(_PIPE_CLOSE_GRACE_SECONDS, max(0.05, drain_deadline - time.monotonic())),
                )
                drained_out, drained_err = None, None
            if drained_out is not None:
                exc.stdout = drained_out
            if drained_err is not None:
                exc.stderr = drained_err
            raise
        except BaseException:
            signal_scope.defer()
            try:
                _terminate_process_tree(process)
            except OSError as cleanup_exc:
                logger.warning(
                    "Failed to terminate interrupted scanner process tree for PID %s: %s",
                    process.pid,
                    cleanup_exc,
                )
            if process.poll() is None:
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=_PROCESS_REAP_TIMEOUT_SECONDS)
            if process.poll() is None:
                with suppress(OSError):
                    process.kill()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=_PROCESS_REAP_TIMEOUT_SECONDS)
            _close_process_pipes_bounded(process, timeout=_PIPE_CLOSE_GRACE_SECONDS)
            raise

    return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)


def _skillspector_version(stdout: str, stderr: str) -> str | None:
    """Read an unambiguous SkillSpector identity line, preserving release suffixes."""
    pattern = r"skillspector(?:,?\s+version)?\s+v?(\d+\.\d+\.\d+[A-Za-z0-9._+-]*)"
    versions = {
        match.group(1)
        for line in (stdout + "\n" + stderr).splitlines()
        if (match := re.fullmatch(pattern, line.strip(), flags=re.IGNORECASE))
    }
    return versions.pop() if len(versions) == 1 else None


class ExternalTool:
    """Wrapper for external CLI tools with consistent error handling.

    Provides automatic PATH lookup, installation hints, timeout handling,
    and structured result objects.
    """

    def __init__(
        self,
        name: str,
        command: str | None = None,
        *,
        prefer_interpreter_sibling: bool = False,
        override_env: str | None = None,
        managed: bool = False,
    ):
        """Initialize tool wrapper.

        Args:
            name: Human-readable tool name for error messages
            command: Command name to look up in PATH (defaults to name)
            prefer_interpreter_sibling: Prefer the executable installed next
                to SkillEvaluator's interpreter over a same-named PATH tool.
            override_env: Optional environment variable containing an explicit
                absolute executable path. Invalid overrides fail closed rather
                than silently falling back to another executable.
            managed: Provision the pinned SkillSpector wheel through
                ``uv tool run`` when the scanner is missing or its discovered
                version is unsupported or unverified. Provision the pinned
                Gitleaks binary when Gitleaks is missing.
        """
        self.name = name
        self.command = command or name
        self.override_env = override_env
        self._prefer_interpreter_sibling = prefer_interpreter_sibling
        self._managed = managed
        self.refresh()

    def refresh(self) -> None:
        """Resolve the executable again, e.g. after a managed install."""
        self.resolution_source = "automatic"
        self._configuration_error: str | None = None
        self._version: str | None = None
        self._uv_run: tuple[str, tuple[str, ...]] | None = None
        self._ensure: tuple[str, Callable[..., str | None]] | None = None
        self._skillspector_candidate: str | None = None
        # Why a probe did not accept the discovered SkillSpector.
        self.rejected_candidate: str | None = None
        override_env = self.override_env
        name = self.name

        override = os.environ.get(override_env, "").strip() if override_env else ""
        if override:
            candidate = Path(override)
            if not candidate.is_absolute() or not candidate.is_file() or not os.access(candidate, os.X_OK):
                self._path = None
                self._configuration_error = f"{override_env} must name an absolute executable file; got {override!r}"
            else:
                self._path = str(candidate.resolve())
                self.resolution_source = f"override:{override_env}"
                logger.warning("Using explicit %s executable override from %s: %s", name, override_env, self._path)
        else:
            self._path = resolve_tool_path(
                self.command,
                prefer_interpreter_sibling=self._prefer_interpreter_sibling,
            )
            if self._managed:
                if self._path is not None and self.command == "skillspector":
                    # Discovery must stay cheap and must never execute a PATH
                    # program during module import or unrelated CLI commands.
                    self._skillspector_candidate = self._path
                elif self._path is None:
                    self._resolve_managed()

    def _accept_skillspector_candidate(self, version: str | None, *, download: bool = True) -> bool:
        """Keep a supported plain X.Y.Z release or switch to the managed runtime."""
        if version is not None and SEMVER_RE.fullmatch(version) and Version(version) >= _MIN_SKILLSPECTOR_VERSION:
            return True
        detail = self.rejected_candidate = (
            f"Automatically discovered SkillSpector {version or '(version could not be verified)'} "
            f"at {self._path}; expected a plain X.Y.Z release >= {SKILLSPECTOR_VERSION}"
        )
        self._path = None
        self._version = None
        self._resolve_managed()
        override = self.override_env or "SKILLEVALUATOR_SKILLSPECTOR_PATH"
        if self._path is not None:
            logger.warning(
                "%s. %sSet %s to an absolute executable path for an intentional override.",
                detail,
                # Without a download, the managed runtime may not be there to use.
                "Using the managed runtime via uv tool run. " if download else "",
                override,
            )
        else:
            self._configuration_error = (
                f"{detail}. The pinned runtime requires uv and a valid SKILLEVALUATOR_RUNTIME_DIR; "
                f"install uv or correct the runtime directory, or set {override} to an absolute executable path "
                "for an intentional override."
            )
            logger.warning("%s", self._configuration_error)
        return False

    def _resolve_managed(self) -> None:
        if self.command == "skillspector":
            # A uv on PATH keeps precedence; the packaged one covers a plain pip install.
            uv = resolve_tool_path("uv") or _packaged_uv()
            wheel = managed_skillspector_wheel()
            if uv is not None and wheel is not None:
                self._path = uv
                self._uv_run = (uv, skillspector_uv_run_args(wheel))
                self._ensure = (uv, ensure_skillspector_wheel)
                self.resolution_source = "uv tool run"
        elif self.command == "gitleaks":
            binary = managed_gitleaks_path()
            if binary is not None and gitleaks_platform() is not None:
                self._path = str(binary)
                self._ensure = (self._path, ensure_gitleaks)
                self.resolution_source = "managed"

    def _launch_args(self) -> tuple[str, ...]:
        if self._uv_run is not None and self._path == self._uv_run[0]:
            return self._uv_run[1]
        return ()

    @property
    def is_available(self) -> bool:
        """Check if tool is available in PATH."""
        return self._path is not None

    @property
    def path(self) -> str | None:
        """Get full path to tool binary."""
        return self._path

    @property
    def version(self) -> str | None:
        """The pinned release for managed installs, otherwise what the tool's version command reports."""
        if self._skillspector_candidate is not None and self._skillspector_candidate == self._path:
            self.run(["--version"], timeout=30, log_command=False)
        if self.resolution_source == "uv tool run":
            return SKILLSPECTOR_VERSION
        if self.resolution_source == "managed":
            return GITLEAKS_VERSION
        if self._path is None:
            return None
        if self._version is None:
            argv = [self._path, "version" if self.command == "gitleaks" else "--version"]
            options = {}
            if self.command == "skillspector":
                from skillevaluator.skillspector_cli import skillspector_process_env

                options["env"] = skillspector_process_env()
            try:
                proc = _run_subprocess(argv, timeout=30, **options)
            except (OSError, subprocess.SubprocessError):
                proc = None
            if self.command == "skillspector":
                self._version = (
                    _skillspector_version(proc.stdout or "", proc.stderr or "")
                    if proc is not None and proc.returncode == 0
                    else ""
                ) or ""
            else:
                match = proc and (
                    re.search(r"\d+\.\d+(?:\.\d+)?", proc.stdout or "")
                    or re.search(r"\d+\.\d+(?:\.\d+)?", proc.stderr or "")
                )
                self._version = match.group(0) if match else ""
        return self._version or None

    @property
    def configuration_error(self) -> str | None:
        """Return why executable selection could not satisfy the scanner configuration."""
        return self._configuration_error

    def get_install_hint(self) -> str:
        """Get installation hint for this tool."""
        if self._configuration_error:
            return self._configuration_error
        bundled_scanner_hint = (
            "Bundled with SkillEvaluator — reinstall with: "
            'uv tool install --reinstall "skillevaluator @ git+https://github.com/NVIDIA/SkillEvaluator.git"'
        )
        security_extra_hint = (
            "Bundled with the security extra — reinstall with: "
            'uv tool install "skillevaluator[all] @ git+https://github.com/NVIDIA/SkillEvaluator.git"'
        )
        gitleaks_go = "go install github.com/zricethezav/gitleaks/v8@latest"
        skillspector_hint = f'Install with: uv tool install --python "{SKILLSPECTOR_PYTHON}" {SKILLSPECTOR_WHEEL_URL}'
        if sys.platform == "win32":
            gitleaks_hint = f"Install with: winget install Gitleaks.Gitleaks or {gitleaks_go}"
            semgrep_hint = "Optional; install separately with: uv tool install semgrep"
            # PowerShell can invoke a batch shim, so pass the range through the environment.
            skillspector_hint = (
                "Install in PowerShell with: & { $previousUvPython = $env:UV_PYTHON; "
                f"try {{ $env:UV_PYTHON = '{SKILLSPECTOR_PYTHON}'; uv tool install {SKILLSPECTOR_WHEEL_URL} }} "
                "finally { $env:UV_PYTHON = $previousUvPython } }"
            )
        elif sys.platform == "darwin":
            gitleaks_hint = f"Install with: brew install gitleaks or {gitleaks_go}"
            semgrep_hint = "Optional; install separately with: brew install semgrep or uv tool install semgrep"
        else:
            gitleaks_hint = (
                f"Install with: {gitleaks_go}, or a release binary from https://github.com/gitleaks/gitleaks/releases"
            )
            semgrep_hint = "Optional; install separately with: uv tool install semgrep"
        hints = {
            "gitleaks": gitleaks_hint,
            "pip-audit": security_extra_hint,
            "safety": "Optional secondary scanner; install separately with: uv tool install safety",
            "bandit": bundled_scanner_hint,
            "semgrep": semgrep_hint,
            "skillspector": skillspector_hint,
            "skillevaluator": (
                'Install with: uv tool install "skillevaluator[all] @ git+https://github.com/NVIDIA/SkillEvaluator.git"'
            ),
        }
        return hints.get(self.command, f"Install {self.name} and ensure it's in PATH")

    def run(
        self,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout: int = 120,
        log_command: bool = True,
        env: Mapping[str, str] | None = None,
        replace_env: bool = False,
        download: bool = True,
    ) -> ToolResult:
        """Execute tool with given arguments.

        Args:
            args: Command arguments (tool path prepended automatically)
            cwd: Working directory for command
            timeout: Timeout in seconds
            log_command: Whether to log the command being run
            env: Extra environment variables merged over the parent
                environment for this invocation only
            replace_env: Use ``env`` as the complete child environment instead
                of merging it over the parent. Use this for credential-isolated
                subprocesses.
            download: Whether a managed scanner that is not set up may be
                downloaded first. When False, it is a managed install failure.

        Returns:
            ToolResult with stdout, stderr, and error info
        """
        child_env = dict(env or {}) if replace_env else ({**os.environ, **env} if env else None)
        requested_timeout = timeout
        if self._skillspector_candidate is not None and self._skillspector_candidate == self._path:
            from skillevaluator.skillspector_cli import skillspector_process_env

            self._skillspector_candidate = None
            started = time.monotonic()
            try:
                probe = _run_subprocess(
                    [self._path, "--version"],
                    timeout=min(30, timeout),
                    env=skillspector_process_env(child_env),
                )
            except (OSError, subprocess.SubprocessError):
                probe = None
            version = (
                _skillspector_version(probe.stdout or "", probe.stderr or "")
                if probe is not None and probe.returncode == 0
                else None
            )
            self._version = version or ""
            if self._accept_skillspector_candidate(version, download=download) and args == ["--version"]:
                return ToolResult(True, probe.stdout or "", probe.stderr or "", probe.returncode)
            timeout -= time.monotonic() - started

        if not self.is_available:
            return ToolResult(
                success=False,
                stdout="",
                stderr="",
                exit_code=-1,
                error_message=self.configuration_error or f"{self.name} not installed. {self.get_install_hint()}",
            )
        if timeout <= 0:
            return ToolResult(
                False, "", "", -1, error_message=f"{self.name} timed out after {requested_timeout} seconds"
            )

        launch_args = self._launch_args()
        if self._ensure is not None and self._path == self._ensure[0]:
            ensure = self._ensure[1]
            if error := ensure() if download else ensure(download=False):
                return ToolResult(
                    success=False, stdout="", stderr="", exit_code=-1, error_message=error, managed_install_failed=True
                )
        if launch_args and not download:
            # The wheel alone is not enough: uv also fetches its dependencies and a Python.
            launch_args = ("--offline", *launch_args)

        executable = self._path
        if cwd is not None and not Path(executable).is_absolute():
            # A relative executable would otherwise be looked up below *cwd*
            # instead of the directory it was found from.
            executable = str(Path.cwd() / executable)
        cmd = [executable, *launch_args, *args]
        if launch_args:
            child_env = {**(os.environ if child_env is None else child_env), **SKILLSPECTOR_UV_ENV}

        if log_command:
            logger.info(f"Running {self.name}: {' '.join(cmd[:5])}...")

        try:
            # Text mode decodes with Python's selected codec (the locale codec,
            # or UTF-8 in UTF-8 mode), which Python scanners write by default. A
            # strict decode of bytes outside that codec (a Windows traceback
            # with a CJK path, for example) raises UnicodeDecodeError in the
            # reader thread and leaves proc.stdout/stderr as None, so replace
            # undecodable bytes instead of failing.
            proc = _run_subprocess(
                cmd,
                timeout=timeout,
                cwd=cwd,
                env=child_env,
                encoding="utf-8" if self.command in _UTF8_OUTPUT_COMMANDS else None,
            )
            return ToolResult(
                success=True,
                stdout=_captured_text(proc.stdout),
                stderr=_captured_text(proc.stderr),
                exit_code=proc.returncode,
            )

        except subprocess.TimeoutExpired as exc:
            return ToolResult(
                success=False,
                stdout=_captured_text(exc.stdout),
                stderr=_captured_text(exc.stderr),
                exit_code=-1,
                error_message=f"{self.name} timed out after {requested_timeout} seconds",
            )
        except FileNotFoundError:
            return ToolResult(
                success=False,
                stdout="",
                stderr="",
                exit_code=-1,
                error_message=f"{self.name} binary not found in PATH",
            )
        except OSError as e:
            return ToolResult(
                success=False,
                stdout="",
                stderr="",
                exit_code=-1,
                error_message=f"{self.name} execution failed: {e}",
            )


def parse_json_output(output: str, on_error: str | None = None) -> dict | list | None:
    """Parse JSON output from external tool.

    Args:
        output: Raw stdout from tool
        on_error: Optional message to check for in non-JSON output

    Returns:
        Parsed JSON data or None if parsing fails
    """
    if not output or not output.strip():
        return None

    try:
        return json.loads(output)
    except json.JSONDecodeError:
        if on_error and on_error in output:
            return {}
        return None


def create_temp_config(content: str, suffix: str = ".toml") -> Path:
    """Create a temporary configuration file for external tool configs.

    Caller is responsible for cleanup; consider using contextlib for scoped lifetime.

    Args:
        content: Configuration file content
        suffix: File extension (default: .toml for Gitleaks)

    Returns:
        Path to temporary file
    """
    fd, path_str = tempfile.mkstemp(suffix=suffix, prefix="skillevaluator_")
    os.close(fd)
    config_path = Path(path_str)
    config_path.write_text(content)
    return config_path


class _DeferredTool:
    """Build an ``ExternalTool`` on first access so importing the CLI does not log."""

    def __init__(self, *args, **kwargs) -> None:
        self._args = args
        self._kwargs = kwargs
        self._name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, _obj: object, owner: type | None = None) -> ExternalTool:
        if owner is None:
            raise AttributeError(self._name)
        tool = ExternalTool(*self._args, **self._kwargs)
        setattr(owner, self._name, tool)
        return tool


class Tools:
    """Registry of external tools.

    Provides pre-configured ExternalTool instances for security scanning
    tools and evaluation tools used by SkillEvaluator validators.
    """

    gitleaks = _DeferredTool("Gitleaks", "gitleaks", managed=True)
    pip_audit = _DeferredTool("pip-audit", "pip-audit", prefer_interpreter_sibling=True)
    safety = _DeferredTool("Safety", "safety")
    bandit = _DeferredTool(
        "Bandit",
        "bandit",
        prefer_interpreter_sibling=True,
        override_env="SKILLEVALUATOR_BANDIT_PATH",
    )
    semgrep = _DeferredTool(
        "Semgrep",
        "semgrep",
        prefer_interpreter_sibling=True,
        override_env="SKILLEVALUATOR_SEMGREP_PATH",
    )
    skillspector = _DeferredTool(
        "skillspector",
        "skillspector",
        prefer_interpreter_sibling=True,
        override_env="SKILLEVALUATOR_SKILLSPECTOR_PATH",
        managed=True,
    )
