# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 scanner and Tier 2 provider readiness behind ``doctor --tier``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner
from rich.console import Console

from skillevaluator import doctor as readiness
from skillevaluator.cli import cli
from skillevaluator.constants import CONTENT_DEDUP_LLM_MAX_TOKENS
from skillevaluator.utils import scanner_install, tool_runner
from skillevaluator.utils.tool_runner import ExternalTool, Tools

_SCANNERS = ("skillspector", "gitleaks", "bandit", "semgrep", "pip_audit")
_VERSION_OUTPUT = {
    "skillspector": "SkillSpector v2.11.2\n",
    "gitleaks": "8.21.2\n",
    "bandit": "bandit 1.9.4\n  python version = 3.12.13\n",
    "semgrep": "1.166.0\n",
    "pip-audit": "pip-audit 2.10.1\n",
}
_PROVIDER_ENV = (
    "SKILL_EVAL_LLM_PROVIDER",
    "SKILL_EVAL_LLM_MODEL",
    "SKILL_EVAL_LLM_API_KEY",
    "SKILL_EVAL_LLM_BASE_URL",
    "SKILL_EVAL_EMBEDDING_PROVIDER",
    "SKILL_EVAL_EMBEDDING_MODEL",
    "SKILL_EVAL_EMBEDDING_API_KEY",
    "SKILL_EVAL_EMBEDDING_BASE_URL",
    "NVIDIA_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "SKILLSPECTOR_PROVIDER",
)
# Runner markers that make a local CLI provider refuse to run.
_CI_ENV = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "JENKINS_URL",
    "TF_BUILD",
    "BUILDKITE",
    "TEAMCITY_VERSION",
    "CODEBUILD_BUILD_ID",
)


def _rows(**options) -> dict[str, tuple[str, str]]:
    return {name: (status, detail) for name, status, detail in readiness.readiness_rows(**options)}


@pytest.fixture
def scanners(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Resolve every scanner to a fake path and answer its version probe in-process."""
    for name in _SCANNERS:
        tool = getattr(Tools, name)
        monkeypatch.setattr(tool, "_path", f"/doctor-tools/{tool.command}")
        monkeypatch.setattr(tool, "_configuration_error", None)
        monkeypatch.setattr(tool, "resolution_source", "automatic")
    output = dict(_VERSION_OUTPUT)
    calls: list[tuple[list[str], dict]] = []

    def run(command, **kwargs):
        calls.append((list(command), kwargs))
        name = command[0].rsplit("/", 1)[-1]
        return subprocess.CompletedProcess(command, 0, stdout=output[name], stderr="")

    monkeypatch.setattr(tool_runner, "_run_subprocess", run)
    # Tier 1 readiness is static: it passes with no provider configured.
    for name in _PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
    return SimpleNamespace(calls=calls, output=output)


@pytest.mark.parametrize(
    ("checks", "commands"),
    [
        (None, ["skillspector", "bandit", "semgrep", "gitleaks"]),
        ("security", ["skillspector"]),
        ("code", ["bandit", "semgrep", "gitleaks"]),
        ("deps,security", ["skillspector", "pip-audit"]),
    ],
)
def test_tier1_probes_each_scanner_the_selected_checks_run(scanners, checks, commands) -> None:
    assert readiness.doctor(tier="1", checks=checks, timeout=4) == 0

    assert [call[0] for call in scanners.calls] == [
        [f"/doctor-tools/{name}", "version" if name == "gitleaks" else "--version"] for name in commands
    ]
    assert all(call[1]["timeout"] == 4 for call in scanners.calls)


@pytest.mark.parametrize(
    ("interpreter", "beside"),
    [("/other/python", ""), ("/doctor-tools/python", " (next to SkillEvaluator's Python)")],
)
def test_tier1_reports_each_scanner_version_and_path(scanners, monkeypatch, interpreter, beside) -> None:
    monkeypatch.setattr(sys, "executable", interpreter)

    rows = _rows(tier="1", checks="security,code-integrity,dependency")

    assert rows == {
        "CLI package": rows["CLI package"],
        "SkillSpector": ("pass", f"2.11.2 at /doctor-tools/skillspector{beside}"),
        "Bandit": ("pass", f"1.9.4 at /doctor-tools/bandit{beside}"),
        "Semgrep": ("pass", f"1.166.0 at /doctor-tools/semgrep{beside}"),
        "Gitleaks": ("pass", f"8.21.2 at /doctor-tools/gitleaks{beside}"),
        "pip-audit": ("pass", f"2.10.1 at /doctor-tools/pip-audit{beside}"),
    }


def test_tier1_checks_without_scanners_report_nothing_to_probe(scanners) -> None:
    rows = _rows(tier="1", checks="schema,pii,quality")

    assert rows["Tier 1 scanners"][0] == "pass"
    assert scanners.calls == []


def test_tier1_version_probes_keep_credentials_out_of_skillspector(scanners, monkeypatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "secret-canary")
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")

    assert readiness.doctor(tier="1", checks="security,code") == 0

    environments = {call[0][0].rsplit("/", 1)[-1]: call[1]["env"] for call in scanners.calls}
    assert "secret-canary" not in environments["skillspector"].values()
    assert "NVIDIA_API_KEY" not in environments["skillspector"]
    # The semgrep probe skips Semgrep's network update check, as the scan does.
    assert environments["semgrep"]["SEMGREP_ENABLE_VERSION_CHECK"] == "0"
    assert environments["bandit"] is None


@pytest.fixture
def agent_clis(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Outside CI, resolve every agent CLI the tests ask for; return the names looked up."""
    from skillevaluator.validators import security

    for name in _CI_ENV:
        monkeypatch.delenv(name, raising=False)
    lookups: list[str] = []

    def which(name: str, path: str | None = None) -> str:
        lookups.append(name)
        return _agent_cli_path(name)

    monkeypatch.setattr(security.shutil, "which", which)
    return lookups


def _agent_cli_path(name: str) -> str:
    # Absolute on every platform, as an installed CLI resolves.
    return str(Path("/agent-clis", name).absolute())


@pytest.mark.parametrize(("provider", "binary"), [("claude_cli", "claude"), ("opencode_cli", "opencode")])
def test_tier1_reports_a_local_cli_provider_without_claiming_a_login(
    scanners, agent_clis, monkeypatch, provider, binary
) -> None:
    monkeypatch.setenv("SKILLSPECTOR_PROVIDER", provider)

    assert readiness.doctor(tier="1", checks="security") == 0

    status, detail = _rows(tier="1", checks="security")["SkillSpector LLM provider"]
    assert status == "pass"
    # The row never claims an OpenCode version that SkillSpector accepts.
    unchecked = {
        "claude_cli": "not checked here",
        "opencode_cli": "login and OpenCode version not checked here; SkillSpector accepts only releases it has verified",
    }[provider]
    assert detail == (
        f"{provider}: {binary} at {_agent_cli_path(binary)}; uses that CLI's own login ({unchecked}), "
        "no API key is forwarded by SkillEvaluator"
    )
    assert set(agent_clis) == {binary}
    # The agent CLI is located, never started: only the scanner's version probe runs.
    assert {call[0][0] for call in scanners.calls} == {"/doctor-tools/skillspector"}


def test_tier1_warns_when_the_local_cli_is_not_installed(scanners, agent_clis, monkeypatch) -> None:
    from skillevaluator.validators import security

    monkeypatch.setenv("SKILLSPECTOR_PROVIDER", "claude_cli")
    monkeypatch.setattr(security.shutil, "which", lambda *_args, **_kwargs: None)

    # The static scan does not use the provider, so readiness still passes.
    assert readiness.doctor(tier="1", checks="security") == 0
    assert _rows(tier="1", checks="security")["SkillSpector LLM provider"] == (
        "warn",
        "claude_cli: claude not found on PATH; --llm security analysis cannot run",
    )


@pytest.mark.skipif(os.name != "posix", reason="installs a POSIX executable")
@pytest.mark.parametrize("entry", ["bin", ""], ids=["relative", "empty"])
def test_tier1_warns_when_the_local_cli_resolves_inside_the_current_directory(
    scanners, monkeypatch, tmp_path, entry
) -> None:
    """A skill opened in the shell could supply that CLI, so the scan would not use it either."""
    for name in _CI_ENV:
        monkeypatch.delenv(name, raising=False)
    installed = tmp_path / "installed"
    for directory in (tmp_path / "skill" / entry, installed):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "claude").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (directory / "claude").chmod(0o755)
    monkeypatch.chdir(tmp_path / "skill")
    monkeypatch.setenv("SKILLSPECTOR_PROVIDER", "claude_cli")
    monkeypatch.setenv("PATH", os.pathsep.join([entry, str(installed)]))

    assert readiness.doctor(tier="1", checks="security") == 0
    assert _rows(tier="1", checks="security")["SkillSpector LLM provider"] == (
        "warn",
        "claude_cli: the claude on PATH resolves through a relative PATH entry or the current directory "
        "and is not used; --llm security analysis cannot run",
    )

    # The same installation, reached through an absolute entry only, is accepted.
    monkeypatch.setenv("PATH", str(installed))
    status, detail = _rows(tier="1", checks="security")["SkillSpector LLM provider"]
    assert status == "pass"
    assert f"claude at {installed / 'claude'};" in detail


def test_tier1_warns_that_a_local_cli_provider_is_refused_in_ci(scanners, agent_clis, monkeypatch) -> None:
    monkeypatch.setenv("SKILLSPECTOR_PROVIDER", "claude_cli")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    assert readiness.doctor(tier="1", checks="security") == 0
    assert _rows(tier="1", checks="security")["SkillSpector LLM provider"] == (
        "warn",
        "claude_cli runs on a local claude login and is refused in CI (GITHUB_ACTIONS is set); "
        "--llm needs an API-key provider here",
    )


@pytest.mark.parametrize(
    ("provider", "checks"),
    [
        (None, "security"),
        ("anthropic", "security"),
        ("gemini_cli", "security"),
        ("codex_cli", "security"),
        ("claude_cli", "code"),
    ],
)
def test_tier1_adds_no_provider_row_without_a_local_cli_provider_for_security(
    scanners, agent_clis, monkeypatch, provider, checks
) -> None:
    """An API-key adapter with no key is not probed, so it cannot fail readiness for a missing key."""
    if provider is not None:
        monkeypatch.setenv("SKILLSPECTOR_PROVIDER", provider)

    assert readiness.doctor(tier="1", checks=checks) == 0
    assert "SkillSpector LLM provider" not in _rows(tier="1", checks=checks)
    assert agent_clis == []


def test_tier1_reports_an_explicit_executable_override(scanners, monkeypatch, tmp_path) -> None:
    executable = tmp_path / "bandit"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("SKILLEVALUATOR_BANDIT_PATH", str(executable))
    monkeypatch.setattr(Tools, "bandit", ExternalTool("Bandit", "bandit", override_env="SKILLEVALUATOR_BANDIT_PATH"))

    rows = _rows(tier="1", checks="code")

    location = f"{executable.resolve()} (from SKILLEVALUATOR_BANDIT_PATH)"
    assert rows["Bandit"] == ("pass", f"1.9.4 at {location}")

    scanners.output["bandit"] = "bandit 1.9.3\n"

    # Reinstalling SkillEvaluator would not change which Bandit the override selects.
    assert _rows(tier="1", checks="code")["Bandit"] == (
        "fail",
        f"1.9.3 at {location} is older than the supported 1.9.4. "
        "Update that Bandit or unset SKILLEVALUATOR_BANDIT_PATH.",
    )


def _managed_scanners(
    scanners, monkeypatch, tmp_path, *, download_errors=None, installed=None
) -> dict[str, ExternalTool]:
    """No scanner is installed, so SkillSpector runs through uv and Gitleaks is the managed binary.

    *installed* replaces the executables that resolve and keeps the real install functions.
    """
    errors = download_errors or {}
    resolved = installed or {"uv": "/env/bin/uv"}
    monkeypatch.setenv("SKILLEVALUATOR_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(tool_runner, "resolve_tool_path", lambda command, **_kwargs: resolved.get(command))
    monkeypatch.setattr(tool_runner, "gitleaks_platform", lambda: ("linux", "x64"))
    if installed is None:
        # Without an error, the wheel and the binary are already in place and the probes download nothing.
        monkeypatch.setattr(tool_runner, "ensure_skillspector_wheel", lambda **_kwargs: errors.get("SkillSpector"))
        monkeypatch.setattr(tool_runner, "ensure_gitleaks", lambda **_kwargs: errors.get("Gitleaks"))
    scanners.output["uv"] = "SkillSpector v2.14.0\n"
    tools = {
        "SkillSpector": ExternalTool(
            "skillspector", "skillspector", override_env="SKILLEVALUATOR_SKILLSPECTOR_PATH", managed=True
        ),
        "Gitleaks": ExternalTool("Gitleaks", "gitleaks", managed=True),
    }
    monkeypatch.setattr(Tools, "skillspector", tools["SkillSpector"])
    monkeypatch.setattr(Tools, "gitleaks", tools["Gitleaks"])
    return tools


def test_tier1_reports_managed_provisioning_without_naming_an_override(scanners, monkeypatch, tmp_path) -> None:
    gitleaks = _managed_scanners(scanners, monkeypatch, tmp_path)["Gitleaks"]

    rows = _rows(tier="1", checks="security,code")

    assert rows["SkillSpector"] == ("pass", "2.14.0 at /env/bin/uv (uv tool run)")
    assert rows["Gitleaks"] == ("pass", f"8.21.2 at {gitleaks.path} (managed)")
    assert scanners.calls[0][0][:3] == ["/env/bin/uv", "tool", "run"]
    assert scanners.calls[0][0][-2:] == ["skillspector", "--version"]


def test_tier1_reports_source_selected_during_probe(scanners, monkeypatch) -> None:
    tool = Tools.skillspector

    def run(*args, **kwargs):
        tool._path = "/doctor-tools/uv"
        tool.resolution_source = "uv tool run"
        return tool_runner.ToolResult(True, "SkillSpector v2.14.0", "", 0)

    monkeypatch.setattr(tool, "run", run)

    assert _rows(tier="1", checks="security")["SkillSpector"] == (
        "pass",
        "2.14.0 at /doctor-tools/uv (uv tool run)",
    )


def _ran(stdout="", *, status=0, stderr="") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], status, stdout=stdout, stderr=stderr)


def _rejected(version, missing="") -> str:
    return (
        f"pinned release not installed{missing}. Automatically discovered SkillSpector {version} at "
        f"/old/skillspector; expected a plain X.Y.Z release >= {scanner_install.SKILLSPECTOR_VERSION}"
    )


@pytest.mark.parametrize("output", [["--json"], []], ids=["json", "table"])
@pytest.mark.parametrize(
    ("on_path", "uv", "reason"),
    [
        (None, None, "not installed"),
        (_ran("SkillSpector v2.11.2"), None, _rejected("2.11.2")),
        (_ran("SkillSpector v2.15.0rc1"), None, _rejected("2.15.0rc1")),
        (_ran("development build"), None, _rejected("(version could not be verified)")),
        (_ran("SkillSpector v2.14.0", status=1), None, _rejected("(version could not be verified)")),
        (subprocess.TimeoutExpired("skillspector", 30), None, _rejected("(version could not be verified)")),
        (
            _ran("SkillSpector v2.11.2"),
            _ran(status=2, stderr="hint: but uv is set to offline mode"),
            _rejected("2.11.2", " (uv needs a download to run it)"),
        ),
        (None, _ran("SkillSpector v2.14.0"), None),
    ],
)
def test_no_download_probes_without_entering_the_install_path(
    scanners, monkeypatch, tmp_path, output, on_path, uv, reason
) -> None:
    runtime = tmp_path / "runtime"
    wheel = runtime / "skillspector" / scanner_install.SKILLSPECTOR_VERSION / scanner_install.SKILLSPECTOR_WHEEL
    gitleaks = runtime / "gitleaks" / scanner_install.GITLEAKS_VERSION / "gitleaks"
    installed = {"uv": "/env/bin/uv"}
    launched = []
    if on_path is not None:
        installed["skillspector"] = "/old/skillspector"
        launched.append(["/old/skillspector", "--version"])
    if uv is not None:
        wheel.parent.mkdir(parents=True)
        wheel.write_bytes(b"wheel")
        monkeypatch.setattr(scanner_install, "SKILLSPECTOR_WHEEL_SHA256", hashlib.sha256(b"wheel").hexdigest())
        launched.append(["/env/bin/uv", "--offline", *scanner_install.skillspector_uv_run_args(wheel), "--version"])
    if reason is None:
        gitleaks.parent.mkdir(parents=True)
        gitleaks.touch(mode=0o755)
    before = sorted(runtime.rglob("*"))
    monkeypatch.setattr(scanner_install, "_download_verified", lambda *_args: pytest.fail("entered the install path"))
    tools = _managed_scanners(scanners, monkeypatch, runtime, installed=installed)
    answer = tool_runner._run_subprocess

    def run(command, **kwargs):
        done = answer(command, **kwargs)
        scripted = {"/old/skillspector": on_path, "/env/bin/uv": uv}.get(command[0]) or done
        if isinstance(scripted, Exception):
            raise scripted
        return scripted

    monkeypatch.setattr(tool_runner, "_run_subprocess", run)

    args = ["health-check", "--tier", "1", "--checks", "security,code", "--no-download", *output]
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == (1 if reason else 0), result.output
    # Nothing was downloaded, so the warning about a rejected SkillSpector must not claim a managed run.
    assert "Using the managed runtime" not in " ".join(result.output.split())
    shown = result.stdout
    if output:
        rows = json.loads(shown)["tiers"][0]["checks"]
        shown = "".join(row["check"] + row["status"] + row["detail"] for row in rows)
    expected = {
        "SkillSpector": "pass 2.14.0 at /env/bin/uv (uv tool run) Bandit",
        "Gitleaks": f"pass 8.21.2 at {gitleaks} (managed)",
    }
    if reason is not None:
        note = "A run without --no-download sets up the pinned release"
        expected = {
            "SkillSpector": f"fail {reason}. {note}. {tools['SkillSpector'].get_install_hint()} Bandit",
            "Gitleaks": f"fail not installed. {note}. {tools['Gitleaks'].get_install_hint()}",
        }
    # The table folds long details, so compare without whitespace.
    for label, row in expected.items():
        assert "".join(f"{label} {row}".split()) in "".join(shown.split())
    assert [call[0] for call in scanners.calls if "skillspector" in " ".join(call[0])] == launched
    assert sorted(runtime.rglob("*")) == before


@pytest.mark.parametrize(
    ("stderr", "needs_download"),
    [
        # What uv 0.13 prints with --offline. Releases such as 0.9 also wrap the lines.
        ("hint: A managed Python download is available for Python >=3.12, but uv is set to offline mode", True),
        ("hint: Packages were unavailable because\n      the network was disabled. When the network", True),
        ("cause: Network connectivity is disabled, but the requested data wasn't found in the cache: https://x", True),
        ("hint: A managed Python download is available, but Python downloads are set to 'never'", False),
        ("error: Failed to parse: `uv.toml`", False),
        ("ModuleNotFoundError: No module named 'yara'", False),
    ],
)
def test_uv_failure_blames_the_download_only_when_offline_mode_caused_it(
    scanners, monkeypatch, tmp_path, stderr, needs_download
) -> None:
    hint = _managed_scanners(scanners, monkeypatch, tmp_path)["SkillSpector"].get_install_hint()
    failed = subprocess.CompletedProcess([], 2, stdout="", stderr=stderr)
    monkeypatch.setattr(tool_runner, "_run_subprocess", lambda *_args, **_kwargs: failed)
    status_row = ("fail", "version probe exited with status 2; /env/bin/uv (uv tool run)")
    note = "not installed (uv needs a download to run it). A run without --no-download sets up the pinned release"

    row = _rows(tier="1", checks="security", no_download=True)["SkillSpector"]

    assert row == (("fail", f"{note}. {hint}") if needs_download else status_row)
    # A default run may download, so offline mode then comes from the user's own uv settings.
    assert _rows(tier="1", checks="security")["SkillSpector"] == status_row


def _validation_scanner_diagnostic(label, path) -> str:
    from skillevaluator.validators.secrets import SecretsValidator
    from skillevaluator.validators.security import SecurityValidator

    if label == "SkillSpector":
        result = SecurityValidator()._run_skillspector_once(path, original_root=path, use_llm=False)
        assert result.is_incomplete
        return result.errors[0]
    result = SecretsValidator()._validate_single_skill(path)
    assert result.is_incomplete
    return result.warnings[0]


@pytest.mark.parametrize(
    ("label", "error"),
    [
        ("SkillSpector", "couldn't download SkillSpector 2.14.0 (connection refused)"),
        ("Gitleaks", "couldn't download Gitleaks 8.30.0 (connection refused)"),
        ("SkillSpector", "SkillSpector install failed: [Errno 13] Permission denied: '/runtime/skillspector'"),
        ("Gitleaks", "Gitleaks install failed: [Errno 13] Permission denied: '/runtime/gitleaks'"),
        # The reason of a failed request can repeat the wording of a rejected download.
        ("Gitleaks", "couldn't download Gitleaks 8.30.0 (download exceeded the size limit)"),
    ],
)
def test_tier1_failed_managed_install_names_the_manual_install(scanners, monkeypatch, tmp_path, label, error) -> None:
    """Failed provisioning retains the diagnostic and manual installation command."""
    tools = _managed_scanners(scanners, monkeypatch, tmp_path, download_errors={label: error})

    rows = _rows(tier="1", checks="security,code")

    hint = tools[label].get_install_hint()
    assert hint.startswith("Install with: ")
    assert rows[label] == ("fail", f"{error}. {hint}")
    assert _rows(tier="1", checks="security,code", no_download=True)[label] == rows[label]
    assert _validation_scanner_diagnostic(label, tmp_path) == f"{error}. {hint}"
    # The download never completed, so nothing was launched for this scanner.
    assert all(call[0][0] != tools[label].path for call in scanners.calls)
    other = "Gitleaks" if label == "SkillSpector" else "SkillSpector"
    assert rows[other][0] == "pass"
    assert readiness.doctor(tier="1", checks="security,code") == 1


@pytest.mark.parametrize(
    ("label", "error"),
    [
        ("SkillSpector", "SkillSpector 2.14.0 download failed checksum verification"),
        ("Gitleaks", "Gitleaks 8.30.0 download failed checksum verification"),
        ("SkillSpector", "SkillSpector 2.14.0 download exceeded the size limit"),
        ("Gitleaks", "Gitleaks 8.30.0 download exceeded the size limit"),
    ],
)
def test_tier1_rejected_download_names_no_manual_install(scanners, monkeypatch, tmp_path, label, error) -> None:
    """A manual install does not check what it fetches against the pinned checksum."""
    tools = _managed_scanners(scanners, monkeypatch, tmp_path, download_errors={label: error})

    status, detail = _rows(tier="1", checks="security,code")[label]

    assert status == "fail"
    assert detail == f"{error}. No manual install is suggested for a download that fails this check. Try again later"
    assert "Install with" not in detail
    assert tools[label].get_install_hint() not in detail
    assert _validation_scanner_diagnostic(label, tmp_path) == error
    assert readiness.doctor(tier="1", checks="security,code") == 1


def test_tier1_probe_timeout_of_a_managed_scanner_adds_no_install_command(scanners, monkeypatch, tmp_path) -> None:
    """Reinstalling does not fix a slow probe of an already installed tool."""
    gitleaks = _managed_scanners(scanners, monkeypatch, tmp_path)["Gitleaks"]
    answer = tool_runner._run_subprocess

    def slow_gitleaks(command, **kwargs):
        if command[0] == gitleaks.path:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return answer(command, **kwargs)

    monkeypatch.setattr(tool_runner, "_run_subprocess", slow_gitleaks)

    assert _rows(tier="1", checks="code", timeout=4)["Gitleaks"] == ("fail", "Gitleaks timed out after 4 seconds")


@pytest.mark.parametrize("failure", ["missing", "malformed override", "timeout", "exit status"])
def test_tier1_scanner_failure_does_not_hide_other_scanners(scanners, monkeypatch, failure) -> None:
    if failure == "missing":
        monkeypatch.setattr(Tools.bandit, "_path", None)
    elif failure == "malformed override":
        monkeypatch.setenv("SKILLEVALUATOR_BANDIT_PATH", "relative/bandit")
        monkeypatch.setattr(
            Tools, "bandit", ExternalTool("Bandit", "bandit", override_env="SKILLEVALUATOR_BANDIT_PATH")
        )
    else:
        answer = tool_runner._run_subprocess

        def failing_bandit(command, **kwargs):
            if command[0].endswith("/bandit"):
                if failure == "timeout":
                    raise subprocess.TimeoutExpired(command, kwargs["timeout"], output="secret-canary")
                return subprocess.CompletedProcess(command, 2, stdout="secret-canary", stderr="secret-canary")
            return answer(command, **kwargs)

        monkeypatch.setattr(tool_runner, "_run_subprocess", failing_bandit)

    rows = _rows(tier="1", checks="code", timeout=4)

    status, detail = rows["Bandit"]
    assert status == "fail"
    assert "secret-canary" not in detail
    expected = {
        "missing": "not installed. Bundled with SkillEvaluator",
        "malformed override": "SKILLEVALUATOR_BANDIT_PATH must name an absolute executable file",
        "timeout": "Bandit timed out after 4 seconds",
        "exit status": "version probe exited with status 2",
    }[failure]
    assert expected in detail
    assert rows["Semgrep"][0] == rows["Gitleaks"][0] == "pass"
    assert readiness.doctor(tier="1", checks="code", timeout=4) == 1


_BESIDE = " (next to SkillEvaluator's Python)"


@pytest.mark.parametrize(
    ("command", "output", "exit_code", "beside", "expected"),
    [
        ("bandit", "bandit 1.9.4", 0, "", ("pass", "1.9.4 at {path}")),
        ("bandit", "bandit 1.9.3", 0, "", ("fail", "1.9.3 at {path} is older than the supported 1.9.4. {hint}")),
        # Only an override gets the advice to unset a variable.
        ("bandit", "bandit 1.9.3", 0, _BESIDE, ("fail", "1.9.3 at {path} is older than the supported 1.9.4. {hint}")),
        ("bandit", "bandit 1.9.4", 3, _BESIDE, ("fail", "version probe exited with status 3; {path}")),
        ("gitleaks", "v8.0.0", 0, "", ("pass", "8.0.0 at {path}")),
        ("gitleaks", "v7.6.1", 0, "", ("fail", "7.6.1 at {path} is older than the supported 8.0.0. {hint}")),
        ("semgrep", "development build", 0, "", ("warn", "version not reported; {path}")),
        ("semgrep", "development build", 0, _BESIDE, ("warn", "version not reported; {path}")),
    ],
)
def test_tier1_rejects_scanners_older_than_the_supported_release(
    scanners, monkeypatch, command, output, exit_code, beside, expected
) -> None:
    answer = tool_runner._run_subprocess
    path = f"/doctor-tools/{command}"
    monkeypatch.setattr(
        tool_runner,
        "_run_subprocess",
        lambda argv, **kw: _ran(output, status=exit_code) if argv[0] == path else answer(argv, **kw),
    )
    monkeypatch.setattr(sys, "executable", "/doctor-tools/python" if beside else "/other/python")

    row = _rows(tier="1", checks="code")[command.capitalize()]

    status, detail = expected
    assert row == (status, detail.format(path=path + beside, hint=getattr(Tools, command).get_install_hint()))
    assert readiness.doctor(tier="1", checks="code") == (status == "fail")


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), 3600.5, 1e300])
def test_readiness_rejects_a_timeout_outside_the_supported_range(timeout) -> None:
    with pytest.raises(ValueError, match="finite, positive and at most 3600 seconds"):
        readiness.readiness_rows(tier="1", timeout=timeout)


def test_readiness_only_covers_tiers_1_and_2() -> None:
    with pytest.raises(ValueError, match="tier 1 or 2"):
        readiness.readiness_rows(tier="3")


@pytest.fixture
def provider_api(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Route the real provider SDKs through an in-process transport."""
    for name in _PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-secret-canary")
    requests: list[httpx.Request] = []
    responses: dict[str, httpx.Response] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        endpoint = request.url.path.rsplit("/", 1)[-1]
        if endpoint in responses:
            return responses[endpoint]
        if endpoint == "embeddings":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "m",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.6, 0.8]}],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "probe",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            },
        )

    class _TransportClient(httpx.Client):
        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", _TransportClient)
    return SimpleNamespace(requests=requests, responses=responses)


def test_tier2_resolves_providers_offline_by_default(provider_api) -> None:
    rows = _rows(tier="2")

    assert rows["Embedding provider"] == ("pass", "nv_build / nvidia/nemotron-3.5-embed-1b")
    assert rows["LLM provider"][0] == "pass"
    assert rows["LLM provider"][1].startswith("nv_build / ")
    assert "Embedding model" not in rows
    assert provider_api.requests == []


def test_tier2_missing_provider_fails_without_network(provider_api, monkeypatch, capsys) -> None:
    monkeypatch.delenv("SKILL_EVAL_LLM_PROVIDER")
    monkeypatch.delenv("NVIDIA_API_KEY")

    assert readiness.doctor(tier="2", verify_models=True) == 1

    rows = _rows(tier="2", verify_models=True)
    assert rows["Embedding provider"][0] == rows["LLM provider"][0] == "fail"
    assert "No provider is configured" in rows["LLM provider"][1]
    assert "Embedding model" not in rows
    assert provider_api.requests == []


def test_tier2_without_the_extra_reports_it_missing(monkeypatch) -> None:
    monkeypatch.setattr(readiness, "_module_available", lambda _module: False)

    rows = _rows(tier="2", verify_models=True)

    assert rows["Tier 2 extra"][0] == "fail"
    assert "tier2" in rows["Tier 2 extra"][1]


def _request_timeouts(requests: list[httpx.Request]) -> list[dict[str, float]]:
    return [request.extensions["timeout"] for request in requests]


# 5.0 equals httpx's default client timeout, which the provider SDKs would
# replace with their own 600-second default unless the bound is passed through.
@pytest.mark.parametrize("timeout", [4.0, 5.0])
def test_tier2_live_probe_sends_one_bounded_request_per_model(provider_api, timeout) -> None:
    rows = _rows(tier="2", verify_models=True, timeout=timeout)

    assert rows["Embedding model"] == ("pass", "returned a 2-dimension vector")
    assert rows["Deduplication model"] == ("pass", "returned a chat completion")
    assert [request.url.path for request in provider_api.requests] == ["/v1/embeddings", "/v1/chat/completions"]
    bound = dict.fromkeys(("connect", "read", "write", "pool"), timeout)
    assert _request_timeouts(provider_api.requests) == [bound, bound]
    chat = json.loads(provider_api.requests[1].content)
    assert chat["model"] == rows["LLM provider"][1].split(" / ", 1)[1]
    # The probe uses the output ceiling of Tier 2 duplicate analysis.
    assert chat["max_tokens"] == CONTENT_DEDUP_LLM_MAX_TOKENS


def test_tier2_anthropic_chat_probe_is_bounded_by_the_timeout(provider_api, monkeypatch) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_PROVIDER", "nv_build")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-canary")
    provider_api.responses["messages"] = httpx.Response(
        200,
        json={
            "id": "probe",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )

    rows = _rows(tier="2", verify_models=True, timeout=5.0)

    assert rows["Deduplication model"] == ("pass", "returned a chat completion")
    assert [request.url.path for request in provider_api.requests] == ["/v1/embeddings", "/v1/messages"]
    bound = dict.fromkeys(("connect", "read", "write", "pool"), 5.0)
    assert _request_timeouts(provider_api.requests) == [bound, bound]


def test_tier2_bedrock_chat_probe_passes_the_timeout_to_litellm(provider_api, monkeypatch) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_PROVIDER", "nv_build")
    calls: list[dict] = []

    def completion(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))])

    # Bedrock goes through litellm rather than the shared HTTP client.
    fake_litellm = ModuleType("litellm")
    fake_litellm.completion = completion
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    rows = _rows(tier="2", verify_models=True, timeout=5.0)

    assert rows["Deduplication model"] == ("pass", "returned a chat completion")
    assert [call["timeout"] for call in calls] == [5.0]


@pytest.mark.parametrize("status", [401, 500])
def test_tier2_live_failures_are_reported_without_provider_bodies(provider_api, capsys, status) -> None:
    body = {"error": {"message": "secret-canary nvapi-secret-canary", "code": "secret-canary"}}
    provider_api.responses["embeddings"] = httpx.Response(status, json=body)
    provider_api.responses["completions"] = httpx.Response(status, json=body)

    assert readiness.doctor(tier="2", verify_models=True, timeout=4) == 1

    output = capsys.readouterr().out
    assert f"HTTP {status}" in output
    assert "secret-canary" not in output
    # The chat probe still runs after the embedding probe fails, and neither retries.
    assert [request.url.path for request in provider_api.requests] == ["/v1/embeddings", "/v1/chat/completions"]


def test_readiness_payload_rolls_up_worst_status() -> None:
    payload = readiness.readiness_payload(
        command="doctor",
        tiers=[
            ("1", [("SkillSpector", "warn", "version not reported; /x")]),
            ("2", [("Embedding provider", "pass", "nv_build / m")]),
            ("3", [("Harbor agents", "fail", "Unknown: nope")]),
        ],
    )

    assert payload["schema_version"] == 1
    assert payload["command"] == "doctor"
    assert [tier["tier"] for tier in payload["tiers"]] == ["1", "2", "3"]
    assert [tier["status"] for tier in payload["tiers"]] == ["warn", "pass", "fail"]
    assert payload["status"] == "fail"
    assert payload["tiers"][0]["checks"][0] == {
        "check": "SkillSpector",
        "status": "warn",
        "detail": "version not reported; /x",
    }


def test_readiness_payload_strips_terminal_controls() -> None:
    hostile = "\x1b]8;;https://example.invalid\x1b\\click\x1b]8;;\x1b\\\x9b2J\x1b[31mred\tok"
    payload = readiness.readiness_payload(command="doctor", tiers=[("2", [(f"LLM {hostile}", "warn", hostile)])])

    check = payload["tiers"][0]["checks"][0]
    assert check == {"check": "LLM click2Jred\tok", "status": "warn", "detail": "click2Jred\tok"}


def test_default_table_output_matches_shared_renderer(scanners, capsys) -> None:
    rows = readiness.readiness_rows(tier="1", checks="code")

    assert readiness.doctor(tier="1", checks="code") == 0
    printed = capsys.readouterr().out
    readiness.print_readiness_table(rows, title="SkillEvaluator Doctor (Tier 1)")
    rendered = capsys.readouterr().out

    assert printed == rendered
    assert "SkillEvaluator Doctor (Tier 1)" in printed
    assert "Bandit" in printed


def test_readiness_table_keeps_a_long_install_url() -> None:
    output = StringIO()
    url = tool_runner.SKILLSPECTOR_WHEEL_URL

    readiness.print_readiness_table(
        [("SkillSpector", "fail", f'Download failed. Install with: uv tool install --python ">=3.12,<3.14" {url}')],
        title="Doctor",
        output=Console(file=output, width=80, color_system=None),
    )

    assert url in "".join(output.getvalue().split())


def test_cli_without_json_prints_the_same_table(scanners, monkeypatch, capsys) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    assert readiness.doctor(tier="1", checks="code") == 0
    expected = capsys.readouterr().out

    result = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--checks", "code"])

    assert result.exit_code == 0, result.output
    assert result.output == expected
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.output)


def test_json_tier1_ready(scanners) -> None:
    result = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["schema_version"] == 1
    assert payload["command"] == "doctor"
    assert payload["status"] == "pass"
    assert payload["tiers"][0]["tier"] == "1"
    names = [check["check"] for check in payload["tiers"][0]["checks"]]
    assert names[0] == "CLI package"
    assert "SkillSpector" in names


def test_json_names_a_missing_scanner_and_exits_one(scanners, monkeypatch) -> None:
    monkeypatch.setattr(Tools.bandit, "_path", None)
    result = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--checks", "code", "--json"])

    assert result.exit_code == 1, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "fail"
    bandit = next(check for check in payload["tiers"][0]["checks"] if check["check"] == "Bandit")
    assert bandit["status"] == "fail"
    assert "not installed" in bandit["detail"]


def test_json_reports_a_malformed_override(scanners, monkeypatch) -> None:
    monkeypatch.setenv("SKILLEVALUATOR_BANDIT_PATH", "relative/bandit")
    monkeypatch.setattr(Tools, "bandit", ExternalTool("Bandit", "bandit", override_env="SKILLEVALUATOR_BANDIT_PATH"))
    result = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--checks", "code", "--json"])

    assert result.exit_code == 1, result.output
    payload = json.loads(result.output)
    bandit = next(check for check in payload["tiers"][0]["checks"] if check["check"] == "Bandit")
    assert bandit["status"] == "fail"
    assert "SKILLEVALUATOR_BANDIT_PATH must name an absolute executable file" in bandit["detail"]


def test_json_warn_only_exits_zero(scanners) -> None:
    scanners.output["semgrep"] = "development build\n"
    result = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--checks", "code", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "warn"
    semgrep = next(check for check in payload["tiers"][0]["checks"] if check["check"] == "Semgrep")
    assert semgrep["status"] == "warn"
    assert "version not reported" in semgrep["detail"]


def test_json_stdout_contains_only_json(scanners) -> None:
    result = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--json"])

    assert result.exit_code == 0, result.output
    json.loads(result.output)
    assert result.output.lstrip().startswith("{")
    assert "SkillEvaluator Doctor" not in result.output
    stderr = getattr(result, "stderr", "") or ""
    assert "SkillEvaluator Doctor" not in stderr


def test_json_stdout_parses_when_skillspector_path_is_set(scanners, monkeypatch, tmp_path) -> None:
    executable = tmp_path / "skillspector"
    executable.write_text("#!/bin/sh\necho 'SkillSpector v2.13.4'\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("SKILLEVALUATOR_SKILLSPECTOR_PATH", str(executable))
    loaded: list[object] = []

    class _LoadOnUse:
        def __getattr__(self, name: str):
            if not loaded:
                loaded.append(
                    ExternalTool(
                        "skillspector",
                        "skillspector",
                        prefer_interpreter_sibling=True,
                        override_env="SKILLEVALUATOR_SKILLSPECTOR_PATH",
                        managed=True,
                    )
                )
            return getattr(loaded[0], name)

    monkeypatch.setattr(Tools, "skillspector", _LoadOnUse())
    result = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--checks", "security", "--json"])

    payload = json.loads(result.stdout)
    assert payload["command"] == "doctor"
    spector = next(check for check in payload["tiers"][0]["checks"] if check["check"] == "SkillSpector")
    assert "SKILLEVALUATOR_SKILLSPECTOR_PATH" in spector["detail"]
    assert "WARNING" not in result.stdout
    assert "Using explicit" not in result.stdout


def test_fresh_process_with_skillspector_path_keeps_stdout_json() -> None:
    """Pins the import-time half: building ``Tools`` must not log to stdout."""
    env = {**os.environ, "SKILLEVALUATOR_SKILLSPECTOR_PATH": sys.executable}

    imported = subprocess.run(
        [sys.executable, "-c", "import skillevaluator.cli"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    assert imported.stdout == ""

    doctor_run = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from skillevaluator.cli import cli; "
            "sys.argv = ['skillevaluator', 'doctor', '--tier', '1', '--checks', 'security', '--json']; cli()",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    payload = json.loads(doctor_run.stdout)
    assert payload["command"] == "doctor"
    assert "Using explicit" not in doctor_run.stdout
    assert "Using explicit" in doctor_run.stderr


def test_health_check_json_uses_command_name(scanners) -> None:
    result = CliRunner().invoke(cli, ["health-check", "--tier", "1", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["command"] == "health-check"
    assert payload["tiers"][0]["tier"] == "1"


def test_json_tier2_offline(provider_api) -> None:
    result = CliRunner().invoke(cli, ["doctor", "--tier", "2", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["tiers"][0]["tier"] == "2"
    checks = {check["check"]: check for check in payload["tiers"][0]["checks"]}
    assert checks["Embedding provider"]["status"] == "pass"
    assert "Embedding model" not in checks
    assert provider_api.requests == []
