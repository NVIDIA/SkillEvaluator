# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 and Tier 2 readiness checks for ``doctor`` and ``health-check``.

Tier 3 readiness lives in :func:`skillevaluator.tier3.commands.doctor`. This
module never imports Harbor, and Tier 2 loads provider SDKs only for an
explicit live probe, so Tier 1 readiness works on a base install.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from rich.box import SIMPLE
from rich.console import Console
from rich.table import Table

from skillevaluator import __version__
from skillevaluator.utils.rich_markup import escape_markup, strip_terminal_controls

Row = tuple[str, str, str]

DEFAULT_PROBE_TIMEOUT_SEC = 60.0
# A huge timeout overflows the subprocess timer, and no readiness probe needs
# more than an hour.
MAX_PROBE_TIMEOUT_SEC = 3600.0

# Tier 1 checks that run an external scanner, with the ``Tools`` entries they
# launch, in the order the checks run them.
_SCANNERS_BY_CHECK: dict[str, tuple[str, ...]] = {
    "security": ("skillspector",),
    "code-integrity": ("bandit", "semgrep", "gitleaks"),
    "dependency": ("pip_audit",),
}
# Older releases lack the CLI or report contract the validators parse: the
# Bandit floor matches the core dependency, and Gitleaks 8 introduced the
# ``detect`` command the secrets scan runs.
_MINIMUM_SCANNER_VERSIONS: dict[str, tuple[int, int, int]] = {
    "bandit": (1, 9, 4),
    "gitleaks": (8, 0, 0),
}
_SCANNER_LABELS = {"skillspector": "SkillSpector"}
# What uv prints when ``--offline`` kept it from fetching a Python, a package list or a package.
_UV_OFFLINE_ERRORS = (
    "but uv is set to offline mode",
    "Packages were unavailable because the network was disabled",
    "Network connectivity is disabled, but the requested data wasn't found in the cache",
)
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_PROBE_TEXT = "SkillEvaluator readiness check"
_STATUS_RANK = {"pass": 0, "warn": 1, "fail": 2}

# emoji=False: ":name:" codes in configuration values must print literally.
console = Console(emoji=False)

TIER3_EXTRA_MISSING = "Tier 3 dependencies are not installed. Install skillevaluator[tier3] and try again."
TIER3_EXTRA_MISSING_ROWS: list[Row] = [("Tier 3 extra", "fail", TIER3_EXTRA_MISSING)]


def _probe_run_options(command: str) -> dict[str, Any]:
    """Launch a version probe with the environment the scanner's validator uses."""
    if command == "skillspector":
        # The static SkillSpector scan runs without provider credentials.
        from skillevaluator.skillspector_cli import skillspector_process_env

        return {"env": skillspector_process_env(), "replace_env": True}
    if command == "semgrep":
        # The scan passes --disable-version-check; keep the probe offline too.
        return {"env": {"SEMGREP_ENABLE_VERSION_CHECK": "0"}}
    return {}


def _missing_without_download(tool: Any, found: str, result: Any) -> str | None:
    """Say what a probe with ``--no-download`` left out, or None when a download is not what it lacked."""
    from skillevaluator.utils.scanner_install import NOT_INSTALLED

    if result.error_message == NOT_INSTALLED:
        # A changed path means the probe rejected the SkillSpector on PATH and selected the managed one.
        return NOT_INSTALLED if tool.path == found else f"{NOT_INSTALLED} in a supported version (found {found})"
    # Older uv releases wrap these messages.
    stderr = " ".join(result.stderr.split())
    if (
        result.exit_code != 0
        and tool.resolution_source == "uv tool run"
        and any(error in stderr for error in _UV_OFFLINE_ERRORS)
    ):
        return f"{NOT_INSTALLED} (uv needs a download to run it)"
    return None


def _scanner_row(tool: Any, timeout: float, no_download: bool = False) -> Row:
    """Report one scanner's resolved executable and version without a shell."""
    label = _SCANNER_LABELS.get(tool.command, tool.name)
    if tool.configuration_error:
        return (label, "fail", tool.configuration_error)
    if not tool.is_available:
        return (label, "fail", f"not installed. {tool.get_install_hint()}")
    version_args = ["version"] if tool.command == "gitleaks" else ["--version"]
    found = tool.path
    result = tool.run(
        version_args,
        timeout=timeout,
        log_command=False,
        download=not no_download,
        **_probe_run_options(tool.command),
    )
    if no_download and (missing := _missing_without_download(tool, found, result)):
        note = "A run without --no-download sets up the pinned release"
        return (label, "fail", f"{missing}. {note}. {tool.get_install_hint()}")
    if result.error_message:
        detail = result.error_message
        if result.managed_install_failed:
            from skillevaluator.utils.scanner_install import is_rejected_scanner_download

            if is_rejected_scanner_download(detail):
                # A manual install does not check what it fetches against the pin.
                detail = (
                    f"{detail}. No manual install is suggested for a download that fails this check. Try again later"
                )
            else:
                detail = f"{detail}. {tool.get_install_hint()}"
        return (label, "fail", detail)
    location = tool.path
    if tool.resolution_source.startswith("override:"):
        location += f" (from {tool.override_env})"
    elif tool.resolution_source != "automatic":
        # Managed provisioning: "uv tool run" for SkillSpector, "managed" for Gitleaks.
        location += f" ({tool.resolution_source})"
    elif Path(tool.path).parent == Path(sys.executable or "").parent:
        location += " (next to SkillEvaluator's Python)"
    if result.exit_code != 0:
        return (label, "fail", f"version probe exited with status {result.exit_code}; {location}")
    match = _VERSION_RE.search(result.stdout) or _VERSION_RE.search(result.stderr)
    if match is None:
        return (label, "warn", f"version not reported; {location}")
    version = tuple(int(part) for part in match.groups())
    minimum = _MINIMUM_SCANNER_VERSIONS.get(tool.command)
    if minimum is not None and version < minimum:
        required = ".".join(str(part) for part in minimum)
        remedy = tool.get_install_hint()
        if tool.resolution_source.startswith("override:"):
            remedy = f"Update that {tool.name} or unset {tool.override_env}."
        return (
            label,
            "fail",
            f"{match.group(0)} at {location} is older than the supported {required}. {remedy}",
        )
    return (label, "pass", f"{match.group(0)} at {location}")


def _skillspector_cli_provider_row() -> Row | None:
    """Report a local CLI provider selected for the ``--llm`` security stage.

    Only the CLI binary is located. It is not started, so a pass claims
    neither a verified login nor a CLI version that SkillSpector accepts. The
    static scan does not use the provider, so a CLI that cannot run here is a
    warning, not a failure.
    """
    from skillevaluator.skillspector_cli import skillspector_cli_provider_status

    cli = skillspector_cli_provider_status()
    if cli is None:
        return None
    label = "SkillSpector LLM provider"
    if cli.ci_marker is not None:
        return (
            label,
            "warn",
            f"{cli.provider} runs on a local {cli.binary} login and is refused in CI ({cli.ci_marker} is set); "
            "--llm needs an API-key provider here",
        )
    if cli.binary_issue is not None:
        # No scan is known here, so only a CLI that resolves relative to this directory is caught.
        return (
            label,
            "warn",
            f"{cli.provider}: the {cli.binary} on PATH {cli.binary_issue} and is not used; "
            "--llm security analysis cannot run",
        )
    if cli.binary_path is None:
        return (label, "warn", f"{cli.provider}: {cli.binary} not found on PATH; --llm security analysis cannot run")
    unchecked = "not checked here"
    if cli.provider == "opencode_cli":
        # SkillSpector checks the OpenCode version itself when the stage runs.
        unchecked = "login and OpenCode version not checked here; SkillSpector accepts only releases it has verified"
    return (
        label,
        "pass",
        f"{cli.provider}: {cli.binary} at {cli.binary_path}; uses that CLI's own login ({unchecked}), "
        "no API key is forwarded by SkillEvaluator",
    )


def _tier1_rows(checks: str | None, timeout: float, no_download: bool) -> list[Row]:
    from skillevaluator.tier1.commands import RECOGNIZED_CHECKS, enabled_check_lineup
    from skillevaluator.utils.tool_runner import Tools

    lineup = enabled_check_lineup(checks)
    unknown = sorted(set(lineup) - RECOGNIZED_CHECKS)
    if unknown:
        raise ValueError(f"Unknown Tier 1 check(s): {', '.join(unknown)}")
    names = dict.fromkeys(name for check in lineup for name in _SCANNERS_BY_CHECK.get(check, ()))
    if not names:
        return [("Tier 1 scanners", "pass", "the selected checks run no external scanner")]
    rows = [_scanner_row(getattr(Tools, name), timeout, no_download) for name in names]
    if "skillspector" in names and (cli_row := _skillspector_cli_provider_row()) is not None:
        rows.append(cli_row)
    return rows


def _module_available(module: str) -> bool:
    # find_spec does not import the module, and may raise when a meta-path
    # blocker is active; either way the extra is unavailable.
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _live_row(name: str, probe: Callable[[], str], diagnose: Callable[[Exception], str]) -> Row:
    """Run one live request; report only a bounded diagnostic, never a provider body."""
    try:
        detail = probe()
    except Exception as exc:
        return (name, "fail", diagnose(exc))
    return (name, "pass", detail)


def _probe_embedding(http_client: Any, timeout: float) -> str:
    from skillevaluator.embedding.client import EmbeddingClient

    client = EmbeddingClient(max_retries=0, http_client=http_client, timeout=timeout)
    vector = client.embed_single(_PROBE_TEXT)
    return f"returned a {len(vector)}-dimension vector"


def _embedding_failure(exc: Exception) -> str:
    from skillevaluator.embedding.client import SimilarityConfigError

    if isinstance(exc, SimilarityConfigError):
        # EmbeddingClient builds these messages without provider response bodies.
        return str(exc)
    return f"Embedding request failed ({type(exc).__name__})."


def _probe_chat(http_client: Any, timeout: float) -> str:
    from skillevaluator.constants import CONTENT_DEDUP_LLM_MAX_TOKENS, CONTENT_DEDUP_LLM_REASONING_EFFORT
    from skillevaluator.inference.client import LLMClient

    # The same client settings as Tier 2 duplicate analysis, without retries.
    client = LLMClient(
        max_tokens=CONTENT_DEDUP_LLM_MAX_TOKENS,
        reasoning_effort=CONTENT_DEDUP_LLM_REASONING_EFFORT,
        max_retries=0,
        http_client=http_client,
        timeout=timeout,
    )
    client.completions("Reply with the single word OK.", _PROBE_TEXT)
    return "returned a chat completion"


def _tier2_rows(*, verify_models: bool, timeout: float) -> list[Row]:
    if not _module_available("openai"):
        return [("Tier 2 extra", "fail", "not installed. Reinstall SkillEvaluator with the tier2 or all extra.")]

    from skillevaluator.inference.diagnostics import llm_failure_diagnostic, safe_llm_labels
    from skillevaluator.provider_config import (
        ProviderConfigurationError,
        resolve_embedding_provider,
        resolve_llm_provider,
    )

    rows: list[Row] = []
    resolved: set[str] = set()
    for label, resolve in (("Embedding provider", resolve_embedding_provider), ("LLM provider", resolve_llm_provider)):
        try:
            config = resolve()
        except ProviderConfigurationError as exc:
            rows.append((label, "fail", str(exc)))
            continue
        provider, model = safe_llm_labels(config.provider, config.model)
        rows.append((label, "pass", f"{provider} / {model}"))
        resolved.add(label)
    if not verify_models:
        return rows

    import httpx

    # Each SDK client gets the timeout explicitly and never retries; the shared
    # HTTP client only scopes the connections to this check.
    with httpx.Client(timeout=timeout) as http_client:
        if "Embedding provider" in resolved:
            rows.append(
                _live_row("Embedding model", lambda: _probe_embedding(http_client, timeout), _embedding_failure)
            )
        if "LLM provider" in resolved:
            rows.append(
                _live_row("Deduplication model", lambda: _probe_chat(http_client, timeout), llm_failure_diagnostic)
            )
    return rows


def readiness_rows(
    *,
    tier: str,
    checks: str | None = None,
    verify_models: bool = False,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SEC,
    no_download: bool = False,
) -> list[Row]:
    """Return ``(check, pass|warn|fail, detail)`` rows for Tier 1 or Tier 2.

    Tier 1 reports the external scanner each selected check runs. Tier 2
    resolves the embedding and LLM providers offline; ``verify_models`` also
    sends one embedding and one chat request. ``timeout`` bounds each scanner
    probe and each live request. ``no_download`` reports a scanner that Tier 1
    would download as not installed instead of setting it up.
    """
    if tier not in {"1", "2"}:
        raise ValueError("Expected tier 1 or 2")
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_PROBE_TIMEOUT_SEC:
        raise ValueError(f"Timeout must be finite, positive and at most {MAX_PROBE_TIMEOUT_SEC:g} seconds")
    rows: list[Row] = [("CLI package", "pass", f"skillevaluator {__version__}")]
    if tier == "1":
        rows.extend(_tier1_rows(checks, timeout, no_download))
    else:
        rows.extend(_tier2_rows(verify_models=verify_models, timeout=timeout))
    return rows


def failed_readiness(rows: Sequence[Row]) -> bool:
    """Return True when any readiness row failed."""
    return any(status == "fail" for _, status, _ in rows)


def worst_readiness_status(statuses: Iterable[str]) -> str:
    """Return the worst of ``pass``, ``warn``, and ``fail``."""
    worst = "pass"
    for status in statuses:
        if _STATUS_RANK[status] > _STATUS_RANK[worst]:
            worst = status
    return worst


def print_readiness_table(rows: Sequence[Row], *, title: str, output: Console | None = None) -> None:
    """Print the doctor table. Default human output uses this renderer."""
    table = Table(title=title, box=SIMPLE, show_edge=False)
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details", overflow="fold")
    status_styles = {"pass": "green", "warn": "yellow", "fail": "red"}
    for name, status, detail in rows:
        style = status_styles[status]
        table.add_row(escape_markup(str(name)), f"[{style}]{status}[/{style}]", escape_markup(str(detail)))
    (output or console).print(table)


def readiness_payload(*, command: str, tiers: Sequence[tuple[str, Sequence[Row]]]) -> dict[str, Any]:
    """Build the stable ``--json`` object for doctor and health-check."""
    encoded = []
    for tier, rows in tiers:
        encoded.append(
            {
                "tier": tier,
                "status": worst_readiness_status(status for _, status, _ in rows),
                "checks": [
                    {
                        "check": strip_terminal_controls(str(name)),
                        "status": status,
                        "detail": strip_terminal_controls(str(detail)),
                    }
                    for name, status, detail in rows
                ],
            }
        )
    return {
        "schema_version": 1,
        "command": command,
        "tiers": encoded,
        "status": worst_readiness_status(item["status"] for item in encoded),
    }


def doctor(
    *,
    tier: str,
    checks: str | None = None,
    verify_models: bool = False,
    timeout: float = DEFAULT_PROBE_TIMEOUT_SEC,
    no_download: bool = False,
) -> int:
    """Print Tier 1 or Tier 2 readiness and return 1 when any check failed."""
    rows = readiness_rows(
        tier=tier, checks=checks, verify_models=verify_models, timeout=timeout, no_download=no_download
    )
    print_readiness_table(rows, title=f"SkillEvaluator Doctor (Tier {tier})")
    return 1 if failed_readiness(rows) else 0
