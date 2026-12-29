# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for SkillSpector subprocess environments and local agent CLI launches."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

SKILLSPECTOR_PROCESS_ENV_NAMES = frozenset(
    {
        "COMSPEC",
        "HOME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "PATH",
        "PATHEXT",
        "REQUESTS_CA_BUNDLE",
        # SkillSpector's own workflow deadline, raised together with the watchdog.
        "SKILLSPECTOR_MAX_WORKFLOW_SECONDS",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "WINDIR",
    }
)

# Forwarded variables that name a file or directory. The LLM stage runs outside
# the caller's directory, so a relative value is first resolved against it.
# ``PATH`` is left as it is: its relative entries then no longer resolve inside
# the caller's directory.
SKILLSPECTOR_PATH_ENV_NAMES = frozenset(
    {
        "AWS_CONFIG_FILE",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "CLAUDE_CONFIG_DIR",
        "HOME",
        "NODE_EXTRA_CA_CERTS",
        "REQUESTS_CA_BUNDLE",
        "SKILLSPECTOR_MODEL_REGISTRY",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
    }
)


@dataclass(frozen=True)
class SkillSpectorCliProvider:
    """A SkillSpector provider that runs the LLM analysis through a logged-in agent CLI."""

    binary: str
    # Variables that locate the CLI's own login. None of them holds a credential.
    login_env: frozenset[str]
    login_command: str


# Explicit opt-ins only: no credential exists for the bridge to detect, so it
# never selects one of these on its own. No provider credential is forwarded.
# ``claude`` looks up its macOS Keychain entry by ``USER`` and moves its login
# with ``CLAUDE_CONFIG_DIR``; ``opencode`` keeps ``auth.json`` under
# ``XDG_DATA_HOME``.
# SkillSpector's ``gemini_cli`` is not enabled: its non-interactive permission
# model has not been verified to the same standard as these two, so it stays
# fail-closed like the disabled ``codex_cli`` and ``antigravity_cli``.
SKILLSPECTOR_CLI_PROVIDERS = {
    "claude_cli": SkillSpectorCliProvider("claude", frozenset({"CLAUDE_CONFIG_DIR", "USER"}), "claude auth login"),
    "opencode_cli": SkillSpectorCliProvider("opencode", frozenset({"XDG_DATA_HOME"}), "opencode auth login"),
}
SKILLSPECTOR_CLI_RUNTIME_ENV_NAMES = frozenset({"NODE_EXTRA_CA_CERTS"})

# Set by CI systems on their runners. A local CLI provider is refused there:
# the analysis would run on a personal login instead of an API key.
CI_ENV_NAMES = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "JENKINS_URL",
    "TF_BUILD",
    "BUILDKITE",
    "TEAMCITY_VERSION",
    "CODEBUILD_BUILD_ID",
)
CI_ENV_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

_MAX_SYMLINK_HOPS = 64
# Why an agent CLI that PATH resolves is not used. Each completes "the <cli> on PATH ...".
CLI_BINARY_NOT_ABSOLUTE = "resolves through a relative PATH entry or the current directory"
CLI_BINARY_IN_SCANNED_TREE = "is inside the directory being scanned"


def copy_selected_environment(environ: Mapping[str, str], names: Iterable[str]) -> dict[str, str]:
    return {name: environ[name] for name in names if environ.get(name, "").strip()}


def skillspector_process_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if environ is None else environ
    return copy_selected_environment(source, SKILLSPECTOR_PROCESS_ENV_NAMES)


def skillspector_absolute_path_env(child_env: Mapping[str, str]) -> dict[str, str]:
    """Return *child_env* with relative path-valued variables resolved against the current directory.

    The AWS SDK expands home and environment variables in its config and
    shared credentials paths. Leave those expressions for the SDK.
    """
    resolved = dict(child_env)
    for name in SKILLSPECTOR_PATH_ENV_NAMES & resolved.keys():
        # OpenSSL reads SSL_CERT_DIR as a list of directories.
        parts = resolved[name].split(os.pathsep) if name == "SSL_CERT_DIR" else [resolved[name]]
        sdk_expands = name in {"AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"}
        resolved[name] = os.pathsep.join(
            part
            if not part or Path(part).is_absolute() or (sdk_expands and (part.startswith("~") or "$" in part))
            else str(Path.cwd() / part)
            for part in parts
        )
    return resolved


def _symlink_hops(path: Path) -> list[Path]:
    """Return each symbolic link the absolute *path* passes through, then where it ends.

    Raises ``OSError`` when a link cannot be read and ``RuntimeError`` when the
    chain does not end.
    """
    hops: list[Path] = []
    current = Path(path.anchor)
    pending = list(path.parts[1:])
    followed = 0
    while pending:
        part = pending.pop(0)
        if part == os.curdir:
            continue
        if part == os.pardir:
            current = current.parent
            continue
        candidate = current / part
        if not candidate.is_symlink():
            current = candidate
            continue
        followed += 1
        if followed > _MAX_SYMLINK_HOPS:
            raise RuntimeError(f"too many symbolic links in {path}")
        hops.append(candidate)
        target = candidate.readlink()
        if target.is_absolute():
            current = Path(target.anchor)
            pending = [*target.parts[1:], *pending]
        else:
            pending = [*target.parts, *pending]
    hops.append(current)
    return hops


def inside_scanned_tree(path: str | Path, roots: Iterable[Path], *, include_self: bool = False) -> bool:
    """Whether *path* lies inside one of *roots*: as named, resolved, or at any link on the way.

    A link that sits in a scanned tree decides where the path ends, even when
    it ends outside. A path that cannot be resolved counts as inside, so the
    caller fails closed.
    """
    roots = tuple(roots)
    try:
        named = Path(path).absolute()
        locations = dict.fromkeys((named, *_symlink_hops(named), named.resolve()))
    except (OSError, RuntimeError):
        return True
    for location in locations:
        for ancestor in (location, *location.parents) if include_self else location.parents:
            for root in roots:
                try:
                    if ancestor.samefile(root):
                        return True
                except OSError:
                    continue
    return False


def ci_environment_marker(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the first variable that marks a CI runner, or ``None`` outside CI."""
    source = os.environ if environ is None else environ
    for name in CI_ENV_NAMES:
        value = source.get(name, "").strip().lower()
        if value and value not in CI_ENV_FALSE_VALUES:
            return name
    return None


@dataclass(frozen=True)
class SkillSpectorCliProviderStatus:
    """The local CLI provider ``SKILLSPECTOR_PROVIDER`` names and whether it can run here."""

    provider: str
    binary: str
    login_command: str
    ci_marker: str | None
    # The CLI on PATH when SkillSpector may start it, else ``None``.
    binary_path: str | None
    # Why the CLI on PATH is not used; ``None`` when it is usable or absent.
    binary_issue: str | None = None


def locate_agent_cli(
    binary: str, search_path: str | None, scanned_roots: Iterable[Path]
) -> tuple[str | None, str | None]:
    """Return the agent CLI on *search_path* that SkillSpector may start, or why the one found is not used.

    SkillSpector executes the CLI it finds on PATH, and the skill under review
    is untrusted. A CLI that resolves relative to the caller's directory, or
    that lies inside a scanned directory, could be one the skill supplies, so
    it counts as not found. The first covers a relative or empty PATH entry
    and the current directory, which the lookup searches first on Windows.
    """
    found = shutil.which(binary, path=search_path)
    if found is None:
        return None, None
    if not Path(found).is_absolute():
        return None, CLI_BINARY_NOT_ABSOLUTE
    if inside_scanned_tree(found, scanned_roots):
        return None, CLI_BINARY_IN_SCANNED_TREE
    return found, None


def skillspector_cli_provider_status(
    environ: Mapping[str, str] | None = None,
    *,
    scanned_roots: Iterable[Path] = (),
) -> SkillSpectorCliProviderStatus | None:
    """Describe the selected local CLI provider, or ``None`` when another provider is selected.

    Only the binary is located. Its login is not probed: that would start the
    agent CLI, and SkillSpector checks the login itself when the stage runs.
    *scanned_roots* are the directories under review; a caller without a scan
    passes none.
    """
    source = os.environ if environ is None else environ
    provider = source.get("SKILLSPECTOR_PROVIDER", "").strip().lower()
    spec = SKILLSPECTOR_CLI_PROVIDERS.get(provider)
    if spec is None:
        return None
    binary_path, binary_issue = locate_agent_cli(spec.binary, source.get("PATH"), scanned_roots)
    return SkillSpectorCliProviderStatus(
        provider=provider,
        binary=spec.binary,
        login_command=spec.login_command,
        ci_marker=ci_environment_marker(source),
        binary_path=binary_path,
        binary_issue=binary_issue,
    )


def skillspector_cli_provider_refusal(status: SkillSpectorCliProviderStatus | None) -> str | None:
    """Why the LLM stage must not start on the selected local CLI provider, or ``None``."""
    if status is None:
        return None
    if status.ci_marker is not None:
        return (
            f"skillspector-llm did not run: SKILLSPECTOR_PROVIDER={status.provider} runs on a local "
            f"{status.binary} login and is refused in CI ({status.ci_marker} is set). "
            "Use an API-key provider in CI, or rerun without --llm."
        )
    if status.binary_issue is not None:
        return (
            f"skillspector-llm did not run: SKILLSPECTOR_PROVIDER={status.provider} needs the "
            f"{status.binary} CLI, but the {status.binary} on PATH {status.binary_issue}. A CLI that the "
            f"skill under review could supply is not used. Put a {status.binary} installed elsewhere first "
            "on PATH through an absolute entry, or use an API-key provider."
        )
    if status.binary_path is None:
        return (
            f"skillspector-llm did not run: SKILLSPECTOR_PROVIDER={status.provider} needs the "
            f"{status.binary} CLI, which was not found on PATH. Install it and log in with "
            f"`{status.login_command}`, or use an API-key provider."
        )
    return None


def with_cli_provider_hint(message: str, status: SkillSpectorCliProviderStatus | None) -> str:
    """Append fixed login advice when a failed LLM stage ran on a local CLI provider.

    SkillSpector's diagnostics stay redacted, so the advice names the usual
    causes instead of the one that occurred.
    """
    if status is None:
        return message
    release_hint = (
        ". Check that the installed OpenCode release is supported by SkillSpector"
        if status.provider == "opencode_cli"
        else ""
    )
    return (
        f"{message}. SKILLSPECTOR_PROVIDER={status.provider} runs on your local {status.binary} login: "
        f"check that {status.binary} is logged in (`{status.login_command}`) and that SKILLSPECTOR_MODEL, "
        f"when set, names a model that login can use{release_hint}"
    )
