# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned, checksum-verified provisioning of the external Tier 1 scanners.

Managed SkillSpector provisioning downloads the pinned wheel from its GitHub
release into SkillEvaluator's runtime directory. ``uv tool run`` runs it in a
separate cached environment, including after a plain ``pip install`` of
SkillEvaluator. The runtime directory also holds the pinned Gitleaks binary.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

SKILLSPECTOR_VERSION = "2.14.0"
SKILLSPECTOR_WHEEL = f"skillspector-{SKILLSPECTOR_VERSION}-py3-none-any.whl"
SKILLSPECTOR_WHEEL_URL = (
    f"https://github.com/NVIDIA/SkillSpector/releases/download/v{SKILLSPECTOR_VERSION}/{SKILLSPECTOR_WHEEL}"
)
SKILLSPECTOR_WHEEL_SHA256 = "c3e5b68d1094562676cfaf2b12c15935cac06f7b9e9916498cec6b61419109af"
# SkillSpector needs Python 3.12+, and its yara-python dependency publishes wheels only
# through CPython 3.13. Left unpinned, uv picks its newest Python and has to compile
# yara-python, which fails on hosts without a C toolchain such as a default Windows install.
# The range lets uv use any compatible installed Python 3.12 or 3.13, so an installed 3.12 also
# works offline; uv downloads a Python only when neither is installed. It travels in UV_PYTHON,
# not --python: on Windows uv can be a .cmd shim, and cmd.exe reads < and > in an argument as
# redirection.
SKILLSPECTOR_PYTHON = ">=3.12,<3.14"
SKILLSPECTOR_UV_ENV = MappingProxyType({"UV_PYTHON": SKILLSPECTOR_PYTHON})
GITLEAKS_VERSION = "8.30.0"

_GITLEAKS_SHA256 = MappingProxyType(
    {
        ("linux", "x64"): "79a3ab579b53f71efd634f3aaf7e04a0fa0cf206b7ed434638d1547a2470a66e",
        ("linux", "arm64"): "b4cbbb6ddf7d1b2a603088cd03a4e3f7ce48ee7fd449b51f7de6ee2906f5fa2f",
        ("darwin", "x64"): "ca221d012d247080c2f6f61f4b7a83bffa2453806b0c195c795bbe9a8c775ed5",
        ("darwin", "arm64"): "b251ab2bcd4cd8ba9e56ff37698c033ebf38582b477d21ebd86586d927cf87e7",
    }
)
_ARCH_ALIASES = MappingProxyType({"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"})
DOWNLOAD_TIMEOUT_SECONDS = 120
_MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024


# The ``ensure_*`` error when a download is needed but not allowed.
NOT_INSTALLED = "not installed"
_CHECKSUM_FAILED = "download failed checksum verification"
_SIZE_LIMIT_EXCEEDED = "download exceeded the size limit"


def is_rejected_scanner_download(error: str) -> bool:
    """Tell callers when manual installation would bypass an artifact verification failure."""
    return error.endswith((_CHECKSUM_FAILED, _SIZE_LIMIT_EXCEEDED))


class _InstallError(Exception):
    pass


def _runtime_path(*parts: str) -> Path | None:
    from skillevaluator.tier3.harbor.local_runtime import default_runtime_root

    try:
        return default_runtime_root().joinpath(*parts)
    except ValueError:
        return None


def _download_verified(url: str, sha256: str, name: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            declared_length = getattr(response, "length", None)
            payload = response.read(_MAX_DOWNLOAD_BYTES + 1)
    except (http.client.IncompleteRead, http.client.RemoteDisconnected) as exc:
        raise _InstallError(f"couldn't download {name} (the reply ended early)") from exc
    except http.client.HTTPException as exc:
        raise _InstallError(f"couldn't download {name} (the reply was not valid HTTP)") from exc
    except OSError as exc:
        reason = getattr(exc, "reason", exc)
        detail = getattr(reason, "strerror", None) or str(reason)
        raise _InstallError(f"couldn't download {name} ({detail.lower()})") from exc
    if len(payload) > _MAX_DOWNLOAD_BYTES:
        raise _InstallError(f"{name} {_SIZE_LIMIT_EXCEEDED}")
    # A bounded HTTPResponse.read can return a short body without raising.
    if declared_length is not None and len(payload) < declared_length:
        raise _InstallError(f"couldn't download {name} (the reply ended early)")
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise _InstallError(f"{name} {_CHECKSUM_FAILED}")
    return payload


def _write_atomic(target: Path, data: bytes, mode: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        Path(tmp).chmod(mode)
        Path(tmp).replace(target)
    except OSError:
        Path(tmp).unlink(missing_ok=True)
        raise


def managed_skillspector_wheel() -> Path | None:
    """Where the pinned SkillSpector wheel lives; None when the runtime root is invalid."""
    return _runtime_path("skillspector", SKILLSPECTOR_VERSION, SKILLSPECTOR_WHEEL)


def ensure_skillspector_wheel(*, download: bool = True) -> str | None:
    """Make sure the verified SkillSpector wheel is present; return an error or None.

    With ``download=False`` a missing wheel is the error and nothing is written.
    """
    target = managed_skillspector_wheel()
    if target is None:
        return "SkillEvaluator runtime directory is invalid"
    try:
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == SKILLSPECTOR_WHEEL_SHA256:
            return None
        if not download:
            return NOT_INSTALLED
        payload = _download_verified(
            SKILLSPECTOR_WHEEL_URL, SKILLSPECTOR_WHEEL_SHA256, f"SkillSpector {SKILLSPECTOR_VERSION}"
        )
        _write_atomic(target, payload, 0o644)
    except _InstallError as exc:
        return str(exc)
    except OSError as exc:
        return f"SkillSpector install failed: {exc}"
    return None


def skillspector_uv_run_args(wheel: Path) -> tuple[str, ...]:
    """Arguments after ``uv`` that run the pinned SkillSpector wheel; pair them with ``SKILLSPECTOR_UV_ENV``."""
    return ("tool", "run", "--quiet", "--from", str(wheel), "skillspector")


def skillspector_uv_directory_env(uv: str, env: Mapping[str, str], cwd: Path) -> dict[str, str]:
    """Return the settings that keep uv's Python and tool directories where *env* puts them.

    uv derives both from ``XDG_DATA_HOME``. A run that must hand that variable
    to SkillSpector asks uv for the directories without it and pins them, so
    uv finds the Python and the environment it already uses for the scanner.
    A directory uv does not report is left unpinned.
    """
    pinned: dict[str, str] = {}
    for name, command in (("UV_PYTHON_INSTALL_DIR", ("python", "dir")), ("UV_TOOL_DIR", ("tool", "dir"))):
        try:
            proc = subprocess.run(
                [uv, *command], capture_output=True, text=True, timeout=30, env=dict(env), cwd=cwd, check=False
            )
        except (OSError, subprocess.SubprocessError):
            continue
        directory = (proc.stdout or "").strip()
        if proc.returncode == 0 and Path(directory).is_absolute():
            pinned[name] = directory
    return pinned


def prepare_skillspector(uv: str) -> str | None:
    """Download the SkillSpector wheel and build its uv environment; return an error or None."""
    error = ensure_skillspector_wheel()
    if error:
        return error
    wheel = managed_skillspector_wheel()
    if wheel is None:
        return "SkillEvaluator runtime directory is invalid"
    try:
        proc = subprocess.run(
            [uv, *skillspector_uv_run_args(wheel), "--version"],
            capture_output=True,
            text=True,
            timeout=900,
            env={**os.environ, **SKILLSPECTOR_UV_ENV},
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"couldn't set up SkillSpector {SKILLSPECTOR_VERSION} ({exc})"
    if proc.returncode != 0:
        lines = [line.strip() for line in (proc.stderr or proc.stdout).splitlines() if line.strip()]
        causes = [line.split("Caused by:", 1)[1] for line in lines if "Caused by:" in line]
        reason = (causes[-1] if causes else lines[0] if lines else f"exit {proc.returncode}").strip()
        reason = reason.removeprefix("error:").lstrip("\N{MULTIPLICATION SIGN} ").rstrip(":").strip()
        return f"couldn't set up SkillSpector {SKILLSPECTOR_VERSION} ({reason[:1].lower()}{reason[1:]})"
    return None


def gitleaks_platform() -> tuple[str, str] | None:
    """Return the release (os, arch) for this host, or None when no pinned binary exists."""
    key = (sys.platform, _ARCH_ALIASES.get(platform.machine().lower(), ""))
    return key if key in _GITLEAKS_SHA256 else None


def gitleaks_url(key: tuple[str, str]) -> str:
    os_name, arch = key
    return (
        f"https://github.com/gitleaks/gitleaks/releases/download/v{GITLEAKS_VERSION}/"
        f"gitleaks_{GITLEAKS_VERSION}_{os_name}_{arch}.tar.gz"
    )


def managed_gitleaks_path() -> Path | None:
    """Where the managed Gitleaks binary lives; None when the runtime root is invalid."""
    return _runtime_path("gitleaks", GITLEAKS_VERSION, "gitleaks")


def ensure_gitleaks(*, download: bool = True) -> str | None:
    """Make sure the verified Gitleaks binary is installed; return an error or None.

    With ``download=False`` a missing binary is the error and nothing is written.
    """
    target = managed_gitleaks_path()
    if target is not None and target.is_file() and os.access(target, os.X_OK):
        return None
    return install_gitleaks() if download else NOT_INSTALLED


def install_gitleaks() -> str | None:
    """Download, verify and install the pinned Gitleaks binary; return an error or None."""
    key = gitleaks_platform()
    target = managed_gitleaks_path()
    if key is None or target is None:
        return f"no pinned Gitleaks {GITLEAKS_VERSION} binary for this platform"
    try:
        payload = _download_verified(gitleaks_url(key), _GITLEAKS_SHA256[key], f"Gitleaks {GITLEAKS_VERSION}")
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            member = archive.getmember("gitleaks")
            stream = archive.extractfile(member) if member.isfile() else None
            if stream is None:
                return "Gitleaks archive has no gitleaks binary"
            binary = stream.read()
        _write_atomic(target, binary, 0o755)
    except _InstallError as exc:
        return str(exc)
    except (OSError, KeyError, tarfile.TarError) as exc:
        return f"Gitleaks install failed: {exc}"
    return None
