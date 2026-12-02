# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001, T201 -- standalone CI installer with fixed diagnostics.
"""Install the pinned Tier 3 image's wheels for the runner that owns Harbor's Docker daemon."""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

IMAGE = re.compile(r"ghcr\.io/nvidia/skillevaluator-tier3@sha256:[0-9a-f]{64}")


def docker_connection_settings(scratch: Path) -> dict[str, str]:
    """Use anonymous registry access and the runner's explicitly configured daemon."""
    config = scratch / "docker"
    config.mkdir()
    (config / "config.json").write_text('{"auths":{"ghcr.io":{}}}', encoding="utf-8")
    settings = {"DOCKER_CONFIG": str(config)}
    # A named context lives in the private registry config. Select its endpoint explicitly.
    endpoint = os.environ.get("DOCKER_HOST", "")
    if endpoint.startswith("unix:///"):
        settings["DOCKER_HOST"] = endpoint
    elif endpoint:
        if not endpoint.startswith("tcp://") or not all(
            os.environ.get(k) for k in ("DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH")
        ):
            raise ValueError("Set DOCKER_HOST to a Unix socket, or to TCP with DOCKER_TLS_VERIFY and DOCKER_CERT_PATH.")
        settings["DOCKER_HOST"] = endpoint
        settings["DOCKER_TLS_VERIFY"] = os.environ["DOCKER_TLS_VERIFY"]
        # Docker and Harbor run from scratch directories after this point.
        settings["DOCKER_CERT_PATH"] = str(Path(os.environ["DOCKER_CERT_PATH"]).absolute())
    return settings


def install_local_image(image: str, revision: str, venv: Path, *, pull: bool = False) -> None:
    """The release smoke uses a local build. Consumer jobs must pull an official immutable digest."""
    if pull and not IMAGE.fullmatch(image):
        raise ValueError("Tier 3 requires an official GHCR digest.")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Tier 3 requires an immutable tools-ref commit.")
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Linux", "x86_64", (3, 12)):
        raise ValueError("The Tier 3 image requires a linux/amd64 runner with Python 3.12.")
    venv = venv.absolute()
    if venv.exists() or venv.is_symlink():
        raise ValueError("Choose a fresh virtual environment path for the Tier 3 image.")

    # Neither the registry client nor pip needs the candidate checkout or job credentials.
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "LC_CTYPE") if key in os.environ}
    env.setdefault("PATH", os.defpath)
    with tempfile.TemporaryDirectory(prefix="skillevaluator-tier3-") as temp:
        scratch = Path(temp)
        opts = {"env": {**env, **docker_connection_settings(scratch)}, "cwd": scratch, "check": True}
        if pull:
            subprocess.run(["docker", "pull", image], **opts)
        label = '{{.Os}}/{{.Architecture}} {{index .Config.Labels "org.opencontainers.image.revision"}}'
        inspected = subprocess.run(
            ["docker", "image", "inspect", "--format", label, image], **opts, text=True, stdout=subprocess.PIPE
        )
        if inspected.stdout.splitlines() != [f"linux/amd64 {revision}"]:
            raise ValueError("Tier 3 image platform and OCI revision must match linux/amd64 and tools-ref.")

        created = subprocess.run(
            ["docker", "create", "--pull=never", "--network=none", image], **opts, text=True, stdout=subprocess.PIPE
        )
        container = created.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{64}", container):
            raise ValueError("Docker did not return the ID of the stopped Tier 3 image container.")
        wheels = scratch / "wheelhouse"
        try:
            subprocess.run(["docker", "cp", f"{container}:/opt/skillevaluator/wheelhouse", str(wheels)], **opts)
        finally:
            subprocess.run(["docker", "rm", container], **opts)

        # Construct it at its final location so installed console-script shebangs stay valid.
        venv.mkdir(mode=0o700)
        try:
            python_env = {**env, "PIP_CONFIG_FILE": os.devnull}
            subprocess.run([sys.executable, "-I", "-m", "venv", str(venv)], cwd=scratch, env=python_env, check=True)
            subprocess.run(
                [
                    str(venv / "bin" / "python"),
                    "-I",
                    "-m",
                    "pip",
                    "--isolated",
                    "--disable-pip-version-check",
                    "install",
                    "--no-index",
                    "--no-cache-dir",
                    "--only-binary=:all:",
                    "--find-links",
                    str(wheels),
                    "skillevaluator[tier3]",
                ],
                cwd=scratch,
                env=python_env,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            shutil.rmtree(venv)
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--tools-ref", required=True)
    parser.add_argument("--venv", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        install_local_image(args.image, args.tools_ref, args.venv, pull=True)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    except (OSError, subprocess.SubprocessError):
        print("Could not install the Tier 3 runtime from the published image.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
