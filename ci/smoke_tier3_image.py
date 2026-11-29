# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001, T201 -- standalone image verification CLI.
"""Exercise the direct Tier 3 image and its offline Linux runner install without provider credentials."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from ci.install_tier3_image import docker_connection_settings, install_local_image
    from ci.smoke_image import SmokeError, _commit, _git, _load, _require
else:
    from install_tier3_image import docker_connection_settings, install_local_image
    from smoke_image import SmokeError, _commit, _git, _load, _require

# The same immutable Python image used by the controller. The synthetic trial needs only a POSIX shell.
TRIAL_IMAGE = "python:3.12-slim-bookworm@sha256:62ed8e07e544e8555c5d93748d5275015136b7f5c52b5e8679b4de339c3779d3"


def _direct_worker(image: str, revision: str, scratch: Path, reports: Path, docker_env: dict[str, str]) -> None:
    workspace = scratch / "candidate"
    workspace.mkdir()
    _git(workspace, "init", "--quiet", "--template=")
    skill = workspace / "skills/alpha"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: alpha\ndescription: Sort a list.\n---\nSort alphabetically.\n")
    head = _commit(workspace, "Add a synthetic skill")
    reports.mkdir()
    reports.chmod(0o777)  # Only this temporary output is writable by the image's non-root user.
    common = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,mode=1777",
    ]
    marker = subprocess.check_output(
        [
            *common,
            "--entrypoint",
            "/bin/sh",
            image,
            "-ec",
            'test "$(id -u)" = 10001; docker compose version >&2; docker buildx version >&2; cat /opt/skillevaluator/revision',
        ],
        env=docker_env,
        text=True,
        timeout=60,
    )
    _require(marker.splitlines() == [revision], "Installed revision differs from the image label")
    # Resolve from an empty installation so the Bookworm venv cannot mask a missing glibc 2.28 wheel.
    subprocess.run(
        [
            *common,
            "--entrypoint",
            "/opt/skillevaluator/.venv/bin/python",
            image,
            "-I",
            "-m",
            "pip",
            "--isolated",
            "--disable-pip-version-check",
            "install",
            "--quiet",
            "--dry-run",
            "--ignore-installed",
            "--no-index",
            "--no-cache-dir",
            "--only-binary=:all:",
            "--find-links=/opt/skillevaluator/wheelhouse",
            "--platform",
            "manylinux_2_28_x86_64",
            "--platform",
            "manylinux_2_17_x86_64",
            "--platform",
            "manylinux2014_x86_64",
            "skillevaluator[tier3]",
        ],
        env=docker_env,
        check=True,
        timeout=120,
    )
    subprocess.run(
        [
            *common,
            "--mount",
            f"type=bind,src={workspace},dst=/workspace,readonly",
            "--mount",
            f"type=bind,src={reports},dst=/reports",
            "-e",
            f"REPORT_COMMIT={head}",
            "-e",
            f"SKILLEVALUATOR_TOOLS_REF={revision}",
            image,
            "--workspace",
            "/workspace",
            "--reports",
            "/reports",
        ],
        env=docker_env,
        check=True,
        timeout=120,
    )
    manifest = _load(reports / "tier3/ci-tier.json")
    (tier,) = manifest["tiers"]
    _require(manifest["commit"] == head and manifest["runtime"]["tools_ref"] == revision, "Incorrect source identity")
    _require(manifest["selection"]["selected"] == ["skills/alpha"], "The image did not select the synthetic skill")
    _require(
        tier["tier"] == 3
        and tier["status"] == "incomplete"
        and "credential is missing" in tier["reason"]
        and tier["required"] is False
        and manifest["overall_passed"] is True,
        "Expected a successful advisory job retaining explicit missing-credential evidence",
    )


def _oracle_trial(venv: Path, scratch: Path, output: Path, docker_env: dict[str, str]) -> None:
    task = scratch / "oracle-smoke"
    for directory in ("environment", "solution", "tests"):
        (task / directory).mkdir(parents=True)
    (task / "task.toml").write_text('schema_version = "1.4"\n')
    (task / "instruction.md").write_text("Write the word verified to /tmp/answer.\n")
    (task / "environment/Dockerfile").write_text(f"FROM {TRIAL_IMAGE}\n")
    (task / "solution/solve.sh").write_text("#!/bin/sh\necho verified > /tmp/answer\n")
    (task / "tests/test.sh").write_text(
        '#!/bin/sh\nset -eu\ntest "$(cat /tmp/answer)" = verified\necho 1 > /logs/verifier/reward.txt\n'
    )
    (task / "solution/solve.sh").chmod(0o755)
    (task / "tests/test.sh").chmod(0o755)
    env = {
        **docker_env,
        "PATH": f"{venv / 'bin'}:{docker_env['PATH']}",
        "HARBOR_TELEMETRY": "0",
        "PYTHON_DOTENV_DISABLED": "1",
        "NO_COLOR": "1",
    }
    with (output / "oracle.log").open("wb") as log:
        subprocess.run(
            [
                str(venv / "bin/harbor"),
                "run",
                "--agent",
                "oracle",
                "--path",
                str(task),
                "--env",
                "skillevaluator.tier3.harbor.secure_docker_environment:SkillEvaluatorSecureDockerEnvironment",
                "--jobs-dir",
                str(scratch / "jobs"),
                "--job-name",
                "smoke",
                "--quiet",
            ],
            env=env,
            cwd=scratch,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )
    (trial,) = (scratch / "jobs/smoke").glob("*/result.json")
    result = _load(trial)
    (output / "oracle-result.json").write_text(json.dumps(result, indent=2) + "\n")
    _require(result.get("exception_info") is None, "The Harbor oracle encountered an error")
    _require(
        result["verifier_result"]["rewards"] == {"reward": 1.0}, "The verifier did not observe the oracle's answer"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:@-]{0,511}", args.image):
        parser.error("Expected a local image tag or digest")
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve(strict=True)
    _require(not args.output.is_symlink() and not any(output.iterdir()), "Choose a fresh evidence directory")
    receipt = {"image": args.image, "verified": False}
    try:
        with tempfile.TemporaryDirectory(prefix="skillevaluator-tier3-smoke-") as temporary:
            scratch = Path(temporary).resolve()
            docker_env = {"PATH": os.environ["PATH"], "HOME": str(scratch), **docker_connection_settings(scratch)}
            revision = subprocess.check_output(
                [
                    "docker",
                    "image",
                    "inspect",
                    "--format",
                    '{{index .Config.Labels "org.opencontainers.image.revision"}}',
                    args.image,
                ],
                env=docker_env,
                text=True,
                timeout=30,
            ).strip()
            _require(bool(re.fullmatch(r"[0-9a-f]{40}", revision)), "Image lacks a full source revision")
            receipt["source_revision"] = revision
            _direct_worker(args.image, revision, scratch, output / "reports", docker_env)
            venv = scratch / "venv"
            install_local_image(args.image, revision, venv)
            _oracle_trial(venv, scratch, output, docker_env)
        receipt["verified"] = True
        return 0
    except (OSError, ValueError, KeyError, TypeError, SmokeError, subprocess.SubprocessError) as exc:
        receipt["error"] = str(exc)
        print(f"Tier 3 image smoke failed: {exc}")
        return 1
    finally:
        (output / "smoke-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
