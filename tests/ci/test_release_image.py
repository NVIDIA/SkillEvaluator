# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import urllib.error
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location("release_image", ROOT / "ci/release_image.py")
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)
IMAGE = "ghcr.io/owner/scanner"
REVISION = "a" * 40


class Response(io.BytesIO):
    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}


def registry(monkeypatch, outcome):
    calls = []

    def open_url(request, timeout):
        calls.append(request)
        if "/token?" in request.full_url:
            return Response(b'{"token":"test-bearer"}')
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(release.urllib.request, "urlopen", open_url)
    return calls


def test_resolves_existing_tag_and_checks_manifest_content(monkeypatch):
    body = b'{"schemaVersion":2}'
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    calls = registry(monkeypatch, Response(body, {"Docker-Content-Digest": digest}))
    assert release.resolve_digest(IMAGE, REVISION, token="secret", actor="owner") == f"{IMAGE}@{digest}"
    assert calls[0].get_header("Authorization").startswith("Basic ")
    assert calls[1].get_header("Authorization") == "Bearer test-bearer"
    assert calls[1].full_url.endswith("/manifests/sha-" + REVISION)


def test_only_explicit_registry_not_found_permits_new_build(monkeypatch):
    error = urllib.error.HTTPError(
        "https://ghcr.io", 404, "missing", {}, io.BytesIO(b'{"errors":[{"code":"MANIFEST_UNKNOWN"}]}')
    )
    registry(monkeypatch, error)
    assert release.resolve_digest(IMAGE, REVISION) is None


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
def test_authentication_and_transient_failures_do_not_allow_overwrite(monkeypatch, status):
    error = urllib.error.HTTPError("https://ghcr.io", status, "failed", {}, io.BytesIO(b""))
    registry(monkeypatch, error)
    with pytest.raises(release.ReleaseImageError, match=rf"^Registry lookup failed with HTTP {status}\.$"):
        release.resolve_digest(IMAGE, REVISION)


@pytest.mark.parametrize("error", [TimeoutError(), urllib.error.URLError("unreachable")])
def test_network_failures_report_incomplete_registry_lookup(monkeypatch, error):
    registry(monkeypatch, error)
    with pytest.raises(release.ReleaseImageError, match=r"^Registry lookup could not verify the image revision\.$"):
        release.resolve_digest(IMAGE, REVISION)


def test_unrecognized_not_found_and_digest_mismatch_fail_closed(monkeypatch):
    error = urllib.error.HTTPError("https://ghcr.io", 404, "missing", {}, io.BytesIO(b'{"errors":[{"code":"DENIED"}]}'))
    registry(monkeypatch, error)
    with pytest.raises(release.ReleaseImageError, match="missing manifest"):
        release.resolve_digest(IMAGE, REVISION)
    registry(monkeypatch, Response(b"changed content", {"Docker-Content-Digest": "sha256:" + "0" * 64}))
    with pytest.raises(release.ReleaseImageError, match="digest"):
        release.resolve_digest(IMAGE, REVISION)


@pytest.mark.parametrize(
    ("mismatch", "error"),
    [
        (None, ""),
        ("manifest", "digest"),
        ("config", "digest"),
        ("missing", "HTTP 404"),
        ("platform", "linux/amd64"),
        ("revision", "revision"),
    ],
)
def test_public_digest_checks_exact_manifest_and_runtime_metadata(monkeypatch, mismatch, error):
    config = json.dumps(
        {
            "os": "linux",
            "architecture": "arm64" if mismatch == "platform" else "amd64",
            "config": {
                "Labels": {"org.opencontainers.image.revision": "b" * 40 if mismatch == "revision" else REVISION}
            },
        }
    ).encode()
    config_digest = "sha256:" + hashlib.sha256(config).hexdigest()
    manifest = json.dumps({"schemaVersion": 2, "config": {"digest": config_digest}}).encode()
    digest = "sha256:" + hashlib.sha256(manifest).hexdigest()
    seen = []

    def get(_opener, request, *, timeout):
        seen.append(request)
        if "/token?" in request.full_url:
            assert not request.get_header("Authorization")
            return Response(b'{"token":"test-bearer"}')
        assert request.get_header("Authorization") == "Bearer test-bearer"
        if request.full_url.endswith("/manifests/" + digest):
            if mismatch == "missing":
                raise urllib.error.HTTPError(request.full_url, 404, "missing", {}, None)
            return Response(manifest + b" " if mismatch == "manifest" else manifest)
        assert request.full_url.endswith("/blobs/" + config_digest)
        return Response(config + b" " if mismatch == "config" else config)

    monkeypatch.setattr(release.urllib.request.OpenerDirector, "open", get)
    if mismatch is None:
        release.verify_public_digest(f"{IMAGE}@{digest}", REVISION)
        assert len(seen) == 3
    else:
        with pytest.raises(release.ReleaseImageError, match=error):
            release.verify_public_digest(f"{IMAGE}@{digest}", REVISION)


@pytest.mark.parametrize("scenario", ["existing", "new", "race", "auth-error", "wrong-revision"])
def test_release_shell_never_pushes_an_existing_or_unverified_tag(tmp_path, scenario):
    workflow = yaml.load((ROOT / ".github/workflows/release-tier1-image.yml").read_text(), Loader=yaml.BaseLoader)
    publish = workflow["jobs"]["publish"]
    script = next(step["run"] for step in publish["steps"] if step.get("id") == "release")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    docker = binaries / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [ "$1" = login ]; then cat >/dev/null; fi\n'
        'if [ "$1" = inspect ]; then\n'
        '  if [ "$SCENARIO" = wrong-revision ]; then printf "bad-revision\\n"; else printf "%s\\n" "$SOURCE_SHA"; fi\n'
        "fi\n"
    )
    docker.chmod(0o755)
    python = binaries / "python3"
    python.write_text(
        "#!/bin/sh\n"
        'case "$*" in *--require*) exit 0 ;; esac\n'
        'case "$SCENARIO" in auth-error) exit 1 ;; race) exists=true ;; *) exists=false ;; esac\n'
        'printf "exists=%s\\n" "$exists" > "$RUNNER_TEMP/pre-push-check"\n'
    )
    python.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
        "RUNNER_TEMP": str(tmp_path),
        "COMMAND_LOG": str(tmp_path / "commands"),
        "SCENARIO": scenario,
        "IMAGE": IMAGE,
        "SOURCE_SHA": REVISION,
        "GHCR_TOKEN": "dummy",
        "GITHUB_ACTOR": "owner",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "EXISTING_IMAGE": IMAGE + "@sha256:" + "b" * 64 if scenario in {"existing", "wrong-revision"} else "",
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script], env=environment, capture_output=True, text=True
    )
    commands = (tmp_path / "commands").read_text()
    assert ("push " in commands) is (scenario == "new"), (commands, result.returncode, result.stderr)
    assert (result.returncode == 0) is (scenario in {"existing", "new"})
    if scenario == "existing":
        assert "pull " + environment["EXISTING_IMAGE"] in commands


def test_anonymous_verification_retry_has_no_build_or_write_permission():
    workflow = yaml.load((ROOT / ".github/workflows/release-tier1-image.yml").read_text(), Loader=yaml.BaseLoader)
    onboarding = workflow["jobs"]["onboarding"]
    assert onboarding["needs"] == ["publish", "tier2", "tier3"]
    assert onboarding["env"]["IMAGE_DIGEST"] == "${{ needs.publish.outputs.image_digest }}"
    assert onboarding["permissions"] == {"contents": "read"}
    commands = "\n".join(step.get("run", "") for step in onboarding["steps"])
    assert "docker build" not in commands and "docker push" not in commands and "docker login" not in commands
    assert 'pull "$IMAGE_DIGEST"' in commands
    assert 'ci/smoke_image.py --image "$IMAGE_DIGEST"' in commands
    assert 'ci/release_bundle.py --version "$VERSION" --source-sha "$SOURCE_SHA"' in commands
    assert any(step.get("with", {}).get("name") == "ci-bundle-${{ inputs.version }}" for step in onboarding["steps"])


def test_scanner_locks_cover_every_requirement_with_hashes():
    requirements = ROOT / "ci/requirements"
    for source in requirements.glob("*.in"):
        locked = source.with_suffix(".txt").read_text()
        entries = locked.replace("\\\n", " ").splitlines()
        assert entries
        for entry in entries:
            if not entry.strip() or entry.startswith("#"):
                continue
            assert "==" in entry or " @ https://github.com/NVIDIA/SkillSpector/archive/" in entry
            assert "--hash=sha256:" in entry
    dockerfile = (ROOT / "ci/Dockerfile.tier1").read_text()
    assert "python:3.12-slim-bookworm@sha256:" in dockerfile
    assert dockerfile.count("--require-hashes") == 4
    assert "--no-build-isolation" in dockerfile


def test_tier3_wheel_build_uses_the_hash_locked_backend_offline():
    dockerfile = (ROOT / "ci/Dockerfile.tier3").read_text().replace("\\\n", " ")
    commands = [line.split() for line in dockerfile.splitlines() if line.startswith("RUN ")]
    install = next(command for command in commands if "skillevaluator-build.txt" in command)
    build = next(command for command in commands if "build" in command and "--wheel" in command)
    assert {"--require-hashes", "--only-binary=:all:"} <= set(install)
    assert {"--network=none", "--offline", "--no-build-isolation"} <= set(build)
    assert install[install.index("--python") + 1] == build[build.index("--python") + 1]
