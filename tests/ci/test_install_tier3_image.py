# SPDX-License-Identifier: Apache-2.0
"""The protected Tier 3 runtime comes from a stopped, revision-matched image."""

import subprocess
from pathlib import Path

import pytest

from ci import install_tier3_image as installer

IMAGE = "ghcr.io/nvidia/skillevaluator-tier3@sha256:" + "a" * 64
REVISION = "b" * 40


@pytest.fixture
def install(tmp_path, monkeypatch):
    calls = []
    target = tmp_path / "runtime"
    monkeypatch.setattr(installer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(installer.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(installer.sys, "version_info", (3, 12, 1))
    monkeypatch.setenv("GH_TOKEN", "test-only")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-only")
    for key in ("DOCKER_HOST", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DOCKER_CONTEXT", "unselected")
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "private-registry"))
    monkeypatch.setenv("DOCKER_AUTH_CONFIG", "test-only")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PIP_FIND_LINKS", "https://untrusted.invalid/")
    revision = [REVISION]
    failing = []

    def run(argv, **kwargs):
        args = [str(arg) for arg in argv]
        calls.append((args, kwargs))
        if failing and failing[0] in args:
            raise subprocess.CalledProcessError(1, argv)
        if "inspect" in args:
            output = "linux/amd64 " + revision[0] + "\n"
        elif "create" in args:
            output = "c" * 64 + "\n"
        else:
            output = ""
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(installer.subprocess, "run", run)
    args = ["--image", IMAGE, "--tools-ref", REVISION, "--venv", str(target)]
    return args, calls, target, revision, failing


def test_installs_offline_from_verified_image_without_mounts_or_credentials(install):
    args, calls, target, _, _ = install
    assert installer.main(args) == 0
    docker = [cmd[1:] for cmd, _ in calls if cmd[0] == "docker"]
    assert [command[0] for command in docker] == ["pull", "image", "create", "cp", "rm"]
    assert docker[0][-1] == docker[1][-1] == docker[2][-1] == IMAGE
    assert "--pull=never" in docker[2]
    assert docker[3][1] == "c" * 64 + ":/opt/skillevaluator/wheelhouse"
    assert docker[4][-1] == "c" * 64
    assert not any("run" in command or "--privileged" in command or "--mount" in command for command in docker)
    assert not Path(calls[0][1]["env"]["DOCKER_CONFIG"]).exists()
    expected = {
        str(target / "bin" / "python"),
        "--isolated",
        "--no-index",
        "--only-binary=:all:",
        "skillevaluator[tier3]",
    }
    assert expected <= set(calls[-1][0])
    for _, kwargs in calls:
        assert not kwargs["env"].keys() & {"GH_TOKEN", "DOCKER_HOST", "PYTHONPATH", "NVIDIA_API_KEY", "PIP_FIND_LINKS"}
        assert kwargs["cwd"] != Path.cwd()


@pytest.mark.parametrize(
    "connection",
    [
        {"DOCKER_HOST": "unix:///run/user/1001/docker.sock"},
        {"DOCKER_HOST": "tcp://engine.test:2376", "DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": "/runner/tls"},
        {"DOCKER_HOST": "tcp://engine.test:2376", "DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": "runner/tls"},
    ],
)
def test_explicit_daemon_settings_reach_docker_only(install, tmp_path, monkeypatch, connection):
    args, calls, *_ = install
    monkeypatch.chdir(tmp_path)
    for key, value in connection.items():
        monkeypatch.setenv(key, value)
    assert installer.main(args) == 0
    for argv, kwargs in calls:
        if argv[0] == "docker":
            for key, value in connection.items():
                if key == "DOCKER_CERT_PATH":
                    assert kwargs["cwd"] / kwargs["env"][key] == tmp_path / value
                else:
                    assert kwargs["env"][key] == value
            assert not kwargs["env"]["DOCKER_CONFIG"].endswith("private-registry")
        else:
            assert not kwargs["env"].keys() & connection.keys()
            assert "DOCKER_CONFIG" not in kwargs["env"]
        assert not kwargs["env"].keys() & {"DOCKER_CONTEXT", "DOCKER_AUTH_CONFIG"}


def test_plain_tcp_never_supplies_executable_wheels(install, monkeypatch):
    args, calls, *_ = install
    monkeypatch.setenv("DOCKER_HOST", "tcp://engine.test:2375")
    assert installer.main(args) == 1
    assert not calls


def test_release_smoke_installs_the_local_build_without_a_registry(install):
    _, calls, target, _, _ = install
    installer.install_local_image("skillevaluator-tier3:ci", REVISION, target)
    assert [cmd[1] for cmd, _ in calls if cmd[0] == "docker"] == ["image", "create", "cp", "rm"]


@pytest.mark.parametrize("bad", ["latest", "namespace", "revision", "platform", "python", "existing"])
def test_invalid_inputs_never_pull_or_modify_target(install, bad, monkeypatch):
    args, calls, target, _, _ = install
    if bad == "latest":
        args[1] = IMAGE.split("@", maxsplit=1)[0] + ":latest"
    elif bad == "namespace":
        args[1] = IMAGE.replace("nvidia/", "other/")
    elif bad == "revision":
        args[3] = "main"
    elif bad == "platform":
        monkeypatch.setattr(installer.platform, "machine", lambda: "aarch64")
    elif bad == "python":
        monkeypatch.setattr(installer.sys, "version_info", (3, 11, 0))
    else:
        target.mkdir()
    assert installer.main(args) == 1
    assert not calls
    assert target.exists() == (bad == "existing")


def test_revision_mismatch_never_exports_or_installs_wheels(install):
    args, calls, target, revision, _ = install
    revision[0] = "f" * 40
    assert installer.main(args) == 1
    assert [cmd[1] for cmd, _ in calls] == ["pull", "image"]
    assert not target.exists()


@pytest.mark.parametrize("fail", ["cp", "install"])
def test_failure_removes_stopped_container_and_partial_venv(install, fail):
    args, calls, target, _, failing = install
    failing.append(fail)
    assert installer.main(args) == 1
    assert any(cmd[:2] == ["docker", "rm"] for cmd, _ in calls)
    assert not target.exists()
