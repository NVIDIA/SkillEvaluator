# SPDX-License-Identifier: Apache-2.0
"""The image and native Harbor checks must qualify the same Docker engine."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ci import smoke_tier3_image as smoke


@pytest.mark.parametrize(
    "connection",
    [
        {"DOCKER_HOST": "unix:///run/user/1001/docker.sock"},
        {"DOCKER_HOST": "tcp://engine.test:2376", "DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": "/runner/tls"},
        {"DOCKER_HOST": "tcp://engine.test:2376", "DOCKER_TLS_VERIFY": "1", "DOCKER_CERT_PATH": "runner/tls"},
    ],
)
def test_smoke_selects_one_engine_for_docker_and_harbor(tmp_path, monkeypatch, connection):
    monkeypatch.chdir(tmp_path)
    for key, value in connection.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DOCKER_CONTEXT", "different-engine")
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "private-config"))
    monkeypatch.setenv("GH_TOKEN", "test-only")
    monkeypatch.setenv("DOCKER_AUTH_CONFIG", "test-only")
    output = tmp_path / "evidence"
    monkeypatch.setattr(sys, "argv", ["smoke", "--image", "tier3:test", "--output", str(output)])
    monkeypatch.setattr(smoke, "_direct_worker", lambda *_: None)
    monkeypatch.setattr(smoke, "install_local_image", lambda *_: None)

    def run(argv, **kwargs):
        env = kwargs.get("env", {})
        for key, value in connection.items():
            if key == "DOCKER_CERT_PATH":
                assert kwargs.get("cwd", Path.cwd()) / env[key] == tmp_path / value
            else:
                assert env[key] == value
        assert not env.keys() & {"DOCKER_CONTEXT", "GH_TOKEN", "DOCKER_AUTH_CONFIG"}
        assert json.loads((Path(env["DOCKER_CONFIG"]) / "config.json").read_text(encoding="utf-8")) == {
            "auths": {"ghcr.io": {}}
        }
        if argv[0] == "docker":
            return subprocess.CompletedProcess(argv, 0, stdout="b" * 40 + "\n")
        assert Path(argv[0]).name == "harbor"
        trial = Path(argv[argv.index("--jobs-dir") + 1]) / "smoke/trial"
        trial.mkdir(parents=True)
        (trial / "result.json").write_text('{"verifier_result":{"rewards":{"reward":1.0}}}', encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert smoke.main() == 0
    assert (output / "oracle-result.json").is_file()
