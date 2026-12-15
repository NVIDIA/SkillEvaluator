# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public CLI checks for opt-in skill setup verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.tier3.harbor import runner, setup_check


@pytest.mark.parametrize(
    "args",
    [
        ["--skill", "."],
        ["--verify-setup"],
        *[
            ["--verify-setup", "--skill", ".", *extra]
            for extra in (
                ["--tier", "1"],
                ["--tier", "all"],
                ["--env-mode", "local"],
                ["--backend", "nemo-gym"],
                ["--verify-models"],
                ["--agents", "codex"],
                ["--agent-model", "codex=test"],
                ["--ek", "foo=bar"],
            )
        ],
    ],
)
def test_invalid_setup_options_never_launch(args, monkeypatch):
    monkeypatch.setattr(runner, "_check_prerequisites", lambda **_kw: pytest.fail("unexpected probe"))
    result = CliRunner().invoke(cli, ["doctor", *args])
    assert result.exit_code == 2, result.output
    assert "--verify-setup" in result.output


@pytest.mark.parametrize("prefix", [["doctor"], ["tier3", "doctor"]])
@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("as_json", [False, True])
def test_setup_output_and_exit_code(tmp_path: Path, prefix, success, as_json, monkeypatch):
    status = "pass" if success else "fail"

    def check(skill: Path):
        assert skill == tmp_path.resolve()
        return [("Skill setup", status, "Selected case")]

    monkeypatch.setattr(setup_check, "setup_readiness_rows", check)
    monkeypatch.setattr(runner, "resolve_llm_provider", lambda: pytest.fail("unexpected provider"))
    args = [*prefix, "--skill", str(tmp_path), "--verify-setup"]
    result = CliRunner().invoke(cli, [*args, "--json"] if as_json else args)
    assert result.exit_code == (0 if success else 1), (result.output, result.exception)
    if as_json:
        payload = json.loads(result.stdout)
        assert payload["status"] == status
        assert payload["tiers"][0]["checks"][0]["detail"] == "Selected case"
    else:
        assert "Selected case" in result.output
