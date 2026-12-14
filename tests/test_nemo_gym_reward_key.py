# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score selection belongs to generated Gym datasets, never to an individual task."""

import tomllib
from pathlib import Path

import pytest
from tests.test_nemo_gym_backend import _fake_gym_skill, _native_task, _run_fake_gym

from skillevaluator.tier3.baseline_store import comparison_identity
from skillevaluator.tier3.nemo_gym import runner
from skillevaluator.tier3.nemo_gym.backend import REWARD_KEY_ENV, nemo_gym_settings_errors


@pytest.mark.parametrize(
    ("key", "native", "expected"),
    [(None, False, None), ("  ", False, None), ("overall", False, "overall"), ("overall", True, None)],
)
def test_reward_key_in_both_staged_arms(tmp_path: Path, monkeypatch, key, native, expected) -> None:
    config = (
        "schema_version: 1\nharbor:\n  task_source: native_harbor\ngrading:\n  mode: custom_only\n" if native else ""
    )
    skill, _ = _fake_gym_skill(tmp_path, monkeypatch, config)
    if native:
        _native_task(skill)
    if key is None:
        monkeypatch.delenv(REWARD_KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(REWARD_KEY_ENV, key)
    staged = {}
    original_stage = runner.stage_for_gym

    def record(arm_dir: Path, *args, **kwargs) -> None:
        original_stage(arm_dir, *args, **kwargs)
        manifest = arm_dir / "dataset.toml"
        staged[f"{arm_dir.parent.name}/{arm_dir.name}"] = (
            tomllib.loads(manifest.read_text()) if manifest.exists() else {}
        )

    monkeypatch.setattr(runner, "stage_for_gym", record)
    agents = ["codex", "claude-code"]
    result = _run_fake_gym(skill, tmp_path, max_cases=1, agents=agents)
    backend = result["run_config"]["execution_backend"]
    assert backend.get("reward_key") == expected
    assert ("reward_key" in backend) is bool(expected)
    assert set(staged) == {f"{agent}/{arm}" for agent in agents for arm in ("with", "without")}
    for dataset in staged.values():
        if not native:
            assert dataset["tasks"]
        if expected:
            assert dataset["gym"] == {"defaults": {"reward_key": expected}}
        else:
            assert "gym" not in dataset


def test_reward_key_does_not_split_history() -> None:
    backend = {"name": "nemo-gym", "version": "1", "sandbox": "docker"}
    unset, selected = (
        comparison_identity({"execution_backend": {**backend, **extra}}, {})
        for extra in ({}, {"reward_key": "overall"})
    )
    assert unset == selected


def test_bad_reward_key_rejected_before_launch(tmp_path: Path, monkeypatch) -> None:
    skill, env_log = _fake_gym_skill(tmp_path, monkeypatch)
    monkeypatch.setenv(REWARD_KEY_ENV, "behavior_check")
    assert any(REWARD_KEY_ENV in error for error in nemo_gym_settings_errors())
    result = _run_fake_gym(skill, tmp_path)
    assert REWARD_KEY_ENV in str(result["error"])
    assert not env_log.exists()
