# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One unreadable manifest must not discard quality results for other skills."""

from __future__ import annotations

from pathlib import Path

import pytest

from skillevaluator.models.result import Severity
from skillevaluator.validators.policy import ValidationPolicy, apply_policy
from skillevaluator.validators.quality_score import QualityScoreValidator


def _skill(root, name, *, readable=True):
    skill = root / name
    skill.mkdir()
    content = f"---\nname: {name}\ndescription: Use when checking a valid skill.\n---\n# Instructions\n"
    (skill / "SKILL.md").write_bytes(content.encode("utf-8") + (b"" if readable else b"\xff"))
    return skill


def _unlink_after_discovery(validator, monkeypatch, manifests):
    original = validator._find_all_skills

    def discover(root):
        skills = original(root)
        for manifest in manifests:
            manifest.unlink()
        return skills

    monkeypatch.setattr(validator, "_find_all_skills", discover)


def test_invalid_utf8_manifest_fails_without_a_quality_grade(tmp_path):
    skill = _skill(tmp_path, "broken", readable=False)

    result = QualityScoreValidator().validate(skill)

    assert result.passed is False
    assert any(str(skill / "SKILL.md") in reason and "read" in reason for reason in result.gate_failures)
    assert "quality_scores" not in result.metadata
    assert "quality_config" in result.metadata
    assert not any(detail.check_name == "quality_score" for detail in result.success_details)


@pytest.mark.parametrize("failure", ["encoding", "permission", "disappeared", "disappeared_before_lookup"])
def test_unreadable_member_keeps_healthy_quality_results(tmp_path, monkeypatch, failure):
    broken = _skill(tmp_path, "broken", readable=failure != "encoding")
    healthy = _skill(tmp_path, "healthy")
    validator = QualityScoreValidator()
    expected = validator.validate(healthy).metadata["quality_scores"]
    manifest = broken / "SKILL.md"

    if failure == "disappeared_before_lookup":
        _unlink_after_discovery(validator, monkeypatch, [manifest])
    elif failure != "encoding":
        original = Path.read_text

        def fail_read(path, *args, **kwargs):
            if path == manifest:
                if failure == "permission":
                    raise PermissionError("manifest is not readable")
                raise FileNotFoundError("manifest disappeared after discovery")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", fail_read)

    result = validator.validate(tmp_path)

    assert result.passed is False
    if failure == "disappeared_before_lookup":
        assert not manifest.exists()
        assert any(
            finding.check_name == "skill_manifest"
            and finding.message == "SKILL.md not found"
            and str(broken) in finding.file_path
            for finding in result.findings
        )
    else:
        assert any("[broken]" in reason and str(manifest) in reason for reason in result.gate_failures)
    assert result.metadata["quality_scores_all"] == [{**expected, "collection_skill_path": "healthy"}]
    assert result.metadata["quality_scores"]["skill_count"] == 1
    assert result.metadata["quality_scores"]["overall_score"] == expected["overall_score"]


@pytest.mark.parametrize("failure", ["encoding", "disappeared_before_lookup"])
def test_all_unreadable_members_do_not_produce_an_aggregate_grade(tmp_path, monkeypatch, failure):
    members = [_skill(tmp_path, name, readable=failure != "encoding") for name in ("first", "second")]
    validator = QualityScoreValidator()
    if failure == "disappeared_before_lookup":
        _unlink_after_discovery(validator, monkeypatch, [member / "SKILL.md" for member in members])

    result = validator.validate(tmp_path)

    assert result.passed is False
    if failure == "disappeared_before_lookup":
        assert all(not (member / "SKILL.md").exists() for member in members)
        assert [finding.message for finding in result.findings] == ["SKILL.md not found"] * 2
    else:
        assert len(result.gate_failures) == 2
    assert "quality_scores" not in result.metadata
    assert "quality_scores_all" not in result.metadata

    apply_policy([result], ValidationPolicy(severity_overrides={"QUALITY.*": Severity.INFO}))

    assert result.passed is False
