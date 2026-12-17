# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in capacity for standalone Tier 2 context deduplication."""

import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from skillevaluator.deduplication.intra_skill import intra_skill_validator as core
from skillevaluator.deduplication.intra_skill.semantic_clustering import build_clusters
from skillevaluator.deduplication.plugin.commands import run_plugin_skill_context_dedup
from skillevaluator.deduplication.utils.skill_collector import SkillCollectionError, collect_files
from skillevaluator.inference import LLMVerdict
from skillevaluator.models.result import Severity
from skillevaluator.reporting.json_reporter import JSONReporter
from skillevaluator.reporting.retained import retained_results
from skillevaluator.validators.policy import ValidationPolicy, apply_policy

_ENV = "SKILLEVALUATOR_TIER2_LARGE_SKILL"


def _sections(start, stop):
    return "\n".join(f"## Section {index}\n" + "x" * 100 for index in range(start, stop))


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes", "2", " 1"])
def test_only_exact_opt_in_can_exceed_the_default_ceiling(monkeypatch, tmp_path, value):
    if value is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, value)
    (tmp_path / "SKILL.md").write_text(_sections(0, 1025))

    with patch.object(core, "EmbeddingClient") as embedding:
        result = core.IntraSkillValidator().validate(tmp_path)
        embedding.assert_not_called()

    assert result.metadata["work_limit"]["limit"] == 1024
    assert "resource_limits" not in result.metadata


def test_collection_requires_explicit_opt_in_and_stops_at_first_excess_file(monkeypatch, tmp_path):
    monkeypatch.setenv(_ENV, "1")
    for index in range(256):
        (tmp_path / f"{index}.md").write_text("Text")
    assert len(collect_files(tmp_path)) == 256
    for index in range(256, 513):
        (tmp_path / f"{index}.md").write_text("Text")

    with pytest.raises(SkillCollectionError) as default:
        collect_files(tmp_path)
    assert default.value.metadata == {"actual": 257, "limit": 256}
    with pytest.raises(SkillCollectionError) as large:
        collect_files(tmp_path, large_skill=True)
    assert large.value.check_name == "file_count_limit"
    assert large.value.metadata == {"actual": 513, "limit": 512}


@pytest.mark.parametrize("invalid", [1, "1", None])
def test_collection_rejects_non_boolean_opt_in(tmp_path, invalid):
    with pytest.raises(ValueError, match="large_skill"):
        collect_files(tmp_path, large_skill=invalid)
    with pytest.raises(ValueError, match="large_skill"):
        build_clusters([], large_skill=invalid)


def test_opt_in_is_scoped_to_one_validator_and_survives_json_replay(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    large = core.IntraSkillValidator()
    monkeypatch.delenv(_ENV)
    default = core.IntraSkillValidator()

    payload = json.loads(JSONReporter().render_all([large.validate(tmp_path)]))
    assert payload["results"][0]["resource_limits"]["chunks"] == 2048
    (restored,) = retained_results(payload, allowed_tiers={2})
    assert restored.metadata["resource_limits"]["files"] == 512
    assert "resource_limits" not in json.loads(JSONReporter().render(default.validate(tmp_path)))


def test_policy_cannot_waive_large_skill_file_overflow(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    for index in range(513):
        (tmp_path / f"ref-{index:03d}.md").write_text("Text")
    policy = ValidationPolicy(severity_overrides={"CONTENT_DEDUP.*": Severity.LOW})

    with patch.object(core, "EmbeddingClient") as embedding:
        (result,) = apply_policy([core.IntraSkillValidator().validate(tmp_path)], policy)

    assert not result.passed
    assert result.status == "incomplete"
    assert result.findings == []
    assert result.metadata["work_limit"] == {
        "check_name": "file_count_limit",
        "actual": 513,
        "limit": 512,
        "file_path": "ref-512.md",
    }
    embedding.assert_not_called()


def test_policy_cannot_waive_large_skill_unsafe_input(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    (tmp_path / "SKILL.md").symlink_to("missing.md")
    policy = ValidationPolicy(severity_overrides={"CONTENT_DEDUP.*": Severity.LOW})

    (result,) = apply_policy([core.IntraSkillValidator().validate(tmp_path)], policy)

    assert not result.passed
    assert result.status == "incomplete"
    assert result.findings[0].check_name == "unsafe_path"


def test_large_skill_still_rejects_oversized_files(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    (tmp_path / "SKILL.md").write_bytes(b"x" * 1_048_577)

    result = core.IntraSkillValidator().validate(tmp_path)

    assert result.status == "incomplete"
    assert result.findings[0].check_name == "file_size_limit"
    assert result.findings[0].metadata["limit_bytes"] == 1_048_576
    assert result.metadata["resource_limits"]["files"] == 512


def test_large_skill_compares_first_and_last_chunks_at_both_ceilings(tmp_path, monkeypatch):
    # 512 files with four sections each. Only the last repeats the first.
    monkeypatch.setenv(_ENV, "1")
    (tmp_path / "SKILL.md").write_text(_sections(0, 4))
    for index in range(1, 511):
        (tmp_path / f"ref-{index:03d}.md").write_text(_sections(index * 4, index * 4 + 4))
    (tmp_path / "ref-511.md").write_text(_sections(2044, 2047) + "\n" + _sections(0, 1))

    vectors = {}

    def embed(batch):
        # Distinct sections use distinct directions. Preserve identical text across batches.
        return [vectors.setdefault(text, [math.cos(len(vectors)), math.sin(len(vectors))]) for text in batch]

    with (
        patch.object(core, "EmbeddingClient") as embedding,
        patch.object(core, "LLMClient"),
        patch.object(core, "analyze_cluster", return_value=LLMVerdict("DUPLICATE", 0.95, "Repeated", "Consolidate")),
    ):
        embedding.return_value.embed.side_effect = embed
        result = core.IntraSkillValidator(threshold=1.0).validate(tmp_path)

    assert result.metadata["resource_limits"] == {
        "files": 512,
        "chunks": 2048,
        "pair_comparisons": 2_096_128,
        "scalar_comparisons": 2_146_435_072,
    }
    assert [detail.metadata for detail in result.success_details] == [{"file_count": 512}, {"chunk_count": 2048}]
    (finding,) = result.findings
    assert finding.check_name == "duplicate"
    assert finding.metadata["source_files"] == ["SKILL.md", "ref-511.md"]


def test_chunk_overflow_precedes_embedding_and_plugin_retains_its_ceiling(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    manifest = tmp_path / "SKILL.md"
    with patch.object(core, "EmbeddingClient") as embedding:
        manifest.write_text(_sections(0, 2049))
        result = core.IntraSkillValidator().validate(tmp_path)
        assert result.status == "incomplete"
        assert result.metadata["work_limit"] == {
            "check_name": "chunk_count_limit",
            "actual": 2049,
            "limit": 2048,
            "file_path": "SKILL.md",
        }

        manifest.write_text(_sections(0, 1025))
        profile = SimpleNamespace(bundled_skills=[SimpleNamespace(path=tmp_path, root_relative="skills/example")])
        (member,) = run_plugin_skill_context_dedup(profile, max_chunks=2048)
        assert member.metadata["work_limit"]["limit"] == 1024
        assert "resource_limits" not in member.metadata
        embedding.assert_not_called()


def test_large_skill_rejects_wide_embeddings_after_one_batch(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    (tmp_path / "SKILL.md").write_text(_sections(0, 1449))
    with patch.object(core, "EmbeddingClient") as embedding:
        embedding.return_value.embed.side_effect = lambda batch: [[1.0] * 2048 for _ in batch]
        result = core.IntraSkillValidator().validate(tmp_path)

    assert result.status == "incomplete"
    assert result.metadata["work_limit"]["check_name"] == "scalar_comparison_limit"
    assert result.metadata["work_limit"]["effective_chunk_limit"] == 1448
    assert result.metadata["work_limit"]["limit"] == 2_146_435_072
    assert embedding.return_value.embed.call_count == 1


def test_large_skill_does_not_raise_llm_member_limit(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    (tmp_path / "SKILL.md").write_text(_sections(0, 1025))
    with patch.object(core, "EmbeddingClient") as embedding, patch.object(core, "LLMClient") as llm:
        embedding.return_value.embed.side_effect = lambda batch: [[1.0] for _ in batch]
        result = core.IntraSkillValidator().validate(tmp_path)

    assert result.metadata["work_limit"] == {"check_name": "llm_cluster_member_limit", "actual": 1025, "limit": 1024}
    llm.assert_not_called()


def test_clustering_preserves_default_and_large_hard_limits(monkeypatch, make_chunk):
    monkeypatch.setenv(_ENV, "1")
    chunks = [make_chunk(embedding=[1.0] * 2048)] * 2049
    with pytest.raises(ValueError, match="chunk count"):
        build_clusters(chunks[:1025])
    with pytest.raises(ValueError, match="chunk count"):
        build_clusters(chunks, large_skill=True)
    with pytest.raises(ValueError, match="scalar comparison"):
        build_clusters(chunks[:1449], large_skill=True)


def test_json_and_replay_only_keep_recognized_integer_limits(tmp_path, monkeypatch):
    monkeypatch.setenv(_ENV, "1")
    result = core.IntraSkillValidator().validate(tmp_path)
    untrusted = {"files": 512, "chunks": True, "pair_comparisons": "text", "scalar_comparisons": -1, "extra": 42}
    result.metadata["resource_limits"] = untrusted
    payload = json.loads(JSONReporter().render_all([result]))
    assert payload["results"][0]["resource_limits"] == {"files": 512}

    payload["results"][0]["resource_limits"] = untrusted
    (restored,) = retained_results(payload, allowed_tiers={2})
    assert restored.metadata["resource_limits"] == {"files": 512}
