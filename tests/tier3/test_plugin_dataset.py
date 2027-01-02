# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrapper skill and bounded dataset preparation for a private plugin evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from skillevaluator.plugin_inventory import plugin_inventory_for_root
from skillevaluator.tier3.plugin_prepare import PreparationError, prepare_runtime_package, stage_wrapper_skill


def _skill(name: str) -> str:
    return f"---\nname: {name}\ndescription: {name} skill.\n---\nBody.\n"


def _tree(root: Path, files: dict) -> Path:
    for rel, value in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
    return root


def _package(root: Path):
    inventory = plugin_inventory_for_root(root)
    assert inventory is not None
    return prepare_runtime_package(inventory)


def _plugin(tmp_path: Path, files: dict) -> Path:
    return _tree(tmp_path / "plugin", {".claude-plugin/plugin.json": {"name": "Demo Plugin"}, **files})


def _entries(wrapper) -> list[dict]:
    return json.loads((wrapper.path / "evals" / "evals.json").read_text(encoding="utf-8"))


def test_member_datasets_combine_with_deterministic_unique_ids(tmp_path: Path) -> None:
    root = _plugin(
        tmp_path,
        {
            "skills/a/SKILL.md": _skill("a"),
            "skills/a/evals/evals.json": [{"id": "x", "prompt": "p1"}, {"prompt": "p2"}],
            "skills/b/SKILL.md": _skill("b"),
            "skills/b/evals/evals.json": [{"id": "x", "prompt": "p3"}],
        },
    )
    first = stage_wrapper_skill(_package(root), tmp_path / "out1")
    second = stage_wrapper_skill(_package(root), tmp_path / "out2")
    ids = [entry["id"] for entry in _entries(first)]
    assert ids == ["a-x", "a-case-002", "b-x"] == [entry["id"] for entry in _entries(second)]
    assert first.name == second.name == "plugin-demo-plugin"
    assert {entry["plugin_eval_source_skill"] for entry in _entries(first)} == {"a", "b"}
    assert first.case_sources == {
        "a-x": "skills/a/evals/evals.json",
        "a-case-002": "skills/a/evals/evals.json",
        "b-x": "skills/b/evals/evals.json",
    }


@pytest.mark.parametrize("dataset_path", ["evals/evals.jsonl", "skills/a/evals/evals.jsonl"])
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_jsonl_preserves_unicode_separators(tmp_path: Path, dataset_path: str, separator: str) -> None:
    prompts = [f"First{separator}Last", "Another prompt", "Final prompt"]
    lines = [json.dumps({"id": str(i), "prompt": prompt}, ensure_ascii=False) for i, prompt in enumerate(prompts)]
    root = _plugin(
        tmp_path,
        {"skills/a/SKILL.md": _skill("a"), dataset_path: lines[0] + "\r\n\n" + lines[1] + "\r" + lines[2] + "\n"},
    )

    source = root / "evals" if dataset_path.startswith("evals/") else None
    wrapper = stage_wrapper_skill(_package(root), tmp_path / "out", evals_source=source)
    assert [entry["question"] for entry in _entries(wrapper)] == prompts


def test_explicit_eval_source_wins_and_is_never_agent_visible(tmp_path: Path) -> None:
    root = _plugin(
        tmp_path,
        {
            "skills/a/SKILL.md": _skill("a"),
            "skills/a/evals/evals.json": [{"prompt": "m"}],
            "evals/answers.txt": "secret",
        },
    )
    source = _tree(tmp_path / "ds", {"evals.json": [{"id": "only", "prompt": "q"}], "files/in put.txt": "x"})
    wrapper = stage_wrapper_skill(_package(root), tmp_path / "out", evals_source=source)
    assert [entry["id"] for entry in _entries(wrapper)] == ["only"]
    assert (wrapper.path / "evals" / "files" / "in put.txt").read_text() == "x"
    visible = [p for p in (wrapper.path / "skills").rglob("*") if p.is_file()]
    assert visible and not any("evals" in p.relative_to(wrapper.path).parts[2:] for p in visible)


def test_colliding_fixtures_from_two_members_are_refused_and_rolled_back(tmp_path: Path) -> None:
    root = _plugin(
        tmp_path,
        {
            "skills/a/SKILL.md": _skill("a"),
            "skills/a/evals/evals.json": [{"prompt": "1"}],
            "skills/a/evals/files/data.txt": "one",
            "skills/b/SKILL.md": _skill("b"),
            "skills/b/evals/evals.json": [{"prompt": "2"}],
            "skills/b/evals/files/data.txt": "two",
        },
    )
    out = tmp_path / "out"
    with pytest.raises(PreparationError, match="fixture collision"):
        stage_wrapper_skill(_package(root), out)
    assert not out.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]


@pytest.mark.parametrize(
    ("path", "text", "match"),
    [
        ("skills/plugin-demo-plugin/SKILL.md", _skill("b"), "folder 'plugin-demo-plugin'"),
        ("skills/Plugin-Demo-Plugin/SKILL.md", _skill("b"), "folder 'Plugin-Demo-Plugin'"),
        ("skills/plugin-demo-plugin/skill.md", _skill("b"), "folder 'plugin-demo-plugin'"),
        ("skills/b/SKILL.md", _skill("plugin-demo-plugin"), "frontmatter name 'plugin-demo-plugin'"),
        ("skills/b/SKILL.md", _skill('"Plugin-Demo-Plugin" # quoted'), "frontmatter name 'Plugin-Demo-Plugin'"),
        (
            "skills/b/SKILL.md",
            "---\nx: &x plugin-demo-plugin\nname: *x\n---\n",
            "frontmatter name 'plugin-demo-plugin'",
        ),
        ("skills/b/SKILL.md", "Intro.\n" + _skill("plugin-demo-plugin"), "frontmatter name 'plugin-demo-plugin'"),
        # Not one of the bundle's skills itself, but staged with the declared skill it sits in.
        ("more/c/extra/plugin-demo-plugin/SKILL.md", _skill("b"), "folder 'plugin-demo-plugin'"),
        ("more/c/extra/ plugin-demo-plugin/SKILL.md", _skill("b"), "folder ' plugin-demo-plugin'"),
        ("more/c/extra/latin-1/SKILL.md", _skill("caf\xe9"), None),
        ("skills/b/SKILL.md", _skill("plugin-demo-plugin-2"), None),
        ("skills/b/SKILL.md", _skill("b") + "name: plugin-demo-plugin\n", None),
        ("skills/a/plugin-demo-plugin/NOTES.md", "Not a skill.", None),
        ("skills/a/evals/files/plugin-demo-plugin/SKILL.md", _skill("b"), None),
    ],
)
def test_a_skill_with_the_wrapper_name_is_refused(tmp_path: Path, path: str, text: str, match: str | None) -> None:
    files = {
        ".claude-plugin/plugin.json": {"name": "Demo Plugin", "skills": ["./more/c"]},
        "more/c/SKILL.md": _skill("c"),
        "skills/a/SKILL.md": _skill("a"),
        "skills/a/evals/evals.json": [{"prompt": "1"}],
    }
    root, out = _plugin(tmp_path, {**files, path: ""}), tmp_path / "out"
    (root / path).write_bytes(text.encode("latin-1"))
    package = _package(root)
    if match is None:
        assert stage_wrapper_skill(package, out).name == "plugin-demo-plugin"
        return
    message = f"Refusing to stage '{path}': its {match} matches 'plugin-demo-plugin', the skill generated"
    with pytest.raises(PreparationError, match=re.escape(message)):
        stage_wrapper_skill(package, out)
    assert [entry.name for entry in tmp_path.iterdir()] == ["plugin"]


def test_no_dataset_is_refused(tmp_path: Path) -> None:
    root = _plugin(tmp_path, {"skills/a/SKILL.md": _skill("a")})
    with pytest.raises(PreparationError, match="no evaluation dataset"):
        stage_wrapper_skill(_package(root), tmp_path / "out")


def test_malformed_and_oversized_datasets_are_refused(tmp_path: Path) -> None:
    root = _plugin(tmp_path, {"skills/a/SKILL.md": _skill("a"), "skills/a/evals/evals.json": "{not json"})
    with pytest.raises(PreparationError, match="dataset"):
        stage_wrapper_skill(_package(root), tmp_path / "out")
    many = _tree(tmp_path / "many", {"evals.json": [{"prompt": str(i)} for i in range(5)]})
    with pytest.raises(PreparationError, match="limit"):
        stage_wrapper_skill(_package(root), tmp_path / "out2", evals_source=many, max_cases=4)


@pytest.mark.parametrize(
    "checks",
    [
        [{"type": "output_matches", "pattern": "["}],
        [{"type": "made_up", "value": "x"}],
    ],
)
def test_plugin_dataset_rejects_invalid_declarative_checks(tmp_path: Path, checks: list[dict]) -> None:
    root = _plugin(
        tmp_path,
        {
            "skills/a/SKILL.md": _skill("a"),
            "skills/a/evals/evals.json": [{"id": "case-1", "prompt": "Run", "checks": checks}],
        },
    )

    with pytest.raises(PreparationError, match="invalid declarative checks"):
        stage_wrapper_skill(_package(root), tmp_path / "out")


def test_linked_member_dataset_is_refused(tmp_path: Path) -> None:
    root = _plugin(tmp_path, {"skills/a/SKILL.md": _skill("a")})
    outside = _tree(tmp_path / "outside", {"evals.json": [{"prompt": "x"}]})
    (root / "skills/a/evals").mkdir()
    (root / "skills/a/evals/evals.json").symlink_to(outside / "evals.json")
    with pytest.raises(PreparationError, match="linked"):
        stage_wrapper_skill(_package(root), tmp_path / "out")


def test_existing_destination_is_never_overwritten(tmp_path: Path) -> None:
    root = _plugin(tmp_path, {"skills/a/SKILL.md": _skill("a"), "skills/a/evals/evals.json": [{"prompt": "1"}]})
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(PreparationError, match="exists"):
        stage_wrapper_skill(_package(root), out)
