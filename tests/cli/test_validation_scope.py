# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Package intent, catalog dispatch, and member boundaries must stay independent."""

import json
from importlib import import_module
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.cli_validation_scope import plan_validation_scope, select_validation_target
from skillevaluator.models.result import ValidationResult
from skillevaluator.reporting.html import HTMLReporter
from skillevaluator.tier1.commands import run_validation
from skillevaluator.validators.quality_score import QualityScoreValidator


def _skill(path: Path, *, rich: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    text = (Path(__file__).parents[1] / "fixtures/skills/simple/SKILL.md").read_text()
    text = text.replace("name: simple", f"name: {path.name}")
    if not rich:
        text = text.split("## Instructions")[0] + "## Instructions\n\nAct.\n"
    (path / "SKILL.md").write_text(text)
    return path


def _native(path: Path, layout: str = "root-skill") -> Path:
    path.mkdir(parents=True)
    (path / "plugin.yaml").write_text("name: example\n")
    if layout == "root-skill":
        _skill(path)
    elif layout == "workflows":
        (path / "workflows").mkdir()
    elif layout == "workflow-rules.mdc":
        (path / layout).write_text("# Workflows\n")
    elif layout == "rules.mdc":
        (path / layout).write_text("# Rules\n")
    return path


def _report(output: Path) -> dict:
    return json.loads(next(output.glob("*.json")).read_text())


def _capture_live(monkeypatch) -> list[Path]:
    module = import_module("skillevaluator.cli")
    targets = []

    def capture(target, **_kwargs):
        targets.append(target)
        return ValidationResult(validator_name="AGENT_EVAL", metadata={"skipped": True, "skip_reason": "routing test"})

    monkeypatch.setattr(module, "_run_agent_eval_or_skip", capture)
    return targets


def test_harness_only_catalog_still_dispatches_later_tiers_per_skill(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog"
    skills = [_skill(catalog / name) for name in ("first", "second")]
    targets = _capture_live(monkeypatch)
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(catalog),
            "--checks",
            "harness",
            "--tiers",
            "1,3",
            "--no-autopilot",
            "-r",
            "json",
            "-o",
            str(tmp_path / "reports"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert targets == [skill.resolve() for skill in skills]
    assert not (catalog / "evals").exists()


@pytest.mark.parametrize("layout", ["root-skill", "workflows", "workflow-rules.mdc", "rules.mdc"])
@pytest.mark.parametrize("as_manifest", [False, True])
@pytest.mark.parametrize("skip_harness", [False, True])
def test_native_package_guard_precedes_dataset_work(tmp_path, monkeypatch, layout, as_manifest, skip_harness):
    root = _native(tmp_path / "example", layout)
    target = root / "plugin.yaml" if as_manifest else root
    targets = _capture_live(monkeypatch)
    module = import_module("skillevaluator.cli")
    prepared = []
    monkeypatch.setattr(module, "_ensure_autopilot_dataset", lambda *args, **_kwargs: prepared.append(args))
    options = ["--skip", "harness"] if skip_harness else []
    result = CliRunner().invoke(
        cli, ["validate", str(target), "--checks", "harness", "--tiers", "1,3", "-r", "cli", *options]
    )
    assert result.exit_code == 1
    assert "cannot preserve the parent plugin context" in result.output
    assert not prepared and not targets and not (root / "evals").exists()


@pytest.mark.parametrize("explicit", ["manifest", "type"])
def test_explicit_skill_scope_beside_native_manifest_keeps_skill_workflow(tmp_path, monkeypatch, explicit):
    root = _native(tmp_path / "example")
    target = root / "SKILL.md" if explicit == "manifest" else root
    options = ["--type", "skill"] if explicit == "type" else []
    targets = _capture_live(monkeypatch)
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(target),
            "--checks",
            "harness",
            "--tiers",
            "1,3",
            "--no-autopilot",
            "-r",
            "json",
            "-o",
            str(output),
            *options,
        ],
    )
    assert result.exit_code == 0, result.output
    assert targets == [root.resolve()]
    rows = [row for rows in _report(output)["harness_compatibility"].values() for row in rows]
    assert rows and all(row["artifact_type"] == "skill" for row in rows)


@pytest.mark.parametrize("layout", ["workflows", "workflow-rules.mdc", "rules.mdc"])
@pytest.mark.parametrize("as_manifest", [False, True])
def test_native_package_schedules_harness_with_other_schema_types(tmp_path, layout, as_manifest):
    root = _native(tmp_path / "example", layout)
    target = root / "plugin.yaml" if as_manifest else root
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(target),
            "--checks",
            "harness",
            "--tiers",
            "1",
            "--harness",
            "hermes",
            "-r",
            "json",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    rows = [row for rows in _report(output)["harness_compatibility"].values() for row in rows]
    assert len(rows) == 1 and rows[0]["artifact_type"] == "plugin"
    assert rows[0]["coverage"] == "unassessed"


def test_refused_harness_discovery_preserves_member_checks_and_discovery_failures(tmp_path):
    collection = tmp_path / "collection"
    member = _skill(collection / "broken")
    (member / "SKILL.md").write_text("---\nname: [broken\n---\n# Broken\n")
    outside = _skill(tmp_path / "outside")
    (collection / "linked").symlink_to(outside, target_is_directory=True)
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(collection),
            "--checks",
            "schema,version,quality,harness",
            "--tiers",
            "1",
            "-r",
            "json",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 1, result.output
    report = _report(output)
    schema = next(row for row in report["results"] if row["validator"] == "Schema & Repository Governance")
    assert not schema["passed"] and any(f["check_name"] == "yaml_syntax" for f in schema["findings"])
    discovery = next(row for row in report["results"] if row["validator"] == "Skill Discovery")
    assert not discovery["passed"] and discovery["incomplete_scans"] == ["skill-discovery"]
    assert not any(row.get("skipped") for row in report["results"])
    assert all(row["coverage"] == "unassessed" for rows in report["harness_compatibility"].values() for row in rows)


def test_aggregate_member_checks_keep_boundaries_and_unequal_quality_scores(tmp_path):
    collection = tmp_path / "collection"
    package = collection / "plugin"
    (package / ".claude-plugin").mkdir(parents=True)
    (package / ".claude-plugin/plugin.json").write_text('{"name":"plugin"}')
    members = [_skill(package / "skills/strong"), _skill(package / "skills/weak", rich=False)]
    template = members[0] / "templates/example"
    template.mkdir(parents=True)
    (template / "SKILL.md").write_text("---\nname: [template\n---\n")
    selection = select_validation_target(collection, "auto")
    scope = plan_validation_scope(
        selection,
        checks="schema,version,quality,lint,harness",
        skip=None,
        dedup=False,
        agent_eval=False,
        previous_version=None,
    )
    assert scope.member_scope.members == members
    results = run_validation(
        collection,
        checks="schema,version,quality,lint,harness",
        content_type=selection.content_type,
        skill_member_scope=scope.member_scope,
        min_score=0,
    )
    assert all(result.passed for result in results)
    assert not any(
        "templates/example" in finding.file_path and finding.check_name == "yaml_syntax"
        for result in results
        if result.validator_name != "Harness Compatibility"
        for finding in result.findings
    )
    quality = next(result for result in results if "quality_scores_all" in result.metadata)
    expected = [QualityScoreValidator(min_score=0).validate(path).metadata["quality_scores"] for path in members]
    assert expected[0]["overall_score"] != expected[1]["overall_score"]
    # Each catalog entry is the member's own score plus its path under the scanned root.
    assert quality.metadata["quality_scores_all"] == [
        {**own, "collection_skill_path": path.relative_to(collection).as_posix()}
        for own, path in zip(expected, members, strict=True)
    ]
    assert quality.metadata["quality_scores"]["overall_score"] == round(
        sum(q["overall_score"] for q in expected) / 2, 1
    )
    html = HTMLReporter().render_all(results)
    assert "strong" in html and "weak" in html


@pytest.mark.parametrize("member_root", ["skills", "custom"])
@pytest.mark.parametrize("refused_alias", [False, True])
def test_aggregate_checks_include_public_plugin_members_beside_root_skill(tmp_path, member_root, refused_alias):
    collection = tmp_path / "collection"
    package = _skill(collection / "plugin")
    (package / ".claude-plugin").mkdir()
    manifest = {"name": "plugin"}
    if member_root != "skills":
        manifest["skills"] = f"./{member_root}"
    (package / ".claude-plugin/plugin.json").write_text(json.dumps(manifest))
    member = _skill(package / member_root / "demo") / "SKILL.md"
    member.write_text("---\nname: demo\n---\n# Demo\n\nSummarize the lesson.\n")
    template = member.parent / "templates/example"
    template.mkdir(parents=True)
    (template / "SKILL.md").write_text("---\nname: [template\n---\n")
    if refused_alias:
        (package / "linked").symlink_to(member_root, target_is_directory=True)
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(collection),
            "--checks",
            "schema,harness",
            "--tiers",
            "1",
            "--harness",
            "codex",
            "-r",
            "json",
            "-o",
            str(output),
        ],
    )

    assert result.exit_code == 1, result.output
    report = _report(output)
    schema = next(row for row in report["results"] if row["validator"] == "Schema & Repository Governance")
    assert schema["summary"]["files_scanned"] == 2
    assert any(
        finding["check_name"] == "frontmatter_field"
        and finding["file_path"].endswith(str(member.relative_to(collection)))
        for finding in schema["findings"]
    )
    assert not any(
        finding["check_name"] == "yaml_syntax" and "templates/example" in finding["file_path"]
        for finding in schema["findings"]
    )


@pytest.mark.parametrize("problem_kind", ["unreadable", "unsafe"])
def test_aggregate_discovery_reports_a_packaged_skill_that_cannot_be_read(tmp_path, problem_kind):
    collection = tmp_path / "catalog"
    package = _skill(collection / "plugin")
    (package / ".claude-plugin").mkdir()
    (package / ".claude-plugin/plugin.json").write_text('{"name":"plugin","skills":"./custom"}')
    assessed = _skill(package / "custom/assessed")
    member = _skill(package / "skills/oversized")
    manifest = member / "SKILL.md"
    if problem_kind == "unreadable":
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write("Additional sample content.\n" * 41_000)
    else:
        (package / "skills/linked").symlink_to(member.name, target_is_directory=True)
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(collection),
            "--checks",
            "schema,harness",
            "--tiers",
            "1",
            "--harness",
            "codex",
            "-r",
            "json",
            "-o",
            str(output),
        ],
    )

    assert result.exit_code == 1, result.output
    report = _report(output)
    schema = next(row for row in report["results"] if row["validator"] == "Schema & Repository Governance")
    assert schema["summary"]["files_scanned"] == 2
    assert any(str(assessed / "SKILL.md") in finding["file_path"] for finding in schema["findings"])
    discovery = next(row for row in report["results"] if row["validator"] == "Skill Discovery")
    assert discovery["incomplete_scans"] == ["skill-discovery"]
    assert any(
        finding["check_name"] == "skill_discovery"
        and Path(finding["file_path"]) == package
        and "did not complete" in finding["message"]
        for finding in discovery["findings"]
    )
    if problem_kind == "unreadable":
        assert any(
            Path(finding["file_path"]) == member and "unreadable" in finding["message"]
            for finding in discovery["findings"]
        )


@pytest.mark.parametrize("kind", ["skills", "plugins", "native"])
def test_aggregate_catalog_refuses_shared_previous_version(tmp_path, kind):
    collection = tmp_path / "collection"
    member = _skill(collection / "member")
    if kind == "plugins":
        (collection / ".claude-plugin").mkdir()
        # Keep the outer directory a collection, not a direct public package.
        (member / ".claude-plugin").mkdir()
        (member / ".claude-plugin/plugin.json").write_text('{"name":"member"}')
    elif kind == "native":
        (collection / "plugin.yaml").write_text("name: native\n")
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(collection),
            "--checks",
            "harness",
            "--tiers",
            "1",
            "--previous-version",
            "1.0.0",
            "-r",
            "cli",
        ],
    )
    assert result.exit_code == 1
    assert "--previous-version applies to one skill" in result.output


@pytest.mark.parametrize("target_kind", ["directory", "plugin.json", "SKILL.md"])
@pytest.mark.parametrize("command", ["harness-check", "validate"])
def test_explicit_manifest_identity_survives_cli_normalization(tmp_path, target_kind, command):
    root = _skill(tmp_path / "example")
    (root / "plugin.json").write_text('{"name":"unrelated"}')
    target = root if target_kind == "directory" else root / target_kind
    output = tmp_path / "reports"
    if command == "harness-check":
        output.mkdir()
        options = ["--json", str(output / "harness.json")]
    else:
        options = ["--tiers", "1", "--checks", "harness", "-r", "json", "-o", str(output)]
    result = CliRunner().invoke(cli, [command, str(target), "--harness", "all", *options])
    assert result.exit_code == 0, result.output
    rows = [row for group in _report(output)["harness_compatibility"].values() for row in group]
    expected = "plugin" if target_kind == "plugin.json" else "skill"
    assert len(rows) == 7 and all(row["artifact_type"] == expected for row in rows)
    if expected == "skill":
        assert all(Path(row["source_path"]).parent == root.resolve() for row in rows)


@pytest.mark.parametrize("content_type", ["auto", "skill"])
def test_combined_static_checks_preserve_nested_installed_harness_inventory(tmp_path, content_type):
    collection = tmp_path / "collection"
    writer = _skill(collection / ".agents/skills/writer")
    reviewer = _skill(writer / "reviewer")
    manifest = reviewer / "SKILL.md"
    manifest.write_text(manifest.read_text().replace("description:", "description: First.\ndescription:", 1))
    blocks = []
    for checks in ("harness", "schema,harness"):
        output = tmp_path / checks
        result = CliRunner().invoke(
            cli,
            [
                "validate",
                str(collection),
                "--type",
                content_type,
                "--tiers",
                "1",
                "--checks",
                checks,
                "--harness",
                "codex",
                "-r",
                "json",
                "-o",
                str(output),
            ],
        )
        assert result.exit_code == 0, result.output
        report = _report(output)
        block = report["harness_compatibility"]
        assert set(block) == {str(writer.resolve()), str(reviewer.resolve())}
        child = block[str(reviewer.resolve())][0]
        assert child["status"] == "not_loaded"
        assert "CX-STRICT-YAML" in {finding["id"] for finding in child["findings"]}
        blocks.append(block)
        if checks == "schema,harness":
            schema = next(row for row in report["results"] if row["validator"] == "Schema & Repository Governance")
            assert schema["passed"]
    assert blocks[0] == blocks[1]


@pytest.mark.parametrize("content_type", ["auto", "skill"])
@pytest.mark.parametrize("later_tiers", [False, True])
@pytest.mark.parametrize("skip_harness", [False, True])
def test_rootless_collection_scope_preserves_package_intent(
    tmp_path, monkeypatch, content_type, later_tiers, skip_harness
):
    collection = tmp_path / "collection"
    package = collection / "plugin"
    (package / ".claude-plugin").mkdir(parents=True)
    (package / ".claude-plugin/plugin.json").write_text('{"name":"plugin"}')
    member = _skill(package / "skills/member")
    targets = _capture_live(monkeypatch)
    prepared = []
    monkeypatch.setattr(
        import_module("skillevaluator.cli"), "_ensure_autopilot_dataset", lambda *args, **_: prepared.append(args)
    )
    output = tmp_path / "reports"
    options = ["--skip", "harness"] if skip_harness else []
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(collection),
            "--type",
            content_type,
            "--checks",
            "schema,harness",
            "--tiers",
            "1,3" if later_tiers else "1",
            "--no-autopilot",
            "--harness",
            "claude-code",
            "-r",
            "json",
            "-o",
            str(output),
            *options,
        ],
    )
    assert not prepared
    if later_tiers and not skip_harness:
        assert result.exit_code == 1
        assert "cannot preserve the parent plugin context" in result.output
        assert not targets
        return
    assert result.exit_code == 0, result.output
    assert targets == ([member.resolve()] if later_tiers else [])
    reports = [json.loads(path.read_text()) for path in output.rglob("*.json")]
    rows = [row for report in reports for group in report.get("harness_compatibility", {}).values() for row in group]
    if skip_harness:
        assert not rows
    else:
        assert {row["artifact_type"] for row in rows} == {"plugin", "skill"}
        assert any(row["plugin_root"] == str(package.resolve()) for row in rows)


@pytest.mark.parametrize("content_type", ["auto", "skill"])
@pytest.mark.parametrize("mode", ["fail-fast", "continue", "default"])
def test_discovery_failure_respects_fail_fast_before_first_check(tmp_path, content_type, mode):
    collection = tmp_path / "collection"
    member = _skill(collection / "broken")
    (member / "SKILL.md").write_text("---\nname: [broken\n---\n# Broken\n")
    outside = _skill(tmp_path / "outside")
    (collection / "linked").symlink_to(outside, target_is_directory=True)
    options = [] if mode == "default" else ["--fail-fast"]
    if mode == "continue":
        options.append("--continue-on-failure")
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(collection),
            "--type",
            content_type,
            "--checks",
            "schema,harness",
            "--tiers",
            "1",
            "--harness",
            "codex",
            "-r",
            "json,html",
            "-o",
            str(output),
            *options,
        ],
    )
    assert result.exit_code == 1, result.output
    report = _report(output)
    results = report["results"]
    assert results[0]["validator"] == "Skill Discovery"
    assert results[0]["incomplete_scans"] == ["skill-discovery"]
    if mode == "fail-fast":
        assert len(results) == 1
        assert not report.get("harness_compatibility")
    else:
        assert {row["validator"] for row in results} == {
            "Skill Discovery",
            "Schema & Repository Governance",
            "Harness Compatibility",
        }
        schema = next(row for row in results if row["validator"] == "Schema & Repository Governance")
        assert any(finding["check_name"] == "yaml_syntax" for finding in schema["findings"])
        assert report["harness_compatibility"]
    assert next(output.glob("*.html")).is_file()
    # The refused link prevents certifying a source digest, but finalization
    # still records that limitation and the scan scope on every result.
    assert all("publication_target_conflict" in row and "tier1_unscanned_paths" in row for row in results)
    assert results[0]["publication_evidence"]["check_id"] == "schema"


@pytest.mark.parametrize("as_manifest", [False, True])
@pytest.mark.parametrize("skip_harness", [False, True])
def test_forced_skill_native_package_without_root_skill_keeps_guard(tmp_path, monkeypatch, as_manifest, skip_harness):
    root = _native(tmp_path / "package", "workflows")
    _skill(root / "skills/member")
    target = root / "plugin.yaml" if as_manifest else root
    targets = _capture_live(monkeypatch)
    prepared = []
    monkeypatch.setattr(
        import_module("skillevaluator.cli"), "_ensure_autopilot_dataset", lambda *args, **_: prepared.append(args)
    )
    options = ["--skip", "harness"] if skip_harness else []
    result = CliRunner().invoke(
        cli,
        ["validate", str(target), "--type", "skill", "--tiers", "1,3", "--checks", "harness", "-r", "cli", *options],
    )
    assert result.exit_code == 1
    assert "cannot preserve the parent plugin context" in result.output
    assert not targets and not prepared


def test_forced_skill_package_preserves_content_type_and_package_inventory(tmp_path):
    root = tmp_path / "package"
    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin/plugin.json").write_text('{"name":"package"}')
    _skill(root / "skills/member")
    selection = select_validation_target(root, "skill")
    assert selection.content_type == "skill" and selection.native_package
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(root),
            "--type",
            "skill",
            "--tiers",
            "1",
            "--checks",
            "harness",
            "--harness",
            "claude-code",
            "-r",
            "json",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    report = _report(output)
    assert [row["validator"] for row in report["results"]] == ["Harness Compatibility"]
    assert any(row["artifact_type"] == "plugin" for group in report["harness_compatibility"].values() for row in group)
