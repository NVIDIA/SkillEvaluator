# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-visible regressions for untrusted CommonMark destinations."""

import re
from functools import partial
from pathlib import Path

import pytest
from rich.console import Console

from skillevaluator.reporting import CLIReporter, MarkdownReporter
from skillevaluator.reporting import cli as cli_reporting
from skillevaluator.tier1.commands import run_validation
from skillevaluator.validators import markdown as markdown_validator
from skillevaluator.validators.base import Severity, ValidationResult
from skillevaluator.validators.hygiene import HygieneValidator, _link_display
from skillevaluator.validators.markdown import markdown_link_targets, normalized_local_path
from skillevaluator.validators.policy import ValidationPolicy, apply_policy


def _validate_document(tmp_path: Path, content: str):
    """Scan a supporting document through the public Tier 1 orchestration."""
    (tmp_path / "SKILL.md").write_text("---\nname: sample\ndescription: Example skill\n---\n", encoding="utf-8")
    (tmp_path / "guide.md").write_text(content, encoding="utf-8")
    results = run_validation(tmp_path, checks="code-integrity", content_type="skill")
    return next(result for result in results if result.validator_name == HygieneValidator().name)


def _validate_bundle_document(tmp_path: Path, content: str) -> ValidationResult:
    bundle = tmp_path / "bundle"
    skill = bundle / "skills" / "sample"
    skill.mkdir(parents=True)
    manifest = bundle / ".claude-plugin" / "plugin.json"
    manifest.parent.mkdir()
    manifest.write_text('{"name":"sample","version":"1.0.0"}', encoding="utf-8")
    (skill / "SKILL.md").write_text("---\nname: sample\ndescription: Example skill\n---\n", encoding="utf-8")
    (skill / "guide.md").write_text(content, encoding="utf-8")
    (skill / "escape.md").write_text("Unrelated local document", encoding="utf-8")
    root_document = bundle / "docs with spaces" / "present.md"
    root_document.parent.mkdir()
    root_document.write_text("# Present", encoding="utf-8")
    (bundle / "~overview.md").write_text("# Overview", encoding="utf-8")
    (tmp_path / "escape.md").write_text("Outside the bundle", encoding="utf-8")
    results = run_validation(bundle, checks="code-integrity", skip="secrets", content_type="plugin")
    return next(result for result in results if result.validator_name == HygieneValidator().name)


def test_bundle_hygiene_resolves_plugin_root_links_in_member_markdown(tmp_path: Path) -> None:
    result = _validate_bundle_document(
        tmp_path,
        "[root](${CLAUDE_PLUGIN_ROOT}/docs%20with%20spaces/present.md#present)\n"
        '<a href="%24%7BCLAUDE_PLUGIN_ROOT%7D%2Fdocs%20with%20spaces/present.md?q=1">root</a>\n'
        "[tilde](${CLAUDE_PLUGIN_ROOT}/~overview.md)\n"
        "[relative](escape.md)",
    )
    assert result.passed
    assert not result.findings


def test_bundle_hygiene_reports_missing_and_escaping_root_links(tmp_path: Path) -> None:
    result = _validate_bundle_document(
        tmp_path,
        "[missing](${CLAUDE_PLUGIN_ROOT}/missing.md)\n"
        "[escape](${CLAUDE_PLUGIN_ROOT}/../escape.md)\n"
        "[absolute](${CLAUDE_PLUGIN_ROOT}/%2Foutside.md)\n"
        "[drive](${CLAUDE_PLUGIN_ROOT}/docs%20with%20spaces/D%3Aoutside.md)\n"
        "[stream](${CLAUDE_PLUGIN_ROOT}/docs%20with%20spaces/present.md%3Astream)\n"
        "[literal](elsewhere/../${CLAUDE_PLUGIN_ROOT}/docs%20with%20spaces/present.md)",
    )
    assert not result.passed
    assert [finding.check_name for finding in result.findings] == [
        "dead_link",
        "invalid_local_link",
        "invalid_local_link",
        "invalid_local_link",
        "invalid_local_link",
        "dead_link",
    ]
    assert {finding.file_path for finding in result.findings} == {"skills/sample/guide.md"}
    assert all(finding.metadata["fail_on_medium"] for finding in result.findings)


def test_bundle_dead_link_stays_blocking_under_severity_overrides(tmp_path: Path) -> None:
    result = _validate_bundle_document(tmp_path, "[missing](missing.md)")
    apply_policy([result], ValidationPolicy(severity_overrides={"HYGIENE.dead_link": Severity.LOW}))
    assert not result.passed
    assert len(result.errors) == 1
    assert result.findings[0].severity == Severity.MEDIUM


def test_encoded_colon_stays_a_local_destination(tmp_path: Path) -> None:
    result = _validate_document(tmp_path, "[guide][target]\n\n[target]: missing%3Aguide.md\n")
    assert result.errors == ["Dead link in guide.md: missing%3Aguide.md"]
    assert normalized_local_path("missing%3Aguide.md") == "missing:guide.md"


@pytest.mark.parametrize("href", ["x/../C:/outside.md", "x/../C:outside.md", "C%3A/outside.md", "%5C%5Chost/share"])
def test_normalized_windows_anchors_are_not_local(href: str) -> None:
    assert normalized_local_path(href, allow_directory=True) is None


@pytest.mark.parametrize(
    "href",
    ["x/../C:/outside.md", "x/../C:outside.md", "C%3A/outside.md", "%5C%5Chost/share/outside.md", "%2Foutside.md"],
)
def test_unsafe_relative_anchors_produce_findings_without_lookup(
    tmp_path: Path, href: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert normalized_local_path(href, allow_directory=True) is None
    original_exists = Path.exists

    def exists(path: Path) -> bool:
        assert path.name not in {"outside.md", "C:outside.md"}
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", exists)
    result = _validate_document(tmp_path, f"[bad][target]\n\n[target]: {href}\n\n[other](missing.md)")
    assert len(result.errors) == 2
    assert result.errors[0] == f"Invalid local link in guide.md: {href} (absolute or drive-relative path)"
    assert result.errors[1] == "Dead link in guide.md: missing.md"


def test_repeated_unsafe_anchor_is_reported_once_per_document(tmp_path: Path) -> None:
    content = (
        '[first](C%3A/outside.md) <a href="C%3A/outside.md">second</a> [third][target]\n\n'
        "[target]: C%3A/outside.md\n\n[other](missing.md)"
    )
    (tmp_path / "another.md").write_text(content, encoding="utf-8")
    result = _validate_document(tmp_path, content)
    assert sorted(result.errors) == sorted(
        f"{message} in {name}: {target}"
        for name in ("another.md", "guide.md")
        for message, target in (
            ("Invalid local link", "C%3A/outside.md (absolute or drive-relative path)"),
            ("Dead link", "missing.md"),
        )
    )


def test_invalid_utf8_does_not_alias_an_existing_replacement_character(tmp_path: Path) -> None:
    (tmp_path / "\ufffd.md").write_text("Existing unrelated document", encoding="utf-8")
    result = _validate_document(tmp_path, '<a href="%FF.md">one</a> <a href="%FE.md">two</a>')
    assert result.errors == ["Dead link in guide.md: %FF.md", "Dead link in guide.md: %FE.md"]
    assert normalized_local_path("%FF.md") != normalized_local_path("%FE.md")


@pytest.mark.parametrize("value", ["9" * 5000, "[" * 1500 + "0" + "]" * 1500], ids=["huge-integer", "deep-sequence"])
def test_frontmatter_limits_do_not_abort_validation(tmp_path: Path, value: str) -> None:
    result = _validate_document(tmp_path, f"---\nvalue: {value}\n---\n[guide](missing.md)\n")
    assert result.errors == ["Dead link in guide.md: missing.md"]


def test_reference_lookup_failure_does_not_abort_other_links(tmp_path: Path) -> None:
    target = "a" * 300 + ".md"
    result = _validate_document(tmp_path, f"[long][target]\n\n[target]: {target}\n\n[other](missing.md)\n")
    assert len(result.errors) == 2
    assert result.errors[-1] == "Dead link in guide.md: missing.md"
    assert len(result.errors[0]) < 220


def test_lookup_oserror_is_contained_per_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_exists = Path.exists

    def exists(path: Path) -> bool:
        if path.name == "unreadable.md":
            raise PermissionError("simulated inaccessible target")
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", exists)
    result = _validate_document(tmp_path, "[guide][target]\n\n[target]: unreadable.md\n\n[other](missing.md)")
    assert result.errors == ["Dead link in guide.md: unreadable.md", "Dead link in guide.md: missing.md"]


def test_lookup_programming_errors_are_not_silenced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_exists = Path.exists

    def exists(path: Path) -> bool:
        if path.name == "broken.md":
            raise RuntimeError("unexpected lookup bug")
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", exists)
    (tmp_path / "guide.md").write_text("[bad](broken.md)", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected lookup bug"):
        HygieneValidator()._check_dead_links(tmp_path)


@pytest.mark.parametrize("prefix_length", range(155, 161))
@pytest.mark.parametrize("control", ["\n", "\r", "\x1b", "\x00", "\u2028", "\U0001f600"])
@pytest.mark.parametrize("reporter_type", [CLIReporter, MarkdownReporter])
def test_diagnostic_truncation_cannot_restore_control_characters(
    prefix_length: int, control: str, reporter_type: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Test injected line breaks separately from the CLI's intentional reflow.
    monkeypatch.setattr(cli_reporting, "Console", partial(Console, width=1000, color_system="standard"))
    display = _link_display("a" * prefix_length + control + "::error file=SKILL.md::forged")
    assert len(display) <= 163
    assert all(32 <= ord(character) < 127 for character in display)
    result = ValidationResult()
    result.add_error(f"Dead link: {display}")
    output = reporter_type().render_all([result])
    # The CLI deliberately emits SGR colors; do not mistake its styling for
    # an injected escape. Other escape sequences must remain absent.
    output = re.sub(r"\x1b\[[0-9;]*m", "", output)
    assert not any(line.startswith("::") for line in output.splitlines())
    assert "\x1b" not in output


@pytest.mark.parametrize("reporter_type", [CLIReporter, MarkdownReporter])
def test_link_diagnostics_cannot_inject_report_lines(tmp_path: Path, reporter_type: type) -> None:
    result = _validate_document(tmp_path, '<a href="missing/&#10;::error file=SKILL.md,line=1::forged&#10;.md">bad</a>')
    assert len(result.errors) == 1
    assert "\\n::error" in result.errors[0]
    assert len(result.errors[0].splitlines()) == 1
    output = reporter_type().render_all([result])
    assert not any(line.startswith("::") for line in output.splitlines())


@pytest.mark.parametrize("kib", [8, 16, 32, 64])
@pytest.mark.parametrize(
    "opener", ["<!--", "<?", "<![CDATA[", "<!a"], ids=["comment", "processing", "cdata", "declaration"]
)
def test_unclosed_html_scanning_is_linear(kib: int, opener: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure regex input work for the four guarded forms, not all Markdown."""
    regex_input = 0
    original_rule = markdown_validator.html_inline

    def counted_rule(state, silent):
        nonlocal regex_input
        if state.src[state.pos] == "<":
            regex_input += len(state.src) - state.pos
        return original_rule(state, silent)

    monkeypatch.setattr(markdown_validator, "html_inline", counted_rule)
    content = '<a href="before.md">before</a>' + opener * (kib * 1024 // len(opener))
    assert markdown_link_targets(content) == ["before.md"]
    assert regex_input <= 2 * len(content)


@pytest.mark.parametrize(
    "fragment",
    [
        '<!-- <a href="hidden.md">hidden</a> -->',
        '<!-- <!-- <a href="hidden.md">hidden</a> -->',
        "<!-->",
        "<!--->",
        '<?<a href="hidden.md">hidden</a>?>',
        '<![CDATA[<a href="hidden.md">hidden</a>]]>',
        '<!a <a href="hidden.md">',
    ],
)
def test_html_guard_preserves_closed_fragments_and_later_links(fragment: str) -> None:
    content = f"[first](first.md) {fragment} [last](last.md)\n\n" + "<!--" * 2
    assert markdown_link_targets(content) == ["first.md", "last.md"]


@pytest.mark.parametrize(
    "opener,closed",
    [
        ("<!--", '<!-- <a href="hidden.md">hidden</a> -->'),
        ("<?", '<?<a href="hidden.md">hidden</a>?>'),
        ("<![CDATA[", '<![CDATA[<a href="hidden.md">hidden</a>]]>'),
        ("<!a", '<!a <a href="hidden.md">'),
    ],
)
def test_html_guard_uses_each_inline_sources_offsets(opener: str, closed: str) -> None:
    content = f"prefix {opener}\n\nnext [visible](visible.md) {closed}"
    assert markdown_link_targets(content) == ["visible.md"]


@pytest.mark.parametrize("reporter_type", [CLIReporter, MarkdownReporter])
def test_link_diagnostics_bound_escaped_unicode(tmp_path: Path, reporter_type: type) -> None:
    result = _validate_document(tmp_path, '<a href="missing/' + "\U0001f600" * 200 + '">bad</a>')
    assert len(result.errors) == 1
    assert result.errors[0].endswith("...")
    assert len(result.errors[0]) < 220
    assert "\\U0001f600" in result.errors[0]
    assert len(reporter_type().render_all([result])) < 3000


def test_nested_alias_frontmatter_does_not_block_link_extraction() -> None:
    from tests.yaml_alias_fixtures import alias_bomb_skill_md

    assert markdown_link_targets(alias_bomb_skill_md(body="# Demo\n\nSee [guide](guide.md).\n")) == ["guide.md"]


def test_skill_dir_links_resolve_inside_the_skill_folder(tmp_path: Path) -> None:
    result = _validate_document(tmp_path, "[self](${CLAUDE_SKILL_DIR}/guide.md)\n[folder](${CLAUDE_SKILL_DIR}/)")
    assert result.passed
    assert not result.errors
    # One document can be validated on its own; its folder is then the skill folder.
    assert not HygieneValidator().validate(tmp_path / "guide.md").errors
    # A skill nested below another one uses its own folder.
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "own.md").write_text("Only in the nested skill", encoding="utf-8")
    (tmp_path / "outer.md").write_text("Only in the outer skill", encoding="utf-8")
    _validate_document(nested, "[own](${CLAUDE_SKILL_DIR}/own.md)\n[outer](${CLAUDE_SKILL_DIR}/outer.md)")
    errors = HygieneValidator().validate(tmp_path).errors
    assert errors == ["Dead link in nested/guide.md: $%7BCLAUDE_SKILL_DIR%7D/outer.md"]


@pytest.mark.parametrize(
    "href",
    [
        "${CLAUDE_SKILL_DIR}/missing.md",
        "${CLAUDE_SKILL_DIR}/../escape.md",
        "${CLAUDE_SKILL_DIR}/%2Foutside.md",
        "${CLAUDE_SKILL_DIR}/" + "a" * 300 + ".md",
        "${CLAUDE_SKILL_DIR}/link/secret.md",
    ],
    ids=["missing", "parent-escape", "encoded-absolute", "overlong-name", "symlink-escape"],
)
def test_skill_dir_links_report_missing_and_escaping_targets(tmp_path: Path, href: str) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    (tmp_path / "escape.md").write_text("Outside the skill folder", encoding="utf-8")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.md").write_text("Outside the skill folder", encoding="utf-8")
    (skill / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    result = _validate_document(skill, f"[target]({href})")
    assert not result.passed
    # The symlink boundary check reports the link itself; count only what the Markdown link produced.
    links = [e for e in result.errors if e.startswith(("Dead link in guide.md", "Invalid local link in guide.md"))]
    assert len(links) == 1


@pytest.mark.parametrize(
    ("name", "dead"), [("escape.md", False), ("~overview.md", True)], ids=["in-skill", "only-at-bundle-root"]
)
def test_bundle_skill_dir_links_resolve_in_the_member_skill(tmp_path: Path, name: str, dead: bool) -> None:
    result = _validate_bundle_document(tmp_path, f"[target](${{CLAUDE_SKILL_DIR}}/{name})")
    assert result.passed is not dead
    assert [finding.check_name for finding in result.findings] == ["dead_link"] * dead
