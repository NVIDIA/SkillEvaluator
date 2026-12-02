# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PII findings are grouped by matched value, not repeated per line.

A doc-heavy skill repeating the same placeholder address produced 76
near-identical PII errors for 22 unique addresses; the report must show
one finding per (check, matched value) with an occurrence count and the
line list, so repeated values read as one row instead of pages of noise.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from skillevaluator.validators.security import SecurityValidator

_SLASH_COMMENT_SOURCES = (".c", ".cc", ".cpp", ".cu", ".go", ".java", ".js", ".jsx", ".rs", ".ts", ".tsx")
_SOURCE_EXTENSIONS = (*_SLASH_COMMENT_SOURCES, ".rb")
# Package file suffixes, besides .7z, .whl, .zip and .tar.gz, that exempt an IPv4-shaped release number.
_PACKAGE_SUFFIXES = "apk conda crate deb egg gem jar nupkg rpm tgz tbz2 txz tar.bz2 tar.xz tar.zst"
# A wheel file name whose six compressed platform tags end the suffix 148 characters after the version.
_LONG_WHEEL = "pkg-1.2.3.4-cp312-cp312-" + ".".join(f"manylinux_2_{minor}_x86_64" for minor in range(17, 23)) + ".whl"


@pytest.fixture
def skill_with_repeated_emails(tmp_path) -> Path:
    skill = tmp_path / "mail-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: mail-skill\ndescription: mail helper\n---\n")
    workflows = skill / "workflows"
    workflows.mkdir()
    (workflows / "guide.md").write_text(
        "Intro line without addresses.\n"
        "Contact boss@company.com for approval.\n"
        "Escalate to boss@company.com when urgent.\n"
        "CC alice@company.com on the thread.\n"
        "Archive mail from boss@company.com monthly.\n"
    )
    return skill


def _email_findings(result):
    return [f for f in result.findings if f.check_name == "emails"]


class TestPiiGroupingByValue:
    @pytest.mark.parametrize("as_file", [True, False])
    def test_mdc_rule_and_workflow_pii_is_scanned(self, tmp_path, as_file):
        rule = tmp_path / "instructions.mdc"
        rule.write_text("---\ndescription: Contact rule\n---\nContact boss@company.com.\n", encoding="utf-8")
        target = rule if as_file else tmp_path
        result = SecurityValidator().validate_pii_only(target)
        assert "boss@company.com" in {f.metadata.get("matched_value") for f in _email_findings(result)}

    def test_clean_mdc_has_no_pii(self, tmp_path):
        rule = tmp_path / "clean.mdc"
        rule.write_text("Respond briefly and use the configured contact directory.\n", encoding="utf-8")
        assert SecurityValidator().validate_pii_only(rule).passed

    def test_mdc_headings_and_slash_lines_are_scanned_like_markdown(self, tmp_path):
        rule = tmp_path / "escalation.mdc"
        rule.write_text(
            "---\ndescription: Escalation rule\n---\n# Escalate to lead@company.com\n// Owner: owner@company.com\n",
            encoding="utf-8",
        )
        found = {f.metadata.get("matched_value") for f in _email_findings(SecurityValidator().validate_pii_only(rule))}
        assert {"lead@company.com", "owner@company.com"} <= found

    @pytest.mark.parametrize(
        ("name", "text", "reported"),
        [
            *((f"run{ext}", 'owner = "dev@acme-corp.io"\n', {"dev@acme-corp.io": 1}) for ext in _SOURCE_EXTENSIONS),
            ("tool", "#!/usr/bin/env python3\nowner = 'dev@acme-corp.io'\n", {"dev@acme-corp.io": 2}),
            ("tool", "#!/bin/sh\nOWNER=dev@acme-corp.io\n", {"dev@acme-corp.io": 2}),
            ("tool", "#!/usr/bin/env -S python3.12 -u\nowner = 'e1@acme-corp.io'\n", {"e1@acme-corp.io": 2}),
            ("tool", "#! /usr/bin/zsh\nOWNER=z1@acme-corp.io\n", {"z1@acme-corp.io": 2}),
            ("a.js", "// c1@acme-corp.io\n/* b1@acme-corp.io */\n", {"b1@acme-corp.io": 2}),
            ("a.c", '#define OWNER "d1@acme-corp.io"\n// c1@acme-corp.io\n', {"d1@acme-corp.io": 1}),
            *(
                (f"a{ext}", "// c1@acme-corp.io\n# h1@acme-corp.io\n", {"h1@acme-corp.io": 2})
                for ext in _SLASH_COMMENT_SOURCES
            ),
            ("a.rb", "# c1@acme-corp.io\n// r1@acme-corp.io\n", {"r1@acme-corp.io": 2}),
            ("a.txt", "# c1@acme-corp.io\n// c2@acme-corp.io\n", {}),
            ("tool", '#!/usr/bin/python3\n# c1@acme-corp.io\n"""\n# s1@acme-corp.io\n"""\n', {"s1@acme-corp.io": 4}),
            ("tool", "#!/bin/bash\n# c1@acme-corp.io\ncat <<EOF\n# h1@acme-corp.io\nEOF\n", {"h1@acme-corp.io": 4}),
            ("tool", "#!/usr/bin/env LC_ALL=C python3\nowner = 'v1@acme-corp.io'\n", {"v1@acme-corp.io": 2}),
            (".bootstrap", "#!/bin/sh\nOWNER=d1@acme-corp.io\n", {"d1@acme-corp.io": 2}),
            ("tool", "#!/usr/bin/env".ljust(253) + "zsh\nOWNER=z2@acme-corp.io\n", {"z2@acme-corp.io": 2}),
            ("tool", "#!/usr/bin/env node\nowner = 'n1@acme-corp.io'\n", {}),
            ("tool", "#!/bin/ksh\nOWNER=k1@acme-corp.io\n", {}),
            ("tool", "# /bin/sh\nOWNER=h2@acme-corp.io\n", {}),
            ("tool", "#!/usr/bin/env\npython3\nowner = 'n2@acme-corp.io'\n", {}),
            # An IPv4-shaped release number in a package file name is exempt however many compressed platform tags
            # follow it (up to a 255-character file name), and so is the same number in the directory above the file.
            ("a.md", f"Install [the wheel](https://files.example.com/dist/{_LONG_WHEEL}).\n", {}),
            ("a.txt", f"https://files.example.com/releases/1.2.3.4/{_LONG_WHEEL}?v=1#frag\n", {}),
            ("a.txt", "dist/" + "pkg-1.2.3.4-".ljust(251, "x") + ".whl\n", {}),
            ("a.txt", "package-4.5.1.2.7z and PACKAGE-4.5.1.2.TAR.GZ\n", {}),
            ("a.txt", "pkg-4.5.1.2+cu121-cp312-linux_x86_64.whl\n", {}),
            ("a.txt", "https://files.example.com/dl/4.5.1.2/4.5.1.2/pkg-9.9.9.9.whl\n", {"4.5.1.2": 1}),
            # The search stops 512 characters after the value.
            ("a.txt", "package-4.5.1.2-" + "x" * 507 + ".whl\n", {}),
            ("a.txt", "package-4.5.1.2-" + "x" * 508 + ".whl\n", {"4.5.1.2": 1}),
            ("a.txt", "Server 4.5.1.2 is down, see " + "x" * 100 + ".whl\n", {"4.5.1.2": 1}),
            ("a.txt", "build-4.5.1.2-linux.tar\n", {"4.5.1.2": 1}),
            ("a.txt", "pkg-\u0661.\u0662.\u0663.\u0664.whl and pkg-\uff11.\uff12.\uff13.\uff14.zip\n", {}),
            ("a.txt", "C:\\pkgs\\4.5.1.2\\pkg-4.5.1.2.whl\n", {}),
            ("a.txt", "".join(f"p-4.5.1.2.{suffix} " for suffix in _PACKAGE_SUFFIXES.split()) + "\n", {}),
            ("a.txt", "dl/4.5.1.2/4.5.1.2x/pkg.whl\n", {"4.5.1.2": 1}),
            ("a.txt", "https://files.example.com/1.2.3.4/a.zip/pkg-1.2.3.4.whl\n", {}),
            ("a.txt", "pkg-4.5.1.2.whl/download\n", {}),
            ("a.txt", "pkg-4.5.1.2-zip\n", {"4.5.1.2": 1}),
            ("a.txt", "dl/4.5.1.2/pkg.whl-4.5.1.2x\n", {"4.5.1.2": 1}),
            ("a.txt", "Download https://files.example.com/pkg-8.8.8.8.whl?v=8.8.8.8\n", {"8.8.8.8": 1}),
            ("tool", "#!/bin/pythonista\nowner = 'p1@acme-corp.io'\n", {}),
            ("tool", "\n#!/bin/sh\nOWNER=l1@acme-corp.io\n", {}),
            ("tool", "#!/usr/bin/env".ljust(254) + "zsh\nOWNER=z3@acme-corp.io\n", {}),
            ("tool.bin", "#!/bin/sh\nOWNER=b1@acme-corp.io\n", {}),
            ("README", "Write to r1@acme-corp.io\n", {}),
        ],
    )
    def test_source_and_script_pii_follows_the_language(self, tmp_path, name, text, reported):
        (tmp_path / name).write_text(text, encoding="utf-8")
        result = SecurityValidator().validate_pii_only(tmp_path)
        findings = [f for f in result.findings if f.check_name in {"emails", "ip_addresses"}]
        assert {f.metadata["matched_value"]: f.line_number for f in findings} == reported
        assert {f.file_path for f in findings} <= {name}

    def test_minified_bundle_with_version_like_numbers_finishes(self, tmp_path):
        bundle = tmp_path / "bundle.js"
        bundle.write_text('d="M20.499v' + ".001.021.003.021" * 1600 + '";\n', encoding="utf-8")
        script = """
import json
import sys
from pathlib import Path
from skillevaluator.validators.security import SecurityValidator
result = SecurityValidator().validate_pii_only(Path(sys.argv[1]))
print(json.dumps([finding.check_name for finding in result.findings]))
"""
        # A subprocess keeps a stall from hanging pytest.
        completed = subprocess.run(
            [sys.executable, "-c", script, str(bundle)], capture_output=True, text=True, timeout=120, check=True
        )

        assert json.loads(completed.stdout) == ["ip_addresses"]

    def test_repeated_value_collapses_to_one_finding(self, skill_with_repeated_emails):
        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        findings = _email_findings(result)
        by_value = {f.metadata.get("matched_value"): f for f in findings}
        assert set(by_value) == {"boss@company.com", "alice@company.com"}

        boss = by_value["boss@company.com"]
        assert boss.metadata["occurrence_count"] == 3
        assert [o["line"] for o in boss.metadata["occurrences"]] == [2, 3, 5]
        assert "boss@company.com" in boss.message
        assert "3 occurrences" in boss.message
        assert "workflows/guide.md" in boss.message
        assert boss.line_number == 2

    def test_single_occurrence_message_names_the_value(self, skill_with_repeated_emails):
        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        alice = {f.metadata.get("matched_value"): f for f in _email_findings(result)}["alice@company.com"]
        assert alice.metadata["occurrence_count"] == 1
        assert "alice@company.com" in alice.message
        assert "occurrences" not in alice.message

    def test_error_count_matches_unique_values(self, skill_with_repeated_emails):
        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        email_errors = [e for e in result.errors if "email" in e.lower()]
        assert len(email_errors) == 2

    def test_groups_span_files(self, skill_with_repeated_emails):
        (skill_with_repeated_emails / "workflows" / "extra.md").write_text("Also ping boss@company.com here.\n")

        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        boss = {f.metadata.get("matched_value"): f for f in _email_findings(result)}["boss@company.com"]
        assert boss.metadata["occurrence_count"] == 4
        files = {o["file"] for o in boss.metadata["occurrences"]}
        assert files == {"workflows/guide.md", "workflows/extra.md"}
        assert "workflows/extra.md" in boss.message

    def test_distinct_values_stay_separate(self, tmp_path):
        skill = tmp_path / "two-skill"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: two-skill\ndescription: two addresses\n---\n")
        (skill / "notes.md").write_text("Ping bob@company.com then carol@company.com.\n")

        result = SecurityValidator().validate_pii_only(skill)

        values = {f.metadata.get("matched_value") for f in _email_findings(result)}
        # regex reports the first match per line; a second value on another line groups separately
        (skill / "notes2.md").write_text("Direct line to carol@company.com.\n")
        result = SecurityValidator().validate_pii_only(skill)
        values = {f.metadata.get("matched_value") for f in _email_findings(result)}
        assert values == {"bob@company.com", "carol@company.com"}


def test_folder_run_counts_folded_locations_once(tmp_path):
    from skillevaluator.models.result import ValidationResult
    from skillevaluator.reporting.finding_summary import summarize_findings

    skill = tmp_path / "support"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: support\ndescription: support helper\n---\nMail boss@company.com now.\nCC boss@company.com too.\n"
    )
    single = SecurityValidator(use_llm=False).validate_pii_only(skill)
    parent = ValidationResult()
    parent.merge_with_prefix(single, "support")

    [finding] = [f for f in parent.findings if f.check_name == "emails"]
    assert {item["file"] for item in finding.metadata["occurrences"]} == {finding.file_path}
    summary = summarize_findings([parent])
    assert summary["distinct_occurrences"] == summarize_findings([single])["distinct_occurrences"]
