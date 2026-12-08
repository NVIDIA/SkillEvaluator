# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PII findings are grouped by matched value, not repeated per line.

A doc-heavy skill repeating the same placeholder address produced 76
near-identical PII errors for 22 unique addresses; the report must show
one finding per (check, matched value) with an occurrence count and the
line list, so repeated values read as one row instead of pages of noise.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillevaluator.validators import base
from skillevaluator.validators.security import SecurityValidator

_SLASH_COMMENT_SOURCES = (".c", ".cc", ".cpp", ".cu", ".go", ".java", ".js", ".jsx", ".rs", ".ts", ".tsx")
_SOURCE_EXTENSIONS = (*_SLASH_COMMENT_SOURCES, ".rb")
# Package file suffixes, besides .7z, .whl, .zip and .tar.gz, that exempt an IPv4-shaped release number.
_PACKAGE_SUFFIXES = "apk conda crate deb egg gem jar nupkg rpm tgz tbz2 txz tar.bz2 tar.xz tar.zst"
# A wheel file name whose six compressed platform tags end the suffix 148 characters after the version.
_LONG_WHEEL = "pkg-1.2.3.4-cp312-cp312-" + ".".join(f"manylinux_2_{minor}_x86_64" for minor in range(17, 23)) + ".whl"
# A Luhn-valid epoch-microsecond timestamp, and a card number.
_TS = "1699999912345003"
_CARD = "4532015112830366"
# The padding that makes the record "1,<_TS>,<padding>" exactly as long as a record may be and still have columns.
_PAD_TO_CAP = 65_536 - len(f"1,{_TS},")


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
            # Delimited data files are read, and a row that starts with # or // is data, not a comment.
            ("a.csv", "name,email\nJane,j1@acme-corp.io\n", {"j1@acme-corp.io": 2}),
            ("a.tsv", "name\temail\nJane\tj2@acme-corp.io\n", {"j2@acme-corp.io": 2}),
            ("a.csv", "name,version\nx,1.5.0.5\n", {"1.5.0.5": 2}),
            (
                "a.csv",
                "id,email\n#1,h1@acme-corp.io\n// 2,s1@acme-corp.io\n",
                {"h1@acme-corp.io": 2, "s1@acme-corp.io": 3},
            ),
            ("a.csv", 'name,note,email\n"Roe, Jane","a\nb",q1@acme-corp.io\n', {"q1@acme-corp.io": 3}),
        ],
    )
    def test_source_and_script_pii_follows_the_language(self, tmp_path, name, text, reported):
        (tmp_path / name).write_text(text, encoding="utf-8")
        result = SecurityValidator().validate_pii_only(tmp_path)
        findings = [f for f in result.findings if f.check_name in {"emails", "ip_addresses"}]
        assert {f.metadata["matched_value"]: f.line_number for f in findings} == reported
        assert {f.file_path for f in findings} <= {name}

    @pytest.mark.parametrize(
        ("name", "text", "reported"),
        [
            ("a.csv", f"id,timestamp,latency\n1,{_TS},12\n", {}),
            # A text file has no header, so the same timestamp is reported there.
            ("a.txt", f"id,timestamp,latency\n1,{_TS},12\n", {_TS: 2}),
            ("a.csv", f"id,latency\n{_TS},12\n", {_TS: 2}),
            # Only the columns that hold the value count, whatever else is in the row.
            ("a.csv", f"id,timestamp,card_number\n1,{_TS},{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"card_number,timestamp\n{_CARD},{_TS}\n", {_CARD: 2}),
            ("a.csv", f"timestamp,card_number\n{_CARD},{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"id,card_timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,Card Timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,credit-card-timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,my_card_timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,customerCardTimestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,payment:timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", "id,timestamp\n1,bob.k@acme-corp.io\n", {"bob.k@acme-corp.io": 2}),
            ("a.csv", "id,timestamp\n1,123-45-6789\n", {"123-45-6789": 2}),
            # Header labels follow the label rule of the other file types, in any case and style.
            ("a.csv", f"file,sha256\nx.bin,{_TS}\n", {}),
            ("a.csv", f"id,eventTimestamp\n1,{_TS}\n", {}),
            ("a.csv", f"id,Event_Timestamp_US\n1,{_TS}\n", {}),
            ("a.csv", f"id,event-timestamp\n1,{_TS}\n", {}),
            ("a.csv", f"id,Unix Time\n1,{_TS}\n", {}),
            ("a.csv", f"id,checksum\n1,{_TS}\n", {}),
            ("a.csv", f"id,\u00e9 timestamp\n1,{_TS}\n", {}),
            ("a.csv", f"id,timestamp (us)\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,card.timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,created_at\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id;timestamp\n1;{_TS}\n", {_TS: 2}),
            ("a.csv", "id,timestamp\n1,2024-01-15T10:00:00+0530\n", {}),
            ("a.csv", "id,created\n1,2024-01-15T10:00:00+0530\n", {"+0530": 2}),
            ("a.csv", f"id,timestamp_ms\n1,{_TS}\n", {}),
            ("a.csv", f"id,timestamp_utc\n1,{_TS}\n", {}),
            ("a.csv", f"id,epoch_s\n1,{_TS}\n", {}),
            ("a.csv", f"id,creditcard_hash\n1,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"id,cardnumber_digest\n1,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"id,ccnum_hash\n1,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f'id,"\ttimestamp\t"\n1,{_TS}\n', {}),
            ("a.csv", "name,email,url\nJane,j1@acme-corp.io,https://acme.io/jane\n", {"j1@acme-corp.io": 2}),
            ("a.csv", "name,phone,url\nJane,415-867-5309,https://acme.io/jane\n", {"415-867-5309": 2}),
            ("a.csv", f"note,card\nexample order,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f'note,card\n"example order",{_CARD}\n', {_CARD: 2}),
            ("a.csv", "name,email\nJane,https://j1@acme-corp.io\n", {}),
            (
                "a.csv",
                "email,notes\nj1@acme-corp.io,https://j1@acme-corp.io\n",
                {"j1@acme-corp.io": 2},
            ),
            ("a.csv", f"name account unix time\nJane {_CARD} 1700000000\n", {_CARD: 2}),
            ("a.csv", f"id,timestamp\n1,{_TS}\n\nname,card_number\nJane,{_CARD}\n", {_CARD: 5}),
            ("a.csv", "metric,measurement\nreading,+0.3741\n", {}),
            ("a.csv", "metric,measurement\nreading,+3477\n", {"+3477": 2}),
            ("a.csv", "name,phone\nJane,+14158675309\n", {"+14158675309": 2}),
            # Quoting, a byte order mark and a CRLF line end do not change the column.
            ("a.csv", f'"id","timestamp_us"\n"1","{_TS}"\n', {}),
            ("a.csv", f'name,timestamp\n"Doe, John",{_TS}\n', {}),
            ("a.csv", f"\ufefftimestamp,id\n{_TS},1\n", {}),
            ("a.csv", f"id,timestamp\r\n1,{_TS}\r\n2,{_TS}\r\n", {}),
            ("a.tsv", f"id\ttimestamp\n1\t{_TS}\n", {}),
            ("a.tsv", f"id,timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.tsv", "timestamp\tx\ty\tz\n1699\t9999\t1234\t5003\n", {}),
            ("a.tsv", 'name\tcard\nJane\t"1699\t9999\t1234\t5003"\n', {"1699\t9999\t1234\t5003": 2}),
            ("a.tsv", "name\tleft\tmiddle\tright\nJane\t+1\t415\t8675309\n", {}),
            ("a.csv", f"a,b,timestamp\n1699999,912345003,{_TS}\n", {}),
            # A row is judged only when its columns are certain: width, header position and spanning records.
            ("a.csv", f"id,timestamp\n1,{_TS},x\n", {_TS: 2}),
            ("a.csv", f"id,timestamp\n{_TS}\n", {_TS: 2}),
            ("a.csv", f"timestamp,id,note\n{_TS},1\n", {_TS: 2}),
            ("a.csv", f'id,timestamp\n1,"{_TS}\nmore"\n', {_TS: 2}),
            ("a.csv", f"exported on 2024-01-15\nid,timestamp\n1,{_TS}\n", {_TS: 3}),
            ("a.csv", f'id,note,timestamp\n1,"a\nb",{_TS}\n', {_TS: 3}),
            ("a.csv", f'timestamp,note\n5,"p\n{_TS},r"\n', {_TS: 3}),
            ("a.csv", f'"timestamp\n",id\n{_TS},5\n', {_TS: 3}),
            ("a.csv", f'"a\nb",x\ntimestamp,id\n{_TS},5\n', {_TS: 4}),
            ("a.csv", f'id,timestamp\n"unterminated\n1,{_TS}\n', {_TS: 3}),
            pytest.param(
                "a.csv",
                f'id,timestamp\n"{"x" * 140_000}\n1,{_TS}\n',
                {_TS: 3},
                id="quote-runs-past-the-csv-field-limit",
            ),
            # A record is attributed to columns only up to a length cap, which bounds the work on a very wide row.
            pytest.param(
                "a.csv", f"id,timestamp,pad\n1,{_TS},{'x' * _PAD_TO_CAP}\n", {}, id="record-at-the-length-cap"
            ),
            pytest.param(
                "a.csv",
                f"id,timestamp,pad\n1,{_TS},{'x' * (_PAD_TO_CAP + 1)}\n",
                {_TS: 2},
                id="record-over-the-length-cap",
            ),
        ],
    )
    def test_numbers_in_delimited_data_follow_their_column_header(self, tmp_path, name, text, reported):
        (tmp_path / name).write_bytes(text.encode("utf-8"))
        result = SecurityValidator().validate_pii_only(tmp_path)
        findings = [f for f in result.findings if f.check_name in {"credit_cards", "phone_numbers", "emails", "ssn"}]
        assert {f.metadata["matched_value"]: f.line_number for f in findings} == reported

    def test_a_row_is_parsed_once_however_many_numbers_it_holds(self, tmp_path, monkeypatch):
        """Each number of a row asks which column holds it; the row must not be parsed again for each."""
        parsed: list[int] = []

        def counting_reader(lines, **kwargs):
            parsed.append(len(lines))
            return csv.reader(lines, **kwargs)

        monkeypatch.setattr(base, "csv", SimpleNamespace(reader=counting_reader, Error=csv.Error))

        def parses_for(columns: int) -> int:
            folder = tmp_path / f"wide-{columns}"
            folder.mkdir()
            text = f"{','.join(['timestamp'] * columns)}\n{','.join([_TS] * columns)}\n"
            (folder / "a.csv").write_text(text, encoding="utf-8")
            parsed.clear()
            result = SecurityValidator().validate_pii_only(folder)
            assert [f for f in result.findings if f.check_name == "credit_cards"] == []
            return len(parsed)

        narrow = parses_for(2)
        assert narrow > 0
        assert parses_for(60) == narrow

    def test_delimited_data_is_scanned_outside_evals_and_as_a_file_target(self, tmp_path):
        for folder in ("data", "evals"):
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "contacts.csv").write_text("name,email\nJane,j1@acme-corp.io\n", encoding="utf-8")

        folder_run = SecurityValidator().validate_pii_only(tmp_path)
        file_run = SecurityValidator().validate_pii_only(tmp_path / "data" / "contacts.csv")

        assert {(f.file_path, f.line_number) for f in _email_findings(folder_run)} == {("data/contacts.csv", 2)}
        assert {(f.metadata["matched_value"], f.line_number) for f in _email_findings(file_run)} == {
            ("j1@acme-corp.io", 2)
        }

        capitals = tmp_path / "contacts.CsV"
        capitals.write_text("name,email\nJane,j2@acme-corp.io\n", encoding="utf-8")
        assert {
            (f.file_path, f.line_number) for f in _email_findings(SecurityValidator().validate_pii_only(tmp_path))
        } == {
            ("data/contacts.csv", 2),
            ("contacts.CsV", 2),
        }
        assert {
            (f.metadata["matched_value"], f.line_number)
            for f in _email_findings(SecurityValidator().validate_pii_only(capitals))
        } == {("j2@acme-corp.io", 2)}

    def test_wide_numeric_csv_skips_pair_context_checks_on_uncued_rows(self, tmp_path, monkeypatch):
        row = ",".join(f"37.{value:06d},-122.{value:06d}" for value in range(192))
        (tmp_path / "numbers.csv").write_text(f"{row}\n", encoding="utf-8")
        calls = 0
        original = SecurityValidator._lacks_geospatial_context

        def track_context(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(SecurityValidator, "_lacks_geospatial_context", staticmethod(track_context))
        result = SecurityValidator().validate_pii_only(tmp_path)
        assert "gps_coordinates" not in {finding.check_name for finding in result.findings}
        assert calls == 0
        # The cheap check still recognizes a strong cue in the file name.
        (tmp_path / "gps.csv").write_text("37.774929,-122.419416\n", encoding="utf-8")
        result = SecurityValidator().validate_pii_only(tmp_path)
        assert [
            (finding.file_path, finding.line_number)
            for finding in result.findings
            if finding.check_name == "gps_coordinates"
        ] == [("gps.csv", 1)]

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
