# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from skillevaluator.validators.hook_waivers import HookWaiver, load_hook_waivers


def _entry(**overrides: object) -> dict:
    return {
        "id": "HOOK-01",
        "manifest": "hooks/hooks.json",
        "manifest_sha256": "a" * 64,
        "artifact_sha256": "b" * 64,
        "payload": [{"path": "hooks/run.sh", "sha256": "c" * 64}],
        "reason": "Reviewed the local build hook and its packaged files.",
        "owner": "plugin-reviewers",
        "created": date(2025, 10, 19),
        "expires": date(2027, 1, 19),
        **overrides,
    }


def _write_waivers(tmp_path: Path, *entries: dict) -> Path:
    path = tmp_path.resolve() / "hook-waivers.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "waivers": list(entries)}), encoding="utf-8")
    return path


def test_loads_immutable_review_record(tmp_path: Path) -> None:
    path = _write_waivers(tmp_path, _entry(id=" HOOK-01 "))

    waivers = load_hook_waivers(path)

    assert isinstance(waivers, tuple)
    [waiver] = waivers
    assert isinstance(waiver, HookWaiver)
    assert waiver.id == "HOOK-01"
    assert waiver.manifest == "hooks/hooks.json"
    assert waiver.manifest_sha256 == "a" * 64
    assert waiver.artifact_sha256 == "b" * 64
    assert waiver.payload == {"hooks/run.sh": "c" * 64}
    assert waiver.reason == "Reviewed the local build hook and its packaged files."
    assert waiver.owner == "plugin-reviewers"
    assert waiver.created == date(2025, 10, 19)
    assert waiver.expires == date(2027, 1, 19)
    with pytest.raises(FrozenInstanceError):
        waiver.owner = "someone-else"
    with pytest.raises(TypeError):
        waiver.payload["hooks/run.sh"] = "d" * 64


def test_loads_expired_records_and_expiry_date(tmp_path: Path) -> None:
    today = datetime.now(UTC).date()
    yesterday = today - timedelta(days=1)
    path = _write_waivers(
        tmp_path,
        _entry(created=yesterday, expires=yesterday, payload=[]),
        _entry(id="HOOK-02", created=today.isoformat(), expires=today.isoformat()),
    )

    expired, expires_today = load_hook_waivers(path)

    assert expired.expires == yesterday
    assert not expired.payload
    assert expires_today.expires == today


@pytest.mark.parametrize(
    "document",
    [
        pytest.param("version: true\nwaivers: []\n", id="boolean-version"),
        pytest.param("version: 2\nwaivers: []\n", id="unsupported-version"),
        pytest.param("version: 1\nwaivers: {}\n", id="waivers-not-list"),
        pytest.param("version: 1\nwaivers: []\nextra: false\n", id="extra-root-key"),
        pytest.param("version: 1\nversion: 1\nwaivers: []\n", id="duplicate-root-key"),
        pytest.param("version: 1\nwaivers: [\n", id="malformed-yaml"),
    ],
)
def test_rejects_invalid_document(tmp_path: Path, document: str) -> None:
    path = tmp_path.resolve() / "hook-waivers.yaml"
    path.write_text(document, encoding="utf-8")

    with pytest.raises(ValueError):
        load_hook_waivers(path)


@pytest.mark.parametrize(
    "invalid_fields",
    [
        pytest.param({"extra": True}, id="extra-field"),
        pytest.param({"id": " "}, id="blank-id"),
        pytest.param({"reason": "brief"}, id="short-reason"),
        pytest.param({"owner": 123}, id="owner-not-string"),
        pytest.param({"manifest_sha256": "A" * 64}, id="uppercase-manifest-hash"),
        pytest.param({"artifact_sha256": "b" * 63}, id="short-artifact-hash"),
        pytest.param({"payload": [{"path": "hooks/run.sh", "sha256": "z" * 64}]}, id="non-hex-payload-hash"),
        pytest.param({"payload": [{"path": "hooks/run.sh", "sha256": "c" * 64, "line": 1}]}, id="extra-payload-key"),
        pytest.param({"payload": [{"path": "hooks/run.sh", "sha256": "c" * 64}] * 2}, id="duplicate-payload-path"),
        pytest.param({"payload": [{"path": "hooks/hooks.json", "sha256": "a" * 64}]}, id="manifest-in-payload"),
        pytest.param({"created": "2025-02-30"}, id="invalid-date"),
        pytest.param({"created": "2025-10-19T12:00:00Z"}, id="datetime-instead-of-date"),
        pytest.param({"expires": "2025-10-18"}, id="expires-before-created"),
    ],
)
def test_rejects_invalid_entry_even_after_a_valid_one(tmp_path: Path, invalid_fields: dict) -> None:
    path = _write_waivers(tmp_path, _entry(), _entry(**{"id": "HOOK-02", **invalid_fields}))

    with pytest.raises(ValueError):
        load_hook_waivers(path)


def test_rejects_missing_artifact_hash(tmp_path: Path) -> None:
    path = _write_waivers(tmp_path, {key: value for key, value in _entry().items() if key != "artifact_sha256"})

    with pytest.raises(ValueError, match="artifact_sha256"):
        load_hook_waivers(path)


def test_rejects_duplicate_ids_after_trimming(tmp_path: Path) -> None:
    path = _write_waivers(tmp_path, _entry(), _entry(id=" HOOK-01 "))

    with pytest.raises(ValueError, match="duplicate"):
        load_hook_waivers(path)


@pytest.mark.parametrize(
    "path",
    [
        "/hooks/run.sh",
        "../run.sh",
        "hooks/../run.sh",
        "./hooks/run.sh",
        "hooks//run.sh",
        "hooks/run.sh/",
        "hooks\\run.sh",
        "C:hooks/run.sh",
        "hooks/file:stream",
        "hooks/a.zip!/run.sh",
        "hooks/\x1frun.sh",
    ],
)
def test_rejects_noncanonical_paths(tmp_path: Path, path: str) -> None:
    for entry in (_entry(manifest=path), _entry(payload=[{"path": path, "sha256": "c" * 64}])):
        with pytest.raises(ValueError, match="path"):
            load_hook_waivers(_write_waivers(tmp_path, entry))


def test_rejects_review_created_in_the_future(tmp_path: Path) -> None:
    tomorrow = datetime.now(UTC).date() + timedelta(days=1)
    path = _write_waivers(tmp_path, _entry(created=tomorrow, expires=tomorrow))

    with pytest.raises(ValueError, match="created"):
        load_hook_waivers(path)


def test_rejects_excess_waivers(tmp_path: Path) -> None:
    path = _write_waivers(tmp_path, *(_entry(id=f"HOOK-{i}") for i in range(33)))

    with pytest.raises(ValueError, match="32"):
        load_hook_waivers(path)


def test_rejects_excess_payload_pins(tmp_path: Path) -> None:
    payload = [{"path": f"hooks/run-{i}.sh", "sha256": "c" * 64} for i in range(513)]

    with pytest.raises(ValueError, match="512"):
        load_hook_waivers(_write_waivers(tmp_path, _entry(payload=payload)))


@pytest.mark.parametrize("contents", [b"\xff", b"# " + b"x" * 1024 * 1024], ids=["non-utf8", "oversized"])
def test_rejects_unreadable_approval_bytes(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path.resolve() / "hook-waivers.yaml"
    path.write_bytes(contents)

    with pytest.raises(ValueError):
        load_hook_waivers(path)


def test_rejects_symlinked_approval_file(tmp_path: Path) -> None:
    approval = _write_waivers(tmp_path, _entry())
    link = approval.with_name("link.yaml")
    try:
        link.symlink_to(approval)
    except OSError:
        pytest.skip("symlinks unavailable")

    with pytest.raises(ValueError, match=r"'link\.yaml' is a symlink or reparse point"):
        load_hook_waivers(link)


def test_rejects_approval_below_a_symlinked_ancestor(tmp_path: Path) -> None:
    nested = tmp_path / "external" / "nested"
    nested.mkdir(parents=True)
    approval = _write_waivers(nested, _entry())
    link = tmp_path / "redirect"
    try:
        link.symlink_to(nested.parent, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")

    with pytest.raises(ValueError, match="'redirect' is a symlink or reparse point"):
        load_hook_waivers(link / nested.name / approval.name)


def test_loads_approval_through_regular_parent_path(tmp_path: Path) -> None:
    approval = _write_waivers(tmp_path, _entry())
    child = tmp_path / "child"
    child.mkdir()

    assert load_hook_waivers(child / ".." / approval.name) == load_hook_waivers(approval)


def _hook_finding() -> dict:
    entry = _entry()
    return {
        "check_name": "skillspector_hook_payload_unverified",
        "file_path": entry["manifest"],
        "metadata": {key: entry[key] for key in ("manifest_sha256", "artifact_sha256", "payload")},
    }


def test_failed_draft_write_allows_retry(tmp_path: Path) -> None:
    from skillevaluator.cli import cli

    pytest.importorskip("resource", reason="requires a POSIX file size limit")
    report = tmp_path.resolve() / "report.json"
    report.write_text(json.dumps({"results": [{"findings": [_hook_finding()]}]}), encoding="utf-8")
    output = report.with_name("draft.yaml")
    args = ["draft-hook-waivers", str(report), "--output", str(output)]
    limited_cli = """
import resource
import signal
from skillevaluator.cli import cli

signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
_, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
cli()
"""
    failed = subprocess.run([sys.executable, "-c", limited_cli, *args], capture_output=True, timeout=60)
    assert failed.returncode == 1
    assert b"Error:" in failed.stderr
    assert set(report.parent.iterdir()) == {report}

    retry = CliRunner().invoke(cli, args)
    assert retry.exit_code == 0, retry.output
    [entry] = yaml.safe_load(output.read_text(encoding="utf-8"))["waivers"]
    assert entry["payload"] == _entry()["payload"]


@pytest.mark.parametrize(
    ("result_count", "findings_per_result"),
    [(30, 95), (1, 1024)],
    ids=["large-total", "large-single-result"],
)
def test_drafts_pinned_evidence_from_a_large_report(
    tmp_path: Path, result_count: int, findings_per_result: int
) -> None:
    from skillevaluator.cli import cli
    from skillevaluator.utils.structured_data import StructuredDataLimitError, load_bounded_json

    unrelated = {"check_name": "lint", "file_path": "README.md", "message": "An unrelated finding", "metadata": {}}
    results = [{"findings": [unrelated] * findings_per_result} for _ in range(result_count)]
    results[0]["findings"].append(_hook_finding())
    raw = json.dumps({"results": results})
    with pytest.raises(StructuredDataLimitError):
        load_bounded_json(raw)

    report = tmp_path.resolve() / "security.json"
    report.write_text(raw, encoding="utf-8")
    output = report.with_name("draft.yaml")
    args = ["draft-hook-waivers", str(report), "--output", str(output)]
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, result.output
    written = output.read_text(encoding="utf-8")
    expected = _entry(id="hook-review-1", owner="", reason="", created="", expires="")
    assert yaml.safe_load(written) == {"version": 1, "waivers": [expected]}
    with pytest.raises(ValueError, match="created"):
        load_hook_waivers(output)

    edited = "# Reviewer notes\n" + written
    output.write_text(edited, encoding="utf-8")
    repeated = CliRunner().invoke(cli, args)
    assert repeated.exit_code != 0
    assert "already exists" in repeated.output
    assert output.read_text(encoding="utf-8") == edited


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("coverage", "coverage problems"),
        ("malformed-coverage", "coverage problems"),
        ("missing-artifact", "artifact_sha256"),
        ("empty-payload", "at least one pinned hook script"),
        ("duplicate-manifest", "unambiguous"),
        ("catalog-path", "unambiguous"),
        ("unsafe-path", "canonical relative POSIX path"),
        ("duplicate-key", "Duplicate JSON object member"),
        ("deep", "JSON nesting depth"),
        ("symlink", "symlink or reparse point"),
    ],
)
def test_rejects_ineligible_draft_input(tmp_path: Path, case: str, error: str) -> None:
    from skillevaluator.cli import cli

    finding = _hook_finding()
    findings = [finding]
    match case:
        case "coverage":
            finding["metadata"]["coverage_problems"] = ["Incomplete hook coverage"]
        case "malformed-coverage":
            finding["metadata"]["coverage_problems"] = None
        case "missing-artifact":
            del finding["metadata"]["artifact_sha256"]
        case "empty-payload":
            finding["metadata"]["payload"] = []
        case "duplicate-manifest":
            findings.append(finding)
        case "catalog-path":
            finding["file_path"] = "[member] hooks/hooks.json"
        case "unsafe-path":
            finding["file_path"] = "../hooks/hooks.json"
    raw = json.dumps({"results": [{"findings": findings}]})
    if case == "duplicate-key":
        raw = '{"results": [],' + raw[1:]
    elif case == "deep":
        raw = "[" * 101 + raw + "]" * 101

    report = tmp_path.resolve() / "security.json"
    report.write_text(raw, encoding="utf-8")
    if case == "symlink":
        link = report.with_name("link.json")
        try:
            link.symlink_to(report)
        except OSError:
            pytest.skip("symlinks unavailable")
        report = link
    output = report.with_name("draft.yaml")

    result = CliRunner().invoke(cli, ["draft-hook-waivers", str(report), "--output", str(output)])

    assert result.exit_code != 0
    assert error in result.output
    assert not output.exists()


def test_rejects_draft_exceeding_approval_yaml_limits(tmp_path: Path) -> None:
    from skillevaluator.cli import cli

    findings = []
    for index in range(9):
        finding = _hook_finding()
        finding["file_path"] = f"manifest-{index}.json"
        finding["metadata"]["payload"] = [{"path": f"script-{pin}.sh", "sha256": "c" * 64} for pin in range(512)]
        findings.append(finding)
    report = tmp_path.resolve() / "security.json"
    report.write_text(json.dumps({"results": [{"findings": findings}]}), encoding="utf-8")
    output = report.with_name("draft.yaml")

    result = CliRunner().invoke(cli, ["draft-hook-waivers", str(report), "--output", str(output)])

    assert result.exit_code != 0
    assert "exceeds the hook waiver file limits" in result.output
    assert not output.exists()
