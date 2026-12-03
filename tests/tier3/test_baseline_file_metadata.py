# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Staged entry metadata that changes execution must invalidate baseline reuse."""

import os
import stat
import subprocess
from pathlib import Path

import pytest

from skillevaluator.tier3.baseline_store import baseline_task_tree_digest, comparison_mismatches
from skillevaluator.tier3.harbor.adapter import _stage_task_inputs, _write_dockerfile
from skillevaluator.tier3.harbor.secure_copy import copy_file_secure, copytree_secure


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable permission bits")
def test_staged_executable_permission_change_rejects_the_old_baseline(tmp_path: Path) -> None:
    source = tmp_path / "authored"
    source.mkdir()
    script = source / "check.sh"
    script.write_text("#!/bin/sh\nprintf ready", encoding="utf-8")
    script.chmod(0o755)
    task = tmp_path / "case-001"
    staged = task / "environment" / "repo" / script.name
    staged.parent.mkdir(parents=True)
    copy_file_secure(script, staged, allowed_root=source)
    before = baseline_task_tree_digest({"codex": [task]})
    assert subprocess.run([str(staged)], capture_output=True, text=True, check=True, timeout=5).stdout == "ready"

    script.chmod(0o644)
    copy_file_secure(script, staged, allowed_root=source)
    assert staged.read_bytes() == script.read_bytes()
    with pytest.raises(PermissionError):
        subprocess.run([str(staged)], capture_output=True, text=True, check=True, timeout=5)
    after = baseline_task_tree_digest({"codex": [task]})
    assert comparison_mismatches(
        {"config": {}, "baseline_task_tree_digest": after},
        {"config": {}, "baseline_task_tree_digest": before},
    ) == ["staged baseline task tree changed"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permission bits")
def test_staged_read_only_directory_change_rejects_the_old_baseline(tmp_path: Path) -> None:
    skill = tmp_path / "skill"
    evals = skill / "evals"
    files = evals / "files"
    authored = files / "fixtures"
    authored.mkdir(parents=True)
    (authored / "seed.txt").write_text("unchanged input", encoding="utf-8")
    authored.chmod(0o755)
    task = tmp_path / "case-001"
    environment = task / "environment"
    environment.mkdir(parents=True)
    staged = environment / "input" / "fixtures"
    read_only_runtime = tmp_path / "read-only-runtime" / "fixtures"

    try:
        assert _stage_task_inputs(
            environment, input_files_dir=files, entry={"id": "case-001"}, source_skill_path=skill, evals_dir=evals
        )
        # The local runtime's _copy_dir_contents uses this same secure tree copy.
        runtime = tmp_path / "writable-runtime"
        copytree_secure(environment / "input", runtime, dirs_exist_ok=True)
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o755 for path in (authored, staged, runtime / "fixtures"))
        (runtime / "fixtures" / "result.txt").write_text("writable", encoding="utf-8")
        before = baseline_task_tree_digest({"codex": [task]})

        authored.chmod(0o555)
        assert _stage_task_inputs(
            environment, input_files_dir=files, entry={"id": "case-001"}, source_skill_path=skill, evals_dir=evals
        )
        copytree_secure(environment / "input", read_only_runtime.parent, dirs_exist_ok=True)
        for path in (authored, staged, read_only_runtime):
            assert stat.S_IMODE(path.stat().st_mode) == 0o555
            assert (path / "seed.txt").read_text(encoding="utf-8") == "unchanged input"
        if os.geteuid() != 0:
            with pytest.raises(PermissionError):
                (read_only_runtime / "result.txt").write_text("not writable", encoding="utf-8")

        after = baseline_task_tree_digest({"codex": [task]})
        assert after != before, "a staged directory mode change must change baseline identity"
        assert comparison_mismatches(
            {"config": {}, "baseline_task_tree_digest": after},
            {"config": {}, "baseline_task_tree_digest": before},
        ) == ["staged baseline task tree changed"]
    finally:
        for path in (authored, staged, read_only_runtime):
            if path.exists():
                path.chmod(0o755)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes and symlinks")
def test_regular_file_cannot_impersonate_a_symlinks_digest_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = tmp_path / "case-001"
    task.mkdir()
    entry = task / "entry"
    entry.write_bytes(b"symlink\0target")
    entry.chmod(0o777)
    regular = baseline_task_tree_digest({"codex": [task]})
    entry.unlink()
    entry.symlink_to("target")
    linked = baseline_task_tree_digest({"codex": [task]})
    assert linked != regular
    original_lstat = Path.lstat
    metadata = list(entry.lstat())
    for mode in (0o777, 0o775, 0o755, 0o700):
        metadata[0] = stat.S_IFLNK | mode
        monkeypatch.setattr(
            Path, "lstat", lambda path: os.stat_result(metadata) if path == entry else original_lstat(path)
        )
        assert baseline_task_tree_digest({"codex": [task]}) == linked


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
@pytest.mark.parametrize("planted_canary", [False, True])
def test_file_permissions_matter_but_timestamps_do_not(tmp_path: Path, planted_canary: bool) -> None:
    identities = []
    for mask in (0o022, 0o002, 0o077):
        task = tmp_path / str(mask) / "case-001"
        old_mask = os.umask(mask)
        try:
            (task / "empty").mkdir(parents=True)
            (task / "task.toml").write_text('[task]\nname = "case-001"\n', encoding="utf-8")
            entry = task / "tests" / "entry.json"
            entry.parent.mkdir()
            entry.write_text(
                f'{{"skilleval_canary":{{"token":"{mask}"}}}}' if planted_canary else "{}", encoding="utf-8"
            )
            script = task / "check.sh"
            script.write_text("#!/bin/sh\nprintf ready", encoding="utf-8")
            script.chmod(script.stat().st_mode | stat.S_IXUSR)
            (task / "link").symlink_to("tests/entry.json")
        finally:
            os.umask(old_mask)
        original = baseline_task_tree_digest({"codex": [task]}, planted_canary=planted_canary)
        identities.append(original)
        os.utime(entry, (1_000_000_000, 1_000_000_000))
        assert baseline_task_tree_digest({"codex": [task]}, planted_canary=planted_canary) == original
        entry.chmod(entry.stat().st_mode & ~stat.S_IWUSR)
        assert baseline_task_tree_digest({"codex": [task]}, planted_canary=planted_canary) != original
    assert len(set(identities)) == 1, "group/other permissions from the umask must not change baseline identity"


@pytest.mark.skipif(os.name != "posix", reason="POSIX authored input permissions")
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize(
    "kind,modes", [("file", (0o644, 0o600)), ("file", (0o660, 0o600)), ("directory", (0o755, 0o700))]
)
def test_authored_input_modes_change_identity_without_staging_umask_noise(
    tmp_path: Path, selected: bool, kind: str, modes: tuple[int, int]
) -> None:
    skill = tmp_path / "skill"
    files = skill / "evals" / "files"
    fixtures = files / "nested" / "fixtures"
    fixtures.mkdir(parents=True)
    payload = fixtures / "input.txt"
    payload.write_text("unchanged input", encoding="utf-8")
    payload.chmod(0o644)
    fixtures.chmod(0o755)
    custom = skill / "evals" / "environment"
    custom.mkdir()
    (custom / "Dockerfile").write_text("FROM python:3.12-slim\nUSER 10001:10001\n", encoding="utf-8")
    ref = "files/nested/fixtures/input.txt" if kind == "file" else "files/nested/fixtures"
    entry = {"id": "case-001", **({"files": [ref]} if selected else {})}
    authored = payload if kind == "file" else fixtures
    identities = []
    for mode in modes:
        authored.chmod(mode)
        staged_identities = []
        for mask in (0o022, 0o002, 0o077):
            task = tmp_path / f"{mode}-{mask}" / "case-001"
            old_mask = os.umask(mask)
            try:
                _write_dockerfile(
                    task,
                    skill,
                    None,
                    None,
                    False,
                    input_files_dir=files,
                    entry=entry,
                    evals_dir=skill / "evals",
                    custom_dockerfile_mode="preserve",
                )
            finally:
                os.umask(old_mask)
            staged = task / "environment" / "input" / authored.relative_to(files)
            assert stat.S_IMODE(staged.stat().st_mode) == mode
            assert (
                task / "environment" / "input" / "nested" / "fixtures" / "input.txt"
            ).read_text() == "unchanged input"
            dockerfile = (task / "environment" / "Dockerfile").read_text()
            assert "COPY input/ /workspace/input/" in dockerfile
            assert dockerfile.rstrip().endswith("USER 10001:10001")
            staged_identities.append(baseline_task_tree_digest({"codex": [task]}))
        assert len(set(staged_identities)) == 1, "restaging unchanged authored inputs must ignore the staging umask"
        identities.append(staged_identities[0])
    assert comparison_mismatches(
        {"config": {}, "baseline_task_tree_digest": identities[1]},
        {"config": {}, "baseline_task_tree_digest": identities[0]},
    ) == ["staged baseline task tree changed"]
