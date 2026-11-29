# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Large staged files must preserve versioned baseline identity without full-file copies."""

import os
import tracemalloc
from pathlib import Path

import pytest

from skillevaluator.tier3.baseline_store import baseline_task_tree_digest


def _pin_fixture_modes(task: Path) -> None:
    for path in task.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


def test_large_baseline_file_uses_bounded_memory(tmp_path: Path) -> None:
    task = tmp_path / "case-001"
    payload = task / "repo" / "assets.dat"
    payload.parent.mkdir(parents=True)
    block = bytes(range(256)) * 256
    with payload.open("wb") as stream:
        for _ in range(256):
            stream.write(block)
    _pin_fixture_modes(task)

    tracemalloc.start()
    try:
        observed = baseline_task_tree_digest({"codex": [task]})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Golden v2 identities include the pinned modes reported by POSIX / Windows.
    expected = (
        "sha256:cf96e3c4c2c4c7c613d2e4f7bc78323274c226d5796e87cd19aabe4b895a26fa",
        "sha256:a2b62bfad50b6be056449247e5fcd31efc01c8408f1850a309604e014f360029",
    )
    assert observed == expected[os.name == "nt"]
    assert peak < 2 * 1024 * 1024


@pytest.mark.parametrize(
    ("size", "posix_digest", "windows_digest"),
    [
        (
            0,
            "sha256:02381b7fd8c541a8837912c27ea6eaa8e0700a3f3855997c17cb9f81c2cd5a5e",
            "sha256:ef735cafd83fe98e62e62c6ca6a62edbd049c52bf47e208b8b6a0eef74200a87",
        ),
        (
            1,
            "sha256:4190aa94d54279d6fbb0b515060e7e038d7beeadf8df1b4bba298949597a190c",
            "sha256:8e5ae0518d546b73aa911eaa6048fcf644531f7a9f96835b705e7fb284970fee",
        ),
        (
            65535,
            "sha256:62dd3a9cfcfb6327e40c5327becf55332b7c121c4e47c3e257fbf7cded671445",
            "sha256:7073e4d1626e22a5f2dd9bcda45955873b29ecb4e13faf99acffb3e491de484b",
        ),
        (
            65536,
            "sha256:82b6b387301481f0b56a6e1696d9f2a9992a1aaa8e69b70acf42aeb35d5e3841",
            "sha256:025e5814e4720910622584a483fcfe31349c5bf9d44f02344fa108c38a40f307",
        ),
        (
            65537,
            "sha256:c03fc2dc4962e05406d3a91b931af0651105dffb614ab37820f3a4f1d82ac3f5",
            "sha256:57699a93e44ddb071a4c0bb436ba1305e6efa45515bf8dc3eb544f101644eb28",
        ),
    ],
)
def test_streaming_preserves_versioned_binary_and_metadata_identity(
    tmp_path: Path, size: int, posix_digest: str, windows_digest: str
) -> None:
    for arm in ("with", "without"):
        task = tmp_path / f"case-001-{arm}-skill"
        (task / "repo").mkdir(parents=True)
        (task / "environment").mkdir()
        (task / "task.toml").write_text(
            f'[task]\nname = "case-001-{arm}-skill" # retained comment\n', encoding="utf-8", newline="\n"
        )
        (task / "environment" / "repo-context.json").write_text(f'{{"staged_path":"{arm}"}}', encoding="utf-8")
        (task / "repo" / "repo-context.json").write_text('{"fixture":"authored"}', encoding="utf-8")
        (task / "repo" / "assets.dat").write_bytes((bytes(range(256)) * 257)[:size])
        _pin_fixture_modes(task)

        assert baseline_task_tree_digest({"codex": [task]}) == (windows_digest if os.name == "nt" else posix_digest)


@pytest.mark.parametrize("change", ["grow", "truncate"])
def test_baseline_file_size_change_cannot_publish_a_partial_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    task = tmp_path / "case-001"
    payload = task / "repo" / "assets.dat"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"original" * 16384)
    original_open = Path.open

    class ChangingReader:
        def __init__(self, stream):
            self.stream = stream
            self.changed = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, size=-1):
            if not self.changed:
                self.changed = True
                with original_open(payload, "ab" if change == "grow" else "wb") as writer:
                    writer.write(b"changed")
            return self.stream.read(size)

    def changing_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "r")
        return ChangingReader(stream) if path == payload and mode == "rb" else stream

    monkeypatch.setattr(Path, "open", changing_open)

    with pytest.raises(ValueError, match="changed while hashing"):
        baseline_task_tree_digest({"codex": [task]})
