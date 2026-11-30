# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Large staged files must preserve versioned baseline identity without full-file copies."""

import tracemalloc
from pathlib import Path

import pytest

from skillevaluator.tier3.baseline_store import baseline_task_tree_digest


def test_large_baseline_file_uses_bounded_memory(tmp_path: Path) -> None:
    task = tmp_path / "case-001"
    payload = task / "repo" / "assets.dat"
    payload.parent.mkdir(parents=True)
    block = bytes(range(256)) * 256
    with payload.open("wb") as stream:
        for _ in range(256):
            stream.write(block)

    tracemalloc.start()
    try:
        observed = baseline_task_tree_digest({"codex": [task]})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert observed == "sha256-v2:2bbaa45915944f7ce2c1acbb53a0616d94fad91938b54440fe5b9bb7cc097fef"
    assert peak < 2 * 1024 * 1024


@pytest.mark.parametrize(
    ("size", "expected_digest"),
    [
        (
            0,
            "sha256-v2:ed8276fe56e124d81b64d72d0c4adf23c964d8405bf7122fa08b6bfeda15e41b",
        ),
        (
            1,
            "sha256-v2:58285be1afb558f076d83aa6561e1ed1aa1422c0449a6955a31c96cc43faaf4b",
        ),
        (
            65535,
            "sha256-v2:51e8dc6087803e458c9fa5eec7847b957c1e9ec025fac89e9f594b6248cc3698",
        ),
        (
            65536,
            "sha256-v2:0e4b7f221bd5a273c321d4b216490f4b7d0865affd1213875d548eb4c95bca4e",
        ),
        (
            65537,
            "sha256-v2:28711970bf22bec28c162c32b5389b5d4002eff8b04840c9139a7c5eaa7fe3d3",
        ),
    ],
)
def test_streaming_preserves_versioned_binary_and_metadata_identity(
    tmp_path: Path, size: int, expected_digest: str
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
        assert baseline_task_tree_digest({"codex": [task]}) == expected_digest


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
