# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run native staging in the Codex home chosen by Fabric, then exec the genuine app-server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def prepare_home(home: Path, setup: Path, census: Path) -> None:
    import fcntl

    if not home.is_absolute() or home.is_symlink() or not home.is_dir():
        raise RuntimeError("Expected the Codex home allocated by the Fabric adapter")
    # Setup can append TOML. A reconnect must not apply a partial setup twice.
    with (home / ".skilleval-native-setup").open("a+") as state:
        fcntl.flock(state, fcntl.LOCK_EX)
        state.seek(0)
        previous = state.read(32)
        if previous == "ready":
            return
        if previous:
            raise RuntimeError("A previous native Codex setup did not complete")
        state.write("started")
        state.flush()
        subprocess.run(["/bin/sh", setup], stdin=subprocess.DEVNULL, stdout=sys.stderr, check=True)
        with census.open("rb") as handle:
            raw = handle.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise RuntimeError("The Codex native setup census exceeded its size limit")
        observed = json.loads(raw)
        if not isinstance(observed, dict) or (
            observed.get("agent"),
            observed.get("mode"),
            observed.get("setup_errors"),
        ) != ("codex", "native", ""):
            raise RuntimeError("The Codex native setup census did not confirm successful staging")
        state.seek(0)
        state.truncate()
        state.write("ready")


if __name__ == "__main__":
    from codex_cli_bin import bundled_codex_path, bundled_path_dir

    prepare_home(
        Path(os.environ["CODEX_HOME"]),
        Path("/skilleval/native/setup.sh"),
        Path("/logs/agent/skilleval-load-census.json"),
    )
    # An explicit codex_bin makes the SDK omit its bundled helper directory.
    if path_dir := bundled_path_dir():
        os.environ["PATH"] = os.pathsep.join([str(path_dir), os.environ.get("PATH", "")])
    binary = str(bundled_codex_path())
    os.execv(binary, [binary, *sys.argv[1:]])
