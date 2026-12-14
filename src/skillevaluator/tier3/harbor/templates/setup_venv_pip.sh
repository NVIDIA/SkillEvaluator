# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run in a fresh login shell, after a successful Docker setup. Only repair
# a newly selected user venv whose bare pip would install outside that venv.
set -euo pipefail
interpreter=$(type -P python) || exit 0
pip_path=$(type -P pip) || exit 0
[[ -n "${HOME:-}" && "$interpreter" != "$1" && "$interpreter" == "$HOME/"*/bin/python ]] || exit 0
bin_dir=${interpreter%/*}
[[ -f "$bin_dir/../pyvenv.cfg" && "$pip_path" != "$bin_dir/pip" ]] || exit 0

# Use the selected interpreter and bundled wheels offline.
"$interpreter" -I - <<'PY'
from importlib.util import find_spec
import os
from pathlib import Path
import shlex
import sys
from tempfile import NamedTemporaryFile

prefix = Path(sys.prefix).resolve()
if sys.prefix != sys.base_prefix and prefix.is_relative_to(Path.home().resolve()):
    pip = prefix / "bin" / "pip"
    if not pip.parent.resolve().is_relative_to(prefix):
        sys.exit(0)
    if find_spec("pip") is None:
        import ensurepip

        ensurepip.bootstrap(default_pip=True)
    elif not pip.exists():
        # ensurepip can install only versioned launchers. Keep the installed module.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=pip.parent) as launcher:
            launcher.write(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -m pip \"$@\"\n")
            launcher.flush()
            os.fchmod(launcher.fileno(), 0o755)
            try:
                os.link(launcher.name, pip)
            except FileExistsError:
                # Another setup may have created the same launcher.
                pass
    if not pip.is_file() or not os.access(pip, os.X_OK):
        sys.exit("Setup selected a virtual environment without its own pip executable.")
PY
