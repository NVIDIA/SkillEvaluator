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

# Use the bundled wheels offline. Never bootstrap the system interpreter.
"$interpreter" -I -c '
import sys
from pathlib import Path

prefix = Path(sys.prefix).resolve()
if sys.prefix != sys.base_prefix and prefix.is_relative_to(Path.home().resolve()):
    import ensurepip
    ensurepip.bootstrap(default_pip=True)
    if not (prefix / "bin" / "pip").is_file():
        sys.exit("Setup selected a virtual environment without its own pip executable.")
'
