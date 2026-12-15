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

# Use the selected interpreter and bundled wheels offline. The repair is best
# effort: a setup that passed stays passed when this environment cannot be
# repaired, for example a venv without bundled wheels or one that is read-only.
# Harbor does not keep the output of a setup that passed, so the warning is
# for a run of this script by hand.
"$interpreter" -I - <<'PY' || echo "Warning: could not give the virtual environment ${bin_dir%/bin} its own pip. Bare pip still installs outside it." >&2
from importlib.util import find_spec
import os
from pathlib import Path
import shlex
import sys
from tempfile import NamedTemporaryFile


def inside(path, root):
    # Path.is_relative_to needs Python 3.9. A venv may select an older one.
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


prefix = Path(sys.prefix).resolve()
if sys.prefix != sys.base_prefix and inside(prefix, Path.home().resolve()):
    pip = prefix / "bin" / "pip"
    if not inside(pip.parent.resolve(), prefix):
        sys.exit(0)
    if find_spec("pip") is None:
        import ensurepip

        ensurepip.bootstrap(default_pip=True)
    elif not os.path.lexists(pip):
        # ensurepip can install only versioned launchers. Keep the installed module
        # and add the two bare names that are missing. A pip name that is taken but
        # leads nowhere is left alone, and pip3 with it, so the two never disagree.
        for name in ("pip", "pip3"):
            if os.path.lexists(pip.with_name(name)):
                continue
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=pip.parent) as launcher:
                launcher.write(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -m pip \"$@\"\n")
                launcher.flush()
                os.fchmod(launcher.fileno(), 0o755)
                try:
                    os.link(launcher.name, pip.with_name(name))
                except FileExistsError:
                    # Another setup may have created the same launcher.
                    pass
    if not pip.is_file() or not os.access(pip, os.X_OK):
        sys.exit("The virtual environment still has no pip executable of its own.")
PY
