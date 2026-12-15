# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish a completed file without replacing a concurrent writer's output."""

import ctypes
import errno
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def _load_atomic_rename_backend():
    if sys.platform == "darwin":
        symbol = "renameatx_np"
        flag = 0x4  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        symbol = "renameat2"
        flag = 0x1  # RENAME_NOREPLACE
    else:
        return None, 0
    try:
        library = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return None, flag
    function = getattr(library, symbol, None)
    if function is None:
        return None, flag
    function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    return function, flag


ATOMIC_RENAME, ATOMIC_RENAME_FLAG = _load_atomic_rename_backend()


def write_new_text_file(destination: Path, text: str) -> None:
    """Write UTF-8 text with normal creation permissions and publish only after close."""
    destination = destination.absolute()
    with TemporaryDirectory(dir=destination.parent, prefix=".skilleval-draft-") as directory:
        staged = Path(directory) / "draft"
        staged.write_text(text, encoding="utf-8", newline="\n")
        if os.name == "nt":
            # Windows rename fails if the destination already exists.
            staged.rename(destination)
            return
        if ATOMIC_RENAME is not None:
            # Absolute paths make both directory descriptors immaterial.
            if ATOMIC_RENAME(-1, os.fsencode(staged), -1, os.fsencode(destination), ATOMIC_RENAME_FLAG) == 0:
                return
            error = ctypes.get_errno()
            if error not in {errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP}:
                raise OSError(error, os.strerror(error), destination)
        # Older kernels and filesystems can still publish a closed file exclusively.
        destination.hardlink_to(staged)
