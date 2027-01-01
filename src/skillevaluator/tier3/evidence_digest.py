# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable JSON encoding shared by retained reward and comparison records."""

import hashlib
import json


def evidence_digest(value: object, *, prefix: bytes = b"") -> bytes:
    """Hash parsed evidence without materializing a second copy of a whole run."""
    digest = hashlib.sha256(prefix)
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)
    for chunk in encoder.iterencode(value):
        digest.update(chunk.encode("ascii"))
    return digest.digest()
