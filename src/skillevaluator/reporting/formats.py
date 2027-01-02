# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical ``-r`` / ``--report`` format names and file extensions.

``REPORT_FORMATS`` is the CLI choice set for focused and workflow commands.
``FILE_REPORT_EXTENSIONS`` lists formats that write a file, so catalog-collision
checks can compare ``--save-catalog`` / ``--catalog`` paths against report paths.
Stdout-only formats (``cli``, ``github``) are omitted from that mapping.
"""

from __future__ import annotations

REPORT_FORMATS = (
    "cli",
    "json",
    "html",
    "markdown",
    "sarif",
    "junit",
    "github",
    "badge",
    "codequality",
)

FILE_REPORT_EXTENSIONS = {
    "json": ".json",
    "html": ".html",
    "markdown": ".md",
    "sarif": ".sarif.json",
    "junit": ".junit.xml",
    "badge": ".badge.json",
    "codequality": ".codequality.json",
}
