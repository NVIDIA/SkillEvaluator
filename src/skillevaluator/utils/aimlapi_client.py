# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI SDK transport for the AI/ML API provider."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from openai import OpenAI


class AIMLAPIOpenAI(OpenAI):
    """Keep OpenAI account headers out of AI/ML API requests and client copies."""

    def __init__(self, *, default_headers: Mapping[str, str] | None = None, **kwargs: Any) -> None:
        super().__init__(default_headers=default_headers, **kwargs)
        self.organization = None
        self.project = None
        # The SDK merges OPENAI_CUSTOM_HEADERS into this mapping without an
        # opt-out. Restore the explicitly supplied headers after the merge.
        self._custom_headers = default_headers or {}
