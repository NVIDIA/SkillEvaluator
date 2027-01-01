# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize an import failure caused by a missing ``tier3`` extra."""

from __future__ import annotations

# Top-level import names of the packages that only the ``tier3`` extra installs
# (``[project.optional-dependencies]`` in pyproject.toml).
TIER3_EXTRA_MODULES = frozenset(
    {"anthropic", "boto3", "dotenv", "harbor", "jwt", "litellm", "mcp", "oauthlib", "openai"}
)


def is_missing_tier3_extra(exc: ImportError) -> bool:
    """Return whether ``exc`` names a package that the ``tier3`` extra provides."""
    # A missing symbol or submodule in an installed dependency means a broken or
    # incompatible installation; preserve its real cause instead of claiming the extra is absent.
    return isinstance(exc, ModuleNotFoundError) and exc.name in TIER3_EXTRA_MODULES


def harbor_available() -> bool:
    """Only treat a missing top-level package as an absent Harbor runtime."""
    try:
        import harbor  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "harbor":
            raise
        return False
    return True


def require_harbor() -> None:
    """Stop live commands before provider selection or output creation."""
    if not harbor_available():
        import click

        from skillevaluator.doctor import TIER3_EXTRA_MISSING

        raise click.ClickException(TIER3_EXTRA_MISSING)
