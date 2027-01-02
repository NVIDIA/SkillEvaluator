# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize an import failure caused by a missing ``tier3`` extra."""

from __future__ import annotations

from typing import NamedTuple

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


class HarborProblem(NamedTuple):
    reason_code: str
    message: str


def harbor_problem() -> HarborProblem | None:
    """Distinguish a missing extra from a broken installation."""
    try:
        import harbor  # noqa: F401
    except Exception as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == "harbor":
            from skillevaluator.doctor import TIER3_EXTRA_MISSING

            return HarborProblem("tier3_extra_missing", TIER3_EXTRA_MISSING)
        detail = str(exc) or type(exc).__name__
        return HarborProblem("harbor_import_error", f"Harbor could not be imported: {detail}")
    return None


def require_harbor() -> None:
    """Stop live commands before provider selection or output creation."""
    if problem := harbor_problem():
        import click

        raise click.ClickException(problem.message)
