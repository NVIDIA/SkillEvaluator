# SPDX-License-Identifier: Apache-2.0
"""Display wording for what a Tier 3 run measured: a skill, or a prepared runtime package (a bundle).

A skill run names its arms "with skill" and "without skill" and its headline measure "Skill Lift". A run
of a bundle measures the whole bundle against a baseline that has none of it, so the arms are named after the
bundle and the headline measure after what it compares, "Lift over baseline". The name "Bundle lift" is left
alone: it already means the full bundle against its member skills. Only display text goes through here. Arm identifiers (``with_skill``),
JSON keys, file names, metric names (``skill_execution``) and the member skills' own names are not display
wording and never change. Text that is correct for a bundle as it stands, such as "Skill Execution" (whether
a skill the bundle carries was used), is not in the table either.

The scope is a context variable the entry points of a bundle run enter around their rendering, so the label
helpers deep in the shared console and report code need no extra argument. Outside the scope every function
here returns its input unchanged, which keeps every skill run's output as it was.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from jinja2 import pass_context

_BUNDLE_RUN: ContextVar[bool] = ContextVar("bundle_run_wording", default=False)

# Evaluator-written arm, lift, and activation wording.
_BUNDLE_PHRASES = {
    "Skill Uplift": "Bundle Uplift",
    "SKILL LIFT": "LIFT OVER BASELINE",
    "Skill Lift": "Lift over baseline",
    "skill lift": "lift over baseline",
    "without the target skill": "without the target bundle",
    "without the skill": "without the bundle",
    "not scored with the skill": "not scored with the bundle",
    "Without skill": "Without bundle",
    "without skill": "without bundle",
    "With-Skill": "With-Bundle",
    "With Skill": "With Bundle",
    "With skill": "With bundle",
    "with skill": "with bundle",
    "No Skill": "No Bundle",
    "No skill": "No bundle",
    "no-skill": "no-bundle",
    "with-skill": "with-bundle",
    "skill score": "bundle score",
    "skill-assisted": "bundle-assisted",
    "INCONCLUSIVE: skill never activated": "Bundle activation unverified",
    "Inconclusive: skill never activated": "Bundle activation unverified",
    "inconclusive: skill never activated": "Bundle activation unverified",
    "Skill never activated": "Bundle activation unverified",
    "skill never activated": "Bundle activation unverified",
    "The skill was never activated": "Activation of the bundle could not be verified",
}
_BUNDLE_RESULT_KEYS = ("plugin_provenance", "plugin_inventory", "plugin_runtime_report")
_PATTERN = re.compile(
    r"(?<![\w/-])(?:"
    + "|".join(re.escape(phrase) for phrase in sorted(_BUNDLE_PHRASES, key=len, reverse=True))
    + r")(?![\w/-])"
)


@contextmanager
def bundle_run_wording(active: bool = True) -> Iterator[None]:
    """Name the arms and the lift after the bundle while rendering a bundle run's output."""
    token = _BUNDLE_RUN.set(active)
    try:
        yield
    finally:
        _BUNDLE_RUN.reset(token)


def is_bundle_result(result: object) -> bool:
    """Whether a live engine result carries the records that only a run of a prepared runtime package writes."""
    return isinstance(result, Mapping) and any(isinstance(result.get(key), Mapping) for key in _BUNDLE_RESULT_KEYS)


def subject_word() -> str:
    """The noun for what the run measured: ``skill``, or ``bundle`` for a bundle run."""
    return "bundle" if _BUNDLE_RUN.get() else "skill"


def reword(text: str) -> str:
    """Return generated display text with the arm and lift names a bundle run uses.

    Pass only text the evaluator itself wrote. Case names, agent output and evidence excerpts are data, and
    they keep the words they came with.
    """
    if not _BUNDLE_RUN.get():
        return text
    return _PATTERN.sub(lambda match: _BUNDLE_PHRASES[match.group(0)], text)


@pass_context
def reword_filter(_context: Any, text: object) -> str:
    """``reword`` as a Jinja filter.

    A context filter is never folded into the compiled template, so the wording follows each render's scope
    rather than the scope that happened to be active when the shared template was first compiled.
    """
    return reword(str(text))


def for_bundle_runs(render: Callable[..., Any]) -> Callable[..., Any]:
    """Render a run's documents in the bundle wording when the run is of a prepared runtime package.

    ``render`` takes the skill path and the run directory, and may take the live result as ``engine_result``. The
    live result says what the run was while it is still in memory, and a saved run directory says it through the
    runtime snapshot it keeps.
    """

    @functools.wraps(render)
    def scoped(skill_path: Path, run_dir: Path, **kwargs: Any) -> Any:
        from skillevaluator.reporting.plugin_runtime_io import RUNTIME_REPORT_FILENAME, load_plugin_runtime_report

        root = Path(run_dir).expanduser().resolve()
        bundle = is_bundle_result(kwargs.get("engine_result"))
        if not bundle:
            try:
                (root / RUNTIME_REPORT_FILENAME).lstat()
                load_plugin_runtime_report(root, expected_run_id=root.name)
            except (OSError, ValueError):
                pass
            else:
                bundle = True
        with bundle_run_wording(bundle):
            return render(skill_path, root, **kwargs)

    return scoped
