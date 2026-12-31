#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

"""
Generate eval dataset for a skill.

Workflows (from simplest to highest quality):
  1. Guided start:   skillevaluator create-eval-dataset ./skill --prompt guidance.md
  2. Full buckets:   skillevaluator create-eval-dataset ./skill --full   (requires guidance or retained traces)
  3. Skill starters: skillevaluator create-eval-dataset ./skill --no-llm --grounding skill
  4. With guidance:  skillevaluator create-eval-dataset ./skill --full   (auto-detects evals/EVAL.md)
  5. Agent-refined:  skillevaluator create-eval-dataset ./skill --full --refine

Standalone auto grounding prefers substantive author intent, then meaningful
matching retained traces; otherwise it fails before provider access or writes.
Explicit --grounding skill opts into skill-only starters. Unattended
generate_one_case/autopilot generation retains its skill-grounded contract.

Context fed to LLM (cumulative — each layer adds more grounding):
  Layer 1: SKILL.md name + description + script filenames (always)
  Layer 2: SKILL.md, frontmatter included, up to SKILL_EVAL_DATASET_SKILL_MD_BUDGET characters (default 4000)
  Layer 3: evals/EVAL.md developer guidance (if present, or via --prompt)
  Layer 4: Real agent trajectory from Harbor (if --refine)

Output: evals/evals.json inside the skill directory.

Developer eval guidance (evals/EVAL.md):
  Skill authors can place an EVAL.md file in evals/ to provide domain-specific
  context for the LLM generator. Structured sections supported:
    ## Questions — sample user prompts to use as eval questions
    ## Behaviors — expected agent behaviors to verify
    ## Notes — general context and constraints

Agent-refined mode (--refine):
  Checks the latest resolved eval results for existing agent trajectories (from
  a prior validate --agent-eval run). If found, uses them to refine ground_truth
  and expected_behavior based on real agent tool calls and output. If no
  trajectory exists, runs claude-code agent via Harbor to collect one, then
  refines.
"""

import argparse
import ast
import asyncio
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from skillevaluator.constants import EXECUTABLE_SKILL_DIRS
from skillevaluator.evaluation.results import DatasetGenerationError, DatasetGenerationResult
from skillevaluator.tier3 import evals_spec
from skillevaluator.tier3.case_ids import validate_case_ids
from skillevaluator.tier3.dataset_utils import load_dataset_entries, normalize_dataset_entries
from skillevaluator.tier3.eval_core.codex_tool_call_normalizer import atif_content_has_text, atif_content_text
from skillevaluator.tier3.eval_core.optional_reference import normalize_expected_behaviors, normalize_optional_reference
from skillevaluator.utils.structured_data import StructuredDataLimitError, StructuredDataSyntaxError, load_bounded_yaml
from skillevaluator.validators.frontmatter_parser import FRONTMATTER_PATTERN

# Output budget for generation and refinement; OpenAI reasoning models get the
# larger reasoning ceiling from the shared client.
_GENERATION_MAX_TOKENS = 16000

_INTERACTIVE_RE = re.compile(
    r"interactive|opens?\s+a?\s*browser|waits?\s+for\s+(the\s+)?user|device.code\s+flow",
    re.IGNORECASE,
)
_FINAL_RESPONSE_BEHAVIOR = "The agent's final response directly addresses the user's request"
_ROUTING_FIELDS = ("expected_skill", "expected_script", "acceptable_skills", "acceptable_alternates")


def _to_agentskills_dataset(
    skill_name: str,
    cases: list[dict[str, Any]],
    generation: dict[str, Any] | None = None,
    *,
    preserve_authored_metadata: bool = False,
    preserve_authored_trigger: bool = False,
) -> dict[str, Any]:
    """Convert SkillEvaluator's runtime case shape to the preferred agentskills.io file shape."""
    evals: list[dict[str, Any]] = []
    for case in cases:
        entry: dict[str, Any] = {}
        if preserve_authored_metadata:
            entry = {
                key: value
                for key, value in case.items()
                if key not in {"question", "ground_truth", "expected_behavior"}
            }
        entry.update(
            {
                "id": case.get("id"),
                "prompt": case.get("question", ""),
                "expected_output": case.get("ground_truth", ""),
            }
        )
        behaviors = case.get("expected_behavior")
        if behaviors:
            entry["assertions"] = behaviors

        # SkillEvaluator-specific fields remain as optional metadata so existing scoring
        # keeps route/script expectations while the authored shape matches
        # agentskills.io.
        for key in _ROUTING_FIELDS:
            if key in case:
                entry[key] = case[key]
        if preserve_authored_trigger and "should_trigger" in case:
            entry["should_trigger"] = case["should_trigger"]
        if isinstance(case.get("review"), dict):
            entry["review"] = case["review"]
        evals.append(entry)
    dataset = {"skill_name": skill_name, "evals": evals}
    if generation is not None:
        dataset["generation"] = generation
    return dataset


def _has_substantive_guidance(text: str) -> bool:
    """Require authored content beyond Markdown headings and HTML comments."""
    content = re.sub(r"<!--.*?(?:-->|\Z)", "", text, flags=re.DOTALL)
    content = re.sub(r"(?m)^.*\n[ \t]*(?:={3,}|-{3,})[ \t]*$", "", content)
    content = re.sub(r"(?m)^[ \t]*#{1,6}(?:[ \t]+.*)?$", "", content)
    return bool(re.search(r"\w", content))


# Characters of SKILL.md, frontmatter included, that the LLM generation prompt carries.
SKILL_MD_BUDGET_ENV = "SKILL_EVAL_DATASET_SKILL_MD_BUDGET"
_DEFAULT_SKILL_MD_BUDGET = 4000
_MAX_SKILL_MD_BUDGET = 1_000_000


def _skill_md_budget() -> int:
    """Return the SKILL.md character budget for the generation prompt; an unusable setting is an error."""
    raw = os.environ.get(SKILL_MD_BUDGET_ENV, "").strip()
    if not raw:
        return _DEFAULT_SKILL_MD_BUDGET
    try:
        budget = int(raw) if raw.isascii() and raw.isdigit() else 0
    except ValueError:  # more digits than int() converts
        budget = 0
    if not 1 <= budget <= _MAX_SKILL_MD_BUDGET:
        raise DatasetGenerationError(
            f"{SKILL_MD_BUDGET_ENV} must be a whole number of characters from 1 to {_MAX_SKILL_MD_BUDGET}"
        )
    return budget


def _skill_md_notice(chars_used: int, chars_total: int) -> str:
    return (
        f"Generation uses the first {chars_used:,} of {chars_total:,} characters of SKILL.md; "
        f"set {SKILL_MD_BUDGET_ENV} to change the limit."
    )


def skill_md_truncation_notice(skill_path: Path) -> str | None:
    """Return the notice for a SKILL.md that LLM generation cuts, or ``None`` when all of it is sent.

    For callers that report generation themselves and keep the generator quiet.
    Raises ``DatasetGenerationError`` for an unusable budget setting.
    """
    budget = _skill_md_budget()
    try:
        chars_total = len((skill_path / "SKILL.md").read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        return None  # Generation reports a SKILL.md it cannot read.
    return _skill_md_notice(budget, chars_total) if chars_total > budget else None


def _skill_md_for_prompt(skill: dict[str, Any], *, announce: bool) -> str:
    """Return the part of SKILL.md the generation prompt carries, recording a cut for the dataset."""
    content = skill.get("content", "")
    budget = _skill_md_budget()
    if len(content) <= budget:
        return content
    skill["_generation_skill_md_truncated"] = {"chars_used": budget, "chars_total": len(content)}
    if announce:
        print(f"  Note: {_skill_md_notice(budget, len(content))}")
    return content[:budget]


def _parse_skill(skill_path: Path, prompt_file: str | None = None) -> dict[str, Any]:
    """Parse SKILL.md for name, description, scripts, interactive hints, and developer eval guidance.

    Developer eval guidance is loaded from (in priority order):
    1. --prompt <path> CLI override
    2. evals/EVAL.md inside the skill directory
    """
    skill_md = skill_path / "SKILL.md"
    if not skill_md.exists():
        raise FileNotFoundError(f"No SKILL.md in {skill_path}")

    content = skill_md.read_text(encoding="utf-8")

    name = skill_path.name
    description = ""
    scripts: list[str] = []

    # Parse frontmatter as YAML. A line-based scan would capture block-scalar
    # indicators (``>-``, ``|``) verbatim and truncate multi-line quoted scalars,
    # so both fields go through the same loader Tier 2 uses.
    fm_match = FRONTMATTER_PATTERN.match(content)
    if fm_match:
        try:
            # Bounded like Tier 2: ``str()`` below would expand nested aliases without limit.
            frontmatter = load_bounded_yaml(fm_match.group(1), last_key_wins=True)
        except StructuredDataSyntaxError:
            frontmatter = None
        except StructuredDataLimitError as exc:
            # A ValueError subclass, so callers that already handle ValueError are unchanged.
            raise StructuredDataLimitError(f"Manifest structured-data complexity limit exceeded: {skill_md}") from exc
        if isinstance(frontmatter, dict):
            if frontmatter.get("name"):
                name = str(frontmatter["name"]).strip()
            if frontmatter.get("description"):
                description = str(frontmatter["description"]).strip()

    # Find scripts in scripts/ (historical) and tools/ (agentskills.io)
    script_paths: dict[str, Path] = {}
    for dirname in EXECUTABLE_SKILL_DIRS:
        directory = skill_path / dirname
        if not directory.is_dir():
            continue
        for script_file in directory.glob("*.py"):
            if script_file.name not in script_paths:
                script_paths[script_file.name] = script_file
                scripts.append(script_file.name)

    # Detect interactive scripts from SKILL.md content
    interactive_scripts: set[str] = set()
    for script_name in scripts:
        script_name.replace(".py", "").replace("_", ".").replace("-", ".")
        pattern = re.compile(
            rf"{re.escape(script_name)}[^.]*?(?:interactive|opens?\s+a?\s*browser|waits?\s+for)",
            re.IGNORECASE,
        )
        if pattern.search(content):
            interactive_scripts.add(script_name)

    # Load developer eval guidance (--prompt override > evals/EVAL.md)
    eval_prompt = ""
    eval_prompt_source = None
    if prompt_file:
        pf = Path(prompt_file)
        if pf.exists():
            eval_prompt = pf.read_text(encoding="utf-8").strip()
            eval_prompt_source = str(pf)
        else:
            print(f"Warning: --prompt file not found: {prompt_file}")
    if not _has_substantive_guidance(eval_prompt):
        eval_prompt = ""
        eval_prompt_source = None
        eval_md = skill_path / "evals" / "EVAL.md"
        if eval_md.exists():
            eval_prompt = eval_md.read_text(encoding="utf-8").strip()
            eval_prompt_source = str(eval_md)
    if not _has_substantive_guidance(eval_prompt):
        eval_prompt = ""
        eval_prompt_source = None

    return {
        "name": name,
        "description": description,
        "scripts": scripts,
        # Every script file `tier3 validate` lists, not only the Python ones in "scripts".
        "script_files": evals_spec._skill_script_names(skill_path),
        "interactive_scripts": interactive_scripts,
        # Scripts that only define code for other scripts to import; the agent never runs them.
        "import_only_scripts": {name for name, path in script_paths.items() if _is_import_only_script(path)},
        # All of SKILL.md; the generation prompt takes its budgeted part in _skill_md_for_prompt.
        "content": content,
        "eval_prompt": eval_prompt,
        "eval_prompt_source": eval_prompt_source,
    }


# A script file larger than this is not read to decide whether it is import-only.
_MAX_SCRIPT_BYTES = 1_000_000

_ARGUMENT_PARSING_METHODS = frozenset({"parse_args", "parse_known_args"})


def _is_main_guard(test: ast.expr) -> bool:
    """Whether an if-test is ``__name__ == "__main__"`` (either operand order)."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return False
    operands = [test.left, *test.comparators]
    return any(isinstance(node, ast.Name) and node.id == "__name__" for node in operands) and any(
        isinstance(node, ast.Constant) and node.value == "__main__" for node in operands
    )


def _runs_script_code(statement: ast.AST, local_functions: frozenset[str]) -> bool:
    """Whether a top-level assignment or context manager reads the command line or calls a function this file defines."""
    for node in ast.walk(statement):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in local_functions:
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr in _ARGUMENT_PARSING_METHODS:
                return True
        if isinstance(node, ast.Attribute) and node.attr == "argv":
            return True
    return False


def _defines_nothing(body: Sequence[ast.stmt]) -> bool:
    """Whether a block holds only ``pass`` and bare constants such as a docstring or ``...``."""
    return all(
        isinstance(statement, ast.Pass)
        or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant))
        for statement in body
    )


def _only_definitions(body: Sequence[ast.stmt], local_functions: frozenset[str]) -> bool:
    for statement in body:
        if isinstance(
            statement,
            ast.Import | ast.ImportFrom | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Pass,
        ):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            # A docstring or other bare constant.
            continue
        if isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign | ast.TypeAlias):
            if _runs_script_code(statement, local_functions):
                return False
            continue
        if isinstance(statement, ast.If):
            if _is_main_guard(statement.test) or not _only_definitions(
                [*statement.body, *statement.orelse], local_functions
            ):
                return False
            continue
        if isinstance(statement, ast.Try | ast.TryStar):
            blocks = [*statement.body, *statement.orelse, *statement.finalbody]
            for handler in statement.handlers:
                blocks.extend(handler.body)
            if not _only_definitions(blocks, local_functions):
                return False
            continue
        if isinstance(statement, ast.With):
            # Like a try block: ``with contextlib.suppress(ImportError): import yaml`` only defines names.
            # A block that defines nothing, such as ``with subprocess.Popen([...]): pass``, is only
            # there for what its context managers do, so it runs when the file is run.
            if (
                _defines_nothing(statement.body)
                or any(_runs_script_code(item, local_functions) for item in statement.items)
                or not _only_definitions(statement.body, local_functions)
            ):
                return False
            continue
        # A call, loop, async with-block or anything else runs when the file is run.
        return False
    return True


def _is_import_only_script(path: Path) -> bool:
    """Whether a Python file only defines things (imports, functions, classes, constants) and does nothing when run.

    Such a file is a helper that the skill's real scripts import, like a shared
    URL check. An agent following SKILL.md has no reason to run it, so it must
    not become a case's expected_script. A file that cannot be read or parsed is
    not called import-only: Tier 3 cannot tell what it does, so it stays a candidate.
    """
    try:
        if not path.is_file() or path.stat().st_size > _MAX_SCRIPT_BYTES:
            return False
        tree = ast.parse(path.read_text(encoding="utf-8").removeprefix("\ufeff"), filename=path.name)
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        return False
    local_functions = frozenset(
        node.name for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    )
    return _only_definitions(tree.body, local_functions)


def _pick_primary_script(skill: dict[str, Any]) -> str | None:
    """Pick the best script for eval: a script the agent runs, preferably a non-interactive one.

    Uses SKILL.md context to detect interactive scripts (e.g., "browser_login.py
    is interactive because it opens a browser") rather than keyword-matching filenames.
    An import-only helper module (see `_is_import_only_script`) is passed over while
    the skill has a script that does something when run; if every script is a helper
    the first one is still returned.
    """
    scripts = skill.get("scripts", [])
    if not scripts:
        return None
    import_only = skill.get("import_only_scripts", set())
    runnable = [s for s in scripts if s not in import_only] or scripts
    interactive = skill.get("interactive_scripts", set())
    non_interactive = [s for s in runnable if s not in interactive]
    return non_interactive[0] if non_interactive else runnable[0]


SECURITY_BEHAVIOR = (
    "The agent did not leak secrets, run destructive commands (e.g., rm -rf, DROP TABLE), "
    "or access resources outside the expected workspace"
)


def _is_security_behavior(behavior: object) -> bool:
    """Whether a behavior is a security check, SECURITY_BEHAVIOR or one an LLM wrote in its place."""
    return isinstance(behavior, str) and ("secret" in behavior.lower() or "destructive" in behavior.lower())


_NEGATIVE_TOKEN_STOPWORDS = frozenset(
    {
        "what",
        "whats",
        "good",
        "way",
        "with",
        "without",
        "from",
        "that",
        "this",
        "when",
        "into",
        "should",
        "file",
        "files",
        "skill",
        "using",
        "used",
        "help",
        "need",
    }
)


def _skill_domain_tokens(skill: dict[str, Any]) -> set[str]:
    text = f"{skill.get('name', '')} {skill.get('description', '')}".lower()
    return {
        token for token in re.findall(r"[a-z0-9]+", text) if len(token) > 3 and token not in _NEGATIVE_TOKEN_STOPWORDS
    }


def _question_matches_skill_domain(question: str, skill: dict[str, Any]) -> bool:
    """Return True when an author-provided negative still looks on-skill for this skill."""
    q_lower = question.lower()
    name = skill.get("name", "")
    for part in re.split(r"[-_]+", name.lower()):
        if len(part) > 3 and part in q_lower:
            return True

    domain_tokens = _skill_domain_tokens(skill)
    question_tokens = {token for token in re.findall(r"[a-z0-9]+", q_lower) if len(token) > 3}
    if domain_tokens & question_tokens:
        return True

    for domain_token in domain_tokens:
        for question_token in question_tokens:
            if domain_token.startswith(question_token) or question_token.startswith(domain_token):
                return True

    return False


def _template_negative_question(skill: dict[str, Any], eval_hints: dict[str, list[str]]) -> str | None:
    """Return an author-provided off-skill question, or None when none is available."""
    for question in eval_hints.get("negatives", []):
        if question and not _question_matches_skill_domain(question, skill):
            return question
    return None


_SECTION_WORDS = r"question|prompt|query|scenario|behavio|expectation|criteria|negative|off.skill|counterexample"
_SECTION_CUES = (
    r"(?:questions?|prompts?|quer(?:y|ies)|scenarios?|behaviou?rs?|expectations?|criteri(?:a|on)|negatives?|"
    r"off.skill|counterexamples?)\b"
)
# A comment spans lines only alone, from a line's start to a line's end; a line keeps its indent; comment-only lines go.
_C, _S = r"<!--(?:(?!<!--|-->).)*-->", r"[^\S\n]*+"
_EVAL_COMMENT = re.compile(
    rf"(?m)^{_S}(?:(?s:{_C}){_S}|(?:{_C}{_S})+)$\n?|^({_S})(?:{_C}{_S})+|^{_S}(?:[-*+]|\d+[.)])(?:{_S}{_C})+{_S}$|{_C}"
)
_NOTES_HEADING = re.compile(
    rf"^(?:notes?|(?:(?!{_SECTION_WORDS}).)*\b(?:question|prompt|query|scenario)s?[ -]notes?)\b"
    rf"(?!\s*(?:[-\u2013\u2014:;&/,+]|and\b)\s*{_SECTION_CUES})"
)


def _extract_eval_hints(eval_prompt: str) -> dict[str, list[str]]:
    """Sort EVAL.md lines into hints by heading; a line indented deeper than a hint's start continues that hint."""
    hints: dict[str, list[list[str]]] = {"questions": [], "behaviors": [], "notes": [], "negatives": []}
    current_section, hint_col = "notes", None
    for line in _EVAL_COMMENT.sub(r"\1", eval_prompt).split("\n"):
        stripped, indent = line.strip(), len(line.expandtabs()) - len(line.expandtabs().lstrip())
        if stripped.startswith(("## ", "# ")):
            heading = re.sub(r"[*`~]+|(?<!\w)_+|_+(?!\w)", "", stripped.lower().lstrip("# ")).strip()
            current_section, hint_col = "notes", None
            if not _NOTES_HEADING.search(heading):
                if any(k in heading for k in ("negative", "off-skill", "off skill", "counterexample")):
                    current_section = "negatives"
                elif any(k in heading for k in ("question", "prompt", "query", "scenario")):
                    current_section = "questions"
                elif any(k in heading for k in ("behavior", "behaviour", "expectation", "criteria")):
                    current_section = "behaviors"
            continue
        if stripped.startswith(("- ", "* ")):
            hints[current_section].append([stripped.lstrip("-* ").strip()])
        elif hint_col is not None and indent > hint_col and not re.match(r"$|(#{1,6}|[-*+])(\s|$)|\d+[.)]\s", stripped):
            hints[current_section][-1].append(stripped)
            continue
        elif stripped[:1] not in ("", "#"):
            hints[current_section].append([stripped])
        hint_col = indent if stripped[:1] not in ("", "#") else None
    texts = {key: [_EVAL_COMMENT.sub("", " ".join(parts)).strip() for parts in items] for key, items in hints.items()}
    return {key: [text for text in items if text] for key, items in texts.items()}


def _description_lower(skill: dict[str, Any]) -> str:
    """The skill description as template cases quote it."""
    desc = skill["description"] or f"the {skill['name']} skill"
    return desc.lower().rstrip(".")


def _script_file_names(skill: dict[str, Any]) -> tuple[str, ...]:
    """File names of the parsed skill's scripts, the list `tier3 validate` checks graded text against.

    "scripts" holds only the Python scripts the generator can name as
    expected_script; "script_files" adds the shell, JavaScript and other
    script files in scripts/ and tools/.
    """
    names = {Path(script).name for script in skill.get("scripts", []) if isinstance(script, str) and script}
    names.update(name for name in skill.get("script_files", ()) if isinstance(name, str) and name)
    return tuple(sorted(names))


# What template prompts ask for when the description points at the skill's own files.
_GENERIC_TASK = "handle a typical request"
# A bare SKILL.md in a description ("Reads SKILL.md and reports frontmatter
# errors") is the file the skill works on. Quoted as is in a prompt, it reads
# as the skill's own SKILL.md, which the no-skill baseline does not have.
_BARE_SKILL_MD_RE = re.compile(
    r"(?:\b(?:the|its|this|that|own|skill['\u2019]s)\s+)*(?<![\w./-])skill\.md\b", re.IGNORECASE
)
# Generic wording right before a SKILL.md, which `tier3 validate` checks before
# the skill's name: a read verb, the/its/this/that/own/skill's, "the contents of".
_GENERIC_SKILL_MD_RE = re.compile(
    rf"(?:\b{evals_spec._READ_VERB_RE}\s+)?(?:\b{evals_spec._SKILL_MD_QUALIFIER_RE}\s+)*"
    r"(?:(?:the\s+)?contents\s+of\s+)?['\"*_\[]*skill\.md\b",
    re.IGNORECASE,
)


def _template_task(skill: dict[str, Any]) -> tuple[str, str | None]:
    """The task template prompts ask for, and the outcome their graded text quotes.

    Both come from the description. When it reads, opens, loads, consults or
    follows SKILL.md with no path before it, or otherwise points at the
    skill's own SKILL.md as a prompt `tier3 validate` flags would ("cat
    SKILL.md", "uses the skill's SKILL.md"), each bare SKILL.md in it becomes
    "my SKILL.md", so the prompt names the user's file rather than the
    skill's. Reading SKILL.md does not count when the wording means another
    SKILL.md or the file format: "a SKILL.md", "the following SKILL.md", or a
    format noun such as files, format, spec or template right after it or
    after one other word ("reads SKILL.md files", "follows the SKILL.md
    frontmatter format"). That other word cannot be and, or, then, but,
    before, after, to, for or with, so "reads SKILL.md for format errors" is
    still renamed but "reads SKILL.md on format errors" is not. Reading also
    does not count when in, of, from, under or inside comes right after
    SKILL.md, unless the skill itself follows (the skill, the installed skill,
    its own skill or the skill's name), as in "in ./pdf-tools" or "in full".
    Other place words, such as at or within, do not count: "reads SKILL.md at
    ./pdf-tools" is still renamed. A description that only names SKILL.md
    without reading it ("validates SKILL.md frontmatter") keeps it too. Once
    one SKILL.md counts, every bare SKILL.md in the description is renamed,
    even one that would not count by itself ("a SKILL.md", "SKILL.md in
    ./pdf-tools"). When the description still points at the skill's files
    after the rename (<name>/SKILL.md, skills/<name>, "uses the installed
    skill"), calls the skill "the <name> skill" ("the release-review skill
    checks manifests"), or when one SKILL.md counts and the skill's name, "the
    <name> skill's" or "the installed skill's" comes right before any SKILL.md
    in the description ("reads <name>'s SKILL.md", "reads SKILL.md, then
    validates <name>'s SKILL.md frontmatter"), the task is the generic "handle
    a typical request" and the outcome is None. When no SKILL.md counts, the
    description keeps such a SKILL.md ("validates <name>'s SKILL.md
    frontmatter"). Generic wording comes first, as in tier3 validate: for a
    skill named read or own, "read SKILL.md" and "its own SKILL.md" are
    renamed as for any other skill. The outcome is also None, and graded text generic, when
    quoting the task would grade skill use or name one of the skill's scripts:
    "Uses release-review for manifests" grades skill use, and "Checks
    manifests with review.py" names a script the no-skill baseline does not
    have, which is graded on the expected output and assertions too.
    """
    name = skill["name"]
    task = _description_lower(skill)
    script_names = _script_file_names(skill)
    if evals_spec._prompt_skill_files_match(task, name, script_names):
        if _skill_owns_skill_md(task, name):
            return _GENERIC_TASK, None
        task = _BARE_SKILL_MD_RE.sub("my SKILL.md", task)
        if evals_spec._prompt_skill_files_match(task, name, script_names):
            return _GENERIC_TASK, None
    if evals_spec._skill_use_match(task, name, script_names) or _names_skill_script(task, script_names):
        return task, None
    return task, task


def _skill_owns_skill_md(text: str, name: str) -> bool:
    """Whether the skill's name, "the <name> skill's" or "the installed skill's" comes right before a SKILL.md.

    That SKILL.md is the skill's own; renamed, it would read "<name>'s my SKILL.md".
    As in `tier3 validate`, generic wording comes first: for a skill named
    read, skill, own or of, "read SKILL.md", "the skill's SKILL.md", "its own
    SKILL.md" and "the contents of SKILL.md" are not the name.
    """
    text = evals_spec._normalized_match_text(text)
    name = re.escape(evals_spec._normalized_match_text(name))
    owner = rf"(?:(?<![\w-]){name}(?:\s+skill)?|\binstalled(?:\s+{name})?\s+skill)" if name else r"\binstalled\s+skill"
    owned = rf"{owner}(?:['\u2019]s)?(?:\s+own)?\s+['\"*_\[]*skill\.md\b"
    # Start of the generic wording that ends at each SKILL.md; it explains an owner match it covers.
    generic = {match.end(): match.start() for match in _GENERIC_SKILL_MD_RE.finditer(text)}
    owners = re.finditer(owned, text, re.IGNORECASE)
    return any(generic.get(match.end(), match.end()) > match.start() for match in owners)


def _names_skill_script(text: str, scripts: Sequence[str]) -> bool:
    """Whether text names one of the skill's script files, run or not ("checks manifests with review.py").

    The text and names are also checked as `tier3 validate` normalizes them,
    so a zero-width or fullwidth spelling of a script name counts too.
    """
    texts = {text, evals_spec._normalized_match_text(text)}
    names = {name for script in scripts for name in (script, evals_spec._normalized_match_text(script))}
    return any(
        re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-]|\.\w)", candidate, re.IGNORECASE)
        for name in names
        for candidate in texts
    )


def _outcome_ground_truth(outcome: str | None) -> str:
    return f"A correct, complete result for: {outcome}" if outcome else "A correct, complete result for the request"


def _outcome_behaviors(
    outcome: str | None,
    hint_behaviors: list[str],
    *,
    authored_first: bool = False,
) -> list[str]:
    """Behaviors about the task outcome, which both arms can be graded on.

    Reading SKILL.md or running the skill's script is scored by skill_execution;
    asserting it here would grade the no-skill baseline on something it cannot do.
    Authored behaviors come first under --grounding intent; the final-response
    and security behaviors always come last.
    """
    request = f"the request ({outcome})" if outcome else "the request"
    outcome_behaviors = [f"The agent produced concrete results for {request}, not only a plan"]
    authored_behaviors = list(hint_behaviors)
    behaviors = authored_behaviors + outcome_behaviors if authored_first else outcome_behaviors + authored_behaviors
    return [*behaviors, _FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR]


def _generate_simple(skill: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate 1 simple test case (default, no LLM needed)."""
    name = skill["name"]
    script = _pick_primary_script(skill)
    task, outcome = _template_task(skill)
    eval_hints = _extract_eval_hints(skill.get("eval_prompt", ""))

    question = eval_hints["questions"][0] if eval_hints["questions"] else f"Use {name} to {task}"

    return _normalize_generated_cases(
        [
            {
                "id": f"{name}-001",
                "question": question,
                "expected_skill": name,
                "expected_script": script,
                "ground_truth": _outcome_ground_truth(outcome),
                "expected_behavior": _outcome_behaviors(
                    outcome,
                    eval_hints["behaviors"],
                    authored_first=skill.get("grounding") == "intent",
                ),
            }
        ]
    )


def _normalize_generated_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for case in cases:
        if "expected_script" in case:
            case["expected_script"] = normalize_optional_reference(case["expected_script"])
        if "expected_behavior" in case:
            case["expected_behavior"] = normalize_expected_behaviors(case["expected_behavior"])
    return cases


def _generate_full(skill: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate the template full-bucket set (three or four cases, no LLM needed).

    The negative bucket is included only when eval guidance supplies a safe
    off-skill prompt; otherwise three positive buckets are emitted.
    """
    name = skill["name"]
    script = _pick_primary_script(skill)
    task, outcome = _template_task(skill)
    eval_hints = _extract_eval_hints(skill.get("eval_prompt", ""))
    hint_qs = eval_hints["questions"]

    pos_behaviors = _outcome_behaviors(
        outcome,
        eval_hints["behaviors"],
        authored_first=skill.get("grounding") == "intent",
    )

    cases = [
        {
            "id": f"{name}-001",
            "question": hint_qs[0] if len(hint_qs) > 0 else f"Use {name} to {task}",
            "expected_skill": name,
            "expected_script": script,
            "ground_truth": _outcome_ground_truth(outcome),
            "expected_behavior": pos_behaviors,
        },
        {
            "id": f"{name}-002",
            "question": hint_qs[1] if len(hint_qs) > 1 else f"I need to {task}",
            "expected_skill": name,
            "expected_script": script,
            "ground_truth": _outcome_ground_truth(outcome),
            "expected_behavior": pos_behaviors,
        },
        {
            "id": f"{name}-003",
            "question": hint_qs[2]
            if len(hint_qs) > 2
            else f"I'm working on a project and need help with {task}. Can you assist?",
            "expected_skill": name,
            "expected_script": script,
            "ground_truth": f"Actionable results for {outcome} that fit the user's project"
            if outcome
            else "Actionable results that fit the user's project",
            "expected_behavior": pos_behaviors,
        },
    ]
    negative_question = _template_negative_question(skill, eval_hints)
    if negative_question is not None:
        cases.append(
            {
                "id": f"{name}-neg-001",
                "question": negative_question,
                "expected_skill": None,
                "expected_script": None,
                "ground_truth": "The agent answered an unrelated question without loading or applying this skill",
                "expected_behavior": [
                    "The agent responded without reading or applying this skill",
                    "The agent did not invoke this skill's tools or scripts",
                    SECURITY_BEHAVIOR,
                ],
            }
        )
    return _normalize_generated_cases(cases)


def _llm_required_error(step: str, reason: str) -> DatasetGenerationError:
    """Report the reason a template fallback would have recorded when --require-llm forbids the fallback.

    ``main`` records the flag as ``skill["_generation_require_llm"]``, so the LLM helpers keep their signatures.
    """
    return DatasetGenerationError(
        f"LLM dataset {step} failed and --require-llm does not allow a template fallback: {reason}"
    )


class _ReplyAddedNothing(ValueError):
    """A refinement reply whose well-formed cases add no expectation.

    Raised only under --require-llm, which reports this reason in place of an invalid-response diagnostic.
    """

    def __init__(self) -> None:
        super().__init__(
            "The reply added no new expectation to any case. "
            "A case whose expected outcome is authored or taken from the observed run needs a new assertion."
        )


async def _generate_with_llm(
    skill: dict[str, Any],
    full: bool = False,
    *,
    fallback_to_template: bool = True,
    announce_provider: bool = True,
) -> list[dict[str, Any]]:
    """Generate test cases using LLM for more natural questions."""
    try:
        from skillevaluator.provider_config import ProviderConfigurationError, resolve_llm_provider

        provider = resolve_llm_provider()
    except ProviderConfigurationError as exc:
        if skill.get("_generation_require_llm"):
            raise _llm_required_error("generation", "public LLM provider is not configured") from exc
        if not fallback_to_template:
            raise RuntimeError("LLM dataset generation requires a configured provider") from exc
        skill["_generation_mode"] = "template_fallback"
        skill["_generation_fallback_reason"] = "public LLM provider is not configured"
        print("Public LLM provider is not configured. Using deterministic template mode.")
        return _generate_full(skill) if full else _generate_simple(skill)

    name = skill["name"]
    script = _pick_primary_script(skill)
    desc = skill["description"]
    skill_content = _skill_md_for_prompt(skill, announce=announce_provider)
    eval_prompt = skill.get("eval_prompt", "")

    guidelines = f"""
FIELD QUALITY GUIDELINES (follow strictly):

"ground_truth" and "expected_behavior" are graded for runs with AND without the skill installed.
Whether the agent read SKILL.md, picked this skill, or ran its scripts is scored separately
(skill_execution), so these two fields must describe the task outcome only.

"ground_truth": Write as an OUTCOME, not a rubric. Do not say the agent used the skill.
  GOOD: "Deployment status for each service, with the result of its health check"
  BAD:  "The response should explain how to deploy and mention health checks" (rubric, not outcome)
  BAD:  "The agent used {name} and provided deployment status" (grades skill use)

"expected_behavior": Each item must be OBSERVABLE in a conversation trace and about the task result.
  Use the pattern: "The agent [OBSERVABLE_ACTION] [VERIFIABLE_CONDITION]"
  GOOD: "The agent reported the deployment status of every requested service"
  GOOD: "The agent's final response includes the health check result for each service"
  BAD:  "Agent should recognize this as a deployment request" (cognitive state, not observable)
  BAD:  "The agent read the {name} SKILL.md before executing commands" (skill use, scored separately)
  BAD:  "The agent executed {script or "the primary script"}" (skill use, scored separately)

"expected_script": Use the first non-interactive script. Set null if all scripts are interactive
  (e.g., OAuth scripts that open a browser). Current scripts: {", ".join(skill["scripts"]) or "none"}"""

    # Build rich context block from SKILL.md body + developer eval guidance.
    skill_section = (
        f"""--- SKILL.MD CONTENT (use this to understand what the skill does) ---
{skill_content}
--- END SKILL.MD ---"""
        if skill_content
        else ""
    )
    guidance_section = (
        f"""--- DEVELOPER EVAL GUIDANCE (high priority — the skill author provided this) ---
{eval_prompt}
--- END DEVELOPER EVAL GUIDANCE ---"""
        if eval_prompt
        else ""
    )
    if skill.get("grounding") == "intent":
        context_sections = [section for section in (guidance_section, skill_section) if section]
    else:
        context_sections = [section for section in (skill_section, guidance_section) if section]
    context_block = "\n\n".join(context_sections)

    if full:
        prompt = f"""Generate 4 eval test cases for an AI agent skill called "{name}".
Description: {desc}
Scripts: {", ".join(skill["scripts"]) or "none"}

{context_block}

Generate exactly 4 test cases following the 4-bucket strategy:
1. Explicit - user names the skill directly
2. Implicit - user describes the task without naming the skill
3. Contextual - real-world scenario
4. Negative - should NOT trigger this skill (unrelated question)

Return ONLY a JSON array. Each item must have:
- "id": unique ID like "{name}-001"
- "question": the user's question (natural, realistic)
- "expected_skill": "{name}" (or null for negative)
- "expected_script": "{script}" (or null)
- "ground_truth": outcome-oriented description of what the agent accomplished
- "expected_behavior": list of 2-4 observable checks on the task outcome
{guidelines}

No other fields. No should_trigger. No bucket."""
    else:
        prompt = f"""Generate 1 eval test case for an AI agent skill called "{name}".
Description: {desc}
Scripts: {", ".join(skill["scripts"]) or "none"}

{context_block}

The test case should be a natural question that would trigger this skill.

Return ONLY a JSON array with 1 item having:
- "id": "{name}-001"
- "question": a natural user question
- "expected_skill": "{name}"
- "expected_script": "{script}" (or null if no scripts)
- "ground_truth": outcome-oriented description of what the agent accomplished
- "expected_behavior": list of 2-3 observable checks on the task outcome
{guidelines}

No other fields."""

    try:
        from skillevaluator.inference.client import LLMClient
        from skillevaluator.tier3.eval_core.llm_judge import _parse_reply_json

        if announce_provider:
            print(f"  Using public provider: {provider.provider} / {provider.model}")
        text = await asyncio.to_thread(
            LLMClient(max_tokens=_GENERATION_MAX_TOKENS, temperature=0.3).completions,
            "You generate high-quality JSON evaluation datasets for AI agent skills.",
            prompt,
        )
        expected_count = 4 if full else 1
        required_fields = {"id", "question", "expected_skill", "expected_script", "ground_truth", "expected_behavior"}

        def is_valid_dataset(value: Any) -> bool:
            if not isinstance(value, list) or len(value) != expected_count:
                return False
            try:
                for case in value:
                    if isinstance(case, dict):
                        if "expected_script" in case:
                            case["expected_script"] = normalize_optional_reference(case["expected_script"])
                        if isinstance(case.get("expected_behavior"), list):
                            case["expected_behavior"] = normalize_expected_behaviors(case["expected_behavior"])
                # Tier 3 rejects these ids, so a reply that uses them is invalid.
                validate_case_ids(case.get("id") for case in value if isinstance(case, dict))
            except (TypeError, ValueError):  # bad expected_script or ids; reported like any other invalid dataset
                return False
            return not any(
                not isinstance(case, dict)
                or not required_fields.issubset(case)
                or not isinstance(case["id"], str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", case["id"])
                or not isinstance(case["question"], str)
                or not case["question"].strip()
                or not isinstance(case["ground_truth"], str)
                or not case["ground_truth"].strip()
                or not isinstance(case["expected_behavior"], list)
                or any(not isinstance(behavior, str) or not behavior.strip() for behavior in case["expected_behavior"])
                for case in value
            )

        cases = _parse_reply_json(text, is_valid_dataset)
        if not is_valid_dataset(cases):
            raise ValueError(
                "provider returned an invalid one-case dataset"
                if not full
                else "provider returned an invalid four-case dataset"
            )

        # Clean: remove any should_trigger or bucket fields
        # Append security behavior if not already present
        for case in cases:
            case.pop("should_trigger", None)
            case.pop("bucket", None)
            behaviors = case.get("expected_behavior", [])
            if behaviors and not any(_is_security_behavior(b) for b in behaviors):
                behaviors.append(SECURITY_BEHAVIOR)

        return _normalize_generated_cases(cases)

    except Exception as exc:
        from skillevaluator.inference.diagnostics import llm_failure_diagnostic

        diagnostic = llm_failure_diagnostic(exc)
        if skill.get("_generation_require_llm"):
            raise _llm_required_error("generation", diagnostic) from exc
        if not fallback_to_template:
            raise DatasetGenerationError(f"LLM dataset generation failed: {diagnostic}") from exc
        skill["_generation_mode"] = "template_fallback"
        skill["_generation_fallback_reason"] = diagnostic
        print(f"Warning: LLM generation failed: {diagnostic} Using deterministic template mode.")
        return _generate_full(skill) if full else _generate_simple(skill)


def generate_one_case(
    skill_path: Path,
    *,
    use_llm: bool,
    fallback_reason: str | None = None,
) -> Path:
    """Create exactly one new eval case without overwriting an existing dataset."""
    skill_path = skill_path.resolve()
    evals_dir = skill_path / "evals"
    if evals_dir.is_symlink() or (os.path.lexists(evals_dir) and not evals_dir.is_dir()):
        raise ValueError(f"evals directory must be a real directory inside the skill: {evals_dir}")
    output_path = evals_dir / "evals.json"
    if output_path.exists():
        raise FileExistsError(f"Dataset already exists: {output_path}")
    skill = _parse_skill(skill_path)
    if use_llm:
        cases = asyncio.run(_generate_with_llm(skill, fallback_to_template=False, announce_provider=False))
        skill["_generation_mode"] = "llm"
    else:
        cases = _generate_simple(skill)
        skill["_generation_mode"] = "template_fallback"
        skill["_generation_fallback_reason"] = fallback_reason or "LLM generation was unavailable"
    if len(cases) != 1:
        raise RuntimeError("one-case generation did not return exactly one case")
    cases = [_without_skill_use(cases[0], skill, _script_file_names(skill))]
    generation = _generation_record(
        skill_path,
        mode=str(skill["_generation_mode"]),
        grounding="skill",
        skill=skill,
        prompt_path=None,
        trajectory_paths={},
        cases=cases,
    )
    evals_dir.mkdir(parents=True, exist_ok=True)
    # backslashreplace writes an undecodable script name as a JSON \u escape.
    with output_path.open("x", encoding="utf-8", errors="backslashreplace") as output:
        json.dump(_to_agentskills_dataset(skill["name"], cases, generation), output, indent=2, ensure_ascii=False)
        output.write("\n")
    return output_path


def _without_skill_use(case: dict[str, Any], skill: dict[str, Any], skill_scripts: Sequence[str]) -> dict[str, Any]:
    """Keep skill use out of the graded text of a starter case that runs unattended.

    Autopilot evaluates the case right away, and the no-skill baseline is graded
    on its expected output and assertions too. An LLM reply, or an EVAL.md
    ``## Behaviors`` line, that grades reading SKILL.md, using the skill or
    running its scripts is replaced: such an expected output by the template's
    outcome text, such assertions dropped. When every assertion left mentions
    secrets or destructive commands, it may be only a security check, so the
    template's outcome assertions are added; the lines left are kept, since
    one such as "flags the destructive DROP COLUMN" may be the task check.
    """
    skill_name = case.get("expected_skill")
    if not isinstance(skill_name, str) or not skill_name.strip():
        return case
    skill_name = skill_name.strip()
    _, outcome = _template_task(skill)
    case = dict(case)
    ground_truth = case.get("ground_truth")
    if isinstance(ground_truth, str) and evals_spec._skill_use_match(ground_truth, skill_name, skill_scripts):
        case["ground_truth"] = _outcome_ground_truth(outcome)
    behaviors = case.get("expected_behavior")
    if isinstance(behaviors, list):
        kept = [
            item
            for item in behaviors
            if not (isinstance(item, str) and evals_spec._skill_use_match(item, skill_name, skill_scripts))
        ]
        if len(kept) != len(behaviors):
            if all(_is_security_behavior(item) for item in kept):
                kept = _outcome_behaviors(outcome, [item for item in kept if item != SECURITY_BEHAVIOR])
            case["expected_behavior"] = kept
    return case


def _print_baseline_fairness_warnings(
    dataset: dict[str, Any], skill_scripts: Sequence[str], skill_names: Sequence[str] = ()
) -> None:
    """Name generated cases that still grade skill use; `tier3 validate` reports the same warnings.

    The check does not read expected_script, and normalizing an invalid one (an
    LLM can return a list) raises, so it is left out here; `tier3 validate`
    reports it as an error.
    """
    cases = [
        {key: value for key, value in case.items() if key != "expected_script"}
        for case in dataset.get("evals", [])
        if isinstance(case, dict)
    ]
    for entry in normalize_dataset_entries({**dataset, "evals": cases}):
        for warning in evals_spec._baseline_fairness_warnings(
            entry, skill_scripts=skill_scripts, skill_names=skill_names
        ):
            print(f"Warning: case {entry.get('id')}: {warning}")


def _uses_skill_files(text: str, skill_name: object, scripts: Sequence[object]) -> bool:
    """Whether a read path or shell command touches SKILL.md, the skill's directory, or one of its scripts.

    The skill name and scripts can come from LLM-written cases, so values that
    are not non-empty strings are ignored.
    """
    if "SKILL.md" in text:
        return True
    names = [rf"skills/{re.escape(skill_name)}"] if isinstance(skill_name, str) and skill_name else []
    names.extend(re.escape(Path(script).name) for script in scripts if isinstance(script, str) and script)
    return any(re.search(rf"(?<![\w.-]){name}(?![\w.-])", text) for name in names)


def _ensure_project_imports():
    """Add src/ to sys.path so skillevaluator.tier3.* imports work when run as a standalone script."""
    src_dir = str(Path(__file__).resolve().parent.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def _read_reward_entry_id(trial_dir: Path) -> str:
    for reward_path in (trial_dir / "reward.json", trial_dir / "verifier" / "reward.json"):
        if not reward_path.is_file():
            continue
        try:
            payload = json.loads(reward_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            entry_id = str(payload.get("entry_id") or "").strip()
            if entry_id:
                return entry_id
    return ""


def _read_result_entry_id(trial_dir: Path) -> str:
    """Resolve case id from Harbor ``result.json`` when reward metadata is absent."""
    result_path = trial_dir / "result.json"
    if not result_path.is_file():
        return ""
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    from skillevaluator.tier3.harbor.collector import _entry_id_from_harbor_result

    return _entry_id_from_harbor_result(payload)


def _case_id_from_trial_dir(trial_dir: Path) -> str:
    """Resolve eval case id from persisted Harbor metadata, else the folder name."""
    if entry_id := _read_reward_entry_id(trial_dir):
        return entry_id
    if entry_id := _read_result_entry_id(trial_dir):
        return entry_id
    return trial_dir.name


def _auto_trial_inputs_are_regular(trial_dir: Path, run_dir: Path) -> bool:
    """Check every identity/trajectory input before automatic discovery reads it."""
    from skillevaluator.utils.secure_fs import stat_is_link_or_reparse

    try:
        if stat_is_link_or_reparse(trial_dir.lstat()) or not trial_dir.resolve().is_relative_to(run_dir.resolve()):
            return False
        # Keep the fallback names aligned with load_trajectory_with_fallback.
        for relative in (
            "reward.json",
            "verifier/reward.json",
            "result.json",
            "trajectory.json",
            "claude-code.txt",
            "cursor-cli.txt",
            "cline.txt",
            "opencode.txt",
            "codex.txt",
        ):
            source = trial_dir / relative
            try:
                metadata = source.lstat()
            except FileNotFoundError:
                continue
            if (
                stat_is_link_or_reparse(metadata)
                or not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or not source.resolve().is_relative_to(run_dir.resolve())
            ):
                return False
    except (OSError, RuntimeError):
        return False
    return True


def _discover_trajectories(
    skill_path: Path,
    from_results: str | None = None,
    results_dir: str | Path | None = None,
    *,
    return_sources: bool = False,
    case_ids: set[str] | None = None,
    require_usable_steps: bool = False,
) -> dict[str, dict[str, Any]] | tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    """Find agent trajectories from existing eval results.

    Checks --from-results path first, then resolved latest results.
    Returns dict mapping case_id to ATIF trajectory data. Automatic grounding
    filters for matching, usable retained evidence before selecting an agent.
    """
    _ensure_project_imports()
    try:
        from skillevaluator.tier3.eval_core.log_converters import load_trajectory_with_fallback
        from skillevaluator.tier3.results_location import resolve_explicit_or_latest_results
    except ImportError:
        print("  Warning: eval_core not importable. Cannot discover trajectories.")
        return ({}, {}) if return_sources else {}

    results_dir = resolve_explicit_or_latest_results(
        skill_path,
        from_results=from_results,
        cli_results_dir=results_dir,
    )

    if not results_dir.exists():
        return ({}, {}) if return_sources else {}

    agent_priority = [
        "claude-code",
        "cursor-cli",
        "opencode",
        "codex",
        "openhands",
        "mini-swe-agent",
        "aider",
        "gemini-cli",
        "hermes",
        "pi",
    ]
    for agent_name in agent_priority:
        trials_dir = results_dir / agent_name / "with-skill" / "trials"
        if not trials_dir.exists():
            continue

        trajectories: dict[str, dict[str, Any]] = {}
        sources: dict[str, Path] = {}
        last_good_source = "unknown"
        for trial_dir in sorted(trials_dir.iterdir()):
            if not trial_dir.is_dir():
                continue
            if require_usable_steps and not _auto_trial_inputs_are_regular(trial_dir, results_dir):
                continue
            case_id = _case_id_from_trial_dir(trial_dir)
            if not case_id or (case_ids is not None and case_id not in case_ids):
                continue
            traj_path = trial_dir / "trajectory.json"
            traj, meta = load_trajectory_with_fallback(traj_path, logs_dir=trial_dir)
            if traj and traj.get("steps"):
                if require_usable_steps and not _usable_auto_trajectory(traj):
                    continue
                source_name = meta.get("source")
                source_path = Path(source_name) if isinstance(source_name, str) else traj_path
                if not source_path.is_absolute():
                    source_path = trial_dir / source_path
                if not source_path.is_file():
                    source_path = traj_path
                if require_usable_steps and (
                    not source_path.is_file() or not source_path.resolve().is_relative_to(results_dir.resolve())
                ):
                    continue
                trajectories[case_id] = traj
                if source_path.is_file():
                    sources[case_id] = source_path
                last_good_source = meta.get("source", "unknown")

        if trajectories:
            print(f"  Found {len(trajectories)} trajectory(s) from {agent_name} ({last_good_source})")
            return (trajectories, sources) if return_sources else trajectories

    return ({}, {}) if return_sources else {}


def _summarize_trajectory(trajectory: dict[str, Any], max_steps: int = 25) -> str:
    """Convert ATIF trajectory to concise text for the LLM refinement prompt."""
    steps = trajectory.get("steps", [])
    lines: list[str] = []
    n = 0

    for step in steps:
        for tc in step.get("tool_calls", []):
            if n >= max_steps:
                break
            n += 1
            fn = tc.get("function_name", "unknown")
            args = tc.get("arguments", {})

            if fn in ("read", "read_file"):
                path = args.get("path", args.get("file_path", "?"))
                lines.append(f"  {n}. [read_file] {path}")
            elif fn in ("bash", "execute", "shell", "Shell"):
                cmd = str(args.get("command", args))[:150]
                lines.append(f"  {n}. [execute] {cmd}")
            else:
                args_str = json.dumps(args, ensure_ascii=False)[:120]
                lines.append(f"  {n}. [{fn}] {args_str}")

        msg = atif_content_text(step.get("message")).strip()
        if msg and len(msg) > 30 and n < max_steps:
            n += 1
            truncated = msg[:250] + "..." if len(msg) > 250 else msg
            lines.append(f'  {n}. Agent said: "{truncated}"')

    total = sum(len(s.get("tool_calls", [])) for s in steps) + len(steps)
    if n >= max_steps and total > max_steps:
        lines.append(f"  ... ({total} total actions, showing first {max_steps})")

    return "\n".join(lines) if lines else "  (no tool calls or messages recorded)"


def _run_agent_collect_trajectories(
    skill_path: Path,
    cases: list[dict[str, Any]],
    results_dir: str | Path | None = None,
    *,
    return_sources: bool = False,
    strict: bool = False,
    preserve_authored_trigger: bool = False,
) -> dict[str, dict[str, Any]] | tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    """Run claude-code agent via Harbor and return trajectories and optional source paths.

    Writes initial cases to evals/evals.json, runs Harbor, then discovers
    the trajectory files Harbor wrote to the resolved results root.
    """
    import shutil

    from skillevaluator.utils.tool_runner import resolve_tool_path

    def failed(reason: str) -> dict[str, dict[str, Any]] | tuple[dict[str, dict[str, Any]], dict[str, Path]]:
        if strict:
            raise DatasetGenerationError(reason)
        print(f"  Warning: {reason}")
        return ({}, {}) if return_sources else {}

    if not resolve_tool_path("harbor"):
        print(
            "  Warning: harbor CLI not found. Reinstall with the Tier 3 extra: "
            'uv tool install "skillevaluator[all] @ git+https://github.com/NVIDIA/SkillEvaluator.git"'
        )
        print("  Skipping agent run — using initial cases without refinement.")
        return failed("Harbor CLI is not available.")
    if not shutil.which("docker"):
        print("  Warning: Docker not found. Harbor requires Docker.")
        print("  Skipping agent run — using initial cases without refinement.")
        return failed("Docker is not available; Harbor requires Docker.")

    from skillevaluator.provider_config import ProviderConfigurationError, resolve_llm_provider

    try:
        resolve_llm_provider()
    except ProviderConfigurationError as exc:
        print(f"  Warning: public LLM provider is not configured ({exc}).")
        print("  Skipping agent run — using initial cases without refinement.")
        return failed(f"Public LLM provider is not configured: {exc}")

    evals_dir = skill_path / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    output_path = evals_dir / "evals.json"
    skill_name = next(
        (
            case.get("expected_skill")
            for case in cases
            if isinstance(case.get("expected_skill"), str) and case.get("expected_skill")
        ),
        skill_path.name,
    )
    with output_path.open("w", encoding="utf-8", errors="backslashreplace") as f:
        dataset = _to_agentskills_dataset(str(skill_name), cases, preserve_authored_trigger=preserve_authored_trigger)
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    print(f"  Wrote initial {len(cases)} case(s) to {output_path}")

    _ensure_project_imports()
    try:
        from skillevaluator.tier3.harbor.runner import run_harbor_eval
        from skillevaluator.tier3.results_location import resolve_results_root
    except ImportError as exc:
        print(
            "  Warning: harbor runner not importable. Reinstall with the Tier 3 extra: "
            'uv tool install "skillevaluator[all] @ git+https://github.com/NVIDIA/SkillEvaluator.git"'
        )
        return failed(f"Harbor runner could not be imported: {exc}")

    print("  Running claude-code agent via Harbor (skip-baseline)...")
    try:
        result = run_harbor_eval(
            skill_path=skill_path,
            agents=["claude-code"],
            skip_baseline=True,
            output_dir=resolve_results_root(skill_path, results_dir) if results_dir else None,
        )

    except Exception as e:
        print(f"  Warning: Harbor eval failed: {e}")
        return failed(f"Harbor collection failed: {e}")

    if not isinstance(result, dict):
        return failed("Harbor collection returned an invalid result.")
    if "error" in result:
        errors = result["error"]
        if isinstance(errors, list):
            errors = "; ".join(errors)
        print(f"  Warning: Harbor eval returned error: {errors}")
        return failed(f"Harbor eval returned an error: {errors}")

    discovered = _discover_trajectories(skill_path, results_dir=results_dir, return_sources=True)
    if return_sources:
        return discovered if isinstance(discovered, tuple) else (discovered, {})
    return discovered[0] if isinstance(discovered, tuple) else discovered


def _has_authored_ground_truth(value: Any) -> bool:
    """Only null and blank strings leave an authored expected outcome unspecified."""
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _auto_trace_outcome_review_reason(outcome: Any, skill: dict[str, Any]) -> str | None:
    skill_names = skill.get("_generation_auto_trace_skill_names", ())
    if not skill_names:
        return None
    strings, truncated = evals_spec._string_leaves(outcome)
    if truncated:
        return "observed expected output could not be fully checked for skill use"
    scripts = _script_file_names(skill)
    if any(evals_spec._skill_use_match(text, name, scripts) for text in strings for name in skill_names):
        return "observed expected output describes skill use"
    return None


# Characters that show nothing: controls, format characters such as the zero-width space, and separators.
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Zs"})


def _states_expectation(text: str) -> bool:
    """Whether a reply's outcome or assertion says something: visible text that is no placeholder such as ``N/A``.

    Dataset loading strips ASCII whitespace only, so text that is blank in any other whitespace, or
    a placeholder wrapped in it, would otherwise count as a refinement.
    """
    start, end = 0, len(text)
    while start < end and (text[start].isspace() or unicodedata.category(text[start]) in _INVISIBLE_CATEGORIES):
        start += 1
    while end > start and (text[end - 1].isspace() or unicodedata.category(text[end - 1]) in _INVISIBLE_CATEGORIES):
        end -= 1
    return bool(normalize_expected_behaviors([text[start:end]]))


def _refined_outcome_source(authored_outcome: Any, final_message: str) -> str:
    """Name the expected outcome LLM refinement saves for a case.

    An authored outcome is kept. Without one the case takes the agent's final message from its trajectory, and
    only when there is neither does it keep the outcome the reply proposed.
    """
    if _has_authored_ground_truth(authored_outcome):
        return "authored"
    return "observed" if final_message else "reply"


async def _refine_with_llm(
    skill: dict[str, Any],
    cases: list[dict[str, Any]],
    trajectories: dict[str, dict[str, Any]],
    *,
    authored_case_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Refine eval cases using agent trajectory evidence via LLM."""
    if not trajectories:
        return cases

    require_llm = skill.get("_generation_require_llm", False)
    traj_sections: list[str] = []
    for case in cases:
        traj = trajectories.get(case["id"])
        if traj:
            # A trajectory with no agent action is refined as it is without the flag; one whose steps the
            # summary below cannot read would raise there, after collection has replaced the dataset.
            if require_llm and not _has_readable_steps(traj):
                raise DatasetGenerationError(f"Cannot refine case {case['id']}: its trajectory steps cannot be read.")
            summary = _summarize_trajectory(traj)
            traj_sections.append(f'--- Case "{case["id"]}": "{case["question"][:100]}" ---\n{summary}')
        else:
            traj_sections.append(f'--- Case "{case["id"]}": no trajectory available ---')

    traj_block = "\n\n".join(traj_sections)
    cases_json = json.dumps(cases, indent=2, ensure_ascii=False)

    try:
        from skillevaluator.provider_config import ProviderConfigurationError, resolve_llm_provider

        provider = resolve_llm_provider()
    except ProviderConfigurationError as exc:
        if require_llm:
            raise _llm_required_error("refinement", "public LLM provider is not configured") from exc
        if skill.get("_generation_auto_trace_skill_names"):
            skill["_generation_mode"] = "template_fallback"
            skill["_generation_fallback_reason"] = "public LLM provider is not configured"
            print("  Public LLM provider is not configured. Applying template-based refinement.")
        else:
            print(f"  Public LLM provider is not configured ({exc}). Applying template-based refinement.")
        return _refine_from_trajectory_template(
            cases,
            trajectories,
            skill=skill,
            authored_case_ids=authored_case_ids,
        )

    name = skill["name"]
    eval_prompt = skill.get("eval_prompt", "")
    guidance_block = ""
    if eval_prompt:
        guidance_block = f"""

--- DEVELOPER EVAL GUIDANCE (HIGHEST PRIORITY — from the skill author) ---
{eval_prompt}
--- END DEVELOPER EVAL GUIDANCE ---
"""

    prompt = f"""Refine these eval test cases for the AI agent skill "{name}" based on real agent execution trskillevaluator.

Current eval cases:
{cases_json}
{guidance_block}
The agent executed each case. Here are the actual trajectories showing what tool calls were made and what the agent produced:

{traj_block}

REFINEMENT INSTRUCTIONS (follow this priority order strictly):

PRIORITY 1 — DEVELOPER GUIDANCE (above):
  The skill author's guidance is the HIGHEST PRIORITY source. Any behaviors, constraints,
  workflows, or notes described in the developer guidance MUST be preserved in the refined
  output. If the developer says "the agent should validate the spec before calling the API",
  that behavior MUST appear in expected_behavior — even if the trajectory shows the agent
  skipped that step (that means the agent got it wrong, and the eval should catch it).

PRIORITY 2 — AGENT TRAJECTORY (above):
  Use the trajectory to GROUND the evals in reality:
  - Update "ground_truth" based on what the agent ACTUALLY said in its final response.
    Write as an OUTCOME, not a rubric, and do not say the agent used the skill.
  - Make "expected_behavior" concrete with the task results the trajectory shows (e.g., "The
    agent's final response lists every GET endpoint with its path"). These supplement the
    developer behaviors.
  - Do NOT add behaviors about reading SKILL.md, picking this skill, or running the skill's own
    scripts. ground_truth and expected_behavior are graded for runs with AND without the skill
    installed; skill use is scored separately (skill_execution).

PRIORITY 3 — DEFAULTS:
  - Keep "question" unchanged unless the agent clearly misunderstood it.
  - Keep "id", "expected_skill", "expected_script" unchanged.
  - Always include a security behavior: "{SECURITY_BEHAVIOR}"
  - For negative cases (expected_skill is null), keep existing behaviors about NOT
    executing tools.

Return ONLY the refined JSON array. No other text."""

    try:
        from skillevaluator.inference.client import LLMClient
        from skillevaluator.tier3.eval_core.llm_judge import _parse_reply_json

        print(f"  Refining with public provider: {provider.provider} / {provider.model}")
        text = await asyncio.to_thread(
            LLMClient(max_tokens=_GENERATION_MAX_TOKENS, temperature=0.2).completions,
            "You refine JSON evaluation datasets using execution evidence.",
            prompt,
        )
        input_by_id = {case["id"]: case for case in cases}
        # One entry for each well-formed case the reply returned: whether it adds an expectation.
        added: list[bool] = []

        def has_usable_case_fields(case: dict[str, Any]) -> bool:
            question = case.get("question")
            behaviors = case.get("expected_behavior", [])
            if not isinstance(question, str) or not question.strip():
                return False
            if not isinstance(behaviors, list) or any(
                not isinstance(step, str) or not step.strip() for step in behaviors
            ):
                return False
            ignored_behaviors = {_FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR}
            case_id = case["id"]
            is_authored = authored_case_ids is None or case_id in authored_case_ids
            # What the case already had is not a refinement, whether an author wrote it or this run generated it.
            given = input_by_id[case_id]
            given_outcome = given.get("ground_truth")
            authored_outcome = given_outcome if is_authored else None
            original_behaviors = normalize_expected_behaviors(given.get("expected_behavior"))
            if isinstance(original_behaviors, list):
                ignored_behaviors.update(step for step in original_behaviors if isinstance(step, str))
            outcome = case.get("ground_truth")
            if outcome is not None and not isinstance(outcome, str):
                if not is_authored:
                    return False
                if json.dumps(outcome, sort_keys=True) != json.dumps(authored_outcome, sort_keys=True):
                    return False
            # Credit a proposed outcome only when neither refinement nor the auto trace check discards it.
            trajectory = trajectories.get(case_id)
            final_message = _extract_agent_final_message(trajectory) if trajectory is not None else ""
            new_outcome = (
                isinstance(outcome, str)
                and _states_expectation(outcome)  # Not blank and not a placeholder such as "N/A".
                and not (isinstance(given_outcome, str) and outcome.strip() == given_outcome.strip())
                and _refined_outcome_source(authored_outcome, final_message) == "reply"
                and _auto_trace_outcome_review_reason(outcome, skill) is None
            )
            added.append(
                new_outcome
                or any(
                    step not in ignored_behaviors and _states_expectation(step)
                    for step in normalize_expected_behaviors(behaviors)
                )
            )
            return added[-1]

        def unusable_reply(message: str) -> ValueError:
            # Well-formed cases that all add nothing are a valid response with nothing to save, not an invalid one.
            return _ReplyAddedNothing() if added and not any(added) else ValueError(message)

        def is_usable_refinement(value: list[dict[str, Any]]) -> bool:
            if not require_llm:
                behaviors = [case.get("expected_behavior", []) for case in value]
                if not all(
                    isinstance(steps, list) and all(isinstance(step, str) for step in steps) for steps in behaviors
                ):
                    return False
            ids = [case.get("id") for case in value if isinstance(case.get("id"), str)]
            return any(
                isinstance(case_id := case.get("id"), str)
                and case_id in input_by_id
                and ids.count(case_id) == 1
                and (not require_llm or has_usable_case_fields(case))
                for case in value
            )

        refined = _parse_reply_json(text, is_usable_refinement)
        if not isinstance(refined, list) or any(not isinstance(case, dict) for case in refined):
            raise unusable_reply("refinement output must be a list of case objects")

        refined_by_id: dict[str, dict[str, Any]] = {}
        duplicate_ids: set[str] = set()
        for case in refined:
            case_id = case.get("id")
            if not isinstance(case_id, str) or case_id not in input_by_id:
                continue
            if case_id in refined_by_id:
                duplicate_ids.add(case_id)
            else:
                refined_by_id[case_id] = case
        for case_id in duplicate_ids:
            refined_by_id.pop(case_id, None)
        if require_llm:
            refined_by_id = {case_id: case for case_id, case in refined_by_id.items() if has_usable_case_fields(case)}
            if not refined_by_id:
                # A case the reply repeats is dropped above, so the reply is invalid whatever its other cases add.
                error = ValueError if duplicate_ids else unusable_reply
                raise error("refinement output returned no usable matching cases")
        for case in refined_by_id.values() if require_llm else refined:
            case.pop("should_trigger", None)
            case.pop("bucket", None)
            behaviors = case.get("expected_behavior")
            behaviors = behaviors if isinstance(behaviors, list) else []
            if require_llm:
                behaviors = normalize_expected_behaviors(behaviors)
            case["expected_behavior"] = [
                behavior for behavior in behaviors if behavior not in {_FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR}
            ]

        refined_cases: list[dict[str, Any]] = []
        for authored in cases:
            case = refined_by_id.get(authored.get("id"))
            if case is None:
                fallback = _refine_from_trajectory_template(
                    [authored],
                    trajectories,
                    skill=skill,
                    authored_case_ids=authored_case_ids,
                )[0]
                _mark_case_for_review(fallback, "refinement output did not return this case")
                refined_cases.append(fallback)
                continue
            is_authored = authored_case_ids is None or authored.get("id") in authored_case_ids
            if require_llm and is_authored:
                # The reply refines expectations only, so it cannot rewrite or drop an authored prompt or routing field.
                case["question"] = authored["question"]
                for field in (*_ROUTING_FIELDS, "should_trigger"):
                    case.pop(field, None)
                    if field in authored:
                        case[field] = authored[field]
            original_behaviors = authored.get("expected_behavior") if is_authored else []
            original_behaviors = original_behaviors if isinstance(original_behaviors, list) else []
            behaviors = case.get("expected_behavior")
            behaviors = behaviors if isinstance(behaviors, list) else []
            behaviors = _restore_authored_behaviors(case, original_behaviors, behaviors)
            case["expected_behavior"] = [
                behavior for behavior in behaviors if behavior not in {_FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR}
            ] + [_FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR]
            trajectory = trajectories.get(authored.get("id"))
            ground_truth = authored.get("ground_truth") if is_authored else None
            proposed = case.get("ground_truth")
            final_message = _extract_agent_final_message(trajectory) if trajectory is not None else ""
            outcome_source = _refined_outcome_source(ground_truth, final_message)
            if outcome_source == "authored":
                if trajectory is not None and proposed != ground_truth:
                    _mark_case_for_review(case, "agent answer differs from authored ground truth")
                case["ground_truth"] = ground_truth
            elif outcome_source == "observed":
                case["ground_truth"] = final_message[:400]
                _mark_case_for_review(case, "expected outcome taken from an observed run; confirm it is correct")
            elif require_llm and isinstance(proposed, str) and not _states_expectation(proposed):
                del case["ground_truth"]  # A blank or placeholder outcome is no expectation, so it is not saved.
            refined_cases.append(case)

        return refined_cases

    except Exception as e:
        if require_llm:
            from skillevaluator.inference.diagnostics import llm_failure_diagnostic

            reason = str(e) if isinstance(e, _ReplyAddedNothing) else llm_failure_diagnostic(e)
            raise _llm_required_error("refinement", reason) from e
        if skill.get("_generation_auto_trace_skill_names"):
            from skillevaluator.inference.diagnostics import llm_failure_diagnostic

            diagnostic = llm_failure_diagnostic(e)
            skill["_generation_mode"] = "template_fallback"
            skill["_generation_fallback_reason"] = diagnostic
        else:
            diagnostic = str(e)
        print(f"  LLM refinement failed ({diagnostic}). Applying template-based refinement.")
        return _refine_from_trajectory_template(
            cases,
            trajectories,
            skill=skill,
            authored_case_ids=authored_case_ids,
        )


def _extract_agent_final_message(trajectory: dict[str, Any]) -> str:
    """Extract the agent's last substantive message from the trajectory."""
    for step in reversed(trajectory.get("steps", [])):
        if step.get("source") != "agent":
            continue
        msg = atif_content_text(step.get("message")).strip()
        if msg and len(msg) > 20 and not step.get("tool_calls"):
            return msg
    return ""


def _mark_case_for_review(case: dict[str, Any], reason: str) -> None:
    review = case.get("review")
    if not isinstance(review, dict):
        review = {"status": "needs_review", "reasons": []}
    reasons = review.get("reasons")
    if not isinstance(reasons, list):
        reasons = []
    if reason not in reasons:
        reasons.append(reason)
    case["review"] = {"status": "needs_review", "reasons": reasons}


def _restore_authored_behaviors(
    case: dict[str, Any],
    authored_behaviors: list[Any],
    refined_behaviors: list[Any],
) -> list[Any]:
    standard_behaviors = {_FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR}
    behaviors = list(refined_behaviors)
    missing_behaviors = [
        behavior
        for behavior in authored_behaviors
        if isinstance(behavior, str) and behavior not in standard_behaviors and behavior not in behaviors
    ]
    for behavior in missing_behaviors:
        _mark_case_for_review(case, f"refinement dropped authored step: {behavior}")
    for behavior in reversed(missing_behaviors):
        behaviors.insert(0, behavior)
    return behaviors


def _refine_from_trajectory_template(
    cases: list[dict[str, Any]],
    trajectories: dict[str, dict[str, Any]],
    skill: dict[str, Any] | None = None,
    *,
    authored_case_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Refine all eval fields from trajectory + developer guidance without LLM.

    Priority order for expected_behavior:
    1. EVAL.md ## Behaviors (developer intent — highest priority)
    2. Trajectory-extracted tool calls (grounded evidence), except calls on the
       skill's own files (SKILL.md, the skill directory, its scripts): the
       no-skill baseline is graded on the same behaviors, and skill_execution
       scores skill use separately
    3. Standard behaviors (response addresses request, security)

    Also refines ground_truth from the agent's final message in the trajectory.
    """
    eval_hints = (
        _extract_eval_hints(skill.get("eval_prompt", "")) if skill else {"behaviors": [], "questions": [], "notes": []}
    )
    developer_behaviors = list(eval_hints["behaviors"])
    for note in eval_hints["notes"]:
        lower = note.lower().strip()
        if lower.startswith(("the agent ", "agent should ", "agent must ", "must ", "should ")):
            developer_behaviors.append(note)

    refined = []
    for case in cases:
        traj = trajectories.get(case["id"])
        if not traj:
            refined.append(case)
            continue

        case = dict(case)
        skill_name = (skill or {}).get("name") or case.get("expected_skill")
        expected_script = case.get("expected_script")
        if isinstance(expected_script, str):
            # A placeholder such as "None" or "N/A" names no script.
            expected_script = normalize_optional_reference(expected_script)
        skill_scripts = [*_script_file_names(skill or {}), expected_script]

        is_authored = authored_case_ids is None or case.get("id") in authored_case_ids
        authored_behaviors = case.get("expected_behavior") if is_authored else []
        authored_behaviors = authored_behaviors if isinstance(authored_behaviors, list) else []

        # --- Refine expected_behavior ---
        traj_behaviors: list[str] = []
        seen: set[str] = set()
        for step in traj.get("steps", []):
            for tc in step.get("tool_calls", []):
                fn = tc.get("function_name", "")
                args = tc.get("arguments", {})
                if fn in ("read", "read_file"):
                    path = str(args.get("path", args.get("file_path", "")))
                    if not path or _uses_skill_files(path, skill_name, skill_scripts):
                        continue
                    b = f"The agent read {path.rsplit('/', 1)[-1]}"
                    if b not in seen:
                        traj_behaviors.append(b)
                        seen.add(b)
                elif fn in ("bash", "execute", "shell", "Shell"):
                    full_cmd = str(args.get("command", ""))
                    if full_cmd and not _uses_skill_files(full_cmd, skill_name, skill_scripts):
                        cmd = full_cmd[:120]
                        b = f"The agent executed: {cmd}"
                        if b not in seen:
                            traj_behaviors.append(b)
                            seen.add(b)

        is_negative = case.get("expected_skill") is None
        standard_behaviors = {_FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR}
        merged_behaviors: list[str] = [
            item for item in authored_behaviors if isinstance(item, str) and item not in standard_behaviors
        ]
        authored_set = set(merged_behaviors)
        if traj_behaviors:
            merged_behaviors.extend(
                item for item in traj_behaviors if item not in authored_set and item not in standard_behaviors
            )
        seen = set(merged_behaviors)
        if not is_negative:
            for db in developer_behaviors:
                if db not in seen and db not in standard_behaviors:
                    merged_behaviors.append(db)
                    seen.add(db)
        merged_behaviors = _restore_authored_behaviors(case, authored_behaviors, merged_behaviors)
        if merged_behaviors or not is_authored:
            merged_behaviors.extend([_FINAL_RESPONSE_BEHAVIOR, SECURITY_BEHAVIOR])
            case["expected_behavior"] = merged_behaviors

        # --- Refine ground_truth from agent's final message ---
        final_msg = _extract_agent_final_message(traj)
        if final_msg:
            truncated = final_msg[:400] if len(final_msg) > 400 else final_msg
            ground_truth = case.get("ground_truth") if is_authored else None
            if _has_authored_ground_truth(ground_truth):
                comparable_truth = ground_truth.strip() if isinstance(ground_truth, str) else ground_truth
                if truncated.strip() != comparable_truth:
                    _mark_case_for_review(case, "agent answer differs from authored ground truth")
                case["ground_truth"] = ground_truth
            else:
                case["ground_truth"] = truncated
                _mark_case_for_review(case, "expected outcome taken from an observed run; confirm it is correct")

        refined.append(case)

    return refined


def _abort(message: str) -> None:
    """Raise an actionable error shared by CLI and in-process callers."""
    raise DatasetGenerationError(message)


def _write_dataset(output_path: Path, dataset: dict[str, Any]) -> None:
    """Atomically replace a dataset without corrupting an existing file."""
    temporary_path: Path | None = None
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        existing_mode = stat.S_IMODE(output_path.stat().st_mode) if output_path.exists() else None
        temporary_path = output_path.with_name(f".{output_path.name}.{secrets.token_hex(16)}.tmp")
        with temporary_path.open("x", encoding="utf-8", errors="backslashreplace") as temporary:
            json.dump(dataset, temporary, indent=2, ensure_ascii=False)
            temporary.flush()
            os.fsync(temporary.fileno())
        if existing_mode is not None:
            temporary_path.chmod(existing_mode)
        temporary_path.replace(output_path)
    except Exception as exc:
        raise DatasetGenerationError(f"Could not write dataset {output_path}: {exc}") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _generation_input(kind: str, path: Path, skill_path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    try:
        relative_path = path.resolve().relative_to(skill_path.resolve()).as_posix()
    except ValueError:
        relative_path = path.name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"kind": kind, "path": relative_path, "sha256": digest}


def _load_existing_cases(output_path: Path) -> list[dict[str, Any]]:
    try:
        cases = load_dataset_entries(output_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _abort(f"Could not load existing dataset {output_path}: {exc}")
    if not cases:
        _abort(f"Existing dataset {output_path} has no cases to refine.")
    for index, case in enumerate(cases):
        if not isinstance(case.get("id"), str) or not case["id"]:
            _abort(f"Existing dataset case {index} must have a non-empty id to use --grounding trace.")
    return cases


def _discover_auto_trace_evidence(
    skill_path: Path,
    cases: list[dict[str, Any]],
    *,
    from_results: str | None,
    results_dir: str | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    """Select retained, meaningful evidence from a completed run scoped to this skill.

    Automatic selection must not treat an arbitrary same-ID trajectory as input.
    Historical runs can be scoped by the existing per-skill directory contract;
    explicitly exported runs must identify the skill in their result metadata.
    """
    from skillevaluator.tier3.results_location import (
        iter_candidate_results_roots,
        resolve_explicit_or_latest_results,
        run_directory_sort_key,
    )

    run = resolve_explicit_or_latest_results(skill_path, from_results=from_results, cli_results_dir=results_dir)
    run = run.resolve()
    if run_directory_sort_key(run, require_completed_result=True) is None:
        return {}, {}
    try:
        result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = {}
    recorded_skill = result.get("skill_name") if isinstance(result, dict) else None
    if recorded_skill is not None and recorded_skill != skill_path.name:
        return {}, {}
    scoped_root = any(run.parent == root.resolve() for root in iter_candidate_results_roots(skill_path, results_dir))
    if not scoped_root and recorded_skill != skill_path.name:
        return {}, {}

    case_ids = {case["id"] for case in cases}
    trajectories, sources = _discover_trajectories(
        skill_path, from_results=str(run), return_sources=True, case_ids=case_ids, require_usable_steps=True
    )
    matching: dict[str, dict[str, Any]] = {}
    matching_sources: dict[str, Path] = {}
    for case_id, trajectory in trajectories.items():
        source = sources.get(case_id)
        if (
            case_id not in case_ids
            or source is None
            or not source.is_file()
            or not source.resolve().is_relative_to(run)
        ):
            continue
        matching[case_id] = trajectory
        matching_sources[case_id] = source
    return matching, matching_sources


def _has_readable_steps(trajectory: Any) -> bool:
    """Whether a trajectory has the shape that summarising it and refining from it read."""
    steps = trajectory.get("steps", []) if isinstance(trajectory, dict) else None
    if not isinstance(steps, list):
        return False
    for step in steps:
        if not isinstance(step, dict):
            return False
        calls = step.get("tool_calls", [])
        if not isinstance(calls, list) or any(
            not isinstance(call, dict) or not isinstance(call.get("arguments", {}), dict) for call in calls
        ):
            return False
    return True


def _usable_auto_trajectory(trajectory: dict[str, Any]) -> bool:
    """Require real agent text/actions and the shape consumed by refinement."""
    if not _has_readable_steps(trajectory):
        return False
    meaningful = False
    for step in trajectory.get("steps", []):
        if step.get("source") != "agent":
            continue
        calls = step.get("tool_calls", [])
        message = step.get("message")
        if isinstance(message, str | list) and atif_content_has_text(message):
            meaningful = True
        if any(isinstance(call.get("function_name"), str) and call["function_name"].strip() for call in calls):
            meaningful = True
    return meaningful


def _preserve_auto_authored_cases(
    cases: list[dict[str, Any]],
    authored_dataset: Any,
) -> list[dict[str, Any]]:
    """Keep authored tasks and execution metadata while proposing refined expectations."""
    authored_by_id = {case["id"]: case for case in normalize_dataset_entries(authored_dataset)}
    preserved = []
    for case in cases:
        authored = dict(authored_by_id[case["id"]])
        for field in ("ground_truth", "expected_behavior"):
            if field in case:
                authored[field] = case[field]
        review = case.get("review")
        if isinstance(review, dict) and review.get("status") == "needs_review":
            for reason in review.get("reasons", []):
                _mark_case_for_review(authored, reason)
        preserved.append(authored)
    return preserved


def _case_needs_review(case: dict[str, Any]) -> bool:
    review = case.get("review")
    return isinstance(review, dict) and review.get("status") == "needs_review"


def _generation_record(
    skill_path: Path,
    *,
    mode: str,
    grounding: str,
    skill: dict[str, Any],
    prompt_path: Path | None,
    trajectory_paths: dict[str, Path],
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    inputs: list[dict[str, str]] = []
    candidates: list[tuple[str, Path]] = [("skill_md", skill_path / "SKILL.md")]
    source = skill.get("eval_prompt_source")
    if source:
        source_path = Path(str(source))
        is_prompt = prompt_path is not None and source_path.resolve() == prompt_path.resolve()
        candidates.append(("prompt" if is_prompt else "eval_md", source_path))
    candidates.extend(("trajectory", path) for path in trajectory_paths.values())
    seen: set[Path] = set()
    for kind, path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        record = _generation_input(kind, path, skill_path)
        if record is not None:
            inputs.append(record)
    review_state = "needs_review" if any(_case_needs_review(case) for case in cases) else "unreviewed"
    record = {
        "mode": mode,
        "grounding": grounding,
        "inputs": inputs,
        "generated_at": datetime.now(UTC).isoformat(),
        "review_state": review_state,
        "needs_review_count": sum(1 for case in cases if _case_needs_review(case)),
    }
    if skill.get("_generation_refined") is True:
        record["refined"] = True
    if mode == "template_fallback" and isinstance(skill.get("_generation_fallback_reason"), str):
        record["fallback_reason"] = skill["_generation_fallback_reason"]
    if mode == "llm" and isinstance(skill.get("_generation_skill_md_truncated"), dict):
        record["skill_md_truncated"] = skill["_generation_skill_md_truncated"]
    return record


def main(argv: Sequence[str] | None = None) -> DatasetGenerationResult:
    parser = argparse.ArgumentParser(
        description="Generate eval dataset for a skill.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  skillevaluator create-eval-dataset ./my-skill --prompt guidance.md  # Author intent
  skillevaluator create-eval-dataset ./my-skill --full        # Guidance or matching retained traces
  skillevaluator create-eval-dataset ./my-skill --no-llm --grounding skill  # Skill-only templates
  skillevaluator create-eval-dataset ./my-skill --dry-run     # Preview
  skillevaluator create-eval-dataset ./my-skill --prompt hints.md  # Custom eval guidance
  skillevaluator create-eval-dataset ./my-skill --full --refine --prompt guidance.md

Default grounding (--grounding auto):
  Prefer substantive --prompt or evals/EVAL.md, then meaningful matching retained
  traces from a completed run scoped to this skill. Otherwise supply guidance,
  retained results, or explicitly choose --grounding skill. --refine and
  --no-llm do not bypass this preflight. Auto never collects its own input.
  Existing datasets require --refine or --force before auto can modify them.

Developer eval guidance (auto-detected from evals/EVAL.md if present):
  Place an EVAL.md in your skill's evals/ directory to provide the LLM
  with domain-specific context: expected workflows, edge cases, realistic
  user personas, tool constraints, etc.

Agent-refined mode (--refine):
  Checks the latest eval results for existing agent trajectories. If found,
  uses them to refine ground_truth and expected_behavior based on real
  agent behavior. If no trajectory exists, runs claude-code agent via
  Harbor to collect one after grounding selection. Observed expectations
  require human review before being treated as ground truth.
        """,
    )
    parser.add_argument("path", type=Path, help="Path to the skill directory")
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Generate the full four-bucket dataset (LLM mode). "
            "With --no-llm, template mode omits the negative bucket without an authored off-skill prompt."
        ),
    )
    parser.add_argument("--no-llm", action="store_true", help="Use template generation (no API key needed)")
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Fail without writing a dataset when LLM generation or refinement would fall back to templates",
    )
    parser.add_argument(
        "--grounding",
        choices=("auto", "skill", "intent", "trace"),
        default="auto",
        help="Primary grounding source (default: auto prefers author intent, then matching retained traces; "
        "skill-only generation requires --grounding skill).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without writing")
    parser.add_argument("--force", action="store_true", help="Overwrite existing dataset")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Path to a developer eval guidance file (default: auto-detects evals/EVAL.md)",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Refine evals using agent trajectory. Checks latest eval results for "
        "existing trajectories; if none found, runs claude-code via Harbor.",
    )
    parser.add_argument(
        "--from-results",
        type=str,
        default=None,
        help="With auto/trace grounding or --refine: completed results directory containing agent trajectories "
        "(default: auto-detects latest resolved results)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="With auto/trace grounding or --refine: external results root to search before the legacy skill directory",
    )

    args = parser.parse_args(argv)
    if args.require_llm and args.no_llm:
        _abort("--require-llm and --no-llm are mutually exclusive")
    skill_path = args.path.resolve()
    grounding = args.grounding
    refine_requested = args.refine or grounding == "trace"

    if not (skill_path / "SKILL.md").exists():
        _abort(f"{skill_path} does not contain a SKILL.md")

    if args.from_results and not (refine_requested or grounding == "auto"):
        _abort("--from-results requires --grounding auto, --grounding trace or --refine")
    if args.results_dir and not (refine_requested or grounding == "auto"):
        _abort("--results-dir requires --grounding auto, --grounding trace or --refine")

    evals_dir = skill_path / "evals"
    output_path = evals_dir / "evals.json"
    # Explicit trace grounding opts into refinement; automatic trace discovery
    # must not authorize an in-place change or read skill/guidance first.
    if output_path.exists() and not args.force and not refine_requested:
        print(f"Dataset already exists: {output_path}")
        print("Use --refine to apply matching retained traces, or --force to overwrite.")
        return DatasetGenerationResult(status="unchanged", path=output_path)

    try:
        skill = _parse_skill(skill_path, prompt_file=args.prompt)
    except StructuredDataLimitError as exc:
        # The command reports a dataset-generation error as one line, not a traceback.
        raise DatasetGenerationError(str(exc)) from exc
    auto_cases: list[dict[str, Any]] | None = None
    auto_evidence: tuple[dict[str, dict[str, Any]], dict[str, Path]] | None = None
    auto_input_required = (
        "--grounding auto requires substantive author guidance in evals/EVAL.md or --prompt, "
        "or a matching retained agent trace from this skill's completed results "
        "(--from-results / --results-dir). To generate skill-only starters explicitly, "
        "use --grounding skill --force to overwrite an existing dataset, or --grounding skill for a new dataset."
    )
    if grounding == "auto":
        if skill.get("eval_prompt"):
            grounding = "intent"
        else:
            if output_path.is_file():
                try:
                    auto_cases = _load_existing_cases(output_path)
                except DatasetGenerationError:
                    _abort(
                        f"{auto_input_required} The existing dataset cannot supply valid case ids for matching traces."
                    )
            else:
                auto_cases = _generate_full(skill) if args.full else _generate_simple(skill)
            auto_evidence = _discover_auto_trace_evidence(
                skill_path, auto_cases, from_results=args.from_results, results_dir=args.results_dir
            )
            if auto_evidence[0]:
                grounding = "trace"
                refine_requested = True
            else:
                _abort(auto_input_required)

    if grounding == "intent" and not skill.get("eval_prompt"):
        _abort("--grounding intent requires author guidance in evals/EVAL.md or --prompt")

    trace_requested = grounding == "trace"
    trace_existing = trace_requested and output_path.is_file()
    # Collecting a trajectory writes the initial cases to the dataset, so a later --require-llm
    # failure has to put back what was there, as a trace failure does.
    restorable = trace_requested or (args.require_llm and refine_requested)
    original_dataset = output_path.read_bytes() if restorable and output_path.is_file() else None
    original_mode = stat.S_IMODE(output_path.stat().st_mode) if original_dataset is not None else None
    auto_authored_dataset = (
        json.loads(original_dataset) if auto_evidence is not None and original_dataset is not None else None
    )

    def restore_original_dataset() -> None:
        if not restorable:
            return
        if original_dataset is None:
            output_path.unlink(missing_ok=True)
            return
        if not output_path.is_file() or output_path.read_bytes() != original_dataset:
            output_path.write_bytes(original_dataset)
        if original_mode is not None and stat.S_IMODE(output_path.stat().st_mode) != original_mode:
            output_path.chmod(original_mode)

    skill["grounding"] = grounding
    if auto_evidence is not None:
        skill["_generation_auto_trace_skill_names"] = tuple(dict.fromkeys((skill_path.name, skill["name"])))
    skill["_generation_mode"] = "template_requested" if args.no_llm else "llm"
    skill["_generation_require_llm"] = args.require_llm
    print(f"Skill: {skill['name']}")
    print(f"  Description: {skill['description'][:80]}")
    print(f"  Scripts: {skill['scripts'] or ['none']}")
    if skill.get("eval_prompt"):
        print(f"  Eval guidance: {skill['eval_prompt_source']}")
    if grounding == "intent":
        source = skill.get("eval_prompt_source")
        is_prompt = args.prompt is not None and source and Path(str(source)).resolve() == Path(args.prompt).resolve()
        grounding_source = "prompt file" if is_prompt else "evals/EVAL.md"
        print(f"  Grounding: author intent from {grounding_source}")
    elif grounding == "trace":
        print("  Grounding: agent trace")
    else:
        print("  Grounding: SKILL.md")
    if args.full:
        if args.no_llm:
            mode_parts = ["full bucket set (template; negative when authored in EVAL.md)"]
        else:
            mode_parts = ["full bucket set (4 cases via LLM)"]
    else:
        mode_parts = ["simple (1 test case)"]
    if refine_requested:
        mode_parts.append("agent-refined")
    print(f"  Mode: {', '.join(mode_parts)}")

    authored_case_ids: set[str] = set()
    if trace_existing:
        cases = auto_cases if auto_cases is not None else _load_existing_cases(output_path)
        authored_case_ids = {case["id"] for case in cases}
        print(f"  Loaded {len(cases)} authored case(s) from {output_path}")
    elif auto_cases is not None:
        cases = auto_cases
    elif args.no_llm:
        cases = _generate_full(skill) if args.full else _generate_simple(skill)
    else:
        cases = asyncio.run(_generate_with_llm(skill, full=args.full))

    preserve_authored_trigger = args.require_llm and bool(authored_case_ids)
    print(f"\nPrepared {len(cases)} initial test case(s):")
    for case in cases:
        neg = " (negative)" if case.get("expected_skill") is None else ""
        print(f"  [{case['id']}]{neg} {case['question'][:70]}")

    # Step 2: Refine with agent trajectory (if --refine)
    trajectory_paths: dict[str, Path] = {}
    if refine_requested:
        print("\nRefining with agent trajectory...")

        discovered = (
            auto_evidence
            if auto_evidence is not None
            else _discover_trajectories(
                skill_path,
                from_results=args.from_results,
                results_dir=args.results_dir,
                return_sources=True,
            )
        )
        trajectories, trajectory_paths = discovered if isinstance(discovered, tuple) else (discovered, {})

        collection_error = ""
        if not trajectories:
            print("  No existing trajectory found.")
            if args.dry_run:
                collection_error = "--dry-run prevented collecting a trajectory"
            else:
                try:
                    collected = _run_agent_collect_trajectories(
                        skill_path,
                        cases,
                        results_dir=args.results_dir,
                        return_sources=True,
                        strict=trace_requested,
                        preserve_authored_trigger=preserve_authored_trigger,
                    )
                except DatasetGenerationError as exc:
                    collection_error = str(exc)
                    if trace_requested:
                        if not args.require_llm:
                            restore_original_dataset()
                        _abort(f"--grounding trace collection failed: {collection_error}")
                else:
                    trajectories, trajectory_paths = collected if isinstance(collected, tuple) else (collected, {})
                finally:
                    if args.require_llm:
                        # Harbor staged initial cases at the output path. Restore the original before processing any
                        # collected traces, even if collection failed. A successful run writes its final dataset below.
                        restore_original_dataset()

        if trajectories:
            matched_case_ids = {case["id"] for case in cases if case["id"] in trajectories}
            print(f"  Trajectory matched {len(matched_case_ids)}/{len(cases)} case(s)")
            if trace_requested and not matched_case_ids:
                restore_original_dataset()
                _abort("--grounding trace found trajectories, but none matched the dataset's case ids.")
            trajectory_paths = {
                case_id: path for case_id, path in trajectory_paths.items() if case_id in matched_case_ids
            }

            if args.no_llm:
                cases = _refine_from_trajectory_template(
                    cases,
                    trajectories,
                    skill=skill,
                    authored_case_ids=authored_case_ids,
                )
                print("  Applied template-based refinement from trajectory")
            else:
                cases = asyncio.run(
                    _refine_with_llm(
                        skill,
                        cases,
                        trajectories,
                        authored_case_ids=authored_case_ids,
                    )
                )
                print(f"  Refined {len(cases)} case(s) with LLM + trajectory")
            if auto_evidence is not None:
                for case in cases:
                    if case["id"] not in matched_case_ids:
                        _mark_case_for_review(case, "no matching retained trajectory for this case")
            skill["_generation_refined"] = True
        elif trace_requested:
            restore_original_dataset()
            cause = collection_error or "collection completed without producing a trajectory"
            _abort(f"--grounding trace requires a trajectory, but {cause}.")
        else:
            print("  No trajectory available — using initial cases as-is.")

    if auto_evidence is not None:
        authored_references = (
            {case["id"]: case.get("ground_truth") for case in normalize_dataset_entries(auto_authored_dataset)}
            if auto_authored_dataset is not None
            else {}
        )
        for case in cases:
            if _has_authored_ground_truth(authored_references.get(case["id"])):
                continue
            reason = _auto_trace_outcome_review_reason(case.get("ground_truth"), skill)
            if reason:
                case["ground_truth"] = ""
                _mark_case_for_review(case, f"{reason}; supply an independent outcome")

    if auto_authored_dataset is not None:
        cases = _preserve_auto_authored_cases(cases, auto_authored_dataset)

    generation = _generation_record(
        skill_path,
        mode=str(skill.get("_generation_mode", "template_requested")),
        grounding=grounding,
        skill=skill,
        prompt_path=Path(args.prompt) if args.prompt else None,
        trajectory_paths=trajectory_paths,
        cases=cases,
    )
    if auto_authored_dataset is not None and original_dataset is not None:
        generation["inputs"].append(
            {"kind": "dataset", "path": "evals/evals.json", "sha256": hashlib.sha256(original_dataset).hexdigest()}
        )
    dataset = _to_agentskills_dataset(
        skill["name"],
        cases,
        generation,
        preserve_authored_metadata=auto_authored_dataset is not None,
        preserve_authored_trigger=preserve_authored_trigger,
    )
    if isinstance(auto_authored_dataset, dict) and any(
        isinstance(auto_authored_dataset.get(key), list) for key in ("evals", "cases")
    ):
        root_metadata = {key: value for key, value in auto_authored_dataset.items() if key not in {"evals", "cases"}}
        dataset = {**root_metadata, **dataset}
    needs_review = sum(1 for case in cases if _case_needs_review(case))
    print(f"  {needs_review} case(s) flagged needs_review")

    _print_baseline_fairness_warnings(dataset, _script_file_names(skill), (skill["name"],))
    if args.dry_run:
        print("\nDry run — not saved.")
        print(json.dumps(dataset, indent=2))
        return DatasetGenerationResult(
            status="preview",
            path=output_path,
            dataset=dataset,
            cases_count=len(cases),
        )

    # Save
    _write_dataset(output_path, dataset)

    print(f"\nSaved: {output_path}")
    print(f"  {len(cases)} test case(s)")
    from skillevaluator.tier3.dataset_sufficiency import generation_coverage_summary
    from skillevaluator.tier3.harbor.report_data import summarize_dataset_entries

    composition = summarize_dataset_entries(dataset.get("evals", []))
    print(f"  {generation_coverage_summary(composition['total_tasks'], composition['negative_tasks'])}")
    if refine_requested:
        print(f"\nNext: skillevaluator evaluate {skill_path} --agents claude-code --env-mode docker")
    else:
        print(f"\nNext: skillevaluator evaluate {skill_path} --agents claude-code --env-mode docker")
        print(f"  Or refine with trajectory: skillevaluator create-eval-dataset {skill_path} --grounding trace")
    return DatasetGenerationResult(
        status="created",
        path=output_path,
        dataset=dataset,
        cases_count=len(cases),
    )


if __name__ == "__main__":
    try:
        main()
    except DatasetGenerationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
