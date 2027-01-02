# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Script Lint Validator — AST-based advisory checks for skill scripts.

Ported from SkillEvaluator lint_skill_scripts.py. These are ADVISORY checks
for code style and maintainability — they produce warnings but never
fail validation.

Checks performed per .py file in scripts/ or tools/:
  - Flat script (no function definitions)
  - Deep nesting (> 6 levels of control flow)
  - Magic numbers (raw numeric constants)
  - Missing shebang line
  - Missing input validation
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

from skillevaluator.constants import (
    EXECUTABLE_SKILL_DIRS,
    NODE_SCRIPT_PATTERNS,
    PYTHON_SCRIPT_PATTERNS,
    SCRIPT_LINT_MAX_NESTING,
    SCRIPT_LINT_SAFE_CONSTANTS,
)
from skillevaluator.logging_config import get_logger
from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.validators.base import ValidatorBase

logger = get_logger(__name__)

_NESTING_NODES = (
    ast.If,
    ast.For,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.Match,
    ast.AsyncFor,
    ast.AsyncWith,
)


def _calculate_nesting_depth(tree: ast.AST, source: str) -> int:
    """Calculate maximum nesting depth of control flow statements in *tree*, parsed from *source*."""
    elif_starts = _elif_starts(source)
    max_depth = 0
    pending = [(tree, 0)]
    while pending:
        node, depth = pending.pop()
        if isinstance(node, _NESTING_NODES):
            depth += 1
            max_depth = max(max_depth, depth)
        # Expression depth can exceed Python's call stack even when control flow is shallow.
        pending.extend(
            (child, depth - 1 if _is_elif(node, child, elif_starts) else depth) for child in ast.iter_child_nodes(node)
        )
    return max_depth


def _elif_starts(source: str) -> set[tuple[int, int]]:
    """Return the (line, column) of every ``elif`` keyword in *source*.

    Only whitespace can precede the keyword on its line, so the column equals the AST's UTF-8 byte offset.
    """
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return {token.start for token in tokens if token.type == tokenize.NAME and token.string == "elif"}


def _is_elif(node: ast.AST, child: ast.AST, elif_starts: set[tuple[int, int]]) -> bool:
    """Python stores ``elif`` and an ``if`` alone inside ``else:`` the same way; only the keyword tells them apart."""
    return (
        isinstance(node, ast.If)
        and isinstance(child, ast.If)
        and node.orelse == [child]
        and (child.lineno, child.col_offset) in elif_starts
    )


def _nested_bodies(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """Return the statement blocks inside a class or a compound statement, never a function's body."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    blocks = [getattr(stmt, field, None) for field in ("body", "orelse", "finalbody")]
    blocks += [handler.body for handler in getattr(stmt, "handlers", [])]
    blocks += [case.body for case in getattr(stmt, "cases", [])]
    return [block for block in blocks if isinstance(block, list)]


# Checks for a script that is run from the command line. They do not apply to an imported helper.
_COMMAND_LINE_CHECKS = frozenset({"flat_script", "missing_shebang", "no_input_validation"})

# Nodes a constant expression is built from: literals, arithmetic and literal containers.
_CONSTANT_EXPRESSION_NODES = (
    ast.Constant,
    ast.UnaryOp,
    ast.BinOp,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.operator,
    ast.unaryop,
    ast.expr_context,
)


def _is_upper_target(target: ast.expr) -> bool:
    """Whether *target* is an UPPER_CASE name, or a tuple or list of them (``WIDTH, HEIGHT = 800, 600``)."""
    if isinstance(target, (ast.Tuple, ast.List)):
        return bool(target.elts) and all(_is_upper_target(element) for element in target.elts)
    return isinstance(target, ast.Name) and target.id.isupper()


def _named_constant_values(tree: ast.AST) -> set[int]:
    """Return the ids of numbers assigned to UPPER_CASE names at module or class level.

    The value may be a constant expression such as ``24 * 60 * 60`` or ``(1, 2, 4)``; a value
    with a name, call or other expression in it does not count. Assignments under ``if``,
    ``try``, ``with`` or loop blocks at that level count too; function bodies do not.
    """
    named: set[int] = set()
    bodies = [tree.body] if isinstance(tree, ast.Module) else []
    while bodies:
        for stmt in bodies.pop():
            bodies.extend(_nested_bodies(stmt))
            if isinstance(stmt, ast.Assign):
                targets, value = stmt.targets, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                targets, value = [stmt.target], stmt.value
            else:
                continue
            if not all(_is_upper_target(t) for t in targets):
                continue
            nodes = list(ast.walk(value))
            if all(isinstance(node, _CONSTANT_EXPRESSION_NODES) for node in nodes):
                named.update(id(node) for node in nodes if isinstance(node, ast.Constant))
    return named


def _has_magic_numbers(tree: ast.AST) -> bool:
    """Check if the AST contains magic number constants outside named constants."""
    named = _named_constant_values(tree)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and node.value not in SCRIPT_LINT_SAFE_CONSTANTS
            and id(node) not in named
        ):
            return True
    return False


def _count_functions(tree: ast.AST) -> int:
    """Count function definitions in the AST."""
    return sum(1 for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))


def _has_main_guard(tree: ast.Module) -> bool:
    """Whether *tree* has an ``if __name__ == "__main__"`` block."""
    return any(
        isinstance(stmt, ast.If)
        and any(isinstance(node, ast.Name) and node.id == "__name__" for node in ast.walk(stmt.test))
        and any(isinstance(node, ast.Constant) and node.value == "__main__" for node in ast.walk(stmt.test))
        for stmt in ast.walk(tree)
    )


def _same_directory_imports(tree: ast.Module, script: Path) -> set[Path]:
    """Return the paths of the modules that *script*, parsed as *tree*, can import from its own directory.

    Counts ``import helper``, ``from helper import x``, ``from .helper import x``, ``from . import helper``
    and the same through the directory name (``from scripts.helper import x``). Other dotted names, such
    as ``from google.cloud import storage``, belong to a package elsewhere. The files may not exist.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level <= 1:
            prefix = f"{node.module}." if node.module else ""
            names.update([node.module or "", *(prefix + alias.name for alias in node.names)])
    names = {name.removeprefix(f"{script.parent.name}.") for name in names} - {"", script.stem}
    return {script.with_name(f"{name}.py") for name in names if "." not in name}


def _has_input_validation(content: str) -> bool:
    """Heuristic check for input validation patterns."""
    return any(
        p in content
        for p in [
            "if len(sys.argv)",
            "argparse",
            "click",
            "typer",
            "ValueError",
            "raise",
        ]
    )


class ScriptLintValidator(ValidatorBase):
    """Advisory AST-based linter for skill scripts/ directories.

    All findings are MEDIUM/LOW severity — they produce warnings but
    never fail validation. Lint remains advisory and separate from quality
    scores.
    """

    @property
    def name(self) -> str:
        return "Script Lint (Advisory)"

    @property
    def description(self) -> str:
        return "AST-based code quality checks for skill scripts"

    def validate(self, skill_path: Path) -> ValidationResult:
        """Lint scripts in a skill directory or folder of skills."""
        if self._is_skill_directory(skill_path):
            return self._lint_skill(skill_path)
        return self._lint_folder(skill_path)

    def _lint_folder(self, root: Path) -> ValidationResult:
        skill_dirs = self._find_all_skills(root)
        result = ValidationResult(
            validator_name="SCRIPT_LINT",
            validator_description=self.description,
        )
        if not skill_dirs:
            result.add_success(check_name="lint", message="No skills found to lint")
            return result
        labels = self._member_labels(root, skill_dirs)
        for sd in skill_dirs:
            sub = self._lint_skill(sd)
            if not sub.gate_failures:
                for finding in sub.findings:
                    finding.metadata.update(
                        collection_skill=labels[sd],
                        collection_skill_path=sd.resolve().relative_to(root.resolve()).as_posix(),
                    )
            result.merge_with_prefix(sub, labels[sd])
        return result

    def _lint_skill(self, skill_path: Path) -> ValidationResult:
        """Lint all Python scripts in a skill's scripts/ or tools/ directory."""
        result = ValidationResult(
            validator_name="SCRIPT_LINT",
            validator_description=self.description,
        )
        py_files: list[Path] = []
        node_files: list[Path] = []
        for dirname in EXECUTABLE_SKILL_DIRS:
            directory = skill_path / dirname
            if directory.is_dir():
                for pattern in PYTHON_SCRIPT_PATTERNS:
                    py_files.extend(sorted(directory.glob(pattern)))
                for pattern in NODE_SCRIPT_PATTERNS:
                    node_files.extend(sorted(directory.glob(pattern)))
        not_linted = f"{len(node_files)} Node script(s) not linted (script lint parses Python only)"
        suffix = f"; {not_linted}" if node_files else ""
        if not py_files:
            if not any((skill_path / dirname).is_dir() for dirname in EXECUTABLE_SKILL_DIRS):
                result.add_success(check_name="lint", message="No scripts/ or tools/ directory found")
            else:
                result.add_success(check_name="lint", message=f"No Python scripts found in scripts/ or tools/{suffix}")
            return result

        # Whether a script is a helper is known only once every script has been read, so its
        # command-line findings are left out afterwards. No text or syntax tree is kept until then.
        linted = ValidationResult()
        imported: set[Path] = set()
        guarded: set[Path] = set()
        unparsed = [script for script in py_files if not self._lint_script(script, linted, imported, guarded)]
        helpers = {str(script) for script in imported - guarded}
        for finding in linted.findings:
            if finding.check_name not in _COMMAND_LINE_CHECKS or finding.file_path not in helpers:
                result.add_finding(finding)
        unparsed_paths = ", ".join(script.relative_to(skill_path).as_posix() for script in unparsed)

        if not result.findings:
            checked = len(py_files) - len(unparsed)
            message = (
                f"Checked {checked} script(s); skipped {len(unparsed)} due to syntax errors: {unparsed_paths}"
                if unparsed
                else f"All {checked} script(s) passed lint checks"
            )
            result.add_success(check_name="lint", message=f"{message}{suffix}")
            return result

        # Informational findings survive folder aggregation and the JSON report
        # without adding another completed check.
        if unparsed:
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.INFO,
                    check_name="python_scripts_not_parsed",
                    message=f"{len(unparsed)} Python script(s) not linted due to syntax errors: {unparsed_paths}",
                    file_path=str(unparsed[0]),
                )
            )
        if node_files:
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.INFO,
                    check_name="node_scripts_not_linted",
                    message=not_linted,
                    file_path=node_files[0].parent.name,
                )
            )
        return result

    def _lint_script(self, script: Path, result: ValidationResult, imported: set[Path], guarded: set[Path]) -> bool:
        """Run lint checks and return False only for a syntax error.

        Adds the modules that the script imports from its directory to *imported*, and the script
        itself to *guarded* when it has a main guard.
        """
        try:
            content = script.read_text(encoding="utf-8")
        except Exception as e:
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.MEDIUM,
                    check_name="read_error",
                    message=f"Cannot read file: {e}",
                    file_path=str(script),
                )
            )
            return True

        source = content.removeprefix("\ufeff")
        try:
            tree = ast.parse(source, filename=script.name)
        except SyntaxError:
            return False
        except RecursionError:
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.MEDIUM,
                    check_name="parser_limit",
                    message="Cannot lint file: Python parser recursion limit exceeded",
                    file_path=str(script),
                    suggestion="Split complex expressions into smaller intermediate values",
                )
            )
            return True

        imported |= _same_directory_imports(tree, script)
        if _has_main_guard(tree):
            guarded.add(script)

        fname = script.name
        # A package's __init__.py is imported, not run, so the command-line checks do not apply.
        is_package_init = fname == "__init__.py"

        if not is_package_init and _count_functions(tree) == 0:
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.MEDIUM,
                    check_name="flat_script",
                    message=f"{fname} has no function definitions (flat script)",
                    file_path=str(script),
                    suggestion="Wrap logic in functions for maintainability and testability",
                )
            )

        depth = _calculate_nesting_depth(tree, source)
        if depth > SCRIPT_LINT_MAX_NESTING:
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.MEDIUM,
                    check_name="deep_nesting",
                    message=f"{fname} has deeply nested code (depth {depth}, max {SCRIPT_LINT_MAX_NESTING})",
                    file_path=str(script),
                    suggestion="Refactor into smaller functions to reduce complexity",
                )
            )

        if _has_magic_numbers(tree):
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.LOW,
                    check_name="magic_numbers",
                    message=f"{fname} contains magic numbers",
                    file_path=str(script),
                    suggestion="Extract magic numbers to named constants",
                )
            )

        shebang_warning = None
        if content.startswith("\ufeff#!"):
            shebang_warning = (
                f"{fname} shebang is preceded by a UTF-8 BOM and will be ignored",
                "Save the file as UTF-8 without a BOM",
            )
        elif not content.startswith("#!"):
            shebang_warning = (f"{fname} missing shebang line", "Add: #!/usr/bin/env python3")

        if shebang_warning and not is_package_init:
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.LOW,
                    check_name="missing_shebang",
                    message=shebang_warning[0],
                    file_path=str(script),
                    suggestion=shebang_warning[1],
                )
            )

        if not is_package_init and not _has_input_validation(content):
            result.add_finding(
                Finding(
                    category="SCRIPT_LINT",
                    severity=Severity.LOW,
                    check_name="no_input_validation",
                    message=f"{fname} may lack input validation",
                    file_path=str(script),
                    suggestion="Add argument checks and raise descriptive errors",
                )
            )
        return True
