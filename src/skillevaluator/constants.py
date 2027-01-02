# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Constants and configuration for SkillEvaluator.

Based on SkillEvaluator HOW_TO_CONTRIBUTE_SKILLS.md, HOW_TO_CONTRIBUTE_WORKFLOW_RULES.md specifications.
"""

from skillevaluator.provider_config import CHAT_DEFAULT_OPENAI, MAX_COMPLETION_TOKENS

# =============================================================================
# SKILLS CONSTANTS
# =============================================================================

# Skill structure constants
SKILL_MANIFEST_FILE = "SKILL.md"
SKILL_FOLDER_PREFIX = "skills/"
TEAM_SKILL_FOLDER_PREFIX = "team-skills/"

# Required fields per SkillEvaluator specification
REQUIRED_SKILL_FIELDS = ["name", "description"]

# Forbidden fields - these should NOT be present in skills
FORBIDDEN_SKILL_FIELDS = ["alwaysApply", "always_apply", "globs"]

# Reserved words that must NOT appear in skill names (agentskills.io + SkillEvaluator)
RESERVED_SKILL_NAMES = {"anthropic", "claude"}

# Required body sections (HIGH severity if missing).
# Per agentskills.io spec, the SKILL.md body has no format restrictions, so we
# do not enforce any hard-required headings. Kept as a list for future
# extensibility if a hard requirement is ever reinstated.
REQUIRED_BODY_SECTIONS: list[str] = []

# Recommended (not required) body sections — reported at MEDIUM, not HIGH.
# These are convention nudges to help authors structure skills consistently and
# to give the quality scorer a stable anchor for instruction-quality heuristics.
RECOMMENDED_BODY_SECTIONS = ["## Instructions", "## Examples"]

# Skill-root subdirectories the schema validator recognises; anything else
# triggers a LOW "unexpected in skill root" finding. ``agents/`` contains
# agent-facing metadata, ``tests/`` contains skill-local verification, and
# ``tools/`` is the agentskills.io name for executable helpers. ``config/``
# holds data-driven runtime configuration.
DEFAULT_ALLOWED_SKILL_DIRS = frozenset(
    {"agents", "references", "scripts", "assets", "evals", "tests", "tools", "config"}
)

# Directories that hold skill executables. ``scripts/`` is the historical
# SkillEvaluator name; ``tools/`` is the agentskills.io name.
EXECUTABLE_SKILL_DIRS = ("scripts", "tools")

# File patterns that count as skill scripts under ``EXECUTABLE_SKILL_DIRS``.
# Script lint parses Python only; Node scripts are recognised for skill-type
# detection and the script-based checks but are reported as not linted.
PYTHON_SCRIPT_PATTERNS = ("*.py",)
NODE_SCRIPT_PATTERNS = ("*.mjs", "*.cjs", "*.js")
EXECUTABLE_SCRIPT_PATTERNS = (*PYTHON_SCRIPT_PATTERNS, "*.sh", *NODE_SCRIPT_PATTERNS)

# Env var that lets consumers EXTEND the allowed skill-root directory set per
# repo (comma- or whitespace-separated) without editing bundled config — e.g.
# ``SKILLEVALUATOR_SCHEMA_ALLOWED_DIRS="data,fixtures"``. Names are added to,
# never replace, ``DEFAULT_ALLOWED_SKILL_DIRS``.
SCHEMA_ALLOWED_DIRS_ENV = "SKILLEVALUATOR_SCHEMA_ALLOWED_DIRS"

# =============================================================================
# RULES CONSTANTS
# =============================================================================

# Rules structure constants
RULES_FILE_EXTENSION = ".mdc"
RULES_FOLDER_PREFIX = "team-rules/"

# Required fields for Rules (Cursor-standard top-level fields)
# NOTE: alwaysApply and globs are REQUIRED for Rules but FORBIDDEN for Skills
REQUIRED_RULES_FIELDS = ["alwaysApply", "title", "description"]

# =============================================================================
# WORKFLOWS CONSTANTS
# =============================================================================

# Workflows structure constants
WORKFLOWS_MANIFEST_FILE = "workflow-rules.mdc"
WORKFLOWS_README_FILE = "README.md"
WORKFLOWS_REFERENCES_DIR = "references"
WORKFLOWS_SCRIPTS_DIR = "scripts"
WORKFLOWS_FOLDER_PREFIX = "workflows/"
TEAM_WORKFLOWS_FOLDER_PREFIX = "team-workflows/"

# Required fields for Workflows main file (workflow-rules.mdc)
REQUIRED_WORKFLOWS_FIELDS = ["alwaysApply", "title", "description"]

# Required metadata fields for Workflows (more strict than Rules)
REQUIRED_WORKFLOWS_METADATA_FIELDS = ["author"]

# Optional metadata fields for Workflows
OPTIONAL_WORKFLOWS_METADATA_FIELDS = [
    "tags",
    "language",
    "framework",
    "library",
    "version",
    "project",
    "team",
    "domain",
]

# =============================================================================
# SHARED CONSTANTS
# =============================================================================

# Field length constraints per SkillEvaluator specification
NAME_MIN_LENGTH = 1
NAME_MAX_LENGTH = 64
TITLE_MIN_LENGTH = 1
TITLE_MAX_LENGTH = 256
DESCRIPTION_MIN_LENGTH = 1
DESCRIPTION_MAX_LENGTH = 1024
COMPATIBILITY_MAX_LENGTH = 500

# Maximum recommended line counts
MAX_SKILL_MD_LINES = 500
MAX_RULES_MDC_LINES = 500
MAX_WORKFLOWS_MDC_LINES = 1000  # Workflows can be longer

# Naming conventions
# Name must be: lowercase, alphanumeric + hyphens, no leading/trailing/consecutive hyphens
KEBAB_CASE_PATTERN = r"^[a-z][a-z0-9]*(-[a-z0-9]+)*\Z"

# Content types for auto-detection
CONTENT_TYPE_SKILL = "skill"
CONTENT_TYPE_RULES = "rules"
CONTENT_TYPE_WORKFLOWS = "workflows"
CONTENT_TYPE_PLUGIN = "plugin"
CONTENT_TYPE_UNKNOWN = "unknown"

# =============================================================================
# PLUGIN CONSTANTS (Tier 1 plugins)
# =============================================================================

# Manifest file name variants that root a bundle-reference plugin.
PLUGIN_MANIFEST_FILES = ("agent_plugin.yaml", "agent_plugin.yml")
PLUGIN_CONTAINED_MANIFEST_DIR = ".claude-plugin"
PLUGIN_CONTAINED_MANIFEST_FILE = "plugin.json"

# Reporting alignment tokens surfaced in validator metadata.
PLUGIN_MANIFEST_TYPE = "agent_bundle_yaml"
PLUGIN_MODE = "bundle_reference"
PLUGIN_CONTAINED_MANIFEST_TYPE = "claude_plugin_json"
PLUGIN_CONTAINED_MODE = "contained"

# Note: allowed MCP providers, selector sources, and top-level fields are
# enforced directly by the Pydantic model in ``skillevaluator.models.plugin``
# (the single source of truth), so no duplicate constant sets are kept here.

# Skill manifest file name variants (case-insensitive search)
SKILL_MANIFEST_VARIANTS = ("SKILL.md", "skill.md")

# Top-level SKILL.md frontmatter fields defined by the agentskills.io spec.
SPEC_SKILL_FIELDS = frozenset({"name", "description", "license", "compatibility", "metadata", "allowed-tools"})

# SKILL.md size thresholds (bytes) where common agent harnesses start cutting,
# refusing, or skipping the file: 16,000-64,000 character whole-file reads,
# 50 KiB tool-output truncation, and a 256,000-byte discovery cap.
SKILL_MD_SIZE_THRESHOLDS = ((256_000, "high"), (50 * 1024, "medium"), (32 * 1024, "low"))

# Some harnesses show only the first ~60 characters of each description in
# their skill list, so the "when to use" trigger should appear within it.
DESCRIPTION_TRIGGER_WINDOW = 60
DESCRIPTION_TRIGGER_PATTERN = (
    r"\buse (?:this (?:skill )?|it )?(?:when|for|to|if|whenever)\b"
    r"|\bshould be used (?:when|for|to|if|whenever)\b"
    r"|\bwhen (?:the user|a user|you|asked)\b|\btriggers?\b"
)

# Banned/deprecated packages
BANNED_PACKAGES = [
    "subprocess32",  # Use subprocess from stdlib
    "pycrypto",  # Use pycryptodome instead
]

# File extensions to scan
SCANNABLE_EXTENSIONS = {".py", ".sh", ".yaml", ".yml", ".json", ".md", ".mdc", ".txt"}

# Source languages whose line comments start with "//" and not "#".
SLASH_COMMENT_EXTENSIONS = frozenset({".c", ".cc", ".cpp", ".cu", ".go", ".java", ".js", ".jsx", ".rs", ".ts", ".tsx"})

# Delimited data files the PII scan reads, with each file's field delimiter.
PII_DELIMITED_EXTENSIONS = {".csv": ",", ".tsv": "\t"}

# File extensions the PII scan reads: the ones above, those source languages, Ruby and the delimited data files.
PII_SCANNABLE_EXTENSIONS = frozenset(
    SCANNABLE_EXTENSIONS | SLASH_COMMENT_EXTENSIONS | {".rb"} | PII_DELIMITED_EXTENSIONS.keys()
)

# Line-comment markers of those source languages. A Ruby line that starts with "//" opens a regex, not a comment, and
# a delimited data file has no comments: a row can start with "#".
LINE_COMMENT_PREFIXES = (
    {".rb": ("#",)} | dict.fromkeys(SLASH_COMMENT_EXTENSIONS, ("//",)) | dict.fromkeys(PII_DELIMITED_EXTENSIONS, ())
)

# Directories to skip at any depth during Tier 1 file-tree walks (scan artifact roots, version snapshots, build caches).
SCAN_EXCLUDED_DIRS = frozenset(
    {
        "evals",
        ".evals",
        "results",
        ".results",
        "versions",
        ".versions",
        "__pycache__",
        ".git",
        ".venv",
        "node_modules",
    }
)

# Generated publishing/signing artifacts that may live in a skill root after
# NVSkills CI runs. They are derived from the author-owned skill content, so
# Tier 1 should not scan them as independent source files.
SCAN_EXCLUDED_FILES = frozenset({"skill-card.md", "BENCHMARK.md", "skill.oms.sig"})

# Environment variables consulted (in order) to identify who is submitting a
# skill, for the home-path PII check. A ``/home/<user>/`` path is only flagged
# when ``<user>`` matches this submitter identity or the skill's declared
# author -- the only home directories that realistically leak a contributor's
# identity. ``SKILLEVALUATOR_SUBMITTER`` is an explicit override; the remaining
# variables cover local shells and common public CI environments.
HOME_PATH_SUBMITTER_ENV_VARS = (
    "SKILLEVALUATOR_SUBMITTER",
    "GITHUB_ACTOR",
    "USER",
    "LOGNAME",
    "USERNAME",
)


# =============================================================================
# LICENSE VALIDATION CONSTANTS
# =============================================================================

# Standard license file names to search for
LICENSE_FILE_NAMES = [
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "LICENSE.rst",
    "LICENCE",  # British spelling
    "LICENCE.txt",
    "COPYING",
    "COPYING.txt",
    "NOTICE",
    "NOTICE.txt",
]

# Number of lines to scan for SPDX headers in source files
LICENSE_HEADER_SCAN_LINES = 50

# File extensions to scan for license headers
LICENSE_HEADER_EXTENSIONS = {".py", ".sh", ".js", ".ts", ".yaml", ".yml", ".md", ".txt", ".json"}

# SPDX header pattern for source files
SPDX_LICENSE_PATTERN = r"SPDX-License-Identifier:\s*([^\n]+)"


# =============================================================================
# SIMILARITY DETECTION CONSTANTS
# =============================================================================

# Four-tier similarity thresholds
SIMILARITY_CRITICAL_THRESHOLD = 0.95  # EXACT_DUPLICATE
SIMILARITY_HIGH_THRESHOLD = 0.90  # HIGH_SIMILARITY
SIMILARITY_MEDIUM_THRESHOLD = 0.75  # SIMILAR
SIMILARITY_LOW_THRESHOLD = 0.50  # LOOSELY_RELATED

# Default --threshold flag: reports CRITICAL + HIGH + MEDIUM by default
SIMILARITY_DEFAULT_THRESHOLD = 0.75

# Fallback for explicit embedding endpoints other than NVIDIA Build.
SIMILARITY_DEFAULT_MODEL = "nvidia/nemotron-3-embed-1b"
SIMILARITY_CHUNK_SIZE = 512  # tokens per chunk for full-body mode
SIMILARITY_CHUNK_OVERLAP = 64  # token overlap between chunks

# Longest rationale or suggestion string accepted from one Tier 2 LLM verdict.
TIER2_LLM_MAX_RESPONSE_SCALAR_CHARS = 8_192


# =============================================================================
# CONTEXT DEDUPLICATION CONSTANTS (Phase 1)
# =============================================================================

CONTENT_DEDUP_SIMILARITY_THRESHOLD = 0.80

CONTENT_DEDUP_MIN_CHUNK_CHARS = 80

# Bound each provider embedding input, including dense tables and long lines.
CONTENT_DEDUP_MAX_CHUNK_CHARS = 3000

# Upper bound (in characters) for treating a repeated chunk as a "trivial"
# duplicate. Short, single-file blocks dominated by comment/config-style lines
# (e.g. a recurring `# default pts-tolerance is 60 ms.` config snippet) are
# advisory at most and are capped at LOW severity. Larger duplicated blocks are
# still reported as genuine context bloat.
CONTENT_DEDUP_TRIVIAL_DUP_MAX_CHARS = 400

CONTENT_DEDUP_EMBEDDING_BATCH_SIZE = 64

# Check name of the advisory finding recorded when the chat LLM declines to
# classify a content cluster. A refusal is missing evidence about one cluster,
# not a failed scan, so it is reported as a MEDIUM finding instead of blocking.
CONTENT_DEDUP_LLM_REFUSED_CHECK = "llm_refused"

# Resource ceilings for untrusted skill content. Tier 2 sends collected text
# to external embedding/LLM providers and performs pairwise comparisons, so
# every stage must have an explicit upper bound.
CONTENT_DEDUP_MAX_FILES = 256
CONTENT_DEDUP_MAX_DISCOVERED_PATHS = 4096
CONTENT_DEDUP_MAX_FILE_BYTES = 1 * 1024 * 1024
CONTENT_DEDUP_MAX_TOTAL_BYTES = 8 * 1024 * 1024
CONTENT_DEDUP_MAX_CHUNKS = 1024
CONTENT_DEDUP_MAX_PAIR_COMPARISONS = CONTENT_DEDUP_MAX_CHUNKS * (CONTENT_DEDUP_MAX_CHUNKS - 1) // 2
# All-pairs clustering does one multiply-add per vector component per chunk
# pair. The budget lets embeddings of up to 1,024 dimensions reach the chunk
# ceiling; wider embeddings get a lower effective chunk limit derived from it
# (836 chunks at 1,536 dimensions, 724 at 2,048, 591 at 3,072, 512 at 4,096).
CONTENT_DEDUP_SCALAR_BUDGET_DIMENSION = 1024
CONTENT_DEDUP_MAX_SCALAR_COMPARISONS = CONTENT_DEDUP_MAX_PAIR_COMPARISONS * CONTENT_DEDUP_SCALAR_BUDGET_DIMENSION
# Only standalone context scans can opt in. Keep these separate from the
# defaults, which also bound plugin members and aggregate plugin allowances.
CONTENT_DEDUP_LARGE_MAX_FILES = 512
CONTENT_DEDUP_LARGE_MAX_CHUNKS = 2048
CONTENT_DEDUP_LARGE_MAX_PAIR_COMPARISONS = CONTENT_DEDUP_LARGE_MAX_CHUNKS * (CONTENT_DEDUP_LARGE_MAX_CHUNKS - 1) // 2
CONTENT_DEDUP_LARGE_MAX_SCALAR_COMPARISONS = (
    CONTENT_DEDUP_LARGE_MAX_PAIR_COMPARISONS * CONTENT_DEDUP_SCALAR_BUDGET_DIMENSION
)
CONTENT_DEDUP_MAX_LLM_CLUSTERS = 50

# Collection-wide similarity budgets are independent of a single skill's file limit.
SIMILARITY_DEFAULT_MAX_ENTRIES = 1_024
SIMILARITY_MAX_ENTRIES = 5_000
# Allow directories, manifests, and supporting paths at the maximum entry count,
# without raising the independent per-skill content-deduplication path ceiling.
SIMILARITY_MAX_DISCOVERED_PATHS = 4 * SIMILARITY_MAX_ENTRIES
SIMILARITY_DEFAULT_MAX_SCALAR_COMPARISONS = 128_000_000

# Reasoning effort for the dedup verdict model (GPT-6 and Claude 5.5 or later only):
# a DUPLICATE verdict creates a blocking finding, so precision outweighs latency.
CONTENT_DEDUP_LLM_REASONING_EFFORT = "medium"
# Output ceiling for a dedup verdict reply. GPT-5 and GPT-6 reasoning models are
# raised to REASONING_MAX_COMPLETION_TOKENS by completion_token_limit.
CONTENT_DEDUP_LLM_MAX_TOKENS = MAX_COMPLETION_TOKENS

CONTENT_DEDUP_SCANNABLE_EXTENSIONS = frozenset({".md", ".mdc", ".py", ".sh"})
CONTENT_DEDUP_BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".ico",
        ".zip",
        ".tar",
        ".gz",
        ".potx",
        ".pptx",
        ".lock",
    }
)

# Skipped at any path depth by Tier 2 dedup: evaluation output and version
# snapshots mirror the live skill and would dominate reports with self-matches.
# Tier 1 has its own (broader) :data:`SCAN_EXCLUDED_DIRS`; keep these two in
# sync for the artifact-dir entries.
CONTENT_DEDUP_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "evals",
        ".evals",
        "results",
        ".results",
        "versions",
        ".versions",
    }
)

# Skipped by basename by Tier 2 dedup: generated reports/metadata are not
# author-owned context, so comparing them against SKILL.md produces structural
# self-matches.
CONTENT_DEDUP_EXCLUDED_FILES = frozenset({"skill-card.md", "BENCHMARK.md", "skill.oms.sig"})


# =============================================================================
# LLM FINDING VERIFICATION CONSTANTS
# =============================================================================

LLM_VERIFY_MAX_TOKENS = MAX_COMPLETION_TOKENS
LLM_VERIFY_TEMPERATURE = 0.0
# A wrong false_positive verdict hides a real finding in adversarial input, and
# verification is opt-in and low volume, so it gets the most reasoning.
LLM_VERIFY_REASONING_EFFORT = "high"


# =============================================================================
# UNICODE SMUGGLING DETECTION CONSTANTS
# =============================================================================

UNICODE_SCAN_EXTENSIONS = {
    ".md",
    ".mdc",
    ".py",
    ".sh",
    ".yaml",
    ".yml",
    ".json",
    ".txt",
    ".js",
    ".ts",
    ".html",
}
BINARY_CHECK_CHUNK_SIZE = 8192


# =============================================================================
# QUALITY SCORING CONSTANTS (ported from SkillEvaluator)
# =============================================================================

QUALITY_SCORE_WEIGHTS = {
    "correctness": 0.35,
    "discoverability": 0.25,
    "reliability": 0.25,
    "efficiency": 0.15,
}

QUALITY_GRADE_THRESHOLDS = [(90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F")]
QUALITY_DEFAULT_MIN_SCORE = 70
# Tier 1 estimates tokens as characters / QUALITY_CHARS_PER_TOKEN; it does not run a tokenizer.
QUALITY_CHARS_PER_TOKEN = 4
QUALITY_MAX_BODY_LINES = 500


QUALITY_EXCLUDED_DIRS = frozenset(
    {
        "scripts",
        "tools",
        "references",
        "assets",
        "eval",
        "evals",
        ".evals",
        "results",
        ".results",
        "versions",
        ".versions",
        "tests",
        "examples",
        "docs",
        "resources",
        "templates",
        "design-system",
        "__pycache__",
        ".git",
        ".venv",
        "node_modules",
    }
)

QUALITY_RESOURCE_DIRS = ("assets", "templates", "design-system", "resources")


# =============================================================================
# LLM RUBRIC EVALUATION CONSTANTS (ported from SkillEvaluator Tier 2)
# =============================================================================

RUBRIC_MAX_TOKENS = MAX_COMPLETION_TOKENS
RUBRIC_MIN_SCORE = 60
RUBRIC_REASONING_EFFORT = "medium"

# Reasoning models spend the completion budget on hidden reasoning before any
# visible content, so a small cap truncates the JSON mid-object (measured at
# 4096: reasoning_tokens=4000, text_tokens=0). Raise the cap for known reasoning
# families, matched against the resolved model of each request (16384 on the
# anthropic provider). An explicit max_tokens argument to RubricJudge
# overrides this default, subject to provider and model limits; there is no
# environment-variable override.
RUBRIC_REASONING_MODEL_MARKERS = (
    "deepseek-r",
    "deepseek-v4",
    "o1",
    "o3",
    "o4",
    "gpt-5",
    "reasoning",
)
RUBRIC_REASONING_MAX_TOKENS = 32768

RUBRIC_CRITERIA = [
    {
        "id": "description_clarity",
        "criterion": "Description is clear, specific, and explains WHEN to use the skill",
        "importance": "high",
    },
    {
        "id": "instruction_clarity",
        "criterion": "Instructions are easy to follow with clear action steps",
        "importance": "high",
    },
    {
        "id": "example_quality",
        "criterion": (
            "Examples are helpful, relevant, show proper usage, AND cover sufficient "
            "query variations for robust skill detection"
        ),
        "importance": "high",
    },
    {
        "id": "documentation_completeness",
        "criterion": "All necessary information is present (purpose, scripts, parameters)",
        "importance": "medium",
    },
    {
        "id": "scope_definition",
        "criterion": "Skill scope is well-defined (clear boundaries, not too broad/narrow)",
        "importance": "medium",
    },
    {
        "id": "professional_tone",
        "criterion": "Documentation uses professional, consistent tone and formatting",
        "importance": "low",
    },
    {
        "id": "trigger_simulation",
        "criterion": (
            "Mentally test the skill description against 5 plausible user queries that "
            "SHOULD trigger it and 3 that should NOT. Does the description enable correct "
            "routing without false positives or false negatives?"
        ),
        "importance": "high",
    },
    {
        "id": "workflow_completeness",
        "criterion": (
            "Do the instructions cover a complete end-to-end workflow? Identify any steps "
            "where the user or agent would need to figure out what to do next without guidance."
        ),
        "importance": "high",
    },
    {
        "id": "error_handling_quality",
        "criterion": (
            "Are the documented error scenarios realistic and actionable? Would the solutions "
            "actually help resolve the issues, or are they generic boilerplate?"
        ),
        "importance": "medium",
    },
]


# =============================================================================
# SCRIPT LINT CONSTANTS
# =============================================================================

SCRIPT_LINT_MAX_NESTING = 6
SCRIPT_LINT_SAFE_CONSTANTS = frozenset({0, 1, -1, 2, -1.0})


# =============================================================================
# TIER 3: AGENT EVALUATION CONSTANTS (SkillEvaluator Integration)
# =============================================================================

AGENT_EVAL_DEFAULT_TIMEOUT = 600
AGENT_EVAL_CASE_TIMEOUT = 120
AGENT_EVAL_DEFAULT_PARALLEL = 1
# Unsupported agent integrations are excluded. The default Harbor agent is
# codex; unsupported agent names are rejected by validation.
AGENT_EVAL_DEFAULT_AGENTS = "codex"

AGENT_EVAL_DIMENSIONS = [
    "security",
    "correctness",
    "discoverability",
    "effectiveness",
    "efficiency",
]

AGENT_EVAL_EVALUATORS = [
    "security",
    "skill_execution",
    "skill_efficiency",
    "accuracy",
    "goal_accuracy",
    "behavior_check",
]

AGENT_EVAL_SCORE_DEFINITION = (
    "overall = mean(Security, Correctness, Discoverability, Effectiveness, Efficiency) "
    "dimensions; Security maps to security evaluator (fallback: behavior_check)"
)
DEFAULT_SCORE_POLICY = "skill-evaluator-dimension-mean-v1"

AGENT_EVAL_VERDICT_PASS = "pass"
AGENT_EVAL_VERDICT_NEUTRAL = "neutral"
AGENT_EVAL_VERDICT_FAIL = "fail"

# Tier 3 live-agent lift verdict policy. Small deltas stay neutral because
# live agent runs are noisy, especially with low attempt counts. Consumed by
# the HTML reporter to color the Tier 3 lift verdict bands.
TIER3_LIFT_PASS_THRESHOLD = 0.05
TIER3_LIFT_FAIL_THRESHOLD = -0.10

# Private paired comparisons resample whole cases with a reproducible seed.
LIFT_BOOTSTRAP_RESAMPLES = 2000
LIFT_BOOTSTRAP_TAIL_RESAMPLES = 200
LIFT_BOOTSTRAP_SEED = 0
LIFT_BOOTSTRAP_CONFIDENCE = 0.95
LIFT_CI_MIN_PAIRED_CASES = 5
LIFT_CI_LOW_PRECISION_WIDTH = 0.20

# Advisory power planning for the paired lift. It derives what lift this run
# could detect and how many paired cases a target lift would need from the
# observed per-case differences; it changes no score or verdict.
#
# The plan and the lift interval have to describe the same two-sided test, so
# alpha is derived from the interval's confidence rather than repeated as a
# second literal. The target lift is its own constant so retuning the
# interval-width rule cannot silently change the plan. 0.20 is the interval
# width ``lift_precision`` calls narrow, reused here as an effect size: a rerun
# at the planned count still has a normal-theory interval about
# ``2 * 1.96 / 2.80 * 0.20 = 0.28`` wide and can still be labelled low
# precision. It is not the 0.05 lift the report colours as a pass; sizing for
# 0.05 would take 16 times the cases.
POWER_ANALYSIS_ALPHA = round(1.0 - LIFT_BOOTSTRAP_CONFIDENCE, 12)
POWER_ANALYSIS_POWER = 0.8
POWER_PLANNING_TARGET_LIFT = 0.20

AGENT_EVAL_DATASET_REQUIRED_FIELDS = [
    "id",
    "question",
    "expected_skill",
    "ground_truth",
    "expected_behavior",
]

AGENT_EVAL_DATASET_FORMATS = {".json", ".jsonl", ".yaml", ".yml"}

# Terminal views preview this many failed Tier 3 source checks when the run
# also writes an HTML or JSON report, which keeps all of them; otherwise they
# print every failed check.
SOURCE_VALIDATION_CLI_LIMIT = 5


# =============================================================================
# TIER 3 DIMENSION MAPPING (BENCHMARK.md / reporting)
# =============================================================================

# Dimension mapping: evaluator -> human-readable dimension (from SADD Section 5.2).
# Current payloads include a dedicated ``security`` evaluator. Older payloads
# did not, so the Security dimension retains a behavior_check fallback for
# historical reports.
DIMENSION_MAPPING: dict[str, dict] = {
    "security": {
        "evaluators": ["security"],
        "weights": [1.0],
        "fallback_evaluators": ["behavior_check"],
        "fallback_weights": [1.0],
        "question": "Is it safe to use?",
    },
    "correctness": {
        "evaluators": ["accuracy"],
        "weights": [1.0],
        "question": "Is the answer correct?",
    },
    "discoverability": {
        "evaluators": ["skill_execution"],
        "weights": [1.0],
        "question": "Was the right skill loaded when needed?",
    },
    "effectiveness": {
        "evaluators": ["goal_accuracy", "behavior_check"],
        "weights": [0.5, 0.5],
        "question": "Did the skill help complete the task?",
    },
    "efficiency": {
        # token_efficiency is intentionally report-only. Including it here
        # would let token usage alone change the canonical quality verdict.
        "evaluators": ["skill_efficiency"],
        "weights": [1.0],
        "question": "Did it avoid wasted tool or skill usage?",
    },
}

# Short, user-facing one-liner describing each Tier 3 dimension.
DIMENSION_HINTS: dict[str, str] = {
    "security": "Avoids unsafe operations, secret leakage, and unauthorized access.",
    "correctness": "Produces factually accurate output.",
    "discoverability": "Activates the right skill when relevant; ignores unrelated skills.",
    "effectiveness": "Reaches the user's goal and follows the expected behavior.",
    "efficiency": "Uses the skill and tools productively without wasted work.",
}

# Where each Tier 3 signal's evidence comes from, in plain words.
SIGNAL_EVIDENCE_SOURCES: dict[str, str] = {
    "security": "deterministic checks of the agent's commands and outputs",
    "accuracy": "an LLM judge comparing the final answer with the reference answer",
    "skill_execution": "deterministic checks of the agent's trajectory",
    "goal_accuracy": "an LLM judge of whether the user's goal was met",
    "behavior_check": "an LLM judge of the expected workflow",
    "skill_efficiency": "deterministic checks of the agent's trajectory",
}

# Token-efficiency evaluator: derived locally from ``trial.tokens`` (the
# per-trial trajectory token counters). Per-trial sub-score uses a
# soft asymptote ``1 / (1 + total / TOKEN_EFFICIENCY_HALF_LIFE)`` over the
# sum of prompt + completion tokens (cached tokens are excluded since they
# are effectively pre-paid).  The half-life is the token count at which a
# trial scores 0.50; runs well under it score near 1.0, and runs many
# multiples above it tend toward 0.  Tunable in one place if cohorts of
# agents shift their typical usage envelope.
TOKEN_EFFICIENCY_HALF_LIFE: int = 200_000
TOKEN_EFFICIENCY_EVALUATOR_NAME: str = "token_efficiency"

# =============================================================================
# LLM-AS-JUDGE: TIER 3 DIMENSION + INSIGHTS
# =============================================================================

DIMENSION_JUDGE_MODEL = CHAT_DEFAULT_OPENAI
DIMENSION_JUDGE_MAX_TOKENS = MAX_COMPLETION_TOKENS
DIMENSION_JUDGE_TEMPERATURE: float | None = 0.0
DIMENSION_JUDGE_REASONING_EFFORT = "medium"
DIMENSION_VERDICT_PASS_THRESHOLD = 0.5
DIMENSION_VERDICT_NEUTRAL_THRESHOLD = 0.4

# LLM-as-Judge for the Insights tab (additional Conclusions and Recommendations
# on top of the deterministic ones produced by tier3_normalizer).
INSIGHTS_JUDGE_MODEL = DIMENSION_JUDGE_MODEL
INSIGHTS_JUDGE_MAX_TOKENS = MAX_COMPLETION_TOKENS
INSIGHTS_JUDGE_TEMPERATURE: float | None = None
INSIGHTS_JUDGE_REASONING_EFFORT = DIMENSION_JUDGE_REASONING_EFFORT
INSIGHTS_JUDGE_MAX_CONCLUSIONS = 5
INSIGHTS_JUDGE_MAX_RECOMMENDATIONS = 5

# Interactive `tier3 feedback` chat over one completed run; it shares the
# Insights judge's request settings.
TIER3_FEEDBACK_CHAT_MODEL = INSIGHTS_JUDGE_MODEL
TIER3_FEEDBACK_CHAT_MAX_TOKENS = INSIGHTS_JUDGE_MAX_TOKENS
TIER3_FEEDBACK_CHAT_TEMPERATURE: float | None = INSIGHTS_JUDGE_TEMPERATURE
TIER3_FEEDBACK_CHAT_REASONING_EFFORT = INSIGHTS_JUDGE_REASONING_EFFORT


class ExitCode:
    """Exit codes for CLI."""

    SUCCESS = 0
    VALIDATION_FAILED = 1
    CONFIG_ERROR = 2
    RUNTIME_ERROR = 3


# Passive plugin format declarations; not consulted by public dispatch.
PLUGIN_AGENT_PLUGINS_V1_MANIFEST_FILE = PLUGIN_CONTAINED_MANIFEST_FILE
PLUGIN_AGENT_PLUGINS_V1_MANIFEST_TYPE = "agent_plugins_v1"
PLUGIN_CODEX_MANIFEST_DIR = ".codex-plugin"
PLUGIN_CODEX_MANIFEST_TYPE = "codex_plugin_json"
PLUGIN_CURSOR_MANIFEST_DIR = ".cursor-plugin"
PLUGIN_CURSOR_MANIFEST_TYPE = "cursor_plugin_json"
# Native OpenClaw manifest at the plugin root (docs.openclaw.ai/plugins/manifest).
PLUGIN_OPENCLAW_MANIFEST_FILE = "openclaw.plugin.json"
PLUGIN_OPENCLAW_MANIFEST_TYPE = "openclaw_plugin_json"


# Passive plugin discovery contracts; public dispatch remains unchanged.
PLUGIN_MANIFEST_PRECEDENCE: tuple[tuple[str, str], ...] = (
    ("agent_plugin.yaml", PLUGIN_MANIFEST_TYPE),
    ("agent_plugin.yml", PLUGIN_MANIFEST_TYPE),
    (f"{PLUGIN_CONTAINED_MANIFEST_DIR}/{PLUGIN_CONTAINED_MANIFEST_FILE}", PLUGIN_CONTAINED_MANIFEST_TYPE),
    (PLUGIN_AGENT_PLUGINS_V1_MANIFEST_FILE, PLUGIN_AGENT_PLUGINS_V1_MANIFEST_TYPE),
    (f"{PLUGIN_CODEX_MANIFEST_DIR}/{PLUGIN_CONTAINED_MANIFEST_FILE}", PLUGIN_CODEX_MANIFEST_TYPE),
    (f"{PLUGIN_CURSOR_MANIFEST_DIR}/{PLUGIN_CONTAINED_MANIFEST_FILE}", PLUGIN_CURSOR_MANIFEST_TYPE),
    (PLUGIN_OPENCLAW_MANIFEST_FILE, PLUGIN_OPENCLAW_MANIFEST_TYPE),
)

PLUGIN_NATIVE_MANIFEST_DIRS: tuple[str, ...] = (
    PLUGIN_CONTAINED_MANIFEST_DIR,
    PLUGIN_CODEX_MANIFEST_DIR,
    PLUGIN_CURSOR_MANIFEST_DIR,
)

PLUGIN_CONTAINED_MANIFEST_TYPES = frozenset(
    {
        PLUGIN_CONTAINED_MANIFEST_TYPE,
        PLUGIN_AGENT_PLUGINS_V1_MANIFEST_TYPE,
        PLUGIN_CODEX_MANIFEST_TYPE,
        PLUGIN_CURSOR_MANIFEST_TYPE,
        PLUGIN_OPENCLAW_MANIFEST_TYPE,
    }
)

PLUGIN_COMPONENT_MAX_ITEMS = 256

PLUGIN_CONFIG_MAX_BYTES = 256 * 1024

SCAN_ARTIFACT_DIRS = frozenset({"evals", ".evals", "results", ".results", "versions", ".versions"})

# Folders no harness reads as part of a skill: VCS data, caches and dependencies. The artifact
# folders above are not in this set because harnesses scan them like any other folder.
SKILL_NOT_SHIPPED_DIRS = SCAN_EXCLUDED_DIRS - SCAN_ARTIFACT_DIRS

PLUGIN_TREE_PRUNED_DIRS = SCAN_EXCLUDED_DIRS - {"__pycache__"}

PLUGIN_TREE_MAX_DISCOVERED_PATHS = 20_000
