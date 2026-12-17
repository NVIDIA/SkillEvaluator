# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Context deduplication validator.

Orchestrates the full pipeline: collect → chunk → embed → cluster → LLM analyze → report.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING

from skillevaluator.constants import (
    CONTENT_DEDUP_EMBEDDING_BATCH_SIZE,
    CONTENT_DEDUP_LARGE_MAX_CHUNKS,
    CONTENT_DEDUP_LARGE_MAX_FILES,
    CONTENT_DEDUP_LARGE_MAX_PAIR_COMPARISONS,
    CONTENT_DEDUP_LARGE_MAX_SCALAR_COMPARISONS,
    CONTENT_DEDUP_LLM_MAX_TOKENS,
    CONTENT_DEDUP_LLM_REASONING_EFFORT,
    CONTENT_DEDUP_LLM_REFUSED_CHECK,
    CONTENT_DEDUP_MAX_CHUNKS,
    CONTENT_DEDUP_MAX_LLM_CLUSTERS,
    CONTENT_DEDUP_MAX_SCALAR_COMPARISONS,
    CONTENT_DEDUP_SIMILARITY_THRESHOLD,
    CONTENT_DEDUP_TRIVIAL_DUP_MAX_CHARS,
)
from skillevaluator.deduplication.intra_skill import llm_analyzer
from skillevaluator.deduplication.intra_skill.llm_analyzer import (
    SYSTEM_PROMPT,
    analyze_cluster,
    build_user_prompt,
    verdict_to_severity,
)
from skillevaluator.deduplication.intra_skill.semantic_clustering import ContentCluster, build_clusters
from skillevaluator.deduplication.utils.chunker import ChunkCountLimitError, ContentChunk, chunk_file
from skillevaluator.deduplication.utils.skill_collector import CollectedFile, SkillCollectionError, collect_files
from skillevaluator.embedding.client import EmbeddingClient, SimilarityConfigError, validate_embedding_vector
from skillevaluator.inference import LLMClient, LLMClientError, LLMClientRefusedError
from skillevaluator.inference.diagnostics import llm_failure_diagnostic, safe_llm_labels, safe_llm_model
from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.utils.tier2_paths import safe_path_label
from skillevaluator.validators.base import ValidatorBase

if TYPE_CHECKING:
    from skillevaluator.deduplication.plugin.context_budget import ContextWorkBudget

logger = logging.getLogger(__name__)


# A line that is a comment (#, ;, //, --, !) or a `key = value` / `key: value`
# config assignment. Used to recognize repeated config/comment snippets.
_COMMENT_PREFIXES = ("#", ";", "//", "--", "!")
_CONFIG_KV_RE = re.compile(r"^[\w.\-/]+\s*[=:]\s*\S")
# One cluster may hold every chunk of a default scan. The large-skill
# option leaves this and the other paid review limits unchanged.
CONTENT_DEDUP_MAX_CLUSTER_MEMBERS = CONTENT_DEDUP_MAX_CHUNKS
CONTENT_DEDUP_MAX_TOTAL_LLM_PROMPT_CHARS = 1_000_000
# Most member locations and source files named in one finding message. The
# rest are counted, so a finding for a 1,024-member cluster stays a few kilobytes.
_MAX_REPORTED_LOCATIONS = 64

# Scan label recorded when a work limit stops duplicate analysis early.
_WORK_LIMIT_SCAN = "context-deduplication"


def effective_chunk_limit(
    vector_dimension: int, max_scalar_comparisons: int | None = None, *, max_chunks: int = CONTENT_DEDUP_MAX_CHUNKS
) -> int:
    """Return the most chunks whose all-pairs comparison fits the scalar-work budget."""
    if max_scalar_comparisons is None:
        max_scalar_comparisons = CONTENT_DEDUP_MAX_SCALAR_COMPARISONS
    if type(vector_dimension) is not int or vector_dimension <= 0:
        raise ValueError("vector dimension must be a positive integer")
    if type(max_scalar_comparisons) is not int or max_scalar_comparisons <= 0:
        raise ValueError("scalar comparison budget must be a positive integer")
    pair_budget = max_scalar_comparisons // vector_dimension
    # Largest n with n * (n - 1) / 2 <= pair_budget, in exact integer arithmetic.
    scalar_limited_chunks = (1 + math.isqrt(1 + 8 * pair_budget)) // 2
    return min(max_chunks, scalar_limited_chunks)


def _is_comment_or_config_line(line: str) -> bool:
    """Return True for comment lines or simple ``key=value``/``key: value`` config lines."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith(_COMMENT_PREFIXES):
        return True
    return bool(_CONFIG_KV_RE.match(stripped))


def _chunk_is_short_config(chunk: ContentChunk) -> bool:
    """Return True if a chunk is a short block dominated by comment/config-style lines.

    The chunk's own heading line and code-fence markers are ignored; a chunk
    qualifies when at least 60% of the remaining content lines look like
    comments or config assignments (or there are none beyond the heading).
    """
    if chunk.char_count > CONTENT_DEDUP_TRIVIAL_DUP_MAX_CHARS:
        return False
    content_lines = [
        stripped
        for raw in chunk.text.splitlines()
        if (stripped := raw.strip()) and stripped != chunk.heading and not stripped.startswith(("```", "~~~"))
    ]
    if not content_lines:
        return True
    config = sum(1 for line in content_lines if _is_comment_or_config_line(line))
    return config / len(content_lines) >= 0.6


def _is_trivial_intra_file_duplicate(cluster: ContentCluster) -> bool:
    """Return True for single-file duplicates made only of short comment/config chunks.

    These are legitimately-repeated config snippets (the same comment line
    recurring inside one reference file), not the cross-file context bloat that
    deduplication is meant to surface, so they should not be a HIGH finding.
    """
    if cluster.cross_file:
        return False
    return all(_chunk_is_short_config(member) for member in cluster.members)


def _cluster_location_text(cluster: ContentCluster) -> tuple[str, str]:
    """Return the finding scope and member location list, bounded in length."""
    distinct_files = sorted({c.source_file for c in cluster.members})
    if len(distinct_files) == 1:
        scope = f"within {distinct_files[0]}"
    else:
        scope = f"across {' and '.join(distinct_files[:_MAX_REPORTED_LOCATIONS])}"
        if (omitted_files := len(distinct_files) - _MAX_REPORTED_LOCATIONS) > 0:
            scope += f" and {omitted_files} more file{'s' if omitted_files != 1 else ''}"

    locations = [
        f'"{c.heading}" in {c.source_file} (lines {c.start_line}-{c.end_line})'
        for c in cluster.members[:_MAX_REPORTED_LOCATIONS]
    ]
    location_text = "\n  vs ".join(locations)
    if (omitted := len(cluster.members) - _MAX_REPORTED_LOCATIONS) > 0:
        noun = "locations" if omitted != 1 else "location"
        location_text += f"\n  and {omitted} more {noun} ({len(cluster.members)} in total)"
    return scope, location_text


def _mark_work_limit_incomplete(
    result: ValidationResult,
    check_name: str,
    message: str,
    suggestion: str,
    **details: object,
) -> None:
    """Record a tripped work limit as incomplete coverage, not a duplicate finding.

    The scan stopped before duplicate analysis finished, so it can neither
    report nor rule out duplicated content. A finding would misreport the skill
    and could be waived by a policy severity override; the incomplete status
    cannot. ``metadata["work_limit"]`` keeps the limit for JSON reports.
    """
    result.mark_scan_incomplete(_WORK_LIMIT_SCAN)
    result.metadata["work_limit"] = {"check_name": check_name, **details}
    result.add_error(f"Tier 2 scan incomplete: {message} {suggestion}")


class IntraSkillValidator(ValidatorBase):
    """Detect redundant content within a skill directory."""

    def __init__(
        self,
        threshold: float = CONTENT_DEDUP_SIMILARITY_THRESHOLD,
        embedding_model: str | None = None,
        llm_model: str | None = None,
        max_llm_clusters: int | None = None,
        _max_scalar_comparisons: int | None = None,
        _max_total_prompt_chars: int | None = None,
        _aggregate_budget: ContextWorkBudget | None = None,
    ) -> None:
        self._threshold = threshold
        self._aggregate_budget = _aggregate_budget
        # Plugin members always share a bundle budget and retain their own default limits.
        self._large_skill = _aggregate_budget is None and os.environ.get("SKILLEVALUATOR_TIER2_LARGE_SKILL") == "1"
        self._max_chunks = CONTENT_DEDUP_LARGE_MAX_CHUNKS if self._large_skill else CONTENT_DEDUP_MAX_CHUNKS
        # None defers to provider resolution (SKILL_EVAL_EMBEDDING_MODEL);
        # pinning SIMILARITY_DEFAULT_MODEL here would override the env var.
        self._embedding_model = embedding_model
        self._llm_model = llm_model
        max_llm_clusters = CONTENT_DEDUP_MAX_LLM_CLUSTERS if max_llm_clusters is None else max_llm_clusters
        if type(max_llm_clusters) is not int or not 1 <= max_llm_clusters <= CONTENT_DEDUP_MAX_LLM_CLUSTERS:
            raise ValueError(f"max_llm_clusters must be within [1, {CONTENT_DEDUP_MAX_LLM_CLUSTERS}]")
        self._max_llm_clusters = max_llm_clusters
        scalar_ceiling = (
            CONTENT_DEDUP_LARGE_MAX_SCALAR_COMPARISONS if self._large_skill else CONTENT_DEDUP_MAX_SCALAR_COMPARISONS
        )
        self._max_scalar_comparisons = scalar_ceiling if _max_scalar_comparisons is None else _max_scalar_comparisons
        self._max_total_prompt_chars = (
            CONTENT_DEDUP_MAX_TOTAL_LLM_PROMPT_CHARS if _max_total_prompt_chars is None else _max_total_prompt_chars
        )
        for value in (self._max_scalar_comparisons, self._max_total_prompt_chars):
            if type(value) is not int or value < 1:
                raise ValueError("Private comparison budgets must be positive integers")
        self._max_scalar_comparisons = min(self._max_scalar_comparisons, scalar_ceiling)

    @property
    def name(self) -> str:
        return "Context Deduplication"

    @property
    def description(self) -> str:
        return "Detect redundant content within a skill directory"

    def validate(self, skill_path: Path, *, _collected_files: list[CollectedFile] | None = None) -> ValidationResult:
        """Run context deduplication on a single skill directory."""
        result = ValidationResult(
            validator_name=self.name,
            validator_description=self.description,
        )

        if self._large_skill:
            result.metadata["resource_limits"] = {
                "files": CONTENT_DEDUP_LARGE_MAX_FILES,
                "chunks": self._max_chunks,
                "pair_comparisons": CONTENT_DEDUP_LARGE_MAX_PAIR_COMPARISONS,
                "scalar_comparisons": self._max_scalar_comparisons,
            }

        # Step 1: Collect files
        logger.info("Collecting files from %s...", safe_path_label(skill_path))
        try:
            collected = (
                collect_files(skill_path, large_skill=self._large_skill)
                if _collected_files is None
                else _collected_files
            )
        except SkillCollectionError as e:
            if self._large_skill:
                if e.check_name == "file_count_limit":
                    _mark_work_limit_incomplete(
                        result, e.check_name, str(e), e.suggestion, file_path=e.rel_path, **e.metadata
                    )
                    return result
                # Preserve the unsafe-input finding while ensuring a severity
                # override cannot turn missing coverage into a successful scan.
                result.mark_scan_incomplete(_WORK_LIMIT_SCAN)
            result.add_finding(
                Finding(
                    category="CONTENT_DEDUP",
                    severity=Severity.CRITICAL,
                    check_name=e.check_name,
                    message=str(e),
                    file_path=e.rel_path,
                    suggestion=e.suggestion,
                    metadata=e.metadata,
                )
            )
            return result
        logger.info("Collected %d file(s)", len(collected))
        result.add_success(
            "file_collection",
            f"Collected {len(collected)} file(s)",
            file_count=len(collected),
        )

        if not collected:
            result.add_success("context_dedup", "No text files found in skill directory")
            return result

        # Step 2: Chunk all files
        logger.info("Chunking %d file(s)...", len(collected))
        all_chunks: list[ContentChunk] = []
        for f in collected:
            try:
                file_chunks = chunk_file(f, max_chunks=self._max_chunks - len(all_chunks))
            except ChunkCountLimitError as exc:
                _mark_work_limit_incomplete(
                    result,
                    "chunk_count_limit",
                    f"the skill produced more than {self._max_chunks} content chunks "
                    f"(the limit was reached in {f.rel_path}).",
                    "Reduce or split the skill content before running Tier 2.",
                    file_path=f.rel_path,
                    actual=len(all_chunks) + exc.actual,
                    limit=self._max_chunks,
                )
                return result
            all_chunks.extend(file_chunks)

        logger.info("Extracted %d chunk(s)", len(all_chunks))
        result.add_success(
            "chunking",
            f"Extracted {len(all_chunks)} chunk(s)",
            chunk_count=len(all_chunks),
        )

        if len(all_chunks) < 2:
            result.add_success("context_dedup", "Not enough content to compare")
            return result

        budget = self._aggregate_budget
        pair_count = len(all_chunks) * (len(all_chunks) - 1) // 2
        scalar_limit = (
            min(self._max_scalar_comparisons, budget.remaining_scalars) if budget else self._max_scalar_comparisons
        )

        def scalar_limit_exceeded(dimension):
            scalar_work = pair_count * dimension
            if scalar_work <= scalar_limit:
                return False
            chunk_limit = (
                effective_chunk_limit(dimension, scalar_limit, max_chunks=self._max_chunks) if scalar_limit else 1
            )
            _mark_work_limit_incomplete(
                result,
                "scalar_comparison_limit",
                f"scalar comparison work of {scalar_work} exceeds the limit of {scalar_limit}; "
                f"the effective chunk limit is {chunk_limit} for {dimension}-dimensional embeddings; "
                f"this skill has {len(all_chunks)} chunks.",
                (
                    "Use an explicit bounded plugin context allowance or reduce/split the skill content before running Tier 2."
                    if budget
                    else "Reduce or split the skill content before running Tier 2."
                ),
                pair_count=pair_count,
                vector_dimension=dimension,
                scalar_work=scalar_work,
                limit=scalar_limit,
                effective_chunk_limit=chunk_limit,
                chunk_count=len(all_chunks),
            )
            return True

        # A prior member established the dimension, so refuse excess work before
        # another provider request. The first member is checked after its first batch.
        if budget and budget.vector_dimension and scalar_limit_exceeded(budget.vector_dimension):
            return result

        # Step 3: Batch embed all chunks
        logger.info("Embedding %d chunk(s) via the configured public provider...", len(all_chunks))
        try:
            client = EmbeddingClient(model=self._embedding_model)
            texts = [c.text for c in all_chunks]

            vector_dimension: int | None = budget.vector_dimension if budget else None
            for i in range(0, len(texts), CONTENT_DEDUP_EMBEDDING_BATCH_SIZE):
                batch = texts[i : i + CONTENT_DEDUP_EMBEDDING_BATCH_SIZE]
                vectors = client.embed(batch)
                if len(vectors) != len(batch):
                    raise SimilarityConfigError(
                        f"Embedding provider returned {len(vectors)} vectors for {len(batch)} chunks in a batch."
                    )
                for chunk, vector in zip(all_chunks[i : i + len(batch)], vectors, strict=True):
                    vector_dimension = validate_embedding_vector(vector, vector_dimension, context="Embedding provider")
                    chunk.embedding = vector
                    if budget:
                        budget.chunks_embedded += 1
                if budget:
                    budget.vector_dimension = vector_dimension
                # The first validated response establishes the dimension. Refuse
                # excess pairwise work before requesting another provider batch.
                if scalar_limit_exceeded(vector_dimension):
                    return result

            logger.info("Embedding complete")

        except SimilarityConfigError as e:
            result.mark_scan_incomplete("embedding-provider")
            result.add_error(f"Embedding provider error: {e}")
            return result

        # Step 4: Cluster by similarity
        logger.info("Clustering %d chunks (threshold: %.2f)...", len(all_chunks), self._threshold)
        clusters = build_clusters(all_chunks, self._threshold, large_skill=self._large_skill)
        if budget:
            budget.scalar_comparisons += pair_count * vector_dimension
        logger.info("Found %d cluster(s)", len(clusters))

        cluster_limit = min(self._max_llm_clusters, budget.remaining_llm_calls) if budget else self._max_llm_clusters
        if len(clusters) > cluster_limit:
            _mark_work_limit_incomplete(
                result,
                "llm_cluster_count_limit",
                f"{len(clusters)} content clusters require LLM review, more than the limit of {cluster_limit}.",
                "Reduce duplicated content or split the skill before rerunning Tier 2.",
                actual=len(clusters),
                limit=cluster_limit,
            )
            return result

        if not clusters:
            result.add_success(
                "context_dedup",
                f"No redundant content detected (threshold: {self._threshold})",
            )
            return result

        total_prompt_chars = 0
        prompt_limit = (
            min(self._max_total_prompt_chars, budget.remaining_prompt_chars) if budget else self._max_total_prompt_chars
        )
        for cluster in clusters:
            prompt_chars = len(SYSTEM_PROMPT) + len(build_user_prompt(cluster))
            total_prompt_chars += prompt_chars
            limits = (
                (
                    len(cluster.members),
                    CONTENT_DEDUP_MAX_CLUSTER_MEMBERS,
                    "llm_cluster_member_limit",
                    "a content cluster has {actual} members, more than the limit of {limit} for LLM review.",
                ),
                (
                    prompt_chars,
                    # Read at call time: build_user_prompt shares repeated text
                    # against this same attribute, so one value sets both.
                    llm_analyzer.MAX_PROMPT_CHARS,
                    "llm_prompt_size_limit",
                    "an LLM review prompt of {actual} characters exceeds the limit of {limit}.",
                ),
                (
                    total_prompt_chars,
                    prompt_limit,
                    "llm_total_prompt_size_limit",
                    "LLM review prompts total {actual} characters, more than the limit of {limit}.",
                ),
            )
            for actual, limit, check, message in limits:
                if actual > limit:
                    _mark_work_limit_incomplete(
                        result,
                        check,
                        message.format(actual=actual, limit=limit),
                        "Reduce duplicated content or split the skill before rerunning Tier 2.",
                        actual=actual,
                        limit=limit,
                    )
                    return result

        # Step 5: LLM analysis for each cluster (concurrent)
        logger.info("Running LLM analysis on %d cluster(s) concurrently...", len(clusters))
        try:
            llm = LLMClient(
                model=self._llm_model,
                max_tokens=CONTENT_DEDUP_LLM_MAX_TOKENS,
                reasoning_effort=CONTENT_DEDUP_LLM_REASONING_EFFORT,
            )
            config = llm._resolved_config()
            provider, model = safe_llm_labels(config.provider, config.model)
        except LLMClientError:
            result.mark_scan_incomplete("deduplication-llm")
            result.add_error("LLM analysis could not start. Check the LLM provider configuration, then rerun Tier 2.")
            return result

        def analyze_one(cluster):
            logger.info(
                "  [thread] Analyzing cluster (%d chunks, max similarity: %.3f)...",
                len(cluster.members),
                cluster.max_similarity,
            )
            try:
                verdict = analyze_cluster(llm, cluster)
                logger.info("  [thread] Verdict: %s (confidence: %.2f)", verdict.verdict, verdict.confidence)
                return (cluster, verdict, None)
            except LLMClientRefusedError:
                # The model declined to classify this content. That says nothing
                # about duplication and the same model usually refuses again, so
                # it carries neither a verdict nor a failure diagnostic.
                return (cluster, None, None)
            except Exception as exc:
                # A provider exception or malformed model response is missing
                # evidence, not a duplicate-content finding. Never log raw bodies.
                return (cluster, None, llm_failure_diagnostic(exc))

        cluster_results = []
        max_workers = min(len(clusters), 5)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for cluster in clusters:
                futures[executor.submit(analyze_one, cluster)] = cluster
                if budget:
                    budget.llm_clusters_submitted += 1
                    budget.prompt_chars_submitted += len(SYSTEM_PROMPT) + len(build_user_prompt(cluster))
            for future in as_completed(futures):
                cluster_results.append(future.result())

        failures = Counter(diagnostic for _, _, diagnostic in cluster_results if diagnostic is not None)
        failed_count = sum(failures.values())
        refused_count = sum(1 for _, verdict, diagnostic in cluster_results if verdict is None and diagnostic is None)
        result.metadata["llm_analysis"] = {
            "provider": provider,
            "model": model,
            "clusters_total": len(clusters),
            "clusters_completed": len(clusters) - failed_count - refused_count,
            "clusters_refused": refused_count,
            "clusters_failed": failed_count,
            "failures": [{"count": count, "diagnostic": diagnostic} for diagnostic, count in sorted(failures.items())],
        }
        # "model" above stays the configured model. A server-side fallback can
        # answer some clusters in its place, so name every model that answered.
        models_used = sorted(
            {
                safe_llm_model(verdict.model)
                for _, verdict, _ in cluster_results
                if verdict is not None and verdict.model is not None
            }
        )
        if models_used:
            result.metadata["llm_analysis"]["models_used"] = models_used
        if refused_count:
            logger.warning(
                "LLM declined to classify %d of %d content clusters (provider: %s; model: %s); "
                "reported as advisory findings.",
                refused_count,
                len(clusters),
                provider,
                model,
            )
        if failures:
            result.mark_scan_incomplete("deduplication-llm")
            summary = (
                f"LLM analysis did not complete for {failed_count} of {len(clusters)} content clusters "
                f"(provider: {provider}; model: {model})."
            )
            details = " ".join(f"{count} cluster(s): {diagnostic}" for diagnostic, count in sorted(failures.items()))
            result.add_error(f"{summary} {details}")
            logger.error("%s %s", summary, details)

        # Process results
        for cluster, verdict, diagnostic in cluster_results:
            if diagnostic is not None:
                continue

            distinct_files = sorted({c.source_file for c in cluster.members})
            scope, location_text = _cluster_location_text(cluster)

            if verdict is None:
                # Report the refused overlap so the author can review it, but
                # as an advisory: it is not evidence of duplicate content.
                result.add_finding(
                    Finding(
                        category="CONTENT_DEDUP",
                        severity=Severity.MEDIUM,
                        check_name=CONTENT_DEDUP_LLM_REFUSED_CHECK,
                        message=f"The LLM declined to classify overlapping content {scope}:\n  {location_text}",
                        file_path=cluster.members[0].source_file,
                        line_number=cluster.members[0].start_line,
                        suggestion=(
                            "Review this overlap manually, or rerun Tier 2 with another chat model "
                            "(--llm-model or SKILL_EVAL_LLM_MODEL)."
                        ),
                        metadata={"source_files": distinct_files, "llm_provider": provider, "llm_model": model},
                    )
                )
                continue

            severity = verdict_to_severity(verdict)

            # Only report actionable findings (DUPLICATE)
            if verdict.verdict != "DUPLICATE":
                continue

            # Short, legitimately-repeated comment/config snippets inside a
            # single file (e.g. a recurring `# default pts-tolerance is 60 ms.`
            # config line) are advisory at most: cap them at LOW so they no
            # longer fail the skill, while genuine large-block or cross-file
            # duplication keeps its HIGH/MEDIUM severity.
            if severity in (Severity.HIGH, Severity.MEDIUM) and _is_trivial_intra_file_duplicate(cluster):
                severity = Severity.LOW

            result.add_finding(
                Finding(
                    category=verdict.verdict,
                    severity=severity,
                    check_name=verdict.verdict.lower(),
                    message=f"Duplicate content found {scope}:\n  {location_text}",
                    file_path=cluster.members[0].source_file,
                    line_number=cluster.members[0].start_line,
                    suggestion=verdict.suggestion,
                    metadata={
                        "reasoning": verdict.reasoning,
                        "confidence": verdict.confidence,
                        "source_files": distinct_files,
                        # The model that gave this verdict, which can be a
                        # server-side fallback rather than the configured model.
                        **(
                            {"llm_provider": provider, "llm_model_used": safe_llm_model(verdict.model)}
                            if verdict.model is not None
                            else {}
                        ),
                    },
                )
            )

        return result
