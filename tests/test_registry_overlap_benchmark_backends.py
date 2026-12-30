# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification tests for the optional registry benchmark engines."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest


def test_pgvector_rejects_dimensions_outside_half_precision_hnsw_limit() -> None:
    from scripts.registry_overlap_benchmark_backends import PgVectorBackend

    with pytest.raises(ValueError, match="dimension"):
        PgVectorBackend("", 4001)


@pytest.mark.parametrize(
    ("encoding", "extension", "error"),
    [
        ("SQL_ASCII", ("16.0", b"0.8.2", b"public"), "UTF-8 database"),
        ("UTF8", None, "Install pgvector"),
        ("UTF8", ("16.0", "0.7.4", "public"), "requires pgvector 0.8.2"),
    ],
)
def test_pgvector_benchmark_preflight_rejects_unsupported_installation(encoding, extension, error) -> None:
    pytest.importorskip("psycopg")
    from scripts.registry_overlap_benchmark_backends import _setup_pgvector

    connection = Mock()
    connection.info.parameter_status.return_value = encoding
    connection.execute.return_value.fetchone.return_value = extension

    with pytest.raises(ValueError, match=error):
        _setup_pgvector(connection)

    assert connection.execute.call_count == (0 if encoding == "SQL_ASCII" else 1)


def test_benchmark_reports_pgvector_setup_rejection(tmp_path, monkeypatch, capsys) -> None:
    pytest.importorskip("numpy")
    from scripts import benchmark_registry_overlap as runner

    message = "The PostgreSQL benchmark requires a UTF-8 database"
    monkeypatch.setattr(runner, "_run_backend", Mock(side_effect=runner.PgVectorSetupError(message)))
    output = tmp_path / "report.json"

    code = runner.main(
        [
            "--backend",
            "pgvector",
            "--postgres-dsn",
            "unused",
            "--size",
            "4",
            "--dimension",
            "2",
            "--queries",
            "2",
            "--k",
            "1",
            "--duration",
            "0",
            "--burst-duration",
            "0",
            "--output",
            str(output),
        ]
    )

    assert code == 1
    assert message in capsys.readouterr().err
    assert json.loads(output.read_text())["results"]["pgvector"] == {
        "error": "PgVectorSetupError",
        "detail": message,
    }


@pytest.mark.parametrize(
    ("best", "cutoff", "recall_without_best"),
    [
        (0.500002, 0.5, 1.0),  # The best score equals the rounded float32 upper bound.
        (2e-15, -2e-6, 0.5),  # The float32 upper bound is zero, so the best score is required.
    ],
)
def test_backend_recall_matches_the_float32_tie_boundary(best, cutoff, recall_without_best) -> None:
    np = pytest.importorskip("numpy")
    from scripts.benchmark_registry_overlap import _measure_recall, exact_workload

    scores = np.array([1, best, cutoff, cutoff], dtype=np.float32)
    vectors = np.column_stack((scores, np.sqrt(1 - scores**2)))
    workload = exact_workload(vectors, [0], k=2)
    backend = Mock()

    backend.search.return_value = [1, 2]
    assert _measure_recall(backend, vectors, workload)["mean"] == 1.0
    backend.search.return_value = [2, 3]
    assert _measure_recall(backend, vectors, workload)["mean"] == recall_without_best


@pytest.mark.parametrize(("offset", "direction", "without_edge"), [(0, 1, 2 / 3), (1, -1, 1.0)])
def test_recall_distinguishes_neighbors_on_either_side_of_the_tie_bounds(offset, direction, without_edge) -> None:
    np = pytest.importorskip("numpy")
    from scripts.benchmark_registry_overlap import TIE_TOLERANCE, exact_workload, recall_for_results

    cutoff = np.float32(0.375)
    upper, lower = cutoff + TIE_TOLERANCE, cutoff - TIE_TOLERANCE
    ulp = np.spacing(cutoff)
    # Each small product contributes a quarter ULP. Together they move the rounded score by one ULP.
    vectors = np.zeros((7, 8), dtype=np.float32)
    vectors[0, :4] = 0.5
    vectors[1:, 0] = [1, 2 * (upper + offset * ulp), 2 * cutoff, 2 * cutoff, 2 * lower, 2 * lower]
    vectors[2, 1:4] = direction * ulp / 2
    vectors[5, 1:4] = -ulp / 2
    vectors[:, -1] = np.sqrt(1 - np.sum(vectors**2, axis=1))
    workload = exact_workload(vectors, [1, 0], k=3)

    assert recall_for_results(vectors, workload, 1, [1, 2, 3]) == 1.0
    assert recall_for_results(vectors, workload, 1, [1, 3, 4]) == without_edge
    assert recall_for_results(vectors, workload, 1, [2, 3, 4]) == 2 / 3
    assert recall_for_results(vectors, workload, 1, [1, 2, 5]) == 2 / 3
    assert recall_for_results(vectors, workload, -1, [1, 2, 6]) == 1.0


@pytest.fixture(params=["postgres", "qdrant"])
def prepared_backend(request):
    if request.param == "postgres":
        endpoint = os.getenv("SKILLEVALUATOR_BENCHMARK_POSTGRES_DSN")
    else:
        endpoint = os.getenv("SKILLEVALUATOR_BENCHMARK_QDRANT_URL")
    if not endpoint:
        pytest.skip(f"Set the optional {request.param} benchmark endpoint to run this test")

    numpy = pytest.importorskip("numpy")
    from scripts.registry_overlap_benchmark_backends import PgVectorBackend, QdrantBackend

    # 64 KiB is above the Qdrant planner threshold even when split into two segments.
    # Seeded dense vectors avoid the tied distances that can hide an exact match from HNSW.
    vectors = numpy.random.default_rng(41).normal(size=(128, 128)).astype(numpy.float32)
    backend_cls = PgVectorBackend if request.param == "postgres" else QdrantBackend
    backend = backend_cls(endpoint, vectors.shape[1])
    try:
        preparation = backend.prepare(vectors)
        assert preparation["planner_uses_ann"] is True
        assert preparation["ann_indexed_count"] > 0
        yield backend, vectors
    finally:
        backend.close()


def test_backend_search_returns_bounded_ids_and_excludes_only_requested_id(prepared_backend) -> None:
    backend, vectors = prepared_backend
    assert backend.search(vectors[3], 1) == [3]
    candidates = backend.search(vectors[3], 3, exclude=3)

    assert len(candidates) == len(set(candidates)) == 3
    assert 3 not in candidates
    assert backend.visible(3, 0)


def test_backend_rejects_late_write_after_removal_and_allows_newer_restore(prepared_backend) -> None:
    backend, vectors = prepared_backend
    skill_id = len(vectors)
    with ThreadPoolExecutor(max_workers=2) as workers:
        removal = workers.submit(backend.remove, skill_id, 2)
        stale_update = workers.submit(backend.upsert, skill_id, 1, vectors[3])
        removal.result()
        stale_update.result()

    assert not backend.visible(skill_id, 1)
    assert skill_id not in backend.search(vectors[3], 10)

    backend.upsert(skill_id, 3, vectors[3])
    backend.remove(skill_id, 2)
    assert backend.visible(skill_id, 3)
    assert backend.search(vectors[3], 1, exclude=3) == [skill_id]

    backend.remove(skill_id, 4)
    backend.upsert(skill_id, 4, vectors[3])
    assert not backend.visible(skill_id, 4)
    assert skill_id not in backend.search(vectors[3], 10)


def test_search_effort_has_a_bounded_credential_free_setting(monkeypatch):
    from scripts.registry_overlap_benchmark_backends import _benchmark_ef_search

    variable = "SKILLEVALUATOR_BENCHMARK_POSTGRES_EF_SEARCH"
    monkeypatch.delenv(variable, raising=False)
    assert _benchmark_ef_search(variable) == 200
    monkeypatch.setenv(variable, "80")
    assert _benchmark_ef_search(variable) == 80
    monkeypatch.setenv(variable, "1001")
    with pytest.raises(ValueError, match=r"40\.\.1000"):
        _benchmark_ef_search(variable)
