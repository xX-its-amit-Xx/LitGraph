# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for :mod:`litgraph.eval.metrics` and :mod:`litgraph.eval.harness`.

These run with core dependencies only (pydantic, rapidfuzz, networkx); they build
small in-memory ``Triple`` fixtures and never touch a real PDF, model, or the
filesystem-backed pipeline.
"""
from __future__ import annotations

import math
from typing import Optional

from litgraph.eval.harness import (
    AblationRow,
    EvalReport,
    write_markdown_report,
    write_plots,
)
from litgraph.eval.metrics import PRF, figure_caption_accuracy, triple_prf
from litgraph.graph.schema import NodeType, Provenance, Triple


def _triple(
    subject: str,
    obj: str,
    value: Optional[float] = None,
    unit: Optional[str] = None,
    relation: Optional[str] = None,
    predicate: str = "has_property",
    subject_type: NodeType = NodeType.MATERIAL,
    object_type: NodeType = NodeType.PROPERTY,
) -> Triple:
    """Build a minimal :class:`Triple` for tests."""
    return Triple(
        subject=subject,
        subject_type=subject_type,
        predicate=predicate,
        object=obj,
        object_type=object_type,
        value=value,
        unit=unit,
        relation=relation,
        provenance=Provenance(doc_id="test"),
    )


def _gold_three() -> list[Triple]:
    return [
        _triple("perovskite A", "power conversion efficiency", 22.1, "%", "="),
        _triple("perovskite B", "band gap", 1.5, "eV", "="),
        _triple("perovskite C", "open circuit voltage", 1.1, "V", "="),
    ]


def test_triple_prf_two_exact_of_three():
    """Pred recovering 2 of 3 gold triples exactly -> P=1.0, R=2/3."""
    gold = _gold_three()
    pred = [
        _triple("perovskite A", "power conversion efficiency", 22.1, "%", "="),
        _triple("perovskite B", "band gap", 1.5, "eV", "="),
    ]
    prf = triple_prf(pred, gold)
    assert prf.tp == 2
    assert prf.fp == 0
    assert prf.fn == 1
    assert prf.precision == 1.0
    assert math.isclose(prf.recall, 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(prf.f1, 2 * 1.0 * (2 / 3) / (1.0 + 2 / 3), rel_tol=1e-9)


def test_triple_prf_fuzzy_near_match_counts():
    """A near-miss subject string still matches under the fuzzy fallback."""
    gold = [_triple("perovskite alpha material", "power conversion efficiency", 22.1, "%", "=")]
    # Reordered/typo-free token variant of the subject; object identical.
    pred = [_triple("material perovskite alpha", "power conversion efficiency", 22.1, "%", "=")]
    prf = triple_prf(pred, gold)
    assert prf.tp == 1
    assert prf.precision == 1.0
    assert prf.recall == 1.0


def test_triple_prf_fuzzy_respects_value_tolerance():
    """Fuzzy match is rejected when numeric values disagree beyond 1%."""
    gold = [_triple("perovskite alpha", "pce", 22.1, "%", "=")]
    pred = [_triple("perovskite alpha", "pce", 19.0, "%", "=")]
    prf = triple_prf(pred, gold)
    assert prf.tp == 0
    assert prf.fp == 1
    assert prf.fn == 1


def test_triple_prf_value_within_one_percent_matches():
    """Values within 1% relative tolerance are treated as equal."""
    gold = [_triple("perovskite alpha", "pce", 22.1, "%", "=")]
    pred = [_triple("perovskite alpha", "pce", 22.2, "%", "=")]  # ~0.45% off
    prf = triple_prf(pred, gold)
    assert prf.tp == 1


def test_triple_prf_greedy_one_to_one():
    """Two identical predictions cannot both match a single gold triple."""
    gold = [_triple("x", "pce", 1.0, "%", "=")]
    pred = [
        _triple("x", "pce", 1.0, "%", "="),
        _triple("x", "pce", 1.0, "%", "="),
    ]
    prf = triple_prf(pred, gold)
    assert prf.tp == 1
    assert prf.fp == 1
    assert prf.fn == 0
    assert math.isclose(prf.precision, 0.5, rel_tol=1e-9)
    assert prf.recall == 1.0


def test_triple_prf_empty():
    """Empty pred and gold yields a perfect score with zero counts."""
    prf = triple_prf([], [])
    assert prf.tp == 0 and prf.fp == 0 and prf.fn == 0
    assert prf.precision == 1.0
    assert prf.recall == 1.0


def test_figure_caption_accuracy_half():
    """One of two gold links recovered -> 0.5."""
    assert figure_caption_accuracy([("f0", "c0")], [("f0", "c0"), ("f1", "c1")]) == 0.5


def test_figure_caption_accuracy_perfect_and_empty():
    assert figure_caption_accuracy([("f0", "c0")], [("f0", "c0")]) == 1.0
    assert figure_caption_accuracy([], []) == 1.0
    assert figure_caption_accuracy([("f9", "c9")], [("f0", "c0")]) == 0.0


def test_prf_model_defaults():
    prf = PRF()
    assert prf.precision == 0.0 and prf.tp == 0


def test_write_markdown_report(tmp_path):
    """The Markdown writer produces a non-empty file from a report."""
    report = EvalReport(
        per_document={
            "demo01": {
                "n_gold_triples": 3,
                "n_figures": 1,
                "n_tables": 1,
                "text_only_prf": PRF(precision=0.5, recall=0.5, f1=0.5, tp=1, fp=1, fn=1).model_dump(),
                "multimodal_prf": PRF(precision=1.0, recall=1.0, f1=1.0, tp=3, fp=0, fn=0).model_dump(),
                "figure_caption_accuracy": 1.0,
            }
        },
        ablation=[
            AblationRow(setting="text-only", prf=PRF(precision=0.5, recall=0.5, f1=0.5, tp=1, fp=1, fn=1)),
            AblationRow(setting="multimodal", prf=PRF(precision=1.0, recall=1.0, f1=1.0, tp=3, fp=0, fn=0)),
        ],
        figure_caption_accuracy=1.0,
        summary={"n_documents_evaluated": 1, "multimodal_f1": 1.0},
    )
    out = tmp_path / "report.md"
    write_markdown_report(report, str(out))
    text = out.read_text(encoding="utf-8")
    assert "Evaluation Report" in text
    assert "multimodal" in text
    assert "demo01" in text


def test_write_plots_graceful(tmp_path):
    """write_plots must never raise, whether or not matplotlib is installed."""
    report = EvalReport(
        ablation=[
            AblationRow(setting="text-only", prf=PRF(f1=0.5)),
            AblationRow(setting="multimodal", prf=PRF(f1=0.9)),
        ],
        figure_caption_accuracy=1.0,
    )
    # Should return None and not raise in either branch.
    assert write_plots(report, str(tmp_path)) is None
