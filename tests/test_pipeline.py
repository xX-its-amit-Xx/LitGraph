# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for :mod:`litgraph.pipeline`.

These tests run with **core deps only** and **no real PDF**.  They build a small
in-memory :class:`IngestedDocument` and stub the sibling extraction/graph
components (registered in ``sys.modules`` so the pipeline's lazy
``from litgraph.<...> import <...>`` statements resolve to deterministic fakes).
This keeps the test self-contained and independent of the real, possibly
in-progress, sibling implementations.

The key invariant exercised here is the multimodal ablation gap: the text-only
extraction path sees fewer facts than the fused (multimodal) path, because the
mock VLM reads figure captions and table cells that the text extractors do not.
"""
from __future__ import annotations

import sys
import types

import pytest

from litgraph.config import LitGraphConfig
from litgraph.graph.schema import (
    EdgeType,
    GraphStats,
    NodeType,
    Provenance,
    Triple,
)
from litgraph.ingest.types import (
    BBox,
    Caption,
    Figure,
    IngestedDocument,
    Page,
    Table,
    TextBlock,
)


# --------------------------------------------------------------------------- #
# Fixtures: an in-memory document with body text (2 text facts), a figure with
# a caption (2 figure facts) and a table (2 table facts).
# --------------------------------------------------------------------------- #
def _prov(doc_id: str, source_type: str, element_id: str) -> Provenance:
    return Provenance(
        doc_id=doc_id,
        source_type=source_type,  # type: ignore[arg-type]
        element_id=element_id,
        extractor=f"mock-{source_type}",
    )


def _triple(
    subject: str,
    subject_type: NodeType,
    obj: str,
    value: float,
    unit: str,
    prov: Provenance,
) -> Triple:
    return Triple(
        subject=subject,
        subject_type=subject_type,
        predicate="has_property",
        object=obj,
        object_type=NodeType.PROPERTY,
        value=value,
        unit=unit,
        relation="=",
        provenance=prov,
    )


@pytest.fixture()
def demo_doc() -> IngestedDocument:
    """A two-element page: one body paragraph, one figure+caption, one table."""
    doc_id = "demo01"

    body = TextBlock(
        id="demo01-p1-b0",
        page=1,
        bbox=BBox(x0=0, y0=0, x1=400, y1=60, page=1),
        text=(
            "The perovskite MAPbI3 exhibits a power conversion efficiency (PCE) "
            "of 22.1%. The band gap of MAPbI3 was estimated at 1.55 eV."
        ),
        kind="paragraph",
    )
    caption = Caption(
        id="demo01-p1-cap0",
        page=1,
        bbox=BBox(x0=0, y0=200, x1=400, y1=220, page=1),
        text=(
            "Figure 1. J-V curve of compound 3a showing an open-circuit voltage "
            "of 1.12 V and a fill factor of 0.79."
        ),
        label="Figure 1",
        target_kind="figure",
    )
    figure = Figure(
        id="demo01-p1-fig0",
        page=1,
        bbox=BBox(x0=0, y0=80, x1=400, y1=190, page=1),
        image_path=None,
        caption_id=None,  # linker is expected to fill this in
    )
    table = Table(
        id="demo01-p1-tbl0",
        page=1,
        bbox=BBox(x0=0, y0=240, x1=400, y1=320, page=1),
        rows=[
            ["Compound", "IC50"],
            ["3a", "45 nM"],
            ["3b", "120 nM"],
        ],
        raw_text="Compound IC50 3a 45 nM 3b 120 nM",
    )
    page = Page(
        number=1,
        width=595.0,
        height=842.0,
        text_blocks=[body],
        figures=[figure],
        tables=[table],
        captions=[caption],
    )
    return IngestedDocument(doc_id=doc_id, source_path="<memory>", pages=[page])


# --------------------------------------------------------------------------- #
# Stub sibling modules registered in sys.modules so the pipeline's lazy imports
# resolve to deterministic fakes (no real implementations needed).
# --------------------------------------------------------------------------- #
class _FakeLinkingResult:
    """Minimal stand-in for parse.figure_caption.LinkingResult."""

    def __init__(self, links, unmatched, scores):
        self.links = links
        self.unmatched_figures = unmatched
        self.scores = scores

    def model_dump(self) -> dict:
        return {
            "links": self.links,
            "unmatched_figures": self.unmatched_figures,
            "scores": self.scores,
        }


class _FakeLinker:
    """Links each figure to the first caption on its page; mutates caption_id."""

    def __init__(self, config):
        self.config = config

    def link(self, doc: IngestedDocument) -> _FakeLinkingResult:
        links = []
        scores = {}
        unmatched = []
        for fig in doc.iter_figures():
            page = doc.get_page(fig.page)
            cap = None
            if page is not None and page.captions:
                cap = page.captions[0]
            if cap is not None:
                fig.caption_id = cap.id  # mutate in place, per contract
                links.append((fig.id, cap.id, 1.0))
                scores[fig.id] = 1.0
            else:
                unmatched.append(fig.id)
        return _FakeLinkingResult(links, unmatched, scores)


class _FakeEntity:
    """Minimal NER entity with a model_dump (for json-safe entity dumps)."""

    def __init__(self, text: str, label: str, start: int, end: int):
        self.text = text
        self.label = label
        self.start = start
        self.end = end
        self.score = 1.0

    def model_dump(self) -> dict:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "score": self.score,
        }


class _FakeNER:
    """Returns a couple of gazetteer-style entities for demo body text."""

    def __init__(self, config):
        self.config = config

    def extract(self, text: str) -> list:
        ents = []
        for token, label in (("MAPbI3", "MATERIAL"), ("perovskite", "MATERIAL")):
            idx = text.find(token)
            if idx >= 0:
                ents.append(_FakeEntity(token, label, idx, idx + len(token)))
        return ents


def _fake_extract_relations(blocks, entities_by_block, config) -> list[Triple]:
    """Emit exactly the two text facts present in the body block."""
    triples: list[Triple] = []
    for block in blocks:
        prov = _prov("demo01", "text", block.id)
        if "power conversion efficiency" in block.text:
            triples.append(
                _triple("MAPbI3", NodeType.MATERIAL, "power conversion efficiency", 22.1, "%", prov)
            )
        if "band gap" in block.text:
            triples.append(
                _triple("MAPbI3", NodeType.MATERIAL, "band gap", 1.55, "eV", prov)
            )
    return triples


class _FakeVLM:
    """Deterministic mock VLM: reads figure captions and table cells."""

    def understand_figure(self, image_path, caption_text: str, context: str) -> list[Triple]:
        prov = _prov("demo01", "vlm", "demo01-p1-fig0")
        triples: list[Triple] = []
        if "open-circuit voltage" in caption_text:
            triples.append(
                _triple("3a", NodeType.COMPOUND, "open-circuit voltage", 1.12, "V", prov)
            )
        if "fill factor" in caption_text:
            triples.append(
                _triple("3a", NodeType.COMPOUND, "fill factor", 0.79, "", prov)
            )
        return triples

    def understand_table(self, table: Table, caption_text: str, context: str) -> list[Triple]:
        prov = _prov("demo01", "table", table.id)
        triples: list[Triple] = []
        # Read IC50 cells for compounds 3a and 3b.
        for row in table.rows[1:]:
            if len(row) < 2:
                continue
            compound, cell = row[0], row[1]
            digits = "".join(c for c in cell if c.isdigit())
            if compound in {"3a", "3b"} and digits:
                triples.append(
                    _triple(compound, NodeType.COMPOUND, "IC50", float(digits), "nM", prov)
                )
        return triples


def _fake_get_vlm_backend(config) -> _FakeVLM:
    return _FakeVLM()


def _fake_fuse(text_triples, vlm_triples, config) -> list[Triple]:
    """Dedup by canonical_signature, keeping a stable order (contract behavior)."""
    out: list[Triple] = []
    seen: set = set()
    for t in list(text_triples) + list(vlm_triples):
        sig = t.canonical_signature()
        if sig in seen:
            continue
        seen.add(sig)
        out.append(t)
    return out


class _FakeKnowledgeGraph:
    """Tiny stand-in that records nodes so .stats().n_nodes > 0."""

    def __init__(self, node_keys: set, n_documents: int):
        self._node_keys = node_keys
        self._n_documents = n_documents

    def stats(self) -> GraphStats:
        return GraphStats(
            n_nodes=len(self._node_keys),
            n_edges=0,
            n_documents=self._n_documents,
        )


class _FakeGraphBuilder:
    """Accumulates triples into a node set, then 'builds' a fake graph."""

    def __init__(self, config):
        self.config = config
        self._node_keys: set = set()
        self._doc_ids: set = set()

    def add_triples(self, doc_id: str, triples: list[Triple]) -> None:
        self._doc_ids.add(doc_id)
        self._node_keys.add(("Document", doc_id))
        for t in triples:
            self._node_keys.add((t.subject_type.value, t.subject.lower()))
            self._node_keys.add((t.object_type.value, t.object.lower()))

    def build(self) -> _FakeKnowledgeGraph:
        return _FakeKnowledgeGraph(self._node_keys, len(self._doc_ids))


@pytest.fixture()
def stub_siblings(monkeypatch):
    """Register deterministic fake sibling modules in ``sys.modules``."""

    def _install(name: str, **attrs) -> None:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)

    _install("litgraph.parse.figure_caption", FigureCaptionLinker=_FakeLinker)
    _install("litgraph.extract.ner", SciNER=_FakeNER)
    _install("litgraph.extract.relations", extract_relations=_fake_extract_relations)
    _install("litgraph.extract.vlm", get_vlm_backend=_fake_get_vlm_backend)
    _install("litgraph.extract.fusion", fuse=_fake_fuse)
    _install("litgraph.graph.builder", GraphBuilder=_FakeGraphBuilder)
    yield


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_extract_document_keeps_modalities_separate(demo_doc, stub_siblings):
    from litgraph.pipeline import extract_document

    config = LitGraphConfig.default()
    extraction = extract_document(demo_doc, config)

    assert extraction.doc_id == "demo01"
    assert extraction.n_figures == 1
    assert extraction.n_tables == 1

    # Text path -> 2 facts (PCE, band gap).
    assert len(extraction.text_only_triples) == 2
    # VLM path -> 2 figure facts (Voc, FF) + 2 table facts (IC50 x2) = 4.
    assert len(extraction.vlm_triples) == 4
    # Fused = union (no overlaps here) = 6.
    assert len(extraction.triples) == 6

    # Ablation gap: text-only is strictly fewer than fused.
    assert len(extraction.text_only_triples) < len(extraction.triples)

    # Linking populated the figure's caption_id in place.
    assert demo_doc.pages[0].figures[0].caption_id == "demo01-p1-cap0"
    assert extraction.linking["links"] == [("demo01-p1-fig0", "demo01-p1-cap0", 1.0)]

    # Entities are json-safe dicts keyed by block id.
    assert "demo01-p1-b0" in extraction.entities
    assert all(isinstance(e, dict) for e in extraction.entities["demo01-p1-b0"])


def test_run_pipeline_with_ingested_builds_graph(demo_doc, stub_siblings):
    from litgraph.pipeline import run_pipeline

    config = LitGraphConfig.default()
    result = run_pipeline([], config, ingested=[demo_doc])

    # One document processed; graph attached and non-empty.
    assert len(result.extractions) == 1
    assert result.graph is not None
    assert result.graph.stats().n_nodes > 0

    extraction = result.extractions[0]
    # The ablation gap holds end-to-end through run_pipeline.
    assert len(extraction.text_only_triples) < len(extraction.triples)
    # all_triples convenience accessor returns the fused facts.
    assert len(result.all_triples) == len(extraction.triples) == 6


def test_run_pipeline_does_not_read_pdf_when_ingested_given(demo_doc, stub_siblings, monkeypatch):
    """``ingested=`` must bypass PDF ingestion entirely (offline guarantee)."""

    def _boom(*args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("ingest_pdf must not be called when ingested= is provided")

    fake_ingest = types.ModuleType("litgraph.ingest.pdf_ingest")
    fake_ingest.ingest_pdf = _boom
    monkeypatch.setitem(sys.modules, "litgraph.ingest.pdf_ingest", fake_ingest)

    from litgraph.pipeline import run_pipeline

    config = LitGraphConfig.default()
    result = run_pipeline(["/does/not/exist.pdf"], config, ingested=[demo_doc])
    assert result.graph.stats().n_nodes > 0


def test_pipeline_result_excludes_graph_from_dump(demo_doc, stub_siblings):
    from litgraph.pipeline import run_pipeline

    config = LitGraphConfig.default()
    result = run_pipeline([], config, ingested=[demo_doc])

    dumped = result.model_dump()
    assert "graph" not in dumped
    assert "extractions" in dumped
    assert dumped["extractions"][0]["doc_id"] == "demo01"


def test_schema_symbols_import_with_core_deps():
    """Sanity: frozen schema symbols import cleanly (no heavy deps needed)."""
    assert EdgeType.REPORTED_IN.value == "REPORTED_IN"
    assert NodeType.MATERIAL.value == "Material"
