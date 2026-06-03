# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""End-to-end orchestration: ingest -> parse -> extract -> fuse -> graph.

This module ties the per-stage components together into two public entry
points:

* :func:`extract_document` runs extraction over a single, already-ingested
  document.  It keeps the *text-only* triples and the *VLM* triples separate
  (in addition to the fused result) so the multimodal-vs-text-only ablation in
  :mod:`litgraph.eval` can reuse them without re-running extraction.
* :func:`run_pipeline` ingests (or accepts pre-ingested) documents, extracts
  facts from each, builds a single :class:`~litgraph.graph.builder.KnowledgeGraph`
  with :class:`~litgraph.graph.builder.GraphBuilder`, and returns a
  :class:`PipelineResult` whose ``.graph`` attribute holds the built graph.

All sibling components (figure/caption linking, NER, relation extraction, the
VLM backend, fusion, the graph builder, and PDF ingestion) are imported lazily
inside the functions that use them.  That keeps ``import litgraph.pipeline``
cheap and free of heavy dependencies, and lets the bundled demo / tests run
fully offline by passing ``ingested=[...]`` (so no real PDF is touched).
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from litgraph.config import LitGraphConfig, get_logger
from litgraph.graph.schema import Triple
from litgraph.ingest.types import IngestedDocument
from litgraph.logging_utils import progress

_LOG = get_logger(__name__)

# TextBlock kinds that carry running body prose; these feed the text-only
# extraction path.  Captions and table dumps are intentionally excluded — they
# are the multimodal (VLM) path's responsibility, which is what makes the
# multimodal recall exceed the text-only recall in the ablation.
_BODY_KINDS = ("paragraph", "heading", "other")


class DocumentExtraction(BaseModel):
    """All extraction artefacts for a single document.

    Attributes:
        doc_id: Identifier of the source document.
        triples: The fused (multimodal) list of facts.
        entities: JSON-safe mapping of ``block_id -> list[entity dump]`` for the
            text-path NER output (useful for debugging / eval).
        linking: ``LinkingResult.model_dump()`` for the figure/caption linker.
        n_figures: Number of figures in the document.
        n_tables: Number of tables in the document.
        text_only_triples: Facts from the text path only (no VLM); retained so
            the eval ablation can score a text-only setting.
        vlm_triples: Facts from the VLM path only (figures + tables).
    """

    doc_id: str
    triples: list[Triple] = Field(default_factory=list)
    entities: dict[str, list] = Field(default_factory=dict)
    linking: dict = Field(default_factory=dict)
    n_figures: int = 0
    n_tables: int = 0
    text_only_triples: list[Triple] = Field(default_factory=list)
    vlm_triples: list[Triple] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Result of a full pipeline run.

    The :attr:`graph` attribute holds the built knowledge graph.  It is *not*
    serialized (a :class:`~litgraph.graph.builder.KnowledgeGraph` wraps a
    ``networkx`` object, which is not a Pydantic model), so ``model_dump`` only
    captures the per-document :class:`DocumentExtraction` records.  Serialize the
    graph separately via ``result.graph.to_graphml(...)``.

    Attributes:
        extractions: Per-document extraction artefacts, in input order.
        graph: The built knowledge graph, or ``None`` before ``build``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    extractions: list[DocumentExtraction] = Field(default_factory=list)
    graph: Optional[object] = Field(default=None, exclude=True)

    @property
    def all_triples(self) -> list[Triple]:
        """All fused triples across every document, in document order."""
        out: list[Triple] = []
        for ex in self.extractions:
            out.extend(ex.triples)
        return out


def _body_blocks(doc: IngestedDocument) -> list:
    """Return the document's body text blocks (excluding captions/tables).

    Args:
        doc: The ingested document.

    Returns:
        Text blocks whose ``kind`` is one of the running-prose kinds.
    """
    return [b for b in doc.iter_text_blocks() if b.kind in _BODY_KINDS]


def _context_for_page(doc: IngestedDocument, page_number: int, limit: int = 600) -> str:
    """Build a short body-text context string for VLM grounding.

    Args:
        doc: The ingested document.
        page_number: Page whose body text should be gathered.
        limit: Maximum number of characters to return.

    Returns:
        Concatenated body text from the given page, truncated to ``limit``.
    """
    page = doc.get_page(page_number)
    if page is None:
        return ""
    parts = [b.text for b in page.text_blocks if b.kind in _BODY_KINDS]
    ctx = " ".join(parts).strip()
    return ctx[:limit]


def extract_document(
    doc: IngestedDocument,
    config: LitGraphConfig,
    vlm: Optional[object] = None,
) -> DocumentExtraction:
    """Extract facts from a single ingested document.

    Runs three things and fuses the results:

    1. **Figure/caption linking** (mutates ``Figure.caption_id`` in place).
    2. **Text path**: :class:`~litgraph.extract.ner.SciNER` over each body
       :class:`~litgraph.ingest.types.TextBlock`, then
       :func:`~litgraph.extract.relations.extract_relations` -> ``text_only``.
    3. **VLM path**: a :class:`~litgraph.extract.vlm.VLMBackend` over each
       figure's linked caption and over each table -> ``vlm``.

    The text-only and VLM triples are returned separately *and* fused (deduped)
    so the eval ablation can score multimodal vs. text-only without re-running.

    Args:
        doc: The ingested document to extract from.
        config: Active configuration (selects mock vs. real backends).
        vlm: An optional pre-constructed VLM backend.  If ``None``, one is
            created via :func:`~litgraph.extract.vlm.get_vlm_backend`.

    Returns:
        A :class:`DocumentExtraction` holding fused, text-only, and VLM triples
        plus the NER entities and figure/caption linking summary.
    """
    from litgraph.extract.fusion import fuse
    from litgraph.extract.ner import SciNER
    from litgraph.extract.relations import extract_relations
    from litgraph.extract.vlm import get_vlm_backend
    from litgraph.parse.figure_caption import FigureCaptionLinker

    _LOG.info("Extracting document %s", doc.doc_id)

    # --- 1. Figure <-> caption linking (mutates Figure.caption_id) -----------
    linker = FigureCaptionLinker(config)
    linking_result = linker.link(doc)

    # --- 2. Text path: NER per body block, then relation extraction ----------
    ner = SciNER(config)
    body_blocks = _body_blocks(doc)
    entities_by_block: dict[str, list] = {}
    for block in body_blocks:
        entities_by_block[block.id] = ner.extract(block.text)

    text_only_triples: list[Triple] = list(
        extract_relations(body_blocks, entities_by_block, config)
    )

    # --- 3. VLM path: each figure's linked caption + every table -------------
    backend = vlm if vlm is not None else get_vlm_backend(config)
    vlm_triples: list[Triple] = []

    figures = list(doc.iter_figures())
    for fig in figures:
        caption = doc.get_caption(fig.caption_id) if fig.caption_id else None
        caption_text = caption.text if caption is not None else ""
        if not caption_text:
            continue
        # Append provenance markers the VLM backend folds into each Triple's
        # Provenance, so figure-derived facts trace back to this doc/figure.
        context = (
            _context_for_page(doc, fig.page)
            + f" [doc_id={doc.doc_id}] [element_id={fig.id}]"
        )
        vlm_triples.extend(
            backend.understand_figure(fig.image_path, caption_text, context)
        )

    tables = list(doc.iter_tables())
    table_captions = [c for c in doc.iter_captions() if c.target_kind == "table"]
    for table in tables:
        caption = doc.get_caption(table.caption_id) if table.caption_id else None
        if caption is None:
            # The figure/caption linker only links figures, so fall back to the
            # nearest same-page table caption — otherwise a real VLM loses the
            # table's identity/context and provenance lacks the caption snippet.
            same_page = [c for c in table_captions if c.page == table.page]
            if same_page:
                caption = min(
                    same_page, key=lambda c: abs(c.bbox.y0 - table.bbox.y0)
                )
        caption_text = caption.text if caption is not None else ""
        context = (
            _context_for_page(doc, table.page)
            + f" [doc_id={doc.doc_id}] [element_id={table.id}]"
        )
        vlm_triples.extend(backend.understand_table(table, caption_text, context))

    # Authoritative provenance doc_id: stamp every fact from this document with
    # its id, robust to block-id parsing and VLM context-marker handling.
    for _t in (*text_only_triples, *vlm_triples):
        _t.provenance.doc_id = doc.doc_id

    # --- 4. Fuse the two modalities into the final triple set ----------------
    fused: list[Triple] = list(fuse(text_only_triples, vlm_triples, config))

    # JSON-safe entity dump (Entity is a pydantic model -> model_dump).
    entities_dump: dict[str, list] = {}
    for block_id, ents in entities_by_block.items():
        entities_dump[block_id] = [
            e.model_dump() if hasattr(e, "model_dump") else e for e in ents
        ]

    linking_dump = (
        linking_result.model_dump()
        if hasattr(linking_result, "model_dump")
        else dict(linking_result or {})
    )

    return DocumentExtraction(
        doc_id=doc.doc_id,
        triples=fused,
        entities=entities_dump,
        linking=linking_dump,
        n_figures=len(figures),
        n_tables=len(tables),
        text_only_triples=text_only_triples,
        vlm_triples=vlm_triples,
    )


def run_pipeline(
    pdf_paths: list[str],
    config: LitGraphConfig,
    ingested: Optional[list[IngestedDocument]] = None,
) -> PipelineResult:
    """Run the full pipeline over a set of documents and build the graph.

    If ``ingested`` is provided, those documents are used directly and **no real
    PDF is read** (this is how the demo and the test-suite run offline).
    Otherwise each path in ``pdf_paths`` is ingested via
    :func:`~litgraph.ingest.pdf_ingest.ingest_pdf`.

    Each document is extracted with :func:`extract_document`; its fused triples
    are added to a shared :class:`~litgraph.graph.builder.GraphBuilder` keyed by
    ``doc_id``.  The builder is then run to produce a single resolved
    :class:`~litgraph.graph.builder.KnowledgeGraph`.

    Args:
        pdf_paths: Paths to source PDFs.  Ignored when ``ingested`` is given.
        config: Active configuration.
        ingested: Optional pre-ingested documents to use instead of reading PDFs.

    Returns:
        A :class:`PipelineResult` whose :attr:`~PipelineResult.graph` is the
        built knowledge graph.
    """
    from litgraph.graph.builder import GraphBuilder

    # --- Resolve the set of documents to process -----------------------------
    if ingested is not None:
        documents = list(ingested)
        _LOG.info("Using %d pre-ingested document(s) (no PDF read)", len(documents))
    else:
        from litgraph.ingest.pdf_ingest import ingest_pdf

        documents = []
        for path in progress(list(pdf_paths), desc="ingest"):
            _LOG.info("Ingesting %s", path)
            documents.append(ingest_pdf(path, config))

    # --- Extract per document and accumulate into the graph builder ----------
    builder = GraphBuilder(config)
    extractions: list[DocumentExtraction] = []

    for doc in progress(documents, desc="extract", total=len(documents)):
        extraction = extract_document(doc, config)
        extractions.append(extraction)
        builder.add_triples(doc.doc_id, extraction.triples)

    graph = builder.build()
    _LOG.info("Built graph with %d node(s)", graph.stats().n_nodes)

    return PipelineResult(extractions=extractions, graph=graph)
