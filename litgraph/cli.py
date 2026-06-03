# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Command-line interface for LitGraph.

A thin :mod:`typer` front end over the pipeline.  Every command honours a
``--config`` YAML override, seeds the RNG via
:func:`litgraph.config.set_global_seed`, and configures logging through
:func:`litgraph.config.setup_logging`.

To keep ``litgraph --help`` fast, all heavy or sibling LitGraph submodules
(pipeline, graph, query, …) are imported **lazily inside the command body** and
never at module import time.  Importing this module therefore needs only the
core dependencies (``typer``, ``rich``, ``pydantic``, ``networkx``).

The :func:`demo` command runs the full pipeline end-to-end with the default
(mock) backends on a bundled sample document, builds a graph, runs a couple of
natural-language queries, and writes ``demo.graphml``, ``demo.cypher`` and a
``query_transcript.md`` to the output directory.  It is designed never to hard
fail: if the bundled ingested sample is missing it synthesises a minimal
in-memory document instead.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import typer

from litgraph import __version__
from litgraph.config import (
    LitGraphConfig,
    get_logger,
    load_config,
    set_global_seed,
    setup_logging,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime import cost
    from litgraph.ingest.types import IngestedDocument

app = typer.Typer(
    name="litgraph",
    help="LitGraph — turn scientific PDFs into a queryable knowledge graph.",
    no_args_is_help=True,
    add_completion=False,
)

# Shared option definitions ------------------------------------------------

_CONFIG_OPTION = typer.Option(
    None,
    "--config",
    "-c",
    help="Path to a YAML config override (defaults to built-in mock config).",
)


# Internal helpers ---------------------------------------------------------


def _bootstrap(config_path: Optional[Path]) -> LitGraphConfig:
    """Load config, seed RNG, and set up logging.

    Args:
        config_path: Optional path to a YAML override file.  ``None`` loads the
            built-in defaults (all-mock, offline pipeline).

    Returns:
        The fully resolved :class:`~litgraph.config.LitGraphConfig`.
    """
    config = load_config(str(config_path) if config_path is not None else None)
    set_global_seed(config.seed)
    setup_logging(config.log_level)
    return config


def _console():
    """Return a :class:`rich.console.Console` (rich is a core dependency)."""
    from rich.console import Console

    return Console()


def _build_demo_document(doc_id: str = "demo01") -> "IngestedDocument":
    """Construct a small deterministic in-memory document for the demo.

    Used as a fallback when ``data/ingested/<doc_id>.json`` is not bundled, so
    :func:`demo` never hard fails.  The text deliberately contains a couple of
    quantitative facts the mock extractors can recover (a PCE figure and an
    IC50 assay value) plus one figure with a matching caption.

    Args:
        doc_id: Identifier to stamp on the synthesised document.

    Returns:
        A minimal but well-formed :class:`IngestedDocument`.
    """
    from litgraph.ingest.types import (
        BBox,
        Caption,
        Figure,
        IngestedDocument,
        Page,
        TextBlock,
    )

    body = (
        "The perovskite solar cell achieved a power conversion efficiency of "
        "22.1%. The compound aspirin showed an IC50 of 5.0 nM in the binding "
        "assay. Characterisation was performed by XRD and the band gap was "
        "measured at 1.55 eV."
    )
    block = TextBlock(
        id=f"{doc_id}-p1-b0",
        page=1,
        bbox=BBox(x0=72.0, y0=100.0, x1=523.0, y1=180.0, page=1),
        text=body,
        kind="paragraph",
        order=0,
    )
    caption = Caption(
        id=f"{doc_id}-p1-cap0",
        page=1,
        bbox=BBox(x0=72.0, y0=420.0, x1=523.0, y1=440.0, page=1),
        text="Figure 1. Current-voltage curve of the perovskite solar cell "
        "with a power conversion efficiency of 22.1%.",
        label="Figure 1",
        target_kind="figure",
    )
    figure = Figure(
        id=f"{doc_id}-p1-fig0",
        page=1,
        bbox=BBox(x0=120.0, y0=220.0, x1=460.0, y1=410.0, page=1),
        image_path=None,
        caption_id=None,
    )
    page = Page(
        number=1,
        width=595.0,
        height=842.0,
        text_blocks=[block],
        figures=[figure],
        captions=[caption],
    )
    return IngestedDocument(
        doc_id=doc_id,
        source_path=f"<synthetic:{doc_id}>",
        title="A demonstration perovskite solar cell study",
        year=2026,
        authors=["LitGraph Demo"],
        pages=[page],
    )


def _load_ingested_document(path: Path) -> "IngestedDocument":
    """Load an :class:`IngestedDocument` from a ``model_dump`` JSON file.

    Args:
        path: Path to a JSON file produced by ``IngestedDocument.model_dump()``.

    Returns:
        The validated :class:`IngestedDocument`.
    """
    from litgraph.ingest.types import IngestedDocument

    data = json.loads(path.read_text(encoding="utf-8"))
    return IngestedDocument.model_validate(data)


def _provenance_lines(provs: list) -> list[str]:
    """Render a list of ``Provenance`` objects as short human-readable lines.

    Args:
        provs: Provenance objects (Pydantic models from the graph schema).

    Returns:
        One compact string per provenance entry.
    """
    lines: list[str] = []
    for prov in provs:
        parts = [f"doc={prov.doc_id}", f"source={prov.source_type}"]
        if prov.page is not None:
            parts.append(f"page={prov.page}")
        if prov.element_id:
            parts.append(f"element={prov.element_id}")
        if prov.extractor:
            parts.append(f"extractor={prov.extractor}")
        if prov.snippet:
            snippet = prov.snippet.strip().replace("\n", " ")
            if len(snippet) > 140:
                snippet = snippet[:137] + "..."
            parts.append(f'snippet="{snippet}"')
        lines.append("; ".join(parts))
    return lines


# Commands -----------------------------------------------------------------


@app.command()
def version() -> None:
    """Print the LitGraph version and exit."""
    console = _console()
    console.print(f"litgraph {__version__}")


@app.command()
def ingest(
    pdf: Path = typer.Argument(..., help="Path to the input PDF."),
    config: Optional[Path] = _CONFIG_OPTION,
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Where to write the ingested document JSON "
        "(defaults to {output_dir}/ingested/{doc_id}.json).",
    ),
) -> None:
    """Ingest a single PDF into a typed :class:`IngestedDocument` JSON file."""
    cfg = _bootstrap(config)
    console = _console()
    log = get_logger(__name__)

    from litgraph.ingest.pdf_ingest import ingest_pdf

    log.info("Ingesting %s", pdf)
    doc = ingest_pdf(str(pdf), cfg)

    if out is None:
        out = Path(cfg.output_dir) / "ingested" / f"{doc.doc_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(doc.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    n_pages = len(doc.pages)
    n_figs = sum(1 for _ in doc.iter_figures())
    n_tables = sum(1 for _ in doc.iter_tables())
    console.print(
        f"Ingested doc_id={doc.doc_id}: {n_pages} pages, "
        f"{n_figs} figures, {n_tables} tables -> {out}"
    )


@app.command()
def extract(
    pdf: Path = typer.Argument(..., help="Path to the input PDF."),
    config: Optional[Path] = _CONFIG_OPTION,
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Where to write the extraction JSON (defaults to stdout summary only).",
    ),
) -> None:
    """Run ingestion + extraction for one PDF and report the triples found."""
    cfg = _bootstrap(config)
    console = _console()
    log = get_logger(__name__)

    from litgraph.ingest.pdf_ingest import ingest_pdf
    from litgraph.pipeline import extract_document

    log.info("Extracting from %s", pdf)
    doc = ingest_pdf(str(pdf), cfg)
    extraction = extract_document(doc, cfg)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(extraction.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        console.print(f"Wrote extraction -> {out}")

    console.print(
        f"doc_id={extraction.doc_id}: {len(extraction.triples)} triples "
        f"({len(extraction.text_only_triples)} text-only, "
        f"{len(extraction.vlm_triples)} vlm) over "
        f"{extraction.n_figures} figures / {extraction.n_tables} tables"
    )


@app.command()
def build(
    pdfs: list[Path] = typer.Argument(..., help="One or more input PDFs."),
    out: Path = typer.Option(
        ...,
        "--out",
        "-o",
        help="Output GraphML path.",
    ),
    cypher: Optional[Path] = typer.Option(
        None,
        "--cypher",
        help="Optional path to also write a Neo4j Cypher MERGE script.",
    ),
    config: Optional[Path] = _CONFIG_OPTION,
) -> None:
    """Build a knowledge graph from one or more PDFs and serialise it."""
    cfg = _bootstrap(config)
    console = _console()
    log = get_logger(__name__)

    from litgraph.pipeline import run_pipeline

    pdf_paths = [str(p) for p in pdfs]
    log.info("Building graph from %d PDF(s)", len(pdf_paths))
    result = run_pipeline(pdf_paths, cfg)
    kg = result.graph
    if kg is None:
        raise typer.Exit(code=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    kg.to_graphml(str(out))
    console.print(f"Wrote GraphML -> {out}")

    if cypher is not None:
        from litgraph.graph.neo4j_adapter import to_cypher_script

        cypher.parent.mkdir(parents=True, exist_ok=True)
        cypher.write_text(to_cypher_script(kg), encoding="utf-8")
        console.print(f"Wrote Cypher script -> {cypher}")

    stats = kg.stats()
    console.print(
        f"Graph: {stats.n_nodes} nodes, {stats.n_edges} edges, "
        f"{stats.n_documents} document(s)"
    )


@app.command()
def query(
    question: str = typer.Argument(..., help="A natural-language question."),
    graph: Path = typer.Option(
        ...,
        "--graph",
        "-g",
        help="Path to a GraphML file produced by `litgraph build`.",
    ),
    config: Optional[Path] = _CONFIG_OPTION,
) -> None:
    """Answer a natural-language question against a saved knowledge graph."""
    cfg = _bootstrap(config)
    console = _console()

    from litgraph.graph.builder import KnowledgeGraph
    from litgraph.query.engine import QueryEngine

    kg = KnowledgeGraph.from_graphml(str(graph))
    engine = QueryEngine(kg, cfg)
    result = engine.ask(question)

    console.print(f"Q: {result.question}")
    console.print(f"A: {result.answer}")
    if result.rows:
        console.print(f"({len(result.rows)} row(s))")
    for line in _provenance_lines(result.provenance):
        console.print(f"  - {line}")


@app.command()
def eval(
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        help="Directory holding ground_truth/ and ingested/ (defaults to config.data_dir).",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Where to write the Markdown evaluation report.",
    ),
    config: Optional[Path] = _CONFIG_OPTION,
) -> None:
    """Run the evaluation harness (text-only vs multimodal ablation)."""
    cfg = _bootstrap(config)
    console = _console()

    from litgraph.eval.harness import run_evaluation, write_markdown_report

    resolved_data_dir = str(data_dir) if data_dir is not None else cfg.data_dir
    report = run_evaluation(cfg, resolved_data_dir)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_markdown_report(report, str(out))
        console.print(f"Wrote evaluation report -> {out}")

    console.print(f"Figure-caption accuracy: {report.figure_caption_accuracy:.3f}")
    for row in report.ablation:
        prf = row.prf
        console.print(
            f"  {row.setting:<12} P={prf.precision:.3f} "
            f"R={prf.recall:.3f} F1={prf.f1:.3f}"
        )


@app.command()
def demo(
    out_dir: Path = typer.Option(
        Path("outputs/demo"),
        "--out-dir",
        "-o",
        help="Directory to write demo artifacts into.",
    ),
    config: Optional[Path] = _CONFIG_OPTION,
) -> None:
    """Run the full pipeline end-to-end on a bundled sample with mock backends.

    Loads (or synthesises) a demo document, builds the graph, runs a couple of
    natural-language queries, and writes ``demo.graphml``, ``demo.cypher`` and
    ``query_transcript.md`` to ``out_dir``.  Designed never to hard fail.
    """
    cfg = _bootstrap(config)
    console = _console()
    log = get_logger(__name__)

    from litgraph.pipeline import run_pipeline
    from litgraph.query.engine import QueryEngine

    out_dir.mkdir(parents=True, exist_ok=True)

    # Locate the bundled ingested sample; fall back to a synthetic doc.
    doc_id = "demo01"
    ingested_path = Path(cfg.data_dir) / "ingested" / f"{doc_id}.json"
    if ingested_path.exists():
        log.info("Loading bundled ingested sample: %s", ingested_path)
        try:
            doc = _load_ingested_document(ingested_path)
        except Exception as exc:  # noqa: BLE001 - never hard fail the demo
            log.warning("Could not load %s (%s); using synthetic doc.", ingested_path, exc)
            doc = _build_demo_document(doc_id)
    else:
        log.info("No bundled sample at %s; building synthetic demo doc.", ingested_path)
        doc = _build_demo_document(doc_id)

    # Run the pipeline using the provided ingested document (no real PDF needed).
    result = run_pipeline([], cfg, ingested=[doc])
    kg = result.graph
    if kg is None:
        console.print("Demo pipeline produced no graph.")
        raise typer.Exit(code=1)

    # Serialise the graph.
    graphml_path = out_dir / "demo.graphml"
    cypher_path = out_dir / "demo.cypher"
    transcript_path = out_dir / "query_transcript.md"

    kg.to_graphml(str(graphml_path))

    from litgraph.graph.neo4j_adapter import to_cypher_script

    cypher_path.write_text(to_cypher_script(kg), encoding="utf-8")

    # Run a couple of sample NL queries and record a transcript.
    engine = QueryEngine(kg, cfg)
    sample_questions = [
        "Which materials have a power conversion efficiency above 20%?",
        "Which compounds have an IC50 below 100 nM?",
        "What properties does MAPbI3 have?",
    ]
    transcript_lines: list[str] = [
        "# LitGraph demo — query transcript",
        "",
        f"Document: `{doc.doc_id}` — {doc.title or 'untitled'}",
        "",
    ]
    query_summaries: list[tuple[str, str]] = []
    for question in sample_questions:
        try:
            qresult = engine.ask(question)
            answer = qresult.answer
            provs = qresult.provenance
        except Exception as exc:  # noqa: BLE001 - keep the demo resilient
            log.warning("Query failed (%s): %s", question, exc)
            answer = f"(query failed: {exc})"
            provs = []
        query_summaries.append((question, answer))
        transcript_lines.append(f"## Q: {question}")
        transcript_lines.append("")
        transcript_lines.append(f"**A:** {answer}")
        transcript_lines.append("")
        prov_lines = _provenance_lines(provs)
        if prov_lines:
            transcript_lines.append("Provenance:")
            transcript_lines.append("")
            for line in prov_lines:
                transcript_lines.append(f"- {line}")
            transcript_lines.append("")
    transcript_path.write_text("\n".join(transcript_lines), encoding="utf-8")

    # Print an ASCII summary table via rich.
    from rich.table import Table as RichTable

    stats = kg.stats()
    summary = RichTable(title="LitGraph demo summary")
    summary.add_column("metric")
    summary.add_column("value", justify="right")
    n_triples = sum(len(e.triples) for e in result.extractions)
    summary.add_row("document", doc.doc_id)
    summary.add_row("triples extracted", str(n_triples))
    summary.add_row("graph nodes", str(stats.n_nodes))
    summary.add_row("graph edges", str(stats.n_edges))
    summary.add_row("documents", str(stats.n_documents))
    summary.add_row("queries run", str(len(query_summaries)))
    console.print(summary)

    console.print(f"GraphML       -> {graphml_path}")
    console.print(f"Cypher script -> {cypher_path}")
    console.print(f"Transcript    -> {transcript_path}")
    for question, answer in query_summaries:
        console.print(f"Q: {question}")
        console.print(f"A: {answer}")


def main() -> None:
    """Console-script entry point (``litgraph`` -> ``app``)."""
    app()


if __name__ == "__main__":
    main()
