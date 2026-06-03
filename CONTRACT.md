# LitGraph — Implementation Contract (authoritative)

This file is the **binding API spec** for every module. The foundation files
(`litgraph/ingest/types.py`, `litgraph/graph/schema.py`, `litgraph/config.py`,
`litgraph/logging_utils.py`, and all `__init__.py`) are **already written and
frozen** — import from them, do not redefine their types.

## Non-negotiable rules
1. **Lazy heavy imports.** `torch`, `transformers`, `qwen_vl_utils`, `fitz`
   (pymupdf), `pdfplumber`, `pytesseract`, `doctr`, `rdkit`, `chemdataextractor`,
   `spacy`/`scispacy`, `neo4j`, `matplotlib`, `pint`, `PIL` **must be imported
   inside the function/method that uses them**, never at module top level. Top
   level may import only: stdlib, `pydantic`, `networkx`, `rapidfuzz`, `numpy`,
   `yaml`, and other `litgraph` modules. `import litgraph` and importing any
   single module must succeed with only the core deps installed.
2. **Graceful degradation.** If a heavy lib is missing, raise
   `ImportError("<feature> needs `pip install litgraph[<extra>]`")` *only when
   that code path runs* — not at import time.
3. **Mock backends are first-class.** `config.vlm.backend`, `config.ner.backend`,
   `config.llm.backend`, `config.chem.use_rdkit/use_chemdataextractor` all
   support a deterministic, dependency-free path. With the default config the
   entire pipeline (ingest → graph → query → eval) runs offline and is fully
   reproducible (seeded). Mock outputs must be deterministic given the same input.
4. **Provenance everywhere.** Every `Triple` carries a `Provenance`. Every graph
   node/edge keeps a provenance list. Query answers return provenance.
5. **Style.** Python 3.11+, full type hints, Google-style docstrings, GPLv3
   SPDX header (`# SPDX-License-Identifier: GPL-3.0-or-later`) as line 1 of each
   `.py`. Pydantic v2 syntax. No bare `except:` (use `except Exception`).

## Frozen foundation types (import these)
From `litgraph.ingest.types`: `BBox` (`.width/.height/.area/.center()/.iou()/
.vertical_distance()/.horizontal_overlap()`), `TextBlock`, `Caption`, `Table`
(`.n_rows/.n_cols`), `Figure`, `Page`, `IngestedDocument` (`.iter_text_blocks()`,
`.iter_figures()`, `.iter_tables()`, `.iter_captions()`, `.get_caption(id)`,
`.get_page(n)`, `.full_text`).

From `litgraph.graph.schema`: `NodeType`{DOCUMENT,COMPOUND,MATERIAL,PROPERTY,
METHOD,MEASUREMENT,ASSAY}, `EdgeType`{MENTIONS,HAS_PROPERTY,HAS_VALUE,MEASURED_AS,
USES_METHOD,REPORTED_IN,ASSAYED_BY,RELATED_TO}, `Provenance`, `Node`
(`.canonical_key()`), `Edge`, `Triple` (`.canonical_signature()`), `GraphStats`,
`normalize_text()`.

From `litgraph.config`: `LitGraphConfig` (+ nested `IngestConfig`, `OCRConfig`,
`FigureCaptionConfig`, `VLMConfig`, `NERConfig`, `ChemConfig`, `LLMConfig`,
`GraphConfig`, `QueryConfig`, `EvalConfig`), `load_config(path=None)`,
`set_global_seed(seed)`, `setup_logging(level)`, `get_logger(name)`.

From `litgraph.logging_utils`: `progress(iterable, desc="", total=None)`.

## Data flow
`ingest_pdf` → `IngestedDocument` → `parse` (tables + figure/caption links) →
`extract` (NER + chem + relations + VLM over figures/tables) → `fuse` →
`list[Triple]` → `GraphBuilder` (+ `EntityResolver`) → `KnowledgeGraph` →
`query` / `eval`. Orchestrated by `litgraph/pipeline.py`.

## Modules to implement (exact public API)

### `litgraph/ingest/pdf_ingest.py`
- `class PdfIngestor:` `__init__(self, config: LitGraphConfig)`; `ingest(self, path) -> IngestedDocument`.
- `ingest_pdf(path, config: LitGraphConfig) -> IngestedDocument` (convenience).
- Use `fitz` (PyMuPDF) for text blocks + image rects + page size; `pdfplumber`
  for table candidates (delegate structure to `parse.tables.recover_tables`).
  Detect captions by regex `^(Fig(?:ure)?|Table|Scheme)\s*\.?\s*\d+` and tag the
  `TextBlock.kind="caption"` + emit a `Caption`. Save figure images to
  `{output_dir}/figures/{doc_id}/{fig_id}.png`; set `Figure.image_path`.
- If a page's extracted text < `config.ocr.min_text_chars_for_skip` and
  `config.ocr.enabled`, call `ocr.ocr_page(...)` and set `page.ocr_used=True`.
- Missing PDF libs → `ImportError("PDF ingestion needs `pip install litgraph[pdf]`")`.

### `litgraph/ingest/ocr.py`
- `page_needs_ocr(page: Page, config) -> bool`.
- `ocr_page(pdf_path: str, page_number: int, config) -> list[TextBlock]` (lazy
  pytesseract/doctr + PIL; render page via pymupdf at `config.ingest.render_dpi`).

### `litgraph/parse/tables.py`
- `recover_tables(pdf_path: str, page: Page, config) -> list[Table]`. Lazy
  `pdfplumber`; reconstruct `rows: list[list[str]]`, fill `raw_text`, attach a
  generated `id` (`{page}-tbl-{i}`) and `bbox`.

### `litgraph/parse/figure_caption.py`
- `class LinkingResult(pydantic BaseModel)`: `links: list[tuple[str, str, float]]`
  (figure_id, caption_id, score), `unmatched_figures: list[str]`,
  `scores: dict[str, float]`.
- `class FigureCaptionLinker:` `__init__(self, config)`; `link(self, doc:
  IngestedDocument) -> LinkingResult` — **mutates** matched `Figure.caption_id`.
  Score = `spatial_weight * spatial + semantic_weight * semantic`, where spatial
  rewards a caption directly below (or above) the figure within `max_distance`
  and with horizontal overlap; semantic = token-overlap (Jaccard) of figure
  context vs caption text, plus a strong boost when the caption `label` matches a
  "Figure N" reference near the figure. Greedy max-score assignment, one caption
  per figure.
- `link_figures_to_captions(doc, config) -> LinkingResult` (convenience).

### `litgraph/extract/vlm.py`
- `class VLMBackend(abc.ABC):` `understand_figure(self, image_path: Optional[str],
  caption_text: str, context: str) -> list[Triple]`; `understand_table(self,
  table: Table, caption_text: str, context: str) -> list[Triple]`.
- `class MockVLMBackend(VLMBackend):` deterministic. Parse caption/table text with
  regex to emit quantitative triples (e.g. "PCE of 22.1%" →
  Triple(subject=<material/compound from caption>, predicate="has_property",
  object="power conversion efficiency", value=22.1, unit="%", relation="=",
  object_type=PROPERTY)). Provenance `source_type="vlm"`, `extractor="mock-vlm"`.
  Reuse `extract.chem.parse_measurement`.
- `class Qwen2VLBackend(VLMBackend):` lazy transformers/torch; load
  `config.vlm.model_name`; prompt for JSON facts; tolerant JSON parse → Triples.
- `get_vlm_backend(config) -> VLMBackend` (dispatch on `config.vlm.backend`).

### `litgraph/extract/chem.py`
- `class ChemNormResult(BaseModel)`: `input: str`, `smiles: Optional[str]`,
  `inchikey: Optional[str]`, `canonical_name: str`, `is_valid: bool`.
- `class ChemMention(BaseModel)`: `text: str`, `start: int`, `end: int`,
  `norm: Optional[ChemNormResult]`.
- `class MeasurementValue(BaseModel)`: `value: Optional[float]`, `unit:
  Optional[str]`, `relation: Optional[str]`, `raw: str`.
- `normalize_compound(mention: str, config) -> ChemNormResult` (lazy rdkit; if
  rdkit/CDE absent or `use_rdkit=False`, return `is_valid=False`, canonical_name=
  cleaned mention). `extract_chem_entities(text, config) -> list[ChemMention]`
  (CDE if available; else a curated regex/gazetteer fallback).
- `parse_measurement(text: str) -> Optional[MeasurementValue]` — regex over
  number + optional relation (>, <, =, ~, ≥, ≤) + unit (%, eV, nM, µM, mAh/g,
  K, °C, mol, GPa, S/cm, ...). Pure stdlib `re`; no heavy deps.

### `litgraph/extract/ner.py`
- `class Entity(BaseModel)`: `text`, `label` (MATERIAL|PROPERTY|METHOD|COMPOUND|
  ASSAY|MEASUREMENT|OTHER), `start: int`, `end: int`, `score: float = 1.0`.
- `class SciNER:` `__init__(self, config)`; `extract(self, text: str) ->
  list[Entity]`. `backend="mock"` = curated gazetteer/regex (materials,
  properties like "band gap"/"PCE"/"IC50", methods like "DFT"/"XRD"/"HPLC").
  `scispacy`/`spacy` backends lazy-load the model.

### `litgraph/extract/relations.py`
- `extract_relations(blocks: list[TextBlock], entities_by_block:
  dict[str, list[Entity]], config) -> list[Triple]`. Pattern/proximity rules
  pairing a subject entity with a property+measurement in the same sentence.
  Provenance `source_type="text"`, `element_id=block.id`, snippet=sentence.

### `litgraph/extract/fusion.py`
- `fuse(text_triples: list[Triple], vlm_triples: list[Triple], config) ->
  list[Triple]`. Dedup by `canonical_signature()`; on collision keep the higher
  `confidence`, merge provenance (extend list), prefer a numeric `value` if one
  side has it. Stable order.

### `litgraph/pipeline.py`
- `class DocumentExtraction(BaseModel)`: `doc_id`, `triples: list[Triple]`,
  `entities: dict[str, list]` (json-safe), `linking: dict` (LinkingResult dump),
  `n_figures`, `n_tables`, `text_only_triples: list[Triple]`,
  `vlm_triples: list[Triple]`.
- `class PipelineResult(BaseModel)`: `extractions: list[DocumentExtraction]`;
  plus a non-serialized `.graph: KnowledgeGraph` attribute (use
  `model_config = ConfigDict(arbitrary_types_allowed=True)` and an
  `Optional[object]` field, or attach post-construction).
- `extract_document(doc: IngestedDocument, config, vlm=None) ->
  DocumentExtraction` — runs NER+chem+relations (text) and VLM over linked
  figures/tables, then `fuse`. Must also retain `text_only_triples` (no VLM) and
  `vlm_triples` separately so the eval ablation can reuse them.
- `run_pipeline(pdf_paths: list[str], config, ingested: Optional[list[IngestedDocument]]=None)
  -> PipelineResult` — ingest each (or use provided `ingested`), parse, extract,
  build graph with `GraphBuilder`, return result with `.graph` set. Use
  `progress(...)` and `get_logger(__name__)`. The `ingested` param lets the demo
  and tests run without real PDFs.

### `litgraph/graph/resolve.py`
- `class ResolutionResult(BaseModel)`: `merged_nodes: list[Node]`,
  `id_map: dict[str, str]` (original id → canonical id).
- `class EntityResolver:` `__init__(self, config)`; `resolve(self, nodes:
  list[Node]) -> ResolutionResult`. Group by `canonical_key()`; within a type,
  fuzzy-merge names via `rapidfuzz.fuzz.token_sort_ratio >= config.graph.
  fuzzy_threshold`. Merge aliases + provenance; pick a representative id/name.

### `litgraph/graph/builder.py`
- `class KnowledgeGraph:` wraps a `networkx.MultiDiGraph` (`self.g`). Methods:
  `to_graphml(path)` (serialize node/edge `attributes` + `provenance` to JSON
  strings for GraphML scalar compatibility, restore on load), `stats() ->
  GraphStats`, `provenance_for(node_id) -> list[Provenance]`,
  `nodes_by_type(t: NodeType) -> list[dict]`, `get_node(id)`, `neighbors(id)`,
  `from_graphml(path)` classmethod.
- `class GraphBuilder:` `__init__(self, config)`; `add_triples(self, doc_id: str,
  triples: list[Triple]) -> None` (creates/updates Document, subject, object
  nodes; adds typed edges with provenance; measurements become MEASUREMENT nodes
  with value/unit attrs); `build(self) -> KnowledgeGraph` (runs EntityResolver,
  remaps ids, returns the graph). A Document node per `doc_id`; every fact edge
  also gets a `REPORTED_IN` link to its Document.

### `litgraph/graph/neo4j_adapter.py`
- `to_cypher_script(kg: KnowledgeGraph) -> str` — `MERGE` statements (no live DB
  needed; paste into Neo4j Browser). Escape strings; label = NodeType value.
- `class Neo4jExporter:` `__init__(self, config)`; `export(self, kg)` (lazy
  `neo4j` driver; `MERGE` nodes/edges in a transaction); `close()`.

### `litgraph/query/nl2cypher.py`
- `class GraphQuery(BaseModel)`: `kind: Literal["canned","cypher"]`,
  `canned: Optional[str]`, `params: dict`, `cypher: Optional[str]`,
  `explanation: str`.
- `class NL2CypherTranslator:` `__init__(self, config)`; `translate(self,
  question: str) -> GraphQuery`. `backend="mock"` = regex/intent rules mapping
  e.g. "materials with <property> above <value>" → canned
  `materials_with_property_above`. Also emit an equivalent Cypher string for
  display. Real backends (hf/openai) lazy.

### `litgraph/query/traversals.py`
- `class Answer(BaseModel)`: `text: str`, `fields: dict`,
  `provenance: list[Provenance]`.
- `materials_with_property_above(kg, property_name: str, threshold: float,
  unit: Optional[str]=None, max_results: int=50) -> list[Answer]`.
- `compounds_with_assay_result(kg, assay: str, relation: str, threshold: float,
  unit=None) -> list[Answer]`.
- `provenance_for(kg, node_id: str) -> list[Provenance]`.
- `list_properties_of(kg, entity_name: str) -> list[Answer]`.

### `litgraph/query/engine.py`
- `class QueryResult(BaseModel)`: `question`, `answer: str`, `rows: list[dict]`,
  `provenance: list[Provenance]`, `query: GraphQuery`.
- `class QueryEngine:` `__init__(self, kg, config)`; `ask(self, question: str) ->
  QueryResult` (translate → dispatch to traversal → format answer + provenance).

### `litgraph/eval/metrics.py`
- `class PRF(BaseModel)`: `precision`, `recall`, `f1`, `tp`, `fp`, `fn`.
- `triple_prf(pred: list[Triple], gold: list[Triple], fuzzy_threshold: int=85) ->
  PRF`. Match on `canonical_signature()` with rapidfuzz fuzzy fallback on the
  subject/object strings; numeric values match within 1% tolerance. Greedy
  one-to-one matching.
- `figure_caption_accuracy(pred_links: list[tuple[str,str]],
  gold_links: list[tuple[str,str]]) -> float` (fraction of gold figure→caption
  pairs recovered).

### `litgraph/eval/harness.py`
- `class AblationRow(BaseModel)`: `setting: str` ("text-only"|"multimodal"),
  `prf: PRF`. `class EvalReport(BaseModel)`: `per_document: dict`,
  `ablation: list[AblationRow]`, `figure_caption_accuracy: float`, `summary: dict`.
- `run_evaluation(config, data_dir: str) -> EvalReport`. Load each
  `data/ground_truth/*.json`; build the matching `IngestedDocument` from
  `data/ingested/*.json` if present (else synth). Run `extract_document`; compute
  PRF for **text-only** (use `text_only_triples`) vs **multimodal**
  (fused). Also compute figure-caption accuracy.
- `write_markdown_report(report, path)` and `write_plots(report, out_dir)`
  (matplotlib lazy; if absent, log + skip, do not crash).

### `litgraph/cli.py`
- Typer `app = typer.Typer()`. Commands: `ingest PDF [--config]`,
  `extract PDF [--config]`, `build PDF... --out graph.graphml [--cypher out.cypher]`,
  `query "question" --graph graph.graphml`, `eval [--data-dir] [--out]`,
  `demo [--out-dir]` (one command: builds the bundled sample doc with mock
  backends, builds the graph, runs a sample NL query, writes graphml + cypher +
  a query transcript, prints a summary), `version`. Rich console output, honor
  `--config`, call `set_global_seed`/`setup_logging`.

## Ground-truth & sample data layout (under `data/`)
- `data/ground_truth/<doc_id>.json`:
  ```json
  {
    "doc_id": "demo01",
    "triples": [
      {"subject":"...", "subject_type":"Material", "predicate":"has_property",
       "object":"power conversion efficiency", "object_type":"Property",
       "value":22.1, "unit":"%", "relation":"="}
    ],
    "figure_caption_links": [["demo01-p1-fig0","demo01-p1-cap0"]]
  }
  ```
- `data/ingested/<doc_id>.json`: an `IngestedDocument.model_dump()` so eval/demo
  run with **no real PDF**. (Provide at least one synthetic `demo01`.)
- `data/README.md`: how to fetch real CC-BY PDFs (PMC OA / ChemRxiv) via
  `data/fetch_samples.py`; note we don't commit third-party PDFs.

## Testing
- `pytest` must pass with only core deps installed (mock backends). Heavy-dep
  tests use `pytest.importorskip(...)`. Tests live in `tests/test_<module>.py`,
  build small in-memory `IngestedDocument`/`Triple` fixtures (no PDF needed),
  and assert on pipeline/graph/query/eval behavior deterministically.
