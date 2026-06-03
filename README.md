# LitGraph

**Turn scientific PDFs into a queryable, multimodal knowledge graph — with provenance.**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

LitGraph ingests scientific PDFs (chemistry, materials, drug discovery), extracts
entities and relations from **both text and figures/tables**, fuses them into typed
triples, and builds a queryable knowledge graph you can ask natural-language
questions against — every answer carrying provenance back to the originating paper,
figure, or table.

---

## Motivation

The scientific literature is overwhelmingly **unstructured**. The facts a
researcher actually wants — a material's power conversion efficiency, a compound's
IC50, the method used to measure a band gap — are scattered across prose, and
crucially, **many of them live only in figures and tables**, never restated in the
body text.

A text-only extraction pipeline systematically misses these multimodal facts. On
the bundled demo document, **4 of 6 ground-truth facts** appear only in a figure
caption or a table; a text-only reader recovers just 33% of them. LitGraph closes
that gap by running a Vision-Language Model over figures and tables alongside text
extraction, then fusing both streams into one provenance-tracked graph.

LitGraph is built to be **runnable by anyone, anywhere**: every backend defaults to
a deterministic, dependency-free *mock* implementation, so the entire pipeline runs
offline with **no GPU and no model downloads**. Real backends (Qwen2-VL,
scispaCy, RDKit/ChemDataExtractor, Neo4j) are pluggable via config and optional
extras.

---

## Architecture

```mermaid
flowchart TD
    PDF([Scientific PDF]) --> ING[ingest<br/>PyMuPDF + pdfplumber<br/>OCR fallback: pytesseract / docTR]
    ING --> DOC[IngestedDocument<br/>text blocks · figures · tables · captions<br/>all with bounding boxes]
    DOC --> PAR[parse<br/>table-structure recovery<br/>FigureCaptionLinker: spatial + semantic]
    PAR --> EXT_T[extract: text<br/>SciNER · RDKit/ChemDataExtractor<br/>measurement+unit · relations]
    PAR --> EXT_V[extract: vision<br/>VLM over figures + tables<br/>default Qwen2-VL-2B · mock backend]
    EXT_T --> FUSE[fuse<br/>typed Triples<br/>dedup · merge provenance]
    EXT_V --> FUSE
    FUSE --> GRAPH[graph<br/>EntityResolver dedup<br/>GraphBuilder]
    GRAPH --> KG[(KnowledgeGraph<br/>networkx MultiDiGraph)]
    KG --> EXPORT[GraphML · Cypher · Neo4j]
    KG --> QUERY[query<br/>NL2Cypher + canned traversals]
    QUERY --> ANS([Answers WITH provenance])
    KG --> EVAL[eval<br/>triple P/R/F1 · linking accuracy<br/>multimodal vs text-only ablation]
```

<details>
<summary>ASCII fallback diagram</summary>

```
   PDF
    |
    v
 [ ingest ]   PyMuPDF + pdfplumber  (OCR fallback: pytesseract / docTR)
    |
    v
 IngestedDocument  { pages: text blocks, figures, tables, captions — all w/ bboxes }
    |
    v
 [ parse ]    table-structure recovery + FigureCaptionLinker (spatial + semantic)
    |
    +-------------------------+
    |                         |
    v                         v
 [ extract: text ]      [ extract: vision ]
  SciNER, chem norm,     VLM over figures
  measurements,          + tables (Qwen2-VL
  relations              / deterministic mock)
    |                         |
    +-----------+-------------+
                |
                v
            [ fuse ]   ->  typed Triples (subject, predicate, object,
                |           value, unit, relation, confidence, provenance)
                v
            [ graph ]  ->  EntityResolver (dedup) + GraphBuilder
                |
                v
        KnowledgeGraph (networkx MultiDiGraph)
                |
        +-------+------------------+----------------+
        |                          |                |
        v                          v                v
 GraphML / Cypher / Neo4j     [ query ]         [ eval ]
                              NL2Cypher +        triple P/R/F1,
                              traversals  ->     linking accuracy,
                              answers WITH       multimodal-vs-
                              provenance         text-only ablation
```

</details>

### Graph schema

**Node types:** `Document` · `Compound` · `Material` · `Property` · `Method` ·
`Measurement` · `Assay`

**Edge types:** `MENTIONS` · `HAS_PROPERTY` · `HAS_VALUE` · `MEASURED_AS` ·
`USES_METHOD` · `REPORTED_IN` · `ASSAYED_BY` · `RELATED_TO`

Every node, edge, and triple carries a **provenance** record (document, page,
element id, extractor, snippet), so any answer can be traced back to its source.

---

## Install

LitGraph requires **Python 3.11 or 3.12** (see [Limitations](#limitations) for the
Python 3.14 caveat).

### Quick start (core / all-mock, offline)

The core install is pure-Python and runs the **entire pipeline** with deterministic
mock backends — no GPU, no downloads:

```bash
git clone https://github.com/litgraph/litgraph
cd litgraph
pip install -e .
```

### Real backends

To enable the real (heavy) backends, install the extras and/or use the bundled
conda environment:

```bash
# all optional extras + dev tooling, via pip
pip install -e ".[all,dev]"

# or, recommended for the chemistry stack (RDKit ships best via conda-forge):
conda env create -f environment.yml
conda activate litgraph
```

> **Note:** RDKit is most reliably installed from **conda-forge** (`conda install
> -c conda-forge rdkit`). The `pip` `[chem]` extra works on most platforms but
> conda is the supported path for the chemistry stack.

### Optional extras

| Extra      | Install                      | Enables |
|------------|------------------------------|---------|
| `pdf`      | `pip install -e ".[pdf]"`    | Real PDF ingestion: PyMuPDF + pdfplumber (text blocks, images, table candidates) |
| `ocr`      | `pip install -e ".[ocr]"`    | OCR fallback for scanned/image PDFs (pytesseract + Pillow) |
| `vlm`      | `pip install -e ".[vlm]"`    | Real Vision-Language Model over figures/tables (torch, transformers, Qwen2-VL) |
| `chem`     | `pip install -e ".[chem]"`   | Compound normalization: RDKit + ChemDataExtractor (SMILES/InChIKey, synonyms) |
| `nlp`      | `pip install -e ".[nlp]"`    | Real scientific NER via spaCy / scispaCy |
| `neo4j`    | `pip install -e ".[neo4j]"`  | Live export to a Neo4j database |
| `viz`      | `pip install -e ".[viz]"`    | Evaluation plots (matplotlib) |

`pip install -e ".[all]"` installs every backend; add `dev` for the test/lint
tooling (`pytest`, `pytest-cov`, `ruff`).

---

## Quickstart

### One command, end-to-end

```bash
litgraph demo --out-dir outputs/demo
```

This runs the full pipeline on the bundled sample document with mock backends and
writes `demo.graphml`, `demo.cypher`, and `query_transcript.md` into the output
directory, then prints a summary table.

### Python API

The following runs offline on core dependencies only (mock backends):

```python
from pathlib import Path

from litgraph.config import load_config, set_global_seed
from litgraph.ingest.types import IngestedDocument
from litgraph.pipeline import run_pipeline
from litgraph.query.engine import QueryEngine
from litgraph.graph.neo4j_adapter import to_cypher_script

cfg = load_config("config/default.yaml")
set_global_seed(cfg.seed)

# Load the bundled synthetic document (no real PDF required).
doc = IngestedDocument.model_validate_json(
    Path("data/ingested/demo01.json").read_text(encoding="utf-8")
)

# Run the pipeline offline with mock backends; res.graph is a KnowledgeGraph.
res = run_pipeline([], cfg, ingested=[doc])

# Serialize the graph.
res.graph.to_graphml("outputs/demo.graphml")
Path("outputs/demo.cypher").write_text(to_cypher_script(res.graph), encoding="utf-8")

# Ask a natural-language question — answers come with provenance.
qe = QueryEngine(res.graph, cfg)
qr = qe.ask("Which materials have a power conversion efficiency above 20%?")
print(qr.answer)
#   -> "MAPbI3: power conversion efficiency = 22.1 %"
print(qr.provenance)
#   -> [Provenance(source_type='text', doc_id='demo01',
#         element_id='demo01-p1-blk0',
#         snippet='The mixed-cation perovskite MAPbI3 exhibits a power
#                  conversion efficiency (PCE) of 22.1% ...')]
```

A few more verified demo queries (all return provenance):

| Question | Answer | Provenance source |
|---|---|---|
| `Which materials have a power conversion efficiency above 20%?` | `MAPbI3: power conversion efficiency = 22.1 %` | text (`demo01-p1-blk0`) |
| `Which compounds have an IC50 below 100 nM?` | `3a: IC50 < 45.0 nM` | table (`demo01-p1-tbl0`) |
| `What properties does MAPbI3 have?` | PCE 22.1 %, band gap 1.55 eV, open-circuit voltage 1.12 V, fill factor 0.79 | text + VLM/figure |

### Real PDFs

To process real PDFs you need the `[pdf]` extra (and, for full accuracy, the real
backends):

```bash
pip install -e ".[pdf]"

# Fetch a few real CC-BY PMC Open Access PDFs into data/pdfs/
python data/fetch_samples.py

# Build a graph from PDFs and export GraphML + Cypher
litgraph build data/pdfs/PMC6261268.pdf --out g.graphml --cypher g.cypher

# Query the saved graph
litgraph query "Which materials have a power conversion efficiency above 20%?" --graph g.graphml
```

Or in Python:

```python
res = run_pipeline(["data/pdfs/PMC6261268.pdf"], cfg)
```

### CLI reference

```bash
litgraph demo  --out-dir outputs/demo            # one-command end-to-end demo
litgraph eval  --data-dir data --out outputs/eval_report.md
litgraph build <pdf...> --out g.graphml --cypher g.cypher
litgraph query "..." --graph g.graphml
litgraph ingest <pdf>                             # PDF -> IngestedDocument JSON
litgraph extract <pdf>                            # report triples found
litgraph version
```

---

## Multimodal vs. text-only ablation

These are the **real outputs** of `litgraph eval` on the bundled demo document
(`demo01`, mock backends, `seed=42`):

| Setting                     | Precision | Recall | F1    |
|-----------------------------|-----------|--------|-------|
| Text-only                   | 1.000     | 0.333  | 0.500 |
| Multimodal (text + VLM)     | 1.000     | 1.000  | 1.000 |

- **Figure-caption linking accuracy:** 1.00
- **Multimodal F1 gain:** **+0.50**

**Interpretation.** 4 of the 6 ground-truth facts live **only** in a figure caption
or a table:

- a figure's **fill factor = 0.79** and **open-circuit voltage = 1.12 V** (figure caption),
- table **IC50** values **3a = 45 nM** and **3b = 120 nM** (table).

The text-only path never sees them, so its recall is 0.333. The VLM reads the
figures and tables and recovers all four, lifting recall to 1.000. The resulting
graph for the single demo document has **15 nodes and 27 edges**.

Reproduce it yourself:

```bash
litgraph eval --data-dir data --out outputs/eval_report.md
```

> The ablation is run on **one synthetic document** by design — it makes the
> multimodal gap exact, reproducible, and offline (no PDFs, no downloads, no GPU).

---

## Project layout

```
litgraph/
├── litgraph/                # the package
│   ├── cli.py               # Typer CLI: demo / eval / build / query / ingest / extract / version
│   ├── config.py            # LitGraphConfig, load_config, set_global_seed, logging
│   ├── pipeline.py          # run_pipeline, extract_document (orchestration)
│   ├── logging_utils.py
│   ├── ingest/              # PdfIngestor (PyMuPDF + pdfplumber), OCR fallback, types
│   ├── parse/               # table recovery + FigureCaptionLinker
│   ├── extract/             # SciNER, chem normalization, measurements, relations, VLM
│   ├── graph/               # EntityResolver, GraphBuilder, KnowledgeGraph, Neo4j adapter, schema
│   ├── query/               # NL2Cypher, canned traversals, QueryEngine
│   └── eval/                # metrics (P/R/F1), ablation harness, reports/plots
├── config/
│   └── default.yaml         # all-mock, offline defaults
├── data/
│   ├── ingested/demo01.json       # synthetic IngestedDocument (no PDF needed)
│   ├── ground_truth/demo01.json   # 6 gold triples + figure-caption links
│   ├── fetch_samples.py           # downloads real CC-BY PMC OA PDFs into data/pdfs/
│   └── README.md
├── cookbook/                # tutorial notebooks (see Cookbook)
├── tests/                   # pytest suite (mock backends; heavy-dep tests guarded)
├── CONTRACT.md              # authoritative module/API spec
├── environment.yml          # conda env for real backends (incl. RDKit via conda-forge)
├── pyproject.toml
└── LICENSE                  # GNU GPL v3.0
```

---

## Configuration

LitGraph is **mock-by-default**. With the shipped `config/default.yaml`, every
backend uses a deterministic, dependency-free implementation, so the whole pipeline
(ingest → graph → query → eval) runs offline and reproducibly (seeded with
`seed: 42`).

To use real backends, edit `config/default.yaml` (and install the matching extras),
then pass it via `--config` on the CLI or `load_config(...)` in Python. The key
switches:

```yaml
vlm:
  backend: mock             # mock | qwen2-vl | hf
  model_name: Qwen/Qwen2-VL-2B-Instruct

ner:
  backend: mock             # mock | scispacy | spacy
  spacy_model: en_core_sci_sm

llm:
  backend: mock             # mock | hf | openai   (NL2Cypher translation)

chem:
  use_rdkit: true           # requires the [chem] extra to actually run RDKit
  use_chemdataextractor: true

graph:
  backend: networkx         # networkx | neo4j
  fuzzy_threshold: 90       # rapidfuzz score (0-100) to merge synonyms
```

Each real backend is **lazily imported** only when its code path runs; if the
corresponding extra is missing, LitGraph raises a clear `ImportError` pointing to
the right `pip install litgraph[<extra>]` — it never fails at import time.

```bash
litgraph build paper.pdf --out g.graphml --config config/default.yaml
```

---

## Limitations

LitGraph is honest about what the default install does and does not do:

- **Mock backends are heuristic.** The default VLM, NER, and chem backends are
  deterministic regex/gazetteer/rule-based stand-ins designed for reproducibility
  and offline runnability — **not** production accuracy. Real-world extraction
  quality requires the real backends (Qwen2-VL VLM via `[vlm]`, scispaCy via
  `[nlp]`, RDKit/ChemDataExtractor via `[chem]`).
- **Entity resolution is name/structure based.** Deduplication uses canonical keys
  plus `rapidfuzz` synonym matching (and SMILES/InChIKey when RDKit is available).
  It does not yet do embedding-based or context-aware coreference. Because
  non-structural keys are case-normalized, case-significant chemical symbols that
  differ only in case (e.g. cobalt `Co` vs. carbon monoxide `CO`) may merge unless
  a structural key (SMILES/InChIKey via `[chem]`) is present.
- **OCR and table recovery need extras.** Scanned-PDF OCR requires `[ocr]`, and
  real PDF parsing / table-structure recovery requires `[pdf]`. Without them, use
  the bundled synthetic `IngestedDocument` JSON.
- **The ablation is a single synthetic document.** The text-only-vs-multimodal
  numbers above are measured on one hand-built demo doc, chosen so the multimodal
  gap is exact and reproducible offline. They are an illustration of the *mechanism*,
  not a benchmark over a large corpus.
- **Python version.** Use **Python 3.11–3.12**. Python 3.14 lacks prebuilt wheels
  for several heavy dependencies (torch, RDKit, and others), so the real backends
  may not install there yet.

---

## Cookbook

Worked, runnable tutorials live in [`cookbook/`](cookbook/):

- end-to-end pipeline on the bundled demo document,
- building and querying a graph from real PDFs,
- reproducing the multimodal-vs-text-only ablation,
- swapping in real backends via config.

Each notebook runs on core dependencies (mock backends) unless it explicitly calls
for an extra.

---

## Citation

If you use LitGraph in your research, please cite it:

```bibtex
@software{litgraph,
  title        = {LitGraph: A Multimodal Pipeline for Building Queryable
                  Knowledge Graphs from Scientific PDFs},
  author       = {{LitGraph contributors}},
  year         = {2026},
  license      = {GPL-3.0-or-later},
  url          = {https://github.com/litgraph/litgraph}
}
```

---

## License

LitGraph is free software licensed under the **GNU General Public License v3.0**
(GPLv3). You may redistribute and/or modify it under the terms of the GPLv3 as
published by the Free Software Foundation. It is distributed in the hope that it
will be useful, but **WITHOUT ANY WARRANTY**; without even the implied warranty of
merchantability or fitness for a particular purpose. See the [`LICENSE`](LICENSE)
file for the full text.
