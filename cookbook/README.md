# LitGraph cookbook

Runnable, narrated notebooks that show LitGraph end to end - turning scientific
PDFs into a queryable, provenance-carrying knowledge graph.

Every notebook runs **fully offline on the deterministic mock backends** (no GPU,
no model downloads) using only the core dependencies. Sections that need an
optional extra (e.g. real PDF ingestion) are clearly marked and guarded so the
notebook stays meaningful without them.

LitGraph is licensed under the **GNU GPL v3.0**.

## Notebooks

### [`01_pdf_to_graph_to_query.ipynb`](01_pdf_to_graph_to_query.ipynb) - end-to-end worked example

The complete pipeline on a single document:

- Load the bundled synthetic `demo01` document (no PDF needed).
- Run `run_pipeline` (text NER + chem + relations, plus the mock VLM over figures
  and tables) and inspect the resulting `KnowledgeGraph` (15 nodes, 27 edges).
- Export the graph to **GraphML** and a **Neo4j Cypher** `MERGE` script, and
  round-trip it back via `from_graphml`.
- Run the three demo natural-language queries and display each answer together
  with its **provenance** (which paper / text block / table / figure it came from).
- See why multimodal extraction matters: the measured text-only vs. multimodal
  recall ablation (F1 0.500 -> 1.000).
- **Optional (`[pdf]` extra):** fetch a real CC-BY PMC Open Access PDF via
  `python data/fetch_samples.py` and run the same pipeline on it. The mock VLM
  still works with no GPU.

### [`02_materials_property_threshold_across_papers.ipynb`](02_materials_property_threshold_across_papers.ipynb) - the headline use case

*"Find all reported materials with property X above threshold Y, across many
papers - and tell me which paper each value came from."*

- Build a small corpus: the bundled `demo01` plus a few synthesized in-notebook
  papers reporting different power-conversion-efficiency values.
- Run `run_pipeline` over the whole corpus at once; watch the `EntityResolver`
  deduplicate the same material across papers while keeping each paper's value
  and provenance distinct.
- Answer the threshold query two ways - via `QueryEngine.ask` (natural language)
  and via the `materials_with_property_above` traversal directly.
- Display a **ranked results table** with the source paper for every reported
  value, plus the full per-row provenance trail.
- A note on running the identical workflow over real fetched PDFs instead.

### [`03_neo4j_browser_visualization.ipynb`](03_neo4j_browser_visualization.ipynb) - interop: Neo4j Browser

- Build the demo graph and export a Neo4j Cypher `MERGE` script with
  `to_cypher_script` (no database required to generate it).
- Step-by-step: start Neo4j (Docker one-liner or Desktop), paste the script into
  the Neo4j Browser at `http://localhost:7474`, and explore with example Cypher
  queries over the typed nodes/edges.
- Optional live push via `Neo4jExporter` (`[neo4j]` extra + a running database),
  guarded behind a flag so the notebook stays offline-runnable.

### [`04_rdkit_downstream_cheminformatics.ipynb`](04_rdkit_downstream_cheminformatics.ipynb) - interop: RDKit

- Pull `Compound` nodes out of the knowledge graph.
- Normalize SMILES to canonical SMILES + InChIKey via `normalize_compound`, then
  hand the molecules to RDKit for downstream cheminformatics: MolWt/LogP/TPSA
  descriptors, 2D depictions, and Morgan-fingerprint Tanimoto similarity.
  (`[chem]` extra; cells degrade gracefully if RDKit is absent.)

## Prerequisites

| What | Needed for |
|---|---|
| `pip install -e .` (core deps) | **Notebooks 01-03 by default** (mock backends, offline). |
| `pip install jupyterlab` | Launching the notebooks. |
| `pip install -e ".[pdf]"` | The optional "real PDF" sections of 01-02 (ingestion via PyMuPDF + pdfplumber). The mock VLM still runs with no GPU. |
| `pip install -e ".[chem]"` | Notebook 04's RDKit cells (descriptors, depiction, similarity). |
| `pip install -e ".[neo4j]"` + a running Neo4j | Notebook 03's *optional* live push (the Cypher export needs nothing). |

The full set of optional extras is `litgraph[pdf,ocr,vlm,chem,nlp,neo4j,viz]`;
the notebooks only need `[pdf]`/`[chem]`/`[neo4j]` for the clearly-marked
optional cells, and everything else runs on the core deps offline.

## How to launch

Run Jupyter **from the repository root** so the notebooks' relative paths
(`config/default.yaml`, `data/ingested/demo01.json`, `outputs/`) resolve:

```bash
cd LitGraph
pip install -e .          # core deps -> notebooks run on mock backends, offline
pip install jupyterlab    # if you don't already have it
jupyter lab              # then open a notebook from the cookbook/ folder
```

If you must start Jupyter from a different directory, set the `LITGRAPH_REPO_ROOT`
environment variable (or edit the `REPO_ROOT` value in the first cell) to the
absolute path of your LitGraph checkout; the first cell will `chdir` into it.

## See also

- Command line, no notebook required:
  - `litgraph demo --out-dir outputs/demo` - one-command end-to-end run (writes
    `demo.graphml`, `demo.cypher`, and `query_transcript.md`).
  - `litgraph eval --data-dir data --out outputs/eval_report.md` - the
    text-only vs. multimodal evaluation ablation.
  - `litgraph build <pdf...> --out g.graphml --cypher g.cypher` and
    `litgraph query "..." --graph g.graphml`.
- `data/README.md` - how the sample data and the real-PDF fetcher work.
