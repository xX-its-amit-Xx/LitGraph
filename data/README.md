# LitGraph `data/` directory

This directory holds everything the LitGraph pipeline needs to run **offline and
reproducibly** with the default (mock) backends, plus a helper for fetching real
open-access PDFs.

```
data/
├── README.md            <- this file
├── fetch_samples.py     <- downloads real CC-BY PMC OA PDFs into data/pdfs/
├── ground_truth/        <- gold triples + figure↔caption links, one JSON per doc
│   └── demo01.json
├── ingested/            <- pre-parsed IngestedDocument dumps (no PDF required)
│   └── demo01.json
└── pdfs/                <- (gitignored) downloaded / user-supplied source PDFs
```

We **do not commit any third-party PDF** into the repository. The `pdfs/`
directory is populated locally by `fetch_samples.py` (or by you, with your own
files). The synthetic `demo01` document is fully self-contained and needs no PDF.

---

## `ingested/<doc_id>.json` — pre-parsed documents

Each file is a JSON dump of an `IngestedDocument`
(`litgraph.ingest.types.IngestedDocument.model_dump()`). Because the parsed
layout is captured directly, the evaluation harness and the `litgraph demo`
command can run the full `extract → graph → query → eval` flow **without a real
PDF or any heavy dependency** (PyMuPDF, OCR, models). Load one with:

```python
import json
from litgraph.ingest.types import IngestedDocument

doc = IngestedDocument.model_validate(
    json.load(open("data/ingested/demo01.json", encoding="utf-8"))
)
```

`demo01` is hand-authored to exercise the **multimodal-vs-text-only ablation**:

| Where the fact lives        | Facts                                                              |
| --------------------------- | ----------------------------------------------------------------- |
| Body paragraphs (text-only) | PCE 22.1 %, band gap 1.55 eV (+ XRD/DFT methods)                   |
| Figure caption (VLM-only)   | fill factor 0.79, open-circuit voltage 1.12 V                     |
| Table cells (VLM-only)      | compound `3a` IC50 = 45 nM, compound `3b` IC50 = 120 nM           |

The text-only extractor reads body paragraphs; the (mock) VLM reads figure
captions and table cells. That split is exactly why multimodal recall beats
text-only.

---

## `ground_truth/<doc_id>.json` — gold annotations

Schema (see also `CONTRACT.md`):

```json
{
  "doc_id": "demo01",
  "triples": [
    {
      "subject": "MAPbI3",
      "subject_type": "Material",
      "predicate": "has_property",
      "object": "power conversion efficiency",
      "object_type": "Property",
      "value": 22.1,
      "unit": "%",
      "relation": "="
    }
  ],
  "figure_caption_links": [["demo01-p1-fig0", "demo01-p1-cap0"]]
}
```

Field reference:

- `doc_id` *(str)* — must match the corresponding `ingested/<doc_id>.json`.
- `triples` *(list)* — gold facts. Each is shaped like a `litgraph.graph.schema.Triple`
  minus runtime-only fields (`confidence`, `provenance`). Conventions used
  throughout LitGraph:
  - `subject_type` / `object_type` are `NodeType` **values** (capitalized):
    `"Material"`, `"Compound"`, `"Property"`, `"Method"`, `"Measurement"`,
    `"Assay"`, `"Document"`.
  - Every emitted fact uses `predicate = "has_property"` and `relation = "="`,
    with `object` set to the canonical property/assay name
    (`"power conversion efficiency"`, `"band gap"`, `"fill factor"`,
    `"open-circuit voltage"`, `"IC50"`).
  - `value` *(float | null)* and `unit` *(str | null)*. `unit` is `null` when the
    quantity is dimensionless (e.g. fill factor `0.79`).
- `figure_caption_links` *(list of [figure_id, caption_id])* — the gold
  figure→caption pairing, scored by `eval.metrics.figure_caption_accuracy`.

`demo01` ships with **6 gold triples** and **1 figure→caption link**.

Matching during evaluation is on `Triple.canonical_signature()` with a fuzzy
fallback on subject/object strings and a ~1 % numeric tolerance on `value`
(see `litgraph.eval.metrics.triple_prf`).

---

## Fetching real CC-BY sample PDFs

`fetch_samples.py` downloads a small curated set of **open-access, CC-BY**
chemistry / materials / drug-discovery papers from the
[PMC Open Access subset](https://www.ncbi.nlm.nih.gov/pmc/tools/openftlist/)
into `data/pdfs/`:

```bash
python data/fetch_samples.py            # -> data/pdfs/
python data/fetch_samples.py --out-dir /tmp/litgraph-pdfs
```

The script:

- uses only the Python standard library (`urllib.request`, imported lazily);
- is **idempotent** — files already present are skipped;
- is **best-effort** — a failed download logs a warning and continues;
- verifies each response actually starts with the `%PDF` magic header.

### Attribution / license requirement (read this)

Every downloaded PDF remains **© its respective authors** and is licensed
**CC-BY** (Creative Commons Attribution). CC-BY permits redistribution and reuse
**only with attribution**. If you redistribute, quote, or publish results
derived from these PDFs, you **must** credit the original authors and cite the
source article (the PMCID in `fetch_samples.py` and the article's own citation).
Do **not** re-license them as part of LitGraph, and do not commit them to this
repository.

You may freely **substitute your own** CC-BY (or otherwise redistributable)
PDFs: just drop them into `data/pdfs/` and point the CLI at them
(`litgraph ingest <file.pdf>`). Nothing in the pipeline depends on those
particular articles.
