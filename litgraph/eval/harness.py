# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""End-to-end evaluation harness and reporting.

:func:`run_evaluation` walks ``data/ground_truth/*.json``, loads the matching
``data/ingested/<doc_id>.json`` (an :class:`IngestedDocument` dump) when present,
runs the extraction pipeline, and scores two settings against the gold triples:

* **text-only** — the relation/NER triples only (``DocumentExtraction.text_only_triples``).
* **multimodal** — the fused text + VLM triples (``DocumentExtraction.triples``).

It also scores figure->caption linking accuracy.  The pipeline is imported
lazily so this module imports cleanly with only the core dependencies; the
matplotlib plotting path degrades gracefully when matplotlib is absent.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from litgraph.config import LitGraphConfig, get_logger
from litgraph.eval.metrics import PRF, figure_caption_accuracy, triple_prf
from litgraph.graph.schema import NodeType, Provenance, Triple

logger = get_logger(__name__)


class AblationRow(BaseModel):
    """One row of the text-only vs multimodal ablation table."""

    setting: str  # "text-only" | "multimodal"
    prf: PRF


class EvalReport(BaseModel):
    """Aggregate evaluation result over all ground-truth documents."""

    per_document: dict = Field(default_factory=dict)
    ablation: list[AblationRow] = Field(default_factory=list)
    figure_caption_accuracy: float = 0.0
    summary: dict = Field(default_factory=dict)


def _coerce_node_type(value: Any, default: NodeType) -> NodeType:
    """Coerce a ground-truth type string into a :class:`NodeType`.

    Accepts the enum *value* (e.g. ``"Material"``) case-insensitively as well as
    the enum *name* (e.g. ``"MATERIAL"``).  Falls back to ``default`` on an
    unrecognized or missing value.

    Args:
        value: Raw type field from the ground-truth JSON.
        default: Type to use when ``value`` is missing or unknown.

    Returns:
        The resolved :class:`NodeType`.
    """
    if value is None:
        return default
    text = str(value).strip()
    for nt in NodeType:
        if text.lower() == nt.value.lower() or text.upper() == nt.name:
            return nt
    return default


def _gold_triple(doc_id: str, raw: dict) -> Triple:
    """Build a gold :class:`Triple` from a ground-truth JSON entry.

    Args:
        doc_id: Document identifier (used for the synthetic provenance).
        raw: One element of the ground-truth ``triples`` list.

    Returns:
        A fully populated :class:`Triple` carrying a gold-standard provenance.
    """
    raw_value = raw.get("value")
    try:
        value = float(raw_value) if raw_value is not None else None
    except (TypeError, ValueError):
        # A malformed gold value must not abort the whole evaluation run.
        logger.warning("Non-numeric gold value %r in %s; treating as None", raw_value, doc_id)
        value = None
    return Triple(
        subject=str(raw.get("subject", "")),
        subject_type=_coerce_node_type(raw.get("subject_type"), NodeType.MATERIAL),
        predicate=str(raw.get("predicate", "has_property")),
        object=str(raw.get("object", "")),
        object_type=_coerce_node_type(raw.get("object_type"), NodeType.PROPERTY),
        value=value,
        value_text=raw.get("value_text"),
        unit=raw.get("unit"),
        relation=raw.get("relation"),
        confidence=1.0,
        provenance=Provenance(doc_id=doc_id, source_type="text", extractor="ground-truth"),
    )


def _load_ground_truth(path: Path) -> dict:
    """Load and minimally validate a ground-truth JSON file.

    Args:
        path: Path to a ``data/ground_truth/<doc_id>.json`` file.

    Returns:
        The parsed JSON mapping.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def _aggregate_prf(rows: list[PRF]) -> PRF:
    """Micro-average a list of :class:`PRF` results by summing tp/fp/fn.

    Args:
        rows: Per-document PRF results for one setting.

    Returns:
        A single micro-averaged :class:`PRF`.
    """
    tp = sum(r.tp for r in rows)
    fp = sum(r.fp for r in rows)
    fn = sum(r.fn for r in rows)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return PRF(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn)


def run_evaluation(config: LitGraphConfig, data_dir: str) -> EvalReport:
    """Run the full evaluation over every ground-truth document under ``data_dir``.

    For each ``<data_dir>/ground_truth/*.json`` the matching ingested document at
    ``<data_dir>/ingested/<doc_id>.json`` is loaded; if it is missing the document
    is skipped with a logged warning.  The extraction pipeline is run once and
    scored under the text-only and multimodal settings, and figure->caption
    linking accuracy is accumulated.

    Args:
        config: Active configuration (its ``eval.fuzzy_match_threshold`` drives
            the fuzzy triple matcher).
        data_dir: Root data directory containing ``ground_truth/`` and
            ``ingested/`` subdirectories.

    Returns:
        An :class:`EvalReport` with per-document scores, the ablation table,
        overall figure-caption accuracy, and a summary.
    """
    # Imported here (not at module top) so this module loads with core deps only
    # and does not require the pipeline slice to be present at import time.
    from litgraph.ingest.types import IngestedDocument
    from litgraph.pipeline import extract_document

    data_root = Path(data_dir)
    gt_dir = data_root / "ground_truth"
    ingested_dir = data_root / "ingested"

    threshold = config.eval.fuzzy_match_threshold

    per_document: dict[str, dict] = {}
    text_only_rows: list[PRF] = []
    multimodal_rows: list[PRF] = []
    fc_recovered = 0
    fc_total = 0
    n_evaluated = 0

    gt_files = sorted(gt_dir.glob("*.json")) if gt_dir.is_dir() else []
    if not gt_files:
        logger.warning("No ground-truth files found under %s", gt_dir)

    for gt_path in gt_files:
        gt = _load_ground_truth(gt_path)
        doc_id = str(gt.get("doc_id") or gt_path.stem)

        ingested_path = ingested_dir / f"{doc_id}.json"
        if not ingested_path.is_file():
            logger.warning(
                "Skipping %s: no ingested document at %s", doc_id, ingested_path
            )
            continue

        doc = IngestedDocument.model_validate_json(ingested_path.read_text(encoding="utf-8"))

        gold_triples = [_gold_triple(doc_id, t) for t in gt.get("triples", [])]
        gold_links = [
            (str(pair[0]), str(pair[1]))
            for pair in gt.get("figure_caption_links", [])
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        ]

        extraction = extract_document(doc, config)

        text_prf = triple_prf(extraction.text_only_triples, gold_triples, threshold)
        multi_prf = triple_prf(extraction.triples, gold_triples, threshold)

        pred_links = [
            (str(link[0]), str(link[1]))
            for link in extraction.linking.get("links", [])
            if isinstance(link, (list, tuple)) and len(link) >= 2
        ]
        fc_acc = figure_caption_accuracy(pred_links, gold_links)
        fc_recovered += sum(1 for gl in gold_links if gl in set(pred_links))
        fc_total += len(gold_links)

        per_document[doc_id] = {
            "n_gold_triples": len(gold_triples),
            "n_text_only_triples": len(extraction.text_only_triples),
            "n_multimodal_triples": len(extraction.triples),
            "n_vlm_triples": len(extraction.vlm_triples),
            "n_figures": extraction.n_figures,
            "n_tables": extraction.n_tables,
            "text_only_prf": text_prf.model_dump(),
            "multimodal_prf": multi_prf.model_dump(),
            "figure_caption_accuracy": fc_acc,
        }
        text_only_rows.append(text_prf)
        multimodal_rows.append(multi_prf)
        n_evaluated += 1

    text_agg = _aggregate_prf(text_only_rows)
    multi_agg = _aggregate_prf(multimodal_rows)
    overall_fc = fc_recovered / fc_total if fc_total > 0 else 1.0

    ablation = [
        AblationRow(setting="text-only", prf=text_agg),
        AblationRow(setting="multimodal", prf=multi_agg),
    ]

    summary = {
        "n_documents_evaluated": n_evaluated,
        "n_ground_truth_files": len(gt_files),
        "text_only_f1": text_agg.f1,
        "multimodal_f1": multi_agg.f1,
        "multimodal_f1_gain": multi_agg.f1 - text_agg.f1,
        "figure_caption_accuracy": overall_fc,
    }

    return EvalReport(
        per_document=per_document,
        ablation=ablation,
        figure_caption_accuracy=overall_fc,
        summary=summary,
    )


def write_markdown_report(report: EvalReport, path: str) -> None:
    """Write a human-readable Markdown evaluation report.

    Args:
        report: The evaluation result to render.
        path: Destination file path; parent directories are created as needed.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# LitGraph Evaluation Report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    for key, value in report.summary.items():
        if isinstance(value, float):
            lines.append(f"| {key} | {value:.4f} |")
        else:
            lines.append(f"| {key} | {value} |")
    lines.append("")

    lines.append("## Ablation: text-only vs multimodal")
    lines.append("")
    lines.append("| setting | precision | recall | F1 | tp | fp | fn |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in report.ablation:
        p = row.prf
        lines.append(
            f"| {row.setting} | {p.precision:.4f} | {p.recall:.4f} | "
            f"{p.f1:.4f} | {p.tp} | {p.fp} | {p.fn} |"
        )
    lines.append("")
    lines.append(f"Figure-caption linking accuracy: {report.figure_caption_accuracy:.4f}")
    lines.append("")

    lines.append("## Per-document")
    lines.append("")
    lines.append(
        "| doc_id | gold | text-only F1 | multimodal F1 | fig-caption acc | figures | tables |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for doc_id, info in sorted(report.per_document.items()):
        text_f1 = info.get("text_only_prf", {}).get("f1", 0.0)
        multi_f1 = info.get("multimodal_prf", {}).get("f1", 0.0)
        lines.append(
            f"| {doc_id} | {info.get('n_gold_triples', 0)} | {text_f1:.4f} | "
            f"{multi_f1:.4f} | {info.get('figure_caption_accuracy', 0.0):.4f} | "
            f"{info.get('n_figures', 0)} | {info.get('n_tables', 0)} |"
        )
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote evaluation report to %s", out)


def write_plots(report: EvalReport, out_dir: str) -> None:
    """Write evaluation plots (ablation F1 bar chart) into ``out_dir``.

    Matplotlib is imported lazily; if it is unavailable the function logs a
    warning and returns without raising, so evaluation never hard-depends on a
    plotting backend.

    Args:
        report: The evaluation result to plot.
        out_dir: Directory for the PNG output; created if missing.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless / deterministic backend
        import matplotlib.pyplot as plt
    except Exception:  # matplotlib not installed — degrade gracefully
        logger.warning(
            "matplotlib not available; skipping plots "
            "(pip install litgraph[viz] to enable)."
        )
        return

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    settings = [row.setting for row in report.ablation]
    f1_scores = [row.prf.f1 for row in report.ablation]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(settings, f1_scores, color=["#888888", "#3b7dd8"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("F1")
    ax.set_title("Triple extraction F1: text-only vs multimodal")
    for idx, score in enumerate(f1_scores):
        ax.text(idx, score + 0.01, f"{score:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    plot_path = out / "ablation_f1.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote evaluation plot to %s", plot_path)
