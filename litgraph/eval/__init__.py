# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluation harness: triple precision/recall/F1, figure-caption linking
accuracy, and the multimodal-vs-text-only ablation report.
"""
from __future__ import annotations

__all__ = [
    "triple_prf",
    "figure_caption_accuracy",
    "PRF",
    "run_evaluation",
    "write_markdown_report",
    "write_plots",
    "EvalReport",
]


def __getattr__(name: str):
    if name in ("triple_prf", "figure_caption_accuracy", "PRF"):
        from litgraph.eval import metrics

        return getattr(metrics, name)
    if name in ("run_evaluation", "write_markdown_report", "write_plots", "EvalReport"):
        from litgraph.eval import harness

        return getattr(harness, name)
    raise AttributeError(f"module 'litgraph.eval' has no attribute {name!r}")
