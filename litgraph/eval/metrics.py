# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Evaluation metrics for triple extraction and figure-caption linking.

These metrics compare predicted :class:`~litgraph.graph.schema.Triple` lists
against a gold standard and score figure->caption linking.  Everything here is
pure-Python plus :mod:`rapidfuzz` (a core dependency), so the module imports
with no heavy dependencies installed.

Triple matching strategy (see :func:`triple_prf`):

1. An exact match on :meth:`Triple.canonical_signature` is always accepted.
2. Otherwise a *fuzzy* match is allowed when the subject and object strings are
   each within ``fuzzy_threshold`` (rapidfuzz ``token_sort_ratio``), the
   predicate/type/unit/relation are compatible, and any numeric ``value`` agrees
   within a 1% relative tolerance.
3. Matching is greedy and one-to-one: each gold triple consumes at most one
   prediction and vice versa.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel
from rapidfuzz import fuzz

from litgraph.graph.schema import Triple, normalize_text

# Relative tolerance for numeric value agreement (1%).
_VALUE_REL_TOL = 0.01


class PRF(BaseModel):
    """Precision / recall / F1 with the underlying confusion counts."""

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0


def _values_match(a: Optional[float], b: Optional[float]) -> bool:
    """Return whether two optional numeric values agree.

    Both ``None`` counts as a match (neither side is quantitative).  If exactly
    one side is ``None`` they do not match.  Otherwise they must agree within a
    1% relative tolerance (with an absolute floor so values near zero compare
    sensibly).

    Args:
        a: First value, possibly ``None``.
        b: Second value, possibly ``None``.

    Returns:
        ``True`` when the two values are considered equal for matching.
    """
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    scale = max(abs(a), abs(b))
    tol = _VALUE_REL_TOL * scale if scale > 0 else _VALUE_REL_TOL
    return abs(a - b) <= tol


def _exact_match(pred: Triple, gold: Triple) -> bool:
    """Return whether two triples share an exact canonical signature and value.

    The canonical signature already normalizes subject/object/predicate/unit and
    captures the relation; we additionally require the numeric ``value`` to
    agree within tolerance so that, e.g., ``22.1%`` and ``19.0%`` are not treated
    as the same fact.

    Args:
        pred: Predicted triple.
        gold: Gold triple.

    Returns:
        ``True`` if the triples are an exact match.
    """
    if pred.canonical_signature() != gold.canonical_signature():
        return False
    return _values_match(pred.value, gold.value)


def _fuzzy_match(pred: Triple, gold: Triple, fuzzy_threshold: int) -> bool:
    """Return whether two triples match under the fuzzy fallback.

    Subject and object strings must each score at least ``fuzzy_threshold`` under
    rapidfuzz ``token_sort_ratio``; the predicate (normalized), subject/object
    node types, unit (case-insensitive), and relation must agree; and any numeric
    value must match within tolerance.

    Args:
        pred: Predicted triple.
        gold: Gold triple.
        fuzzy_threshold: Minimum rapidfuzz score (0-100) for subject/object.

    Returns:
        ``True`` if the triples are a fuzzy match.
    """
    if pred.subject_type != gold.subject_type or pred.object_type != gold.object_type:
        return False
    if normalize_text(pred.predicate) != normalize_text(gold.predicate):
        return False
    pred_unit = pred.unit.lower() if pred.unit else None
    gold_unit = gold.unit.lower() if gold.unit else None
    if pred_unit != gold_unit:
        return False
    if pred.relation != gold.relation:
        return False
    if not _values_match(pred.value, gold.value):
        return False
    subj_score = fuzz.token_sort_ratio(normalize_text(pred.subject), normalize_text(gold.subject))
    if subj_score < fuzzy_threshold:
        return False
    obj_score = fuzz.token_sort_ratio(normalize_text(pred.object), normalize_text(gold.object))
    if obj_score < fuzzy_threshold:
        return False
    return True


def triple_prf(pred: list[Triple], gold: list[Triple], fuzzy_threshold: int = 85) -> PRF:
    """Compute precision/recall/F1 of predicted triples against gold triples.

    Each gold triple is matched against at most one predicted triple (and vice
    versa).  An exact canonical-signature match is preferred; a fuzzy match is
    accepted as a fallback (see module docstring).  Matching is greedy: gold
    triples are processed in order, taking the first unconsumed prediction that
    matches (exact matches first, then fuzzy).

    Args:
        pred: Predicted triples.
        gold: Gold-standard triples.
        fuzzy_threshold: Minimum rapidfuzz score (0-100) for the fuzzy fallback
            on subject/object strings.

    Returns:
        A :class:`PRF` with precision, recall, F1, and tp/fp/fn counts.
    """
    n_pred = len(pred)
    n_gold = len(gold)
    matched_pred: set[int] = set()
    tp = 0

    # Two passes over gold: exact matches first (so a perfect prediction is not
    # consumed by a weaker fuzzy match), then the fuzzy fallback.
    matched_gold: set[int] = set()
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if pi in matched_pred:
                continue
            if _exact_match(p, g):
                matched_pred.add(pi)
                matched_gold.add(gi)
                tp += 1
                break

    for gi, g in enumerate(gold):
        if gi in matched_gold:
            continue
        for pi, p in enumerate(pred):
            if pi in matched_pred:
                continue
            if _fuzzy_match(p, g, fuzzy_threshold):
                matched_pred.add(pi)
                matched_gold.add(gi)
                tp += 1
                break

    fp = n_pred - tp
    fn = n_gold - tp
    precision = tp / n_pred if n_pred > 0 else (1.0 if n_gold == 0 else 0.0)
    recall = tp / n_gold if n_gold > 0 else (1.0 if n_pred == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return PRF(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn)


def figure_caption_accuracy(
    pred_links: list[tuple[str, str]],
    gold_links: list[tuple[str, str]],
) -> float:
    """Fraction of gold figure->caption pairs recovered by the predictions.

    A gold ``(figure_id, caption_id)`` pair counts as recovered when the same
    pair appears in ``pred_links``.  The score is ``recovered / |gold|``.

    Args:
        pred_links: Predicted ``(figure_id, caption_id)`` pairs.
        gold_links: Gold ``(figure_id, caption_id)`` pairs.

    Returns:
        Accuracy in ``[0.0, 1.0]``; ``1.0`` when there are no gold links.
    """
    if not gold_links:
        return 1.0
    pred_set = {(str(f), str(c)) for f, c in pred_links}
    recovered = sum(1 for f, c in gold_links if (str(f), str(c)) in pred_set)
    return recovered / len(gold_links)
