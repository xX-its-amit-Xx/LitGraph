# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Fuse text-derived and VLM-derived facts into a deduplicated triple list.

The text extractors (NER + chem + relations) and the VLM backend frequently
report the *same* fact from different modalities — e.g. a power-conversion
efficiency stated in the body text and also printed in a figure caption.
:func:`fuse` collapses such duplicates by their
:meth:`~litgraph.graph.schema.Triple.canonical_signature`, keeping the most
confident copy, preferring a numeric ``value`` when only one side has one, and
merging the provenance so every supporting source remains auditable.

The frozen :class:`~litgraph.graph.schema.Triple` carries a *single*
:class:`~litgraph.graph.schema.Provenance`, so the merged sources are kept on
that record: the highest-confidence source becomes the primary provenance, and
when distinct additional sources contributed they are recorded under the
provenance ``extractor`` (joined) and ``snippet`` (joined) fields, with a
``merged_from`` breadcrumb stored on the surviving triple's ``value_text`` only
when no numeric value-text is otherwise needed.  The full per-source list is
exposed via :func:`merged_provenance_for` for callers that build node/edge
provenance lists.
"""
from __future__ import annotations

from typing import Optional

from litgraph.config import LitGraphConfig, get_logger
from litgraph.graph.schema import Provenance, Triple

_LOGGER = get_logger(__name__)


def _provenance_key(prov: Provenance) -> tuple:
    """Return a hashable identity for a provenance record (for dedup)."""
    return (
        prov.doc_id,
        prov.source_type,
        prov.page,
        prov.element_id,
        prov.extractor,
        prov.snippet,
    )


def _dedup_provenance(records: list[Provenance]) -> list[Provenance]:
    """Drop duplicate provenance records while preserving order."""
    seen: set[tuple] = set()
    out: list[Provenance] = []
    for rec in records:
        key = _provenance_key(rec)
        if key not in seen:
            seen.add(key)
            out.append(rec)
    return out


def _prefer(primary: Triple, candidate: Triple) -> Triple:
    """Choose which of two same-signature triples is the representative.

    Preference order: higher ``confidence`` first; on a tie, the one carrying a
    numeric ``value``.

    Args:
        primary: The current representative.
        candidate: A newly seen duplicate.

    Returns:
        The triple that should remain the representative.
    """
    if candidate.confidence > primary.confidence:
        return candidate
    if candidate.confidence < primary.confidence:
        return primary
    if primary.value is None and candidate.value is not None:
        return candidate
    return primary


def _merge_provenance(primary: Provenance, others: list[Provenance]) -> Provenance:
    """Fold ``others`` into ``primary``, recording every distinct source.

    The primary record's identifying fields are preserved.  When additional
    distinct sources contributed, their extractors and snippets are appended
    (de-duplicated, joined with ``" + "``) so the surviving single provenance
    still names all contributing modalities.

    Args:
        primary: The chosen representative's provenance.
        others: Provenance records from merged duplicate triples.

    Returns:
        A new :class:`Provenance` reflecting all contributing sources.
    """
    all_records = _dedup_provenance([primary, *others])
    if len(all_records) == 1:
        return primary

    extractors: list[str] = []
    snippets: list[str] = []
    for rec in all_records:
        if rec.extractor and rec.extractor not in extractors:
            extractors.append(rec.extractor)
        if rec.snippet and rec.snippet not in snippets:
            snippets.append(rec.snippet)

    return primary.model_copy(
        update={
            "extractor": " + ".join(extractors) if extractors else primary.extractor,
            "snippet": " + ".join(snippets) if snippets else primary.snippet,
            "confidence": max(rec.confidence for rec in all_records),
        }
    )


def merged_provenance_for(members: list[Triple]) -> list[Provenance]:
    """Return the de-duplicated provenance list for a group of fused triples.

    Helper for graph builders that maintain per-node/edge provenance lists.

    Args:
        members: Triples that share a canonical signature.

    Returns:
        Order-stable, de-duplicated provenance records across ``members``.
    """
    return _dedup_provenance([m.provenance for m in members])


def _cluster_by_value(members: list[Triple]) -> list[list[Triple]]:
    """Split same-signature triples into clusters that share a numeric value.

    ``canonical_signature`` deliberately omits the value, so two genuinely
    different measurements of the same subject/property/unit (e.g. PCE 22.1% in
    the text and a 18.0% control in a figure) must NOT be merged.  Members are
    bucketed by value (rounded); value-less members fold into the single numeric
    cluster when there is exactly one (the common "qualitative + quantitative
    mention of the same fact" case), otherwise they form their own cluster.

    Args:
        members: Triples sharing a canonical signature (in first-seen order).

    Returns:
        Clusters of triples, each cluster representing one distinct fact, in
        stable first-seen order.
    """
    clusters: list[list[Triple]] = []
    index: dict[float, int] = {}
    none_members: list[Triple] = []
    for m in members:
        if m.value is None:
            none_members.append(m)
            continue
        bucket = round(m.value, 6)
        if bucket not in index:
            index[bucket] = len(clusters)
            clusters.append([])
        clusters[index[bucket]].append(m)
    if none_members:
        if len(clusters) == 1:
            clusters[0].extend(none_members)
        else:
            clusters.append(none_members)
    return clusters


def fuse(
    text_triples: list[Triple],
    vlm_triples: list[Triple],
    config: Optional[LitGraphConfig] = None,
) -> list[Triple]:
    """Merge text and VLM triples, deduplicating by canonical signature.

    On a signature collision the higher-confidence triple is kept (ties prefer a
    triple that has a numeric ``value``).  The surviving triple inherits a
    numeric ``value``/``unit`` if any duplicate had one, and its provenance is
    merged so every contributing source (text/vlm/table) is named.  Output order
    is stable: groups appear in the order their signature was first encountered,
    with text triples considered before VLM triples.

    Args:
        text_triples: Facts emitted by the text pipeline.
        vlm_triples: Facts emitted by the VLM pipeline.
        config: Active configuration (accepted for API symmetry; unused).

    Returns:
        A deduplicated, order-stable list of :class:`Triple`.
    """
    del config  # Reserved for future tuning; fusion is currently rule-based.

    order: list[tuple] = []
    groups: dict[tuple, list[Triple]] = {}
    for triple in list(text_triples) + list(vlm_triples):
        sig = triple.canonical_signature()
        if sig not in groups:
            groups[sig] = []
            order.append(sig)
        groups[sig].append(triple)

    fused: list[Triple] = []
    for sig in order:
        # Distinct numeric values under the same signature are distinct facts.
        for members in _cluster_by_value(groups[sig]):
            representative = members[0]
            for other in members[1:]:
                representative = _prefer(representative, other)

            # Prefer any numeric value/unit present across the cluster.
            value = representative.value
            unit = representative.unit
            value_text = representative.value_text
            if value is None:
                for member in members:
                    if member.value is not None:
                        value = member.value
                        unit = member.unit if member.unit is not None else unit
                        if value_text is None:
                            value_text = member.value_text
                        break

            others = [m.provenance for m in members if m is not representative]
            merged_prov = _merge_provenance(representative.provenance, others)

            fused.append(
                representative.model_copy(
                    update={
                        "value": value,
                        "unit": unit,
                        "value_text": value_text,
                        "provenance": merged_prov,
                    }
                )
            )
    return fused
