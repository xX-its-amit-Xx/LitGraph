# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Relation extraction over body text.

Pairs a subject entity (material/compound) with a property entity and a nearby
measurement *within the same sentence*, emitting canonical
:class:`~litgraph.graph.schema.Triple` facts of the shape::

    predicate="has_property", object=<property canonical name>,
    object_type=PROPERTY, relation="=", value=<float>, unit=<str>

This module imports only the standard library, Pydantic, and ``litgraph``; the
measurement parser is imported lazily from :mod:`litgraph.extract.chem` inside
the function to avoid an import cycle and to keep heavy deps off the import
path.
"""
from __future__ import annotations

import re
from typing import Optional

from litgraph.config import LitGraphConfig, get_logger
from litgraph.extract.ner import Entity
from litgraph.graph.schema import NodeType, Provenance, Triple
from litgraph.ingest.types import TextBlock

logger = get_logger(__name__)

# Subject labels (the "thing" a property is reported for) and the canonical
# node type each maps to.  Materials -> MATERIAL, synthesized compounds ->
# COMPOUND, matching the demo conventions.
_SUBJECT_TYPE_BY_LABEL: dict[str, NodeType] = {
    "MATERIAL": NodeType.MATERIAL,
    "COMPOUND": NodeType.COMPOUND,
    "ASSAY": NodeType.ASSAY,
}

# A measurement immediately following a property phrase is the strongest signal.
# Sentence splitting: keep it dependency-free and conservative so abbreviations
# with periods inside tokens (e.g. "AM1.5G", "1.55 eV") are not mis-split.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split ``text`` into sentences, preserving absolute offsets.

    Args:
        text: The source text of a single block.

    Returns:
        A list of ``(start, end, sentence_text)`` tuples whose offsets index
        into ``text``.  A block with no terminal punctuation yields one
        sentence spanning the whole block.
    """
    if not text:
        return []
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT.finditer(text):
        end = match.start()
        spans.append((cursor, end, text[cursor:end]))
        cursor = match.end()
    spans.append((cursor, len(text), text[cursor:]))
    # Drop empty/whitespace-only trailing spans.
    return [(s, e, t) for (s, e, t) in spans if t.strip()]


# A bare compound label such as "3a"/"12c" (digit(s) + single lowercase letter)
# looks like "value 3, unit 'a'" to the regex; reject these as measurements.
_COMPOUND_LABEL_RE = re.compile(r"^\d+[a-z]$")

# Block ids follow "{doc_id}-p{N}-..." (doc_id may itself contain hyphens), so
# strip the page/element suffix instead of naively splitting on the first "-".
_BLOCK_ID_SUFFIX_RE = re.compile(r"-p\d+-.*$")


def _doc_id_from_block_id(block_id: str) -> str:
    """Recover the document id from a block id, tolerant of hyphenated doc_ids."""
    stripped = _BLOCK_ID_SUFFIX_RE.sub("", block_id)
    return stripped or block_id


def _measurement_after(
    sentence: str, search_from: int, search_to: Optional[int] = None
) -> Optional[tuple[float, str, str, str]]:
    """Find the first parseable measurement in ``sentence[search_from:search_to]``.

    Scans candidate ``number + unit`` substrings (optionally prefixed by a
    relation operator) and returns the first that :func:`parse_measurement`
    accepts with a numeric value.

    Args:
        sentence: The sentence text.
        search_from: Character offset within ``sentence`` to start scanning from
            (typically the end of the matched property phrase).
        search_to: Exclusive offset to stop scanning at — set to the start of the
            *next* property/subject in the sentence so a value-less property does
            not steal the following property's measurement.  ``None`` scans to
            the end of the sentence.

    Returns:
        ``(value, unit, relation, raw)`` for the first valid measurement, or
        ``None`` if none is found.
    """
    from litgraph.extract.chem import parse_measurement  # lazy: avoid cycle

    # Candidate token: optional relation, a number (with optional decimals/sign),
    # then an optional unit token.  Units may contain %, letters, /, °, µ, etc.
    # The negative lookbehind keeps digits that are part of a chemical token
    # (e.g. the "3" in "MAPbI3") from being mistaken for a measurement value.
    candidate_re = re.compile(
        r"(?P<rel>[<>=~]=?|≥|≤)?\s*"
        r"(?<![A-Za-z])(?P<num>[-+]?\d+(?:\.\d+)?)"
        r"\s*(?P<unit>%|°?[A-Za-zµμµ]+(?:\s*/\s*[A-Za-zµμµ]+)?|[A-Za-z]+/[A-Za-z]+)?"
    )
    endpos = len(sentence) if search_to is None else max(search_from, search_to)
    for match in candidate_re.finditer(sentence, search_from, endpos):
        raw = match.group(0).strip()
        if _COMPOUND_LABEL_RE.match(raw):
            continue  # "3a" is a compound label, not a 3.0 measurement
        parsed = parse_measurement(raw)
        if parsed is not None and parsed.value is not None:
            relation = parsed.relation or "="
            unit = parsed.unit or ""
            return (parsed.value, unit, relation, raw)
    return None


def extract_relations(
    blocks: list[TextBlock],
    entities_by_block: dict[str, list[Entity]],
    config: LitGraphConfig,
) -> list[Triple]:
    """Extract quantitative property facts from body text.

    For each text block, sentences are scanned for a (subject, property,
    measurement) co-occurrence.  The nearest subject preceding the property
    phrase in the same sentence is paired with it (falling back to any subject
    in the sentence), and the first parseable measurement after the property
    phrase supplies the value/unit/relation.

    Args:
        blocks: Text blocks to process (paragraph/body text).
        entities_by_block: Map from ``block.id`` to the entities recognized in
            that block's text (offsets relative to ``block.text``).
        config: The active configuration (carried into provenance/confidence).

    Returns:
        Canonical :class:`Triple` facts (``predicate="has_property"``,
        ``object_type=PROPERTY``), one per recognized fact, in stable document
        order and deduplicated by canonical signature within this call.
    """
    triples: list[Triple] = []
    seen: set[tuple] = set()

    for block in blocks:
        text = block.text or ""
        entities = entities_by_block.get(block.id, [])
        if not text or not entities:
            continue

        subjects = [e for e in entities if e.label in _SUBJECT_TYPE_BY_LABEL]
        properties = [e for e in entities if e.label == "PROPERTY"]
        if not subjects or not properties:
            continue

        for sent_start, sent_end, sentence in _split_sentences(text):
            sent_subjects = [e for e in subjects if sent_start <= e.start < sent_end]
            sent_properties = [e for e in properties if sent_start <= e.start < sent_end]
            if not sent_subjects or not sent_properties:
                continue

            # Stop a value-less property from stealing the NEXT property's
            # measurement by bounding the scan at the next property phrase.  A
            # subject appearing between a property and its value (e.g. "band gap
            # of MAPbI3 was estimated at 1.55 eV") must NOT bound the scan, so we
            # use property starts only — not subject starts.
            prop_starts = sorted(p.start - sent_start for p in sent_properties)
            for prop in sent_properties:
                prop_start_in_sent = prop.start - sent_start
                prop_end_in_sent = prop.end - sent_start
                # Next property phrase after this one (exclusive scan bound).
                search_to = next(
                    (b for b in prop_starts if b > prop_start_in_sent), None
                )
                measurement = _measurement_after(sentence, prop_end_in_sent, search_to)
                if measurement is None:
                    continue
                value, unit, relation, raw = measurement

                subject = _choose_subject(sent_subjects, prop)
                if subject is None:
                    continue

                triple = _build_triple(
                    block=block,
                    subject=subject,
                    prop=prop,
                    value=value,
                    unit=unit,
                    relation=relation,
                    measurement_raw=raw,
                    sentence=sentence.strip(),
                    config=config,
                )
                signature = triple.canonical_signature()
                if signature in seen:
                    continue
                seen.add(signature)
                triples.append(triple)

    logger.debug("extract_relations: %d text triples from %d blocks", len(triples), len(blocks))
    return triples


def _choose_subject(subjects: list[Entity], prop: Entity) -> Optional[Entity]:
    """Pick the subject entity to pair with a property in the same sentence.

    Prefers the nearest subject that *precedes* the property phrase (the usual
    "<subject> ... <property> of <value>" order); if none precedes it, falls
    back to the nearest subject overall.

    Args:
        subjects: Subject entities found in the sentence.
        prop: The property entity being paired.

    Returns:
        The chosen subject, or ``None`` if ``subjects`` is empty.
    """
    if not subjects:
        return None
    preceding = [s for s in subjects if s.start <= prop.start]
    pool = preceding if preceding else subjects
    # Prefer the thing the property actually belongs to: a COMPOUND/MATERIAL
    # outranks an ASSAY (e.g. for "compound 3a inhibited EGFR with an IC50 of
    # 45 nM", the IC50 belongs to 3a, not to the EGFR target/context).  Then
    # nearest by gap to the property; ties break toward earlier start.
    return min(
        pool,
        key=lambda s: (s.label == "ASSAY", abs(prop.start - s.start), s.start),
    )


def _build_triple(
    *,
    block: TextBlock,
    subject: Entity,
    prop: Entity,
    value: float,
    unit: str,
    relation: str,
    measurement_raw: str,
    sentence: str,
    config: LitGraphConfig,
) -> Triple:
    """Assemble a canonical property triple with text provenance.

    Args:
        block: The originating text block (supplies page/element id/bbox).
        subject: The subject entity.
        prop: The property entity (its canonical name becomes ``object``).
        value: Parsed numeric value.
        unit: Parsed unit (empty string if dimensionless).
        relation: Parsed relation operator (``"="`` by default).
        measurement_raw: The raw measurement substring (kept as ``value_text``).
        sentence: The full sentence, stored in provenance ``snippet``.
        config: The active configuration.

    Returns:
        A populated :class:`Triple`.
    """
    subject_type = _SUBJECT_TYPE_BY_LABEL.get(subject.label, NodeType.MATERIAL)
    provenance = Provenance(
        doc_id=_doc_id_from_block_id(block.id),
        source_type="text",
        page=block.page,
        element_id=block.id,
        bbox=block.bbox,
        snippet=sentence,
        extractor="regex-relations",
        confidence=1.0,
    )
    return Triple(
        subject=subject.text,
        subject_type=subject_type,
        predicate="has_property",
        object=prop.text,
        object_type=NodeType.PROPERTY,
        value=value,
        value_text=measurement_raw or None,
        unit=unit or None,
        relation=relation or "=",
        confidence=1.0,
        provenance=provenance,
    )
