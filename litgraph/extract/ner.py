# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Scientific named-entity recognition over body text.

The default ``backend="mock"`` is a deterministic, dependency-free gazetteer +
regex tagger tuned for the bundled demo vocabulary (perovskite/MAPbI3 solar
cells and small-molecule EGFR inhibitors).  The ``scispacy``/``spacy`` backends
lazy-load a spaCy pipeline only when selected, so importing this module never
requires a heavy dependency.

Entities are emitted with canonicalized surface forms where the demo vocabulary
defines a canonical name (e.g. the abbreviation ``PCE`` resolves to
``"power conversion efficiency"``) while preserving the original character span
into the source text.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel

from litgraph.config import LitGraphConfig

EntityLabel = Literal[
    "MATERIAL", "PROPERTY", "METHOD", "COMPOUND", "ASSAY", "MEASUREMENT", "OTHER"
]


class Entity(BaseModel):
    """A typed span of text recognized by :class:`SciNER`.

    Attributes:
        text: Canonical surface form of the entity.  For gazetteer hits this is
            the canonical name (so ``"PCE"`` becomes ``"power conversion
            efficiency"``); ``span_text`` holds the literal matched substring.
        label: Coarse entity type.
        start: Inclusive character offset of the match in the source text.
        end: Exclusive character offset of the match in the source text.
        score: Confidence in ``[0, 1]``; mock gazetteer hits score ``1.0``.
        span_text: The exact substring matched in the source text.
    """

    text: str
    label: EntityLabel
    start: int
    end: int
    score: float = 1.0
    span_text: Optional[str] = None


# ---------------------------------------------------------------------------
# Demo gazetteer.  Each entry maps a canonical name to the surface forms that
# should resolve to it.  Surface matching is case-insensitive and whole-word.
# ---------------------------------------------------------------------------

# Materials/compounds.  MAPbI3 and perovskite are MATERIALs; 3a/3b are
# small-molecule COMPOUNDs (synthesized compound labels).
_MATERIAL_GAZETTEER: dict[str, list[str]] = {
    "MAPbI3": ["MAPbI3", "MAPbI₃", "CH3NH3PbI3"],
    "perovskite": ["perovskite", "perovskites"],
}
_COMPOUND_GAZETTEER: dict[str, list[str]] = {
    "3a": ["3a", "compound 3a"],
    "3b": ["3b", "compound 3b"],
}

# Properties.  Canonical name -> surface forms (including abbreviations).
_PROPERTY_GAZETTEER: dict[str, list[str]] = {
    "power conversion efficiency": [
        "power conversion efficiency",
        "power-conversion efficiency",
        "PCE",
    ],
    "band gap": ["band gap", "bandgap", "band-gap"],
    "fill factor": ["fill factor", "FF"],
    "open-circuit voltage": [
        "open-circuit voltage",
        "open circuit voltage",
        "Voc",
        "V_oc",
        "Vₒₕ",
    ],
    "IC50": ["IC50", "IC₅₀"],
}

# Assays / biological targets.
_ASSAY_GAZETTEER: dict[str, list[str]] = {
    "EGFR": ["EGFR"],
}

# Methods.
_METHOD_GAZETTEER: dict[str, list[str]] = {
    "XRD": ["XRD", "X-ray diffraction"],
    "DFT": ["DFT", "density functional theory"],
    "HPLC": ["HPLC", "high-performance liquid chromatography"],
    "AM1.5G": ["AM1.5G", "AM 1.5G", "AM1.5"],
}


def _build_patterns() -> list[tuple[re.Pattern[str], str, EntityLabel]]:
    """Compile (regex, canonical_name, label) tuples for every gazetteer entry.

    Surface forms are sorted longest-first within a label so that the most
    specific phrase wins (e.g. ``"power conversion efficiency"`` before
    ``"PCE"``), and each is wrapped in word boundaries that tolerate the
    punctuation common in chemical/material names (digits, hyphens, dots).

    Returns:
        A deterministically ordered list of compiled-pattern tuples.
    """
    groups: list[tuple[dict[str, list[str]], EntityLabel]] = [
        (_MATERIAL_GAZETTEER, "MATERIAL"),
        (_COMPOUND_GAZETTEER, "COMPOUND"),
        (_PROPERTY_GAZETTEER, "PROPERTY"),
        (_ASSAY_GAZETTEER, "ASSAY"),
        (_METHOD_GAZETTEER, "METHOD"),
    ]
    patterns: list[tuple[re.Pattern[str], str, EntityLabel]] = []
    for gazetteer, label in groups:
        # Flatten to (surface, canonical) and sort longest-surface-first.
        surfaces: list[tuple[str, str]] = []
        for canonical, forms in gazetteer.items():
            for form in forms:
                surfaces.append((form, canonical))
        surfaces.sort(key=lambda sc: (-len(sc[0]), sc[0]))
        for surface, canonical in surfaces:
            patterns.append((_surface_to_regex(surface), canonical, label))
    return patterns


def _surface_to_regex(surface: str) -> re.Pattern[str]:
    """Build a case-insensitive, boundary-aware pattern for a surface form.

    Standard word boundaries (``\\b``) fail for tokens that begin or end with a
    non-word character (e.g. ``"AM1.5G"`` ends in a word char but ``"3a"``
    begins with a digit), so we assert that the match is not flanked by
    alphanumerics or characters that would extend a chemical token.

    Args:
        surface: The literal surface form to match.

    Returns:
        A compiled, case-insensitive regular expression.
    """
    # The trailing flank must NOT include '-', so hyphenated modifiers like
    # "MAPbI3-based", "PCE-related", "XRD-confirmed" still tag the head term.
    left_flank = r"A-Za-z0-9\-"
    right_flank = r"A-Za-z0-9"
    body = re.escape(surface)
    pattern = rf"(?<![{left_flank}]){body}(?![{right_flank}])"
    return re.compile(pattern, re.IGNORECASE)


_MOCK_PATTERNS = _build_patterns()


class SciNER:
    """Scientific NER tagger with mock/spaCy/scispaCy backends.

    The default mock backend uses a curated gazetteer over the demo vocabulary
    and is fully deterministic.  Real spaCy backends are loaded lazily.
    """

    def __init__(self, config: LitGraphConfig) -> None:
        """Initialize the tagger.

        Args:
            config: The active configuration; ``config.ner.backend`` selects the
                backend and ``config.ner.spacy_model`` the spaCy model name.
        """
        self.config = config
        self._backend = config.ner.backend
        self._nlp = None  # lazy-loaded spaCy pipeline

    def extract(self, text: str) -> list[Entity]:
        """Extract entities from a span of text.

        Args:
            text: Raw text (typically a :class:`~litgraph.ingest.types.TextBlock`
                body or a sentence).

        Returns:
            Entities sorted by ``start`` offset, with overlapping matches
            resolved in favor of the longer span.  Returns ``[]`` for empty
            input.
        """
        if not text:
            return []
        if self._backend == "mock":
            return self._extract_mock(text)
        return self._extract_spacy(text)

    def _extract_mock(self, text: str) -> list[Entity]:
        """Run the deterministic gazetteer/regex tagger.

        Args:
            text: Source text.

        Returns:
            Non-overlapping entities sorted by start offset.
        """
        candidates: list[Entity] = []
        for pattern, canonical, label in _MOCK_PATTERNS:
            for match in pattern.finditer(text):
                candidates.append(
                    Entity(
                        text=canonical,
                        label=label,
                        start=match.start(),
                        end=match.end(),
                        score=1.0,
                        span_text=match.group(0),
                    )
                )
        return _resolve_overlaps(candidates)

    def _extract_spacy(self, text: str) -> list[Entity]:
        """Run a spaCy/scispaCy pipeline (lazy-loaded).

        Args:
            text: Source text.

        Returns:
            Entities mapped from spaCy entity labels onto LitGraph labels, then
            augmented with the gazetteer so demo vocabulary is never missed.

        Raises:
            ImportError: If spaCy (or the configured model) is not installed.
        """
        if self._nlp is None:
            try:
                import spacy
            except Exception as exc:  # noqa: BLE001 - re-raised as ImportError
                raise ImportError(
                    "scispaCy/spaCy NER needs `pip install litgraph[ner]`"
                ) from exc
            try:
                self._nlp = spacy.load(self.config.ner.spacy_model)
            except Exception as exc:  # noqa: BLE001 - model not downloaded
                raise ImportError(
                    "scispaCy/spaCy NER needs `pip install litgraph[ner]` "
                    f"and the model '{self.config.ner.spacy_model}'"
                ) from exc

        doc = self._nlp(text)
        ents: list[Entity] = []
        for ent in doc.ents:
            ents.append(
                Entity(
                    text=ent.text,
                    label=_map_spacy_label(ent.label_),
                    start=int(ent.start_char),
                    end=int(ent.end_char),
                    score=1.0,
                    span_text=ent.text,
                )
            )
        # Always overlay the curated gazetteer so demo terms are tagged with the
        # correct fine-grained label even if the model misses or mislabels them.
        ents.extend(self._extract_mock(text))
        return _resolve_overlaps(ents)


def _map_spacy_label(label: str) -> EntityLabel:
    """Map a spaCy/scispaCy entity label onto a LitGraph :class:`Entity` label.

    Args:
        label: The spaCy ``ent.label_`` string.

    Returns:
        The closest LitGraph label; unknown labels fall back to ``"OTHER"``.
    """
    upper = (label or "").upper()
    mapping = {
        "CHEMICAL": "COMPOUND",
        "SIMPLE_CHEMICAL": "COMPOUND",
        "GENE_OR_GENE_PRODUCT": "ASSAY",
        "GENE": "ASSAY",
        "PROTEIN": "ASSAY",
        "QUANTITY": "MEASUREMENT",
        "PERCENT": "MEASUREMENT",
        "CARDINAL": "MEASUREMENT",
    }
    return mapping.get(upper, "OTHER")  # type: ignore[return-value]


def _resolve_overlaps(candidates: list[Entity]) -> list[Entity]:
    """Drop overlapping entities, keeping the longest (then earliest) span.

    Two entities overlap when their character ranges intersect.  Among an
    overlapping set we keep the entity with the widest span; ties break toward
    the earlier start offset, giving a deterministic result.

    Args:
        candidates: Possibly overlapping entities in any order.

    Returns:
        Non-overlapping entities sorted by ``start`` then ``end``.
    """
    if not candidates:
        return []
    # Sort so the preferred entity in any overlap is encountered first:
    # widest span first, then earliest start, then a stable label/text key.
    ordered = sorted(
        candidates,
        key=lambda e: (-(e.end - e.start), e.start, e.label, e.text),
    )
    kept: list[Entity] = []
    for cand in ordered:
        if any(cand.start < k.end and k.start < cand.end for k in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda e: (e.start, e.end))
    return kept
