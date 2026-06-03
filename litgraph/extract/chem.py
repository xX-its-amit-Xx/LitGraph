# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Chemistry-aware extraction: compound normalization, entity recognition, and
measurement parsing.

This module provides three capabilities used across the extraction stage:

* :func:`normalize_compound` — turn a free-text compound mention into a
  canonical form (SMILES/InChIKey) via RDKit when available, with a
  dependency-free cleaning fallback.
* :func:`extract_chem_entities` — locate chemical/material/compound mentions in
  body text, using ChemDataExtractor when installed and otherwise a curated
  regex + gazetteer fallback tuned for the bundled demo vocabulary.
* :func:`parse_measurement` — parse a quantitative string (value, unit, optional
  relation) using only the standard library, so it never pulls a heavy
  dependency and is safe to reuse from the mock VLM backend.

Heavy dependencies (``rdkit``, ``chemdataextractor``) are imported lazily inside
the functions that use them; importing this module requires only core deps.
"""
from __future__ import annotations

import math
import re
from typing import Optional

from pydantic import BaseModel

from litgraph.config import LitGraphConfig


# ---------------------------------------------------------------------------
# Pydantic models (the public data contract for this module).
# ---------------------------------------------------------------------------
class ChemNormResult(BaseModel):
    """Result of normalizing a single compound mention.

    Attributes:
        input: The original mention text as supplied by the caller.
        smiles: Canonical SMILES if RDKit could parse the mention, else ``None``.
        inchikey: InChIKey if RDKit could compute one, else ``None``.
        canonical_name: A display name; the canonical SMILES when valid, else the
            cleaned (whitespace-normalized) input.
        is_valid: ``True`` only when RDKit successfully parsed a structure.
    """

    input: str
    smiles: Optional[str] = None
    inchikey: Optional[str] = None
    canonical_name: str
    is_valid: bool = False


class ChemMention(BaseModel):
    """A chemical/material/compound mention located within a span of text.

    Attributes:
        text: The matched surface form.
        start: Inclusive start offset into the source text.
        end: Exclusive end offset into the source text.
        norm: Optional normalization result for the mention.
    """

    text: str
    start: int
    end: int
    norm: Optional[ChemNormResult] = None


class MeasurementValue(BaseModel):
    """A parsed quantitative measurement.

    Attributes:
        value: The numeric magnitude, or ``None`` if no number was found.
        unit: The unit string (canonicalized, e.g. ``"uM"`` -> ``"µM"``), or
            ``None`` when the value is dimensionless.
        relation: A leading comparison operator (one of ``>``, ``<``, ``=``,
            ``~``, ``>=``, ``<=``), or ``None`` when absent.
        raw: The original input text, stripped of surrounding whitespace.
    """

    value: Optional[float] = None
    unit: Optional[str] = None
    relation: Optional[str] = None
    raw: str


# ---------------------------------------------------------------------------
# Gazetteer for the dependency-free entity fallback (demo-aligned).
# ---------------------------------------------------------------------------
# Materials/compounds the demo cares about.  Keys are surface forms; the value
# records the kind so callers can route to the right NodeType downstream.
_MATERIAL_TERMS: tuple[str, ...] = ("MAPbI3", "perovskite")
_COMPOUND_LABEL_PATTERN = re.compile(r"\b\d+[a-z]\b")  # e.g. "3a", "3b", "12c"
# A compound label preceded by one of these cues is a cross-reference, not a
# synthesized compound (e.g. "Figure 3a", "Table 2b", "Section 3a", "Eq 1a").
_XREF_CUE_RE = re.compile(
    r"(?:fig(?:ure)?|table|scheme|section|sect|eq(?:uation)?|ref|panel)\.?\s*$"
)

# Common element/formula fragment used to spot ad-hoc inorganic formulae such as
# "MAPbI3" generically (uppercase letter, optional lowercase, optional digits,
# repeated at least twice).  Kept conservative to avoid matching ordinary words.
_FORMULA_PATTERN = re.compile(r"\b(?:[A-Z][a-z]?\d*){2,}\b")

# Tokens the formula heuristic would wrongly flag (acronyms / methods / units).
_FORMULA_STOPWORDS: frozenset[str] = frozenset(
    {
        "PCE",
        "XRD",
        "DFT",
        "HPLC",
        "IC50",
        "EGFR",
        "Voc",
        "Jsc",
        "FF",
        "AM1",
        "DOI",
        "PDF",
        "II",
        "III",
        "IV",
    }
)


# ---------------------------------------------------------------------------
# Measurement parsing (pure stdlib regex).
# ---------------------------------------------------------------------------
# Relation tokens, longest-first so ">=" wins over ">".  Unicode ≥/≤ map to the
# ASCII two-character forms for a stable, normalized representation.
_RELATION_MAP: dict[str, str] = {
    ">=": ">=",
    "<=": "<=",
    "≥": ">=",
    "≤": "<=",
    ">": ">",
    "<": "<",
    "=": "=",
    "~": "~",
    "≈": "~",
}
# Sorted so multi-char / unicode tokens are tried before single-char ones.
_RELATION_TOKENS: tuple[str, ...] = (">=", "<=", "≥", "≤", "≈", ">", "<", "=", "~")

# Concentration units are CASE-SENSITIVE: a capital "M" means molar, so "nM"
# is nanomolar while lowercase "nm" is nanometre (length).  Checked before any
# lowercasing so the two are never conflated (a 750 nm absorption peak must not
# become 750 nanomolar).
_CONC_UNITS: dict[str, str] = {
    "M": "M",
    "mM": "mM",
    "µM": "µM",
    "uM": "µM",
    "μM": "µM",
    "nM": "nM",
    "pM": "pM",
    "fM": "fM",
}

# Unit canonicalization: surface form (case-insensitive) -> canonical unit
# string.  Lowercase "nm"/"um"/"mm" are lengths here; molar concentrations are
# handled case-sensitively via ``_CONC_UNITS`` above.
_UNIT_CANON: dict[str, str] = {
    "%": "%",
    "ev": "eV",
    "mev": "meV",
    "v": "V",
    "mv": "mV",
    "nm": "nm",  # nanometre (length); nanomolar is the case-sensitive "nM"
    "µm": "µm",
    "um": "µm",
    "μm": "µm",
    "mm": "mm",
    "mah/g": "mAh/g",
    "k": "K",
    "°c": "°C",
    "degc": "°C",
    "mol": "mol",
    "gpa": "GPa",
    "mpa": "MPa",
    "pa": "Pa",
    "s/cm": "S/cm",
    "cm-1": "cm-1",
    "wt%": "wt%",
    "at%": "at%",
}

# A unit token: letters / % / slash / degree / micro signs / digits-with-dash.
# Matched greedily after the (optional) relation and number.
_UNIT_RE = r"(?P<unit>%|°?[A-Za-zµμ]+(?:/[A-Za-z]+)?(?:-?\d+)?|wt%|at%)"

# Number: optional sign, integer/decimal, optional scientific exponent.  The
# leading ``(?<![A-Za-z])`` guard stops a digit *inside* a chemical formula
# (e.g. the "3" in "MAPbI3"/"CsPbBr3") from being read as a value.
_NUMBER_RE = r"(?P<num>(?<![A-Za-z])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"

# Relation alternation, escaped, longest-first.
_RELATION_RE = "|".join(re.escape(t) for t in _RELATION_TOKENS)

_MEASUREMENT_RE = re.compile(
    r"^\s*"
    r"(?:(?P<rel>" + _RELATION_RE + r")\s*)?"
    + _NUMBER_RE
    + r"\s*"
    + _UNIT_RE
    + r"?\s*$"
)

# A relaxed variant that searches *within* longer text (no full-string anchors),
# used as a fallback so phrasings like "value of 22.1%" still parse.
_MEASUREMENT_SEARCH_RE = re.compile(
    r"(?:(?P<rel>" + _RELATION_RE + r")\s*)?"
    + _NUMBER_RE
    + r"\s*"
    + _UNIT_RE
    + r"?"
)


def _resolve_unit(raw_unit: Optional[str]) -> Optional[str]:
    """Canonicalize a raw unit token, or return ``None`` if dimensionless/unknown.

    Args:
        raw_unit: The matched unit substring (may be ``None``).

    Returns:
        The canonical unit string, or ``None`` when there is no meaningful unit.
    """
    if not raw_unit:
        return None
    token = raw_unit.strip()
    if not token:
        return None
    # Molar concentrations are matched case-sensitively first (capital "M"),
    # so "nM" (nanomolar) is never confused with "nm" (nanometre).
    if token in _CONC_UNITS:
        return _CONC_UNITS[token]
    lowered = token.lower()
    if lowered in _UNIT_CANON:
        return _UNIT_CANON[lowered]
    # Unknown unit: keep the original surface form rather than dropping signal.
    return token


def parse_measurement(text: str) -> Optional[MeasurementValue]:
    """Parse a measurement string into value, unit, and optional relation.

    Uses only the standard library :mod:`re`, so it carries no heavy
    dependencies and can be reused from any backend (including the mock VLM).
    Handles a leading comparison operator, a signed decimal/scientific number,
    and an optional unit. Recognised relations are ``>``, ``<``, ``=``, ``~``,
    ``>=``, ``<=`` (with unicode ``≥``/``≤``/``≈`` normalized to ASCII).

    Examples:
        ``"22.1%"`` -> value 22.1, unit ``"%"``; ``"1.55 eV"`` -> 1.55 / ``eV``;
        ``"0.79"`` -> 0.79 / ``None``; ``">= 5 uM"`` -> 5.0 / ``µM`` / ``>=``.

    Args:
        text: The raw measurement string.

    Returns:
        A :class:`MeasurementValue`, or ``None`` if no number could be found.
    """
    if text is None:
        return None
    raw = text.strip()
    if not raw:
        return None

    match = _MEASUREMENT_RE.match(raw)
    if match is None:
        # Fall back to a search anywhere in the string (first numeric hit).
        match = _MEASUREMENT_SEARCH_RE.search(raw)
        if match is None:
            return None

    try:
        value = float(match.group("num"))
    except (TypeError, ValueError):
        return None
    # Reject non-finite magnitudes (e.g. "1e400" overflows to inf): they are not
    # valid JSON/Cypher/GraphML scalars downstream.
    if not math.isfinite(value):
        return None

    rel_token = match.group("rel")
    relation = _RELATION_MAP.get(rel_token) if rel_token else None

    unit = _resolve_unit(match.group("unit"))

    return MeasurementValue(value=value, unit=unit, relation=relation, raw=raw)


# ---------------------------------------------------------------------------
# Compound normalization.
# ---------------------------------------------------------------------------
def _clean_mention(mention: str) -> str:
    """Collapse whitespace and strip surrounding punctuation from a mention.

    Args:
        mention: The raw compound mention.

    Returns:
        A trimmed, whitespace-normalized string suitable as a fallback name.
    """
    cleaned = " ".join((mention or "").split())
    return cleaned.strip().strip(",;:.()[]{}")


def normalize_compound(mention: str, config: LitGraphConfig) -> ChemNormResult:
    """Normalize a compound mention to canonical SMILES/InChIKey when possible.

    When ``config.chem.use_rdkit`` is true and RDKit is importable, the mention
    is interpreted as a SMILES string; on success the canonical SMILES and
    InChIKey are returned with ``is_valid=True``. If RDKit is disabled or
    unavailable, or the mention is not a parseable structure, the function
    degrades gracefully: it returns ``is_valid=False`` with ``canonical_name``
    set to the cleaned input (no exception is raised).

    Args:
        mention: The compound mention (ideally a SMILES string, but any text is
            accepted).
        config: The active configuration; ``config.chem.use_rdkit`` gates the
            structural normalization path.

    Returns:
        A :class:`ChemNormResult` describing the normalization outcome.
    """
    cleaned = _clean_mention(mention)

    if not config.chem.use_rdkit:
        return ChemNormResult(input=mention, canonical_name=cleaned, is_valid=False)

    try:
        from rdkit import Chem  # lazy heavy import
        from rdkit.Chem import inchi as rd_inchi
    except ImportError:
        # RDKit not installed: graceful fallback, do not raise.
        return ChemNormResult(input=mention, canonical_name=cleaned, is_valid=False)

    if not cleaned:
        return ChemNormResult(input=mention, canonical_name=cleaned, is_valid=False)

    # RDKit can be noisy on bad input; silence its logger for this call.
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:  # pragma: no cover - logger control is best-effort
        pass

    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        return ChemNormResult(input=mention, canonical_name=cleaned, is_valid=False)

    try:
        canonical_smiles = Chem.MolToSmiles(mol)
    except Exception:
        return ChemNormResult(input=mention, canonical_name=cleaned, is_valid=False)

    inchikey: Optional[str] = None
    try:
        inchi_str = rd_inchi.MolToInchi(mol)
        if inchi_str:
            inchikey = rd_inchi.InchiToInchiKey(inchi_str) or None
    except Exception:
        inchikey = None

    return ChemNormResult(
        input=mention,
        smiles=canonical_smiles,
        inchikey=inchikey,
        canonical_name=canonical_smiles,
        is_valid=True,
    )


# ---------------------------------------------------------------------------
# Chemical entity extraction.
# ---------------------------------------------------------------------------
def _dedup_mentions(mentions: list[ChemMention]) -> list[ChemMention]:
    """Drop overlapping/duplicate spans, keeping the earliest then longest.

    Args:
        mentions: Candidate mentions (any order).

    Returns:
        A list sorted by start offset with no two spans overlapping.
    """
    # Sort by start, then by descending length so a longer span wins a tie.
    ordered = sorted(mentions, key=lambda m: (m.start, -(m.end - m.start)))
    kept: list[ChemMention] = []
    last_end = -1
    for m in ordered:
        if m.start >= last_end:
            kept.append(m)
            last_end = m.end
    return kept


def _fallback_extract(text: str, config: LitGraphConfig) -> list[ChemMention]:
    """Curated regex + gazetteer extraction with no heavy dependencies.

    Recognises the demo vocabulary (``MAPbI3``, ``perovskite``, compound labels
    like ``3a``/``3b``) plus generic inorganic-formula candidates, and attaches
    a (cheap) normalization result to each mention.

    Args:
        text: The source text to scan.
        config: The active configuration (forwarded to :func:`normalize_compound`).

    Returns:
        A de-duplicated, position-ordered list of :class:`ChemMention`.
    """
    if not text:
        return []

    found: list[ChemMention] = []

    # 1) Exact material/compound gazetteer terms (case-insensitive, word-bounded).
    for term in _MATERIAL_TERMS:
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for m in pattern.finditer(text):
            found.append(ChemMention(text=m.group(0), start=m.start(), end=m.end()))

    # 2) Compound labels such as "3a", "3b" (digit followed by a letter), but
    #    NOT cross-references like "Figure 3a" / "Table 3b" / "Section 3a".
    for m in _COMPOUND_LABEL_PATTERN.finditer(text):
        preceding = text[max(0, m.start() - 14):m.start()].lower()
        if _XREF_CUE_RE.search(preceding):
            continue
        found.append(ChemMention(text=m.group(0), start=m.start(), end=m.end()))

    # 3) Generic inorganic formula candidates (e.g. "MAPbI3", "TiO2", "CsPbBr3").
    for m in _FORMULA_PATTERN.finditer(text):
        token = m.group(0)
        if token in _FORMULA_STOPWORDS:
            continue
        # Require at least one digit OR a clear multi-element capitalization to
        # avoid matching plain CamelCase words.
        if not any(ch.isdigit() for ch in token) and sum(ch.isupper() for ch in token) < 2:
            continue
        found.append(ChemMention(text=token, start=m.start(), end=m.end()))

    deduped = _dedup_mentions(found)

    # Attach a lightweight normalization (RDKit-backed if configured/available).
    for mention in deduped:
        mention.norm = normalize_compound(mention.text, config)
    return deduped


def _cde_extract(text: str, config: LitGraphConfig) -> Optional[list[ChemMention]]:
    """Extract chemical entities with ChemDataExtractor, if importable.

    Args:
        text: The source text to scan.
        config: The active configuration (forwarded to :func:`normalize_compound`).

    Returns:
        A list of mentions, or ``None`` when ChemDataExtractor is not installed
        (so the caller can fall back to the regex/gazetteer path).
    """
    try:
        from chemdataextractor import Document  # lazy heavy import
    except ImportError:
        return None

    mentions: list[ChemMention] = []
    doc = Document(text)
    for cem in getattr(doc, "cems", []):
        surface = getattr(cem, "text", None)
        start = getattr(cem, "start", None)
        end = getattr(cem, "end", None)
        if surface is None:
            continue
        if start is None or end is None:
            # CDE older versions may not expose offsets; locate the first match.
            idx = text.find(surface)
            if idx < 0:
                continue
            start, end = idx, idx + len(surface)
        mentions.append(
            ChemMention(
                text=surface,
                start=int(start),
                end=int(end),
                norm=normalize_compound(surface, config),
            )
        )
    return _dedup_mentions(mentions)


def extract_chem_entities(text: str, config: LitGraphConfig) -> list[ChemMention]:
    """Find chemical/material/compound mentions in a span of text.

    Prefers ChemDataExtractor when ``config.chem.use_chemdataextractor`` is set
    and the library is installed; otherwise (the default offline path) falls
    back to a curated regex + gazetteer extractor tuned for the bundled demo
    vocabulary (materials such as ``MAPbI3``/``perovskite`` and compound labels
    such as ``3a``/``3b``).

    Args:
        text: The body text to scan.
        config: The active configuration; ``config.chem.use_chemdataextractor``
            gates the CDE path.

    Returns:
        A de-duplicated, position-ordered list of :class:`ChemMention`.
    """
    if not text:
        return []

    if config.chem.use_chemdataextractor:
        cde_result = _cde_extract(text, config)
        if cde_result is not None:
            return cde_result

    return _fallback_extract(text, config)


__all__ = [
    "ChemNormResult",
    "ChemMention",
    "MeasurementValue",
    "normalize_compound",
    "extract_chem_entities",
    "parse_measurement",
]
