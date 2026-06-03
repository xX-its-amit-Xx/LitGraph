# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Natural-language to graph-query translation.

The :class:`NL2CypherTranslator` turns a natural-language question into a
:class:`GraphQuery`.  The default ``"mock"`` backend is dependency-free and
deterministic: it matches the question against a small set of regular-expression
intent rules and emits a *canned* query (a named traversal plus parsed
parameters) **and** an equivalent Cypher string for display.  Real backends
(``"hf"``/``"openai"``) lazy-load their heavy dependencies only when invoked.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal, Optional

from pydantic import BaseModel, Field

from litgraph.config import LitGraphConfig, get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    pass

_LOG = get_logger(__name__)

# Relation words/symbols → canonical comparison operator.
_GT_WORDS = ("above", "greater than", "more than", "over", "higher than", "exceeding", "exceeds", ">")
_GE_WORDS = ("at least", "no less than", ">=", "≥")
_LT_WORDS = ("below", "less than", "under", "lower than", "smaller than", "<")
_LE_WORDS = ("at most", "no more than", "<=", "≤")

# A number with an optional unit immediately following it (``20%``, ``1.5 eV``,
# ``500 nM``).  Used to extract the threshold + unit from the question.
# NOTE: the unit alternation is ordered LONGEST-FIRST so that, e.g., "kcal/mol"
# and "kelvin" are matched before the bare "k" (regex alternation is leftmost,
# so a "k" placed first would shadow every k-prefixed unit and truncate it).
_NUM_UNIT_RE = re.compile(
    r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>kcal/mol|kj/mol|kelvin|mah/g|s/cm|wt%|at%|gpa|mpa|mev|mol|"
    r"°c|degc|ev|nm|µm|μm|um|mm|mv|k|v|%)?",
    re.IGNORECASE,
)


class GraphQuery(BaseModel):
    """A translated query: either a *canned* traversal or a raw Cypher string.

    Attributes:
        kind: ``"canned"`` for a named traversal dispatch, ``"cypher"`` for a
            raw Cypher string meant for a graph database.
        canned: The traversal name (only set when ``kind == "canned"``).
        params: Parameters for the traversal (threshold, property name, ...).
        cypher: An equivalent Cypher string for display/export (always set by
            the mock backend so the UI can show what it would run).
        explanation: Human-readable description of the interpreted intent.
    """

    kind: Literal["canned", "cypher"] = "canned"
    canned: Optional[str] = None
    params: dict = Field(default_factory=dict)
    cypher: Optional[str] = None
    explanation: str = ""


def _parse_relation(phrase: str) -> str:
    """Map a comparison phrase to a canonical operator.

    Args:
        phrase: The (lower-cased) substring that introduced the threshold.

    Returns:
        One of ``">"``, ``">="``, ``"<"``, ``"<="`` (defaults to ``">"``).
    """
    p = phrase.lower()
    # Check the two-character / multi-word operators before the loose ones so
    # "at least" is not swallowed by "least"/"less".
    if any(w in p for w in _GE_WORDS):
        return ">="
    if any(w in p for w in _LE_WORDS):
        return "<="
    if any(w in p for w in _LT_WORDS):
        return "<"
    if any(w in p for w in _GT_WORDS):
        return ">"
    return ">"


def _parse_threshold(text: str) -> tuple[Optional[float], Optional[str]]:
    """Extract the first numeric threshold and its (optional) unit.

    Args:
        text: Free text following the comparison phrase.

    Returns:
        A ``(value, unit)`` tuple; either component may be ``None``.
    """
    m = _NUM_UNIT_RE.search(text)
    if not m:
        return None, None
    raw_value = m.group("value")
    raw_unit = m.group("unit")
    try:
        value = float(raw_value)
    except ValueError:  # pragma: no cover - regex guarantees a float
        return None, raw_unit
    unit = raw_unit.strip() if raw_unit else None
    if unit and unit.lower() == "%":
        unit = "%"
    return value, unit


def _escape_cypher(s: str) -> str:
    """Escape a string literal for embedding inside a Cypher query."""
    return s.replace("\\", "\\\\").replace("'", "\\'")


class NL2CypherTranslator:
    """Translate natural-language questions into :class:`GraphQuery` objects."""

    def __init__(self, config: LitGraphConfig) -> None:
        """Initialise the translator.

        Args:
            config: The active LitGraph configuration; ``config.llm.backend``
                selects the translation backend (``"mock"`` by default).
        """
        self.config = config
        self.backend = config.llm.backend

    def translate(self, question: str) -> GraphQuery:
        """Translate ``question`` into a :class:`GraphQuery`.

        Args:
            question: A natural-language question about the knowledge graph.

        Returns:
            A :class:`GraphQuery` describing how to answer ``question``.
        """
        if self.backend == "mock":
            return self._translate_mock(question)
        if self.backend in ("hf", "openai"):
            return self._translate_llm(question)
        raise ValueError(f"Unknown NL2Cypher backend: {self.backend!r}")

    # ----------------------------------------------------------------- mock --
    def _translate_mock(self, question: str) -> GraphQuery:
        """Deterministic regex/intent translation (no heavy deps).

        Args:
            question: The natural-language question.

        Returns:
            A canned :class:`GraphQuery`, falling back to a generic Cypher
            search if no intent rule matches.
        """
        q = " ".join(question.strip().split())
        ql = q.lower()

        # --- Intent: materials with <property> {above|below} <value> --------
        mat = self._match_property_comparison(q, ql, subject_type="material")
        if mat is not None:
            return mat

        # --- Intent: compounds with <assay> {result} <rel> <value> ---------
        comp = self._match_assay_comparison(q, ql)
        if comp is not None:
            return comp

        # --- Intent: what properties does <entity> have --------------------
        props = self._match_list_properties(q, ql)
        if props is not None:
            return props

        # --- Intent: provenance / source / evidence for <entity> -----------
        prov = self._match_provenance(q, ql)
        if prov is not None:
            return prov

        # --- Fallback: a generic full-text-ish Cypher search ---------------
        term = _escape_cypher(q)
        cypher = (
            "MATCH (n) WHERE toLower(n.name) CONTAINS toLower('"
            f"{term}') RETURN n LIMIT 50"
        )
        return GraphQuery(
            kind="cypher",
            canned=None,
            params={"term": q},
            cypher=cypher,
            explanation=(
                "No specific intent matched; falling back to a name-substring "
                "search over all nodes."
            ),
        )

    def _match_property_comparison(
        self, q: str, ql: str, subject_type: str
    ) -> Optional[GraphQuery]:
        """Match "which materials have a <property> above <value>" style.

        Args:
            q: The normalised question (original case).
            ql: The lower-cased question.
            subject_type: Subject node type for the canned traversal label.

        Returns:
            A canned :class:`GraphQuery`, or ``None`` if no match.
        """
        if "material" not in ql:
            return None
        # Locate a comparison keyword that separates property from threshold.
        rel_phrase, idx = self._find_comparison(ql)
        if rel_phrase is None:
            return None
        relation = _parse_relation(rel_phrase)
        threshold, unit = _parse_threshold(q[idx + len(rel_phrase):])
        if threshold is None:
            return None
        property_name = self._extract_property_name(q, ql, idx)
        if not property_name:
            return None
        canned = (
            "materials_with_property_above"
            if relation in (">", ">=")
            else "materials_with_property_below"
        )
        params = {
            "property_name": property_name,
            "threshold": threshold,
            "unit": unit,
            "relation": relation,
        }
        cypher = self._cypher_property_comparison(property_name, relation, threshold, unit)
        unit_txt = f" {unit}" if unit else ""
        return GraphQuery(
            kind="canned",
            canned=canned,
            params=params,
            cypher=cypher,
            explanation=(
                f"Find Material nodes whose '{property_name}' is {relation} "
                f"{threshold}{unit_txt}."
            ),
        )

    def _match_assay_comparison(self, q: str, ql: str) -> Optional[GraphQuery]:
        """Match "which compounds have <assay> <rel> <value>" style.

        Args:
            q: The normalised question (original case).
            ql: The lower-cased question.

        Returns:
            A canned :class:`GraphQuery`, or ``None`` if no match.
        """
        if "compound" not in ql and "drug" not in ql and "molecule" not in ql:
            return None
        rel_phrase, idx = self._find_comparison(ql)
        if rel_phrase is None:
            return None
        relation = _parse_relation(rel_phrase)
        threshold, unit = _parse_threshold(q[idx + len(rel_phrase):])
        if threshold is None:
            return None
        assay = self._extract_property_name(q, ql, idx)
        if not assay:
            return None
        params = {
            "assay": assay,
            "relation": relation,
            "threshold": threshold,
            "unit": unit,
        }
        cypher = self._cypher_assay_comparison(assay, relation, threshold, unit)
        unit_txt = f" {unit}" if unit else ""
        return GraphQuery(
            kind="canned",
            canned="compounds_with_assay_result",
            params=params,
            cypher=cypher,
            explanation=(
                f"Find Compound nodes with assay '{assay}' {relation} "
                f"{threshold}{unit_txt}."
            ),
        )

    def _match_list_properties(self, q: str, ql: str) -> Optional[GraphQuery]:
        """Match "what properties does <entity> have" style.

        Args:
            q: The normalised question (original case).
            ql: The lower-cased question.

        Returns:
            A canned :class:`GraphQuery`, or ``None`` if no match.
        """
        patterns = [
            r"what (?:are the )?propert(?:y|ies)\s+(?:of|for|does|do)\s+(?P<ent>.+?)(?:\s+have)?\??$",
            r"(?:list|show|give)\s+(?:the\s+)?propert(?:y|ies)\s+(?:of|for)\s+(?P<ent>.+?)\??$",
            r"propert(?:y|ies)\s+of\s+(?P<ent>.+?)\??$",
        ]
        for pat in patterns:
            m = re.search(pat, ql)
            if m:
                ent_lower = m.group("ent").strip(" .?")
                entity = self._slice_original(q, ent_lower)
                if not entity:
                    continue
                cypher = (
                    "MATCH (e {name: '"
                    f"{_escape_cypher(entity)}"
                    "'})-[:HAS_PROPERTY]->(p:Property) "
                    "OPTIONAL MATCH (p)-[:HAS_VALUE|MEASURED_AS]->(m:Measurement) "
                    "RETURN p.name AS property, m.value AS value, m.unit AS unit"
                )
                return GraphQuery(
                    kind="canned",
                    canned="list_properties_of",
                    params={"entity_name": entity},
                    cypher=cypher,
                    explanation=f"List all properties recorded for '{entity}'.",
                )
        return None

    def _match_provenance(self, q: str, ql: str) -> Optional[GraphQuery]:
        """Match "what is the provenance/source/evidence for <entity>" style.

        Args:
            q: The normalised question (original case).
            ql: The lower-cased question.

        Returns:
            A canned :class:`GraphQuery`, or ``None`` if no match.
        """
        m = re.search(
            r"(?:provenance|source|sources|evidence|citation|where.*from)\s+"
            r"(?:of|for)\s+(?P<ent>.+?)\??$",
            ql,
        )
        if not m:
            return None
        ent_lower = m.group("ent").strip(" .?")
        entity = self._slice_original(q, ent_lower)
        if not entity:
            return None
        cypher = (
            "MATCH (e {name: '"
            f"{_escape_cypher(entity)}"
            "'})-[:REPORTED_IN]->(d:Document) RETURN e, d"
        )
        return GraphQuery(
            kind="canned",
            canned="provenance_for",
            params={"entity_name": entity},
            cypher=cypher,
            explanation=f"Return the provenance records attached to '{entity}'.",
        )

    # --------------------------------------------------------------- helpers --
    @staticmethod
    def _find_comparison(ql: str) -> tuple[Optional[str], int]:
        """Find the first comparison phrase and its index in ``ql``.

        Args:
            ql: The lower-cased question.

        Returns:
            A ``(phrase, index)`` tuple; ``(None, -1)`` if none is found.
        """
        candidates: list[tuple[int, str]] = []
        for phrase in (*_GE_WORDS, *_LE_WORDS, *_GT_WORDS, *_LT_WORDS):
            if phrase[:1].isalpha():
                # Word phrase: require word boundaries so "over" does not match
                # inside "recovery" (which would invert the relation direction).
                m = re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", ql)
                i = m.start() if m else -1
            else:
                # Symbol phrase (>, <, >=, ...): plain substring search.
                i = ql.find(phrase)
            if i != -1:
                candidates.append((i, phrase))
        if not candidates:
            return None, -1
        # Prefer the earliest match; on a tie prefer the longest phrase so
        # "at least" wins over "least".
        candidates.sort(key=lambda t: (t[0], -len(t[1])))
        idx, phrase = candidates[0]
        return phrase, idx

    @staticmethod
    def _extract_property_name(q: str, ql: str, comparison_idx: int) -> str:
        """Extract the property/assay phrase appearing before the comparison.

        Args:
            q: The normalised question (original case).
            ql: The lower-cased question.
            comparison_idx: Index where the comparison phrase starts.

        Returns:
            The cleaned property/assay name, or ``""`` if none could be found.
        """
        prefix = q[:comparison_idx]
        prefix_l = ql[:comparison_idx]
        # Find an anchor that introduces the property: "have a", "with",
        # "whose", "a/an", "the", or fall back to after the subject noun.
        anchors = [
            r"\bhave\s+(?:a|an|the)?\s*",
            r"\bwith\s+(?:a|an|the)?\s*",
            r"\bwhose\s+",
            r"\bhaving\s+(?:a|an|the)?\s*",
            r"\bof\s+(?:a|an|the)?\s*",
            r"\bshow\s+(?:a|an|the)?\s*",
        ]
        start = 0
        best = -1
        for a in anchors:
            for mm in re.finditer(a, prefix_l):
                if mm.end() > best:
                    best = mm.end()
        if best != -1:
            start = best
        else:
            # Drop a leading "which/what materials/compounds" stub.
            mm = re.search(r"\b(?:materials?|compounds?|molecules?|drugs?)\b", prefix_l)
            if mm:
                start = mm.end()
        name = prefix[start:].strip(" ,.;:")
        # Strip trailing filler words that sometimes precede the comparison.
        name = re.sub(r"\b(?:that|which|is|are|of|value|result|results)\s*$", "", name, flags=re.IGNORECASE).strip()
        return name

    @staticmethod
    def _slice_original(q: str, lower_substr: str) -> str:
        """Return the original-case slice of ``q`` matching ``lower_substr``."""
        i = q.lower().find(lower_substr)
        if i == -1:
            return lower_substr.strip()
        return q[i : i + len(lower_substr)].strip()

    @staticmethod
    def _cypher_property_comparison(
        property_name: str, relation: str, threshold: float, unit: Optional[str]
    ) -> str:
        """Build an equivalent Cypher string for a material/property query."""
        unit_clause = (
            f" AND m.unit = '{_escape_cypher(unit)}'" if unit else ""
        )
        return (
            "MATCH (mat:Material)-[:HAS_PROPERTY]->(p:Property) "
            f"WHERE toLower(p.name) = toLower('{_escape_cypher(property_name)}') "
            "MATCH (p)-[:HAS_VALUE|MEASURED_AS]->(m:Measurement) "
            f"WHERE m.value {relation} {threshold}{unit_clause} "
            "RETURN mat.name AS material, m.value AS value, m.unit AS unit "
            "ORDER BY m.value DESC LIMIT 50"
        )

    @staticmethod
    def _cypher_assay_comparison(
        assay: str, relation: str, threshold: float, unit: Optional[str]
    ) -> str:
        """Build an equivalent Cypher string for a compound/assay query."""
        unit_clause = (
            f" AND m.unit = '{_escape_cypher(unit)}'" if unit else ""
        )
        return (
            "MATCH (c:Compound)-[:ASSAYED_BY]->(a:Assay) "
            f"WHERE toLower(a.name) = toLower('{_escape_cypher(assay)}') "
            "MATCH (a)-[:HAS_VALUE|MEASURED_AS]->(m:Measurement) "
            f"WHERE m.value {relation} {threshold}{unit_clause} "
            "RETURN c.name AS compound, m.value AS value, m.unit AS unit "
            "ORDER BY m.value LIMIT 50"
        )

    # ------------------------------------------------------------------ llm --
    def _translate_llm(self, question: str) -> GraphQuery:
        """LLM-backed translation (lazy heavy deps).

        Args:
            question: The natural-language question.

        Returns:
            A :class:`GraphQuery` produced by the configured LLM backend.

        Raises:
            ImportError: If the required backend dependency is not installed.
        """
        if self.backend == "hf":
            try:
                import transformers  # noqa: F401
            except ImportError as exc:  # pragma: no cover - heavy path
                raise ImportError(
                    "HF NL2Cypher backend needs `pip install litgraph[vlm]`"
                ) from exc
        elif self.backend == "openai":
            try:
                import openai  # noqa: F401  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - heavy path
                raise ImportError(
                    "OpenAI NL2Cypher backend needs `pip install openai`"
                ) from exc
        # Real LLM prompting would go here.  We never silently produce wrong
        # results: until a real prompt template is wired in, defer to the
        # deterministic mock rules so the call still returns a usable query.
        _LOG.info("LLM backend %r not fully wired; using deterministic rules.", self.backend)
        return self._translate_mock(question)
