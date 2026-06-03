# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Graph traversals that answer canned queries over a :class:`KnowledgeGraph`.

Each traversal returns a list of :class:`Answer` objects carrying a
human-readable ``text``, structured ``fields``, and the supporting
``provenance``.  The traversals read the graph through its public surface
(``kg.g`` — a :class:`networkx.MultiDiGraph` — plus ``get_node`` /
``provenance_for`` / ``nodes_by_type``), so they are decoupled from the exact
builder internals.

Property/measurement convention (matches :mod:`litgraph.graph.builder`):
a subject node (Material/Compound) connects via a ``HAS_PROPERTY`` (or
``ASSAYED_BY``) edge to a Property/Assay node; the numeric value+unit live
either on that edge's ``attributes`` **or** on a connected ``Measurement``
node's ``attributes`` (reached via ``HAS_VALUE`` / ``MEASURED_AS``).  Both
layouts are handled here so callers do not have to care which the builder used.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Optional

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from litgraph.graph.schema import EdgeType, NodeType, Provenance, normalize_text

if TYPE_CHECKING:  # pragma: no cover - typing only; avoids importing builder
    from litgraph.graph.builder import KnowledgeGraph

# Edge types whose endpoints carry a measurement value (subject -> property).
_PROPERTY_EDGES = (EdgeType.HAS_PROPERTY.value, EdgeType.ASSAYED_BY.value)
# Edge types linking a property/assay node to a measurement node.
_VALUE_EDGES = (EdgeType.HAS_VALUE.value, EdgeType.MEASURED_AS.value)

# How close two property/assay names must be (rapidfuzz token_sort_ratio, 0-100)
# to be treated as the same property.
_NAME_MATCH_THRESHOLD = 85.0


class Answer(BaseModel):
    """A single answer row from a traversal.

    Attributes:
        text: A human-readable rendering of the answer.
        fields: Structured key/value data backing ``text`` (entity, value, ...).
        provenance: Provenance records supporting this answer.
    """

    text: str
    fields: dict = Field(default_factory=dict)
    provenance: list[Provenance] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Internal graph helpers (operate on the networkx MultiDiGraph ``kg.g``).      #
# --------------------------------------------------------------------------- #
def _node_data(kg: "KnowledgeGraph", node_id: str) -> dict:
    """Return the attribute dict for ``node_id`` (empty dict if absent)."""
    g = kg.g
    if node_id not in g:
        return {}
    return dict(g.nodes[node_id])


def _node_type(data: dict) -> Optional[str]:
    """Return the node-type string from a node-data dict, if any."""
    t = data.get("type")
    if isinstance(t, NodeType):
        return t.value
    if isinstance(t, str):
        return t
    return None


def _node_name(data: dict) -> str:
    """Return the display name for a node-data dict."""
    return str(data.get("name", ""))


def _node_attrs(data: dict) -> dict:
    """Return a node's ``attributes`` sub-dict (empty dict if missing)."""
    attrs = data.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _to_provenance(items: Iterable[Any]) -> list[Provenance]:
    """Coerce a heterogeneous provenance container into ``list[Provenance]``."""
    out: list[Provenance] = []
    for it in items or []:
        if isinstance(it, Provenance):
            out.append(it)
        elif isinstance(it, dict):
            try:
                out.append(Provenance.model_validate(it))
            except Exception:  # noqa: BLE001 - skip malformed provenance dicts
                continue
    return out


def _node_provenance(kg: "KnowledgeGraph", node_id: str) -> list[Provenance]:
    """Return provenance for ``node_id`` via the graph API or node attributes."""
    prov_fn = getattr(kg, "provenance_for", None)
    if callable(prov_fn):
        try:
            result = prov_fn(node_id)
        except Exception:  # noqa: BLE001 - fall back to raw attributes
            result = None
        if result:
            return _to_provenance(result)
    data = _node_data(kg, node_id)
    return _to_provenance(data.get("provenance", []))


def _edge_provenance(edge_data: dict) -> list[Provenance]:
    """Return provenance attached to an edge-data dict."""
    return _to_provenance(edge_data.get("provenance", []))


def _iter_out_edges(kg: "KnowledgeGraph", node_id: str) -> Iterable[tuple[str, dict]]:
    """Yield ``(target_id, edge_data)`` for every outgoing edge of ``node_id``."""
    g = kg.g
    if node_id not in g:
        return
    for _src, tgt, data in g.out_edges(node_id, data=True):
        yield tgt, dict(data)


def _edge_type(edge_data: dict) -> Optional[str]:
    """Return the edge-type string for an edge-data dict, if any."""
    t = edge_data.get("type")
    if isinstance(t, EdgeType):
        return t.value
    if isinstance(t, str):
        return t
    return None


def _coerce_float(value: Any) -> Optional[float]:
    """Best-effort conversion of ``value`` to ``float`` (``None`` on failure)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _names_match(a: str, b: str) -> bool:
    """Return ``True`` if two property/assay names refer to the same thing."""
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    return fuzz.token_sort_ratio(na, nb) >= _NAME_MATCH_THRESHOLD


def _norm_unit(unit: str) -> str:
    """Normalize a unit for comparison (collapse spaces, unify micro variants)."""
    # µ (U+00B5) and μ (U+03BC) and ASCII "u" all denote micro (e.g. uM/µM/μM).
    return normalize_text(unit).replace(" ", "").replace("µ", "u").replace("μ", "u")


def _units_compatible(want: Optional[str], have: Optional[str]) -> bool:
    """Return ``True`` if a requested unit is compatible with a stored unit."""
    if not want:
        return True
    if not have:
        return False
    return _norm_unit(want) == _norm_unit(have)


def _compare(value: float, relation: str, threshold: float) -> bool:
    """Apply a comparison operator between ``value`` and ``threshold``."""
    rel = relation or ">"
    if rel == ">":
        return value > threshold
    if rel == ">=":
        return value >= threshold
    if rel == "<":
        return value < threshold
    if rel == "<=":
        return value <= threshold
    if rel == "=":
        return abs(value - threshold) <= 1e-9
    if rel == "~":
        return abs(value - threshold) <= max(1e-9, abs(threshold) * 0.05)
    return value > threshold


def _subject_measurements(
    kg: "KnowledgeGraph", subj_id: str
) -> list[tuple[str, Optional[float], Optional[str], list[Provenance]]]:
    """Collect measurements that belong to a *specific* subject node.

    The builder (:mod:`litgraph.graph.builder`) uses a single shared Property
    node per property name, so a subject's own value cannot be read from the
    Property node's other neighbours.  Instead, the value is reached:

    * via a ``HAS_VALUE`` / ``MEASURED_AS`` edge from the **subject** to a
      ``Measurement`` node (whose ``attributes['property']`` names the property);
    * or directly on the subject's ``HAS_PROPERTY`` / ``ASSAYED_BY`` edge
      ``attributes`` (an alternate, edge-attribute layout).

    Args:
        kg: The knowledge graph.
        subj_id: The id of the subject (Material/Compound) node.

    Returns:
        A list of ``(property_name, value, unit, provenance)`` tuples scoped to
        this subject.  ``property_name`` may be ``""`` when the layout does not
        record it on the measurement (callers then fall back to the edge's
        property node name).
    """
    out: list[tuple[str, Optional[float], Optional[str], list[Provenance]]] = []
    for tgt, edata in _iter_out_edges(kg, subj_id):
        etype = _edge_type(edata)
        tgt_data = _node_data(kg, tgt)
        is_measurement = _node_type(tgt_data) == NodeType.MEASUREMENT.value

        # (a) Subject -> Measurement node (builder's HAS_VALUE / MEASURED_AS).
        if is_measurement and etype in _VALUE_EDGES:
            m_attrs = _node_attrs(tgt_data)
            m_val = _coerce_float(m_attrs.get("value"))
            if m_val is None:
                m_val = _coerce_float(tgt_data.get("value"))
            m_unit = m_attrs.get("unit") or tgt_data.get("unit")
            prop_name = str(m_attrs.get("property") or "")
            prov = _node_provenance(kg, tgt) or _edge_provenance(edata)
            out.append((prop_name, m_val, m_unit, prov))
            continue

        # (b) Value carried on the subject's HAS_PROPERTY / ASSAYED_BY edge.
        if etype in _PROPERTY_EDGES:
            edge_attrs = edata.get("attributes")
            edge_attrs = edge_attrs if isinstance(edge_attrs, dict) else {}
            edge_val = _coerce_float(edge_attrs.get("value"))
            if edge_val is not None:
                prop_name = _node_name(tgt_data)
                prov = _edge_provenance(edata) or _node_provenance(kg, tgt)
                out.append((prop_name, edge_val, edge_attrs.get("unit"), prov))
    return out


def _subject_property_edges(
    kg: "KnowledgeGraph", subj_id: str
) -> list[tuple[str, str, dict]]:
    """Return (prop_id, prop_name, edge_data) for a subject's property edges.

    Args:
        kg: The knowledge graph.
        subj_id: The subject node id.

    Returns:
        One tuple per ``HAS_PROPERTY`` / ``ASSAYED_BY`` edge from the subject.
    """
    out: list[tuple[str, str, dict]] = []
    for tgt, edata in _iter_out_edges(kg, subj_id):
        if _edge_type(edata) not in _PROPERTY_EDGES:
            continue
        out.append((tgt, _node_name(_node_data(kg, tgt)), edata))
    return out


def _iter_subject_property_measurements(
    kg: "KnowledgeGraph", subject_types: tuple[str, ...]
) -> Iterable[tuple[str, str, str, Optional[float], Optional[str], list[Provenance]]]:
    """Yield (subj_id, subj_name, prop_name, value, unit, prov) rows.

    Each row is scoped to a single subject so that a shared Property node never
    leaks one material's value onto another.  The property name is taken from
    the measurement when available, otherwise matched to the subject's property
    edge by name.

    Args:
        kg: The knowledge graph.
        subject_types: Acceptable subject NodeType values (e.g. ``("Material",)``).

    Yields:
        Tuples describing each subject/property/measurement combination.
    """
    g = kg.g
    for node_id in list(g.nodes):
        data = _node_data(kg, node_id)
        if _node_type(data) not in subject_types:
            continue
        subj_name = _node_name(data)
        prop_edges = _subject_property_edges(kg, node_id)
        prop_names = [p_name for _pid, p_name, _ed in prop_edges]
        measurements = _subject_measurements(kg, node_id)

        if measurements:
            for prop_name, value, unit, prov in measurements:
                # Fall back to the lone property-edge name when the measurement
                # did not record which property it belongs to.
                if not prop_name and len(prop_names) == 1:
                    prop_name = prop_names[0]
                yield node_id, subj_name, prop_name, value, unit, prov
            continue

        # No measurements at all -> emit value-less rows so list_properties_of
        # and name-only queries still surface the property.
        for _pid, p_name, edata in prop_edges:
            yield node_id, subj_name, p_name, None, None, _edge_provenance(edata)


# --------------------------------------------------------------------------- #
# Public traversals.                                                          #
# --------------------------------------------------------------------------- #
def materials_with_property_above(
    kg: "KnowledgeGraph",
    property_name: str,
    threshold: float,
    unit: Optional[str] = None,
    max_results: int = 50,
    relation: str = ">",
) -> list[Answer]:
    """Find materials whose ``property_name`` exceeds ``threshold``.

    Args:
        kg: The knowledge graph to query.
        property_name: The property to filter on (fuzzy-matched).
        threshold: The numeric threshold.
        unit: Optional unit the stored value must match.
        max_results: Maximum number of answers to return.
        relation: Comparison operator (``">"`` by default; ``">="`` accepted).

    Returns:
        Answers sorted by value descending, one per matching material.
    """
    matches: list[tuple[float, Answer]] = []
    for (
        _subj_id,
        subj_name,
        prop_name,
        value,
        m_unit,
        prov,
    ) in _iter_subject_property_measurements(kg, (NodeType.MATERIAL.value,)):
        if value is None:
            continue
        if not _names_match(property_name, prop_name):
            continue
        if not _units_compatible(unit, m_unit):
            continue
        if not _compare(value, relation, threshold):
            continue
        unit_txt = f" {m_unit}" if m_unit else ""
        answer = Answer(
            text=f"{subj_name}: {prop_name} = {value}{unit_txt}",
            fields={
                "material": subj_name,
                "property": prop_name,
                "value": value,
                "unit": m_unit,
            },
            provenance=prov,
        )
        matches.append((value, answer))
    matches.sort(key=lambda t: t[0], reverse=True)
    return [a for _v, a in matches[:max_results]]


def materials_with_property_below(
    kg: "KnowledgeGraph",
    property_name: str,
    threshold: float,
    unit: Optional[str] = None,
    max_results: int = 50,
    relation: str = "<",
) -> list[Answer]:
    """Find materials whose ``property_name`` is below ``threshold``.

    Args:
        kg: The knowledge graph to query.
        property_name: The property to filter on (fuzzy-matched).
        threshold: The numeric threshold.
        unit: Optional unit the stored value must match.
        max_results: Maximum number of answers to return.
        relation: Comparison operator (``"<"`` by default; ``"<="`` accepted).

    Returns:
        Answers sorted by value ascending, one per matching material.
    """
    matches: list[tuple[float, Answer]] = []
    for (
        _subj_id,
        subj_name,
        prop_name,
        value,
        m_unit,
        prov,
    ) in _iter_subject_property_measurements(kg, (NodeType.MATERIAL.value,)):
        if value is None:
            continue
        if not _names_match(property_name, prop_name):
            continue
        if not _units_compatible(unit, m_unit):
            continue
        if not _compare(value, relation, threshold):
            continue
        unit_txt = f" {m_unit}" if m_unit else ""
        answer = Answer(
            text=f"{subj_name}: {prop_name} = {value}{unit_txt}",
            fields={
                "material": subj_name,
                "property": prop_name,
                "value": value,
                "unit": m_unit,
            },
            provenance=prov,
        )
        matches.append((value, answer))
    matches.sort(key=lambda t: t[0])
    return [a for _v, a in matches[:max_results]]


def compounds_with_assay_result(
    kg: "KnowledgeGraph",
    assay: str,
    relation: str,
    threshold: float,
    unit: Optional[str] = None,
    max_results: int = 50,
) -> list[Answer]:
    """Find compounds with an assay result satisfying ``relation`` ``threshold``.

    Args:
        kg: The knowledge graph to query.
        assay: The assay/property name to filter on (fuzzy-matched).
        relation: Comparison operator (``">"``, ``"<"``, ``">="``, ``"<="``,
            ``"="``, ``"~"``).
        threshold: The numeric threshold.
        unit: Optional unit the stored value must match.
        max_results: Maximum number of answers to return.

    Returns:
        Answers for matching compounds, sorted by value (ascending for ``<``
        relations, descending otherwise).
    """
    matches: list[tuple[float, Answer]] = []
    for (
        _subj_id,
        subj_name,
        prop_name,
        value,
        m_unit,
        prov,
    ) in _iter_subject_property_measurements(kg, (NodeType.COMPOUND.value,)):
        if value is None:
            continue
        if not _names_match(assay, prop_name):
            continue
        if not _units_compatible(unit, m_unit):
            continue
        if not _compare(value, relation, threshold):
            continue
        unit_txt = f" {m_unit}" if m_unit else ""
        answer = Answer(
            text=f"{subj_name}: {prop_name} {relation} {value}{unit_txt}",
            fields={
                "compound": subj_name,
                "assay": prop_name,
                "value": value,
                "unit": m_unit,
                "relation": relation,
            },
            provenance=prov,
        )
        matches.append((value, answer))
    ascending = relation in ("<", "<=")
    matches.sort(key=lambda t: t[0], reverse=not ascending)
    return [a for _v, a in matches[:max_results]]


def provenance_for(kg: "KnowledgeGraph", node_id: str) -> list[Provenance]:
    """Return the provenance records for a node.

    Accepts either a node id or a node *name*; if ``node_id`` is not a literal
    id, the first node whose name matches (case-insensitively) is used.

    Args:
        kg: The knowledge graph to query.
        node_id: A node id or display name.

    Returns:
        The provenance records attached to the resolved node (possibly empty).
    """
    if node_id in kg.g:
        return _node_provenance(kg, node_id)
    target = normalize_text(node_id)
    for nid in kg.g.nodes:
        data = _node_data(kg, nid)
        if normalize_text(_node_name(data)) == target:
            return _node_provenance(kg, nid)
    return []


def list_properties_of(kg: "KnowledgeGraph", entity_name: str) -> list[Answer]:
    """List all properties (with values) recorded for an entity.

    Args:
        kg: The knowledge graph to query.
        entity_name: The name (or id) of the Material/Compound entity.

    Returns:
        One :class:`Answer` per property/measurement found for the entity.
    """
    target = normalize_text(entity_name)
    subject_ids: list[str] = []
    if entity_name in kg.g:
        subject_ids.append(entity_name)
    else:
        for nid in kg.g.nodes:
            data = _node_data(kg, nid)
            ntype = _node_type(data)
            if ntype in (NodeType.MATERIAL.value, NodeType.COMPOUND.value):
                if normalize_text(_node_name(data)) == target:
                    subject_ids.append(nid)

    answers: list[Answer] = []
    for subj_id in subject_ids:
        subj_name = _node_name(_node_data(kg, subj_id))
        prop_edges = _subject_property_edges(kg, subj_id)
        prop_names = [p_name for _pid, p_name, _ed in prop_edges]
        measurements = _subject_measurements(kg, subj_id)
        # Track which property names already produced a measured answer so we do
        # not also emit a redundant value-less row for the same property.
        measured_props: set[str] = set()

        for prop_name, value, unit, prov in measurements:
            if not prop_name and len(prop_names) == 1:
                prop_name = prop_names[0]
            measured_props.add(normalize_text(prop_name))
            unit_txt = f" {unit}" if unit else ""
            val_txt = f" = {value}{unit_txt}" if value is not None else ""
            answers.append(
                Answer(
                    text=f"{subj_name}: {prop_name}{val_txt}",
                    fields={
                        "entity": subj_name,
                        "property": prop_name,
                        "value": value,
                        "unit": unit,
                    },
                    provenance=prov,
                )
            )

        # Properties that have no associated measurement -> value-less rows.
        for _pid, p_name, edata in prop_edges:
            if normalize_text(p_name) in measured_props:
                continue
            answers.append(
                Answer(
                    text=f"{subj_name}: {p_name}",
                    fields={"entity": subj_name, "property": p_name, "value": None, "unit": None},
                    provenance=_edge_provenance(edata),
                )
            )
    return answers
