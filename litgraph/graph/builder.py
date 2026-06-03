# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""NetworkX-backed knowledge graph and the builder that populates it.

:class:`KnowledgeGraph` wraps a :class:`networkx.MultiDiGraph`. Node and edge
``attributes``/``provenance`` are kept as Python objects in memory and are
serialized to JSON strings on :meth:`KnowledgeGraph.to_graphml` for GraphML
scalar compatibility (and restored by :meth:`KnowledgeGraph.from_graphml`).

:class:`GraphBuilder` turns a stream of :class:`~litgraph.graph.schema.Triple`
facts into nodes and typed edges. Every fact is attributed to a per-``doc_id``
:data:`~litgraph.graph.schema.NodeType.DOCUMENT` node via a
:data:`~litgraph.graph.schema.EdgeType.REPORTED_IN` edge, and quantitative facts
additionally spawn a :data:`~litgraph.graph.schema.NodeType.MEASUREMENT` node.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

import networkx as nx

from litgraph.config import LitGraphConfig, get_logger
from litgraph.graph.resolve import EntityResolver
from litgraph.graph.schema import (
    Edge,
    EdgeType,
    GraphStats,
    Node,
    NodeType,
    Provenance,
    Triple,
    normalize_text,
)

logger = get_logger(__name__)


def _stable_id(prefix: str, *parts: str) -> str:
    """Build a deterministic short id from ``parts``.

    Args:
        prefix: Human-readable id prefix (e.g. ``"node"`` or ``"meas"``).
        *parts: Strings combined to derive the hash.

    Returns:
        A string of the form ``"{prefix}_{hexdigest[:12]}"`` that is stable
        across runs for identical inputs.
    """
    digest = hashlib.sha1("".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:12]}"


class KnowledgeGraph:
    """A typed, provenance-carrying knowledge graph over a NetworkX backend.

    Attributes:
        g: The underlying :class:`networkx.MultiDiGraph`. Node data dicts carry
            ``type`` (the :class:`NodeType` value string), ``name``, ``aliases``,
            ``attributes`` (dict) and ``provenance`` (list of
            :class:`Provenance`). Edge data dicts carry ``type`` (the
            :class:`EdgeType` value string), ``attributes`` and ``provenance``.
    """

    def __init__(self, graph: Optional["nx.MultiDiGraph"] = None) -> None:
        """Initialize the graph.

        Args:
            graph: An existing multigraph to wrap; a fresh one is created when
                omitted.
        """
        self.g: nx.MultiDiGraph = graph if graph is not None else nx.MultiDiGraph()

    # ------------------------------------------------------------------ mutate
    def add_node(self, node: Node) -> None:
        """Add or merge a :class:`Node` into the graph.

        If a node with the same id already exists, aliases, attributes and
        provenance are merged rather than overwritten.

        Args:
            node: The node to insert or merge.
        """
        if self.g.has_node(node.id):
            data = self.g.nodes[node.id]
            existing_aliases: list[str] = list(data.get("aliases", []))
            for alias in [node.name, *node.aliases]:
                if alias and alias not in existing_aliases and alias != data.get("name"):
                    existing_aliases.append(alias)
            data["aliases"] = existing_aliases
            merged_attrs = dict(data.get("attributes", {}))
            merged_attrs.update(node.attributes)
            data["attributes"] = merged_attrs
            data.setdefault("provenance", [])
            data["provenance"].extend(node.provenance)
        else:
            self.g.add_node(
                node.id,
                type=node.type.value,
                name=node.name,
                aliases=list(node.aliases),
                attributes=dict(node.attributes),
                provenance=list(node.provenance),
            )

    def add_edge(self, edge: Edge) -> None:
        """Add an :class:`Edge` to the graph (keyed by its id).

        Args:
            edge: The edge to insert.
        """
        self.g.add_edge(
            edge.source_id,
            edge.target_id,
            key=edge.id,
            id=edge.id,
            type=edge.type.value,
            attributes=dict(edge.attributes),
            provenance=list(edge.provenance),
        )

    # ----------------------------------------------------------------- queries
    def get_node(self, node_id: str) -> Optional[dict]:
        """Return the data dict for ``node_id`` (with its ``id``), or ``None``.

        Args:
            node_id: Node identifier.

        Returns:
            A dict copy of the node's stored data plus an ``id`` key, or
            ``None`` if the node is absent.
        """
        if not self.g.has_node(node_id):
            return None
        data = dict(self.g.nodes[node_id])
        data["id"] = node_id
        return data

    def neighbors(self, node_id: str) -> list[str]:
        """Return successor and predecessor node ids of ``node_id``.

        Args:
            node_id: Node identifier.

        Returns:
            A sorted, de-duplicated list of adjacent node ids (both directions);
            empty if the node is absent.
        """
        if not self.g.has_node(node_id):
            return []
        adj = set(self.g.successors(node_id)) | set(self.g.predecessors(node_id))
        return sorted(adj)

    def nodes_by_type(self, t: NodeType) -> list[dict]:
        """Return all nodes of type ``t`` as data dicts (each including ``id``).

        Args:
            t: The node type to filter on.

        Returns:
            A list of node data dicts sorted by id.
        """
        out: list[dict] = []
        for node_id, data in self.g.nodes(data=True):
            if data.get("type") == t.value:
                row = dict(data)
                row["id"] = node_id
                out.append(row)
        out.sort(key=lambda d: d["id"])
        return out

    def provenance_for(self, node_id: str) -> list[Provenance]:
        """Return the provenance records attached to ``node_id``.

        Args:
            node_id: Node identifier.

        Returns:
            A list of :class:`Provenance` (empty if the node is absent). Records
            stored as dicts (e.g. after a GraphML round-trip) are coerced back to
            :class:`Provenance`.
        """
        if not self.g.has_node(node_id):
            return []
        out: list[Provenance] = []
        for p in self.g.nodes[node_id].get("provenance", []):
            out.append(p if isinstance(p, Provenance) else Provenance.model_validate(p))
        return out

    def stats(self) -> GraphStats:
        """Compute aggregate counts over the graph.

        Returns:
            A :class:`GraphStats` with total node/edge counts, the number of
            ``Document`` nodes, and per-type breakdowns.
        """
        nodes_by_type: dict[str, int] = {}
        n_documents = 0
        for _, data in self.g.nodes(data=True):
            t = data.get("type", "")
            nodes_by_type[t] = nodes_by_type.get(t, 0) + 1
            if t == NodeType.DOCUMENT.value:
                n_documents += 1
        edges_by_type: dict[str, int] = {}
        for _, _, data in self.g.edges(data=True):
            t = data.get("type", "")
            edges_by_type[t] = edges_by_type.get(t, 0) + 1
        return GraphStats(
            n_nodes=self.g.number_of_nodes(),
            n_edges=self.g.number_of_edges(),
            n_documents=n_documents,
            nodes_by_type=nodes_by_type,
            edges_by_type=edges_by_type,
        )

    # ------------------------------------------------------------ (de)serialize
    @staticmethod
    def _provenance_to_jsonable(provs: list) -> list[dict]:
        """Convert a provenance list to JSON-serializable dicts."""
        out: list[dict] = []
        for p in provs:
            if isinstance(p, Provenance):
                out.append(p.model_dump(mode="json"))
            elif isinstance(p, dict):
                out.append(p)
            else:  # pragma: no cover - defensive
                out.append(Provenance.model_validate(p).model_dump(mode="json"))
        return out

    def to_graphml(self, path: str) -> None:
        """Serialize the graph to a GraphML file at ``path``.

        GraphML attribute values must be scalars, so ``aliases``, ``attributes``
        and ``provenance`` are encoded as JSON strings. :meth:`from_graphml`
        reverses this exactly.

        Args:
            path: Filesystem path to write the GraphML document to.
        """
        out = nx.MultiDiGraph()
        for node_id, data in self.g.nodes(data=True):
            out.add_node(
                node_id,
                type=str(data.get("type", "")),
                name=str(data.get("name", "")),
                aliases=json.dumps(list(data.get("aliases", [])), ensure_ascii=True),
                attributes=json.dumps(dict(data.get("attributes", {})), ensure_ascii=True),
                provenance=json.dumps(
                    self._provenance_to_jsonable(data.get("provenance", [])),
                    ensure_ascii=True,
                ),
            )
        for src, dst, key, data in self.g.edges(keys=True, data=True):
            out.add_edge(
                src,
                dst,
                key=str(key),
                id=str(data.get("id", key)),
                type=str(data.get("type", "")),
                attributes=json.dumps(dict(data.get("attributes", {})), ensure_ascii=True),
                provenance=json.dumps(
                    self._provenance_to_jsonable(data.get("provenance", [])),
                    ensure_ascii=True,
                ),
            )
        nx.write_graphml(out, path)

    @classmethod
    def from_graphml(cls, path: str) -> "KnowledgeGraph":
        """Load a graph previously written by :meth:`to_graphml`.

        Args:
            path: Filesystem path to a GraphML document.

        Returns:
            A :class:`KnowledgeGraph` with JSON-encoded attributes/provenance
            decoded back into Python objects.
        """
        raw = nx.read_graphml(path, force_multigraph=True)
        kg = cls(nx.MultiDiGraph())
        for node_id, data in raw.nodes(data=True):
            kg.g.add_node(
                node_id,
                type=data.get("type", ""),
                name=data.get("name", ""),
                aliases=cls._loads(data.get("aliases"), default=[]),
                attributes=cls._loads(data.get("attributes"), default={}),
                provenance=[
                    Provenance.model_validate(p)
                    for p in cls._loads(data.get("provenance"), default=[])
                ],
            )
        for src, dst, key, data in raw.edges(keys=True, data=True):
            kg.g.add_edge(
                src,
                dst,
                key=str(key),
                id=data.get("id", str(key)),
                type=data.get("type", ""),
                attributes=cls._loads(data.get("attributes"), default={}),
                provenance=[
                    Provenance.model_validate(p)
                    for p in cls._loads(data.get("provenance"), default=[])
                ],
            )
        return kg

    @staticmethod
    def _loads(value, default):
        """JSON-decode ``value`` (a string), returning ``default`` if empty.

        Args:
            value: The stored value (typically a JSON string).
            default: Fallback returned for ``None``/empty input.

        Returns:
            The decoded Python object, or a copy-safe ``default``.
        """
        if value is None or value == "":
            return default
        if isinstance(value, (list, dict)):
            return value
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return default


class GraphBuilder:
    """Accumulate triples and build a resolved :class:`KnowledgeGraph`.

    Triples are staged as in-memory :class:`Node`/:class:`Edge` objects; calling
    :meth:`build` runs the :class:`EntityResolver`, remaps every edge endpoint to
    its canonical node, and returns the populated graph.
    """

    def __init__(self, config: LitGraphConfig) -> None:
        """Initialize the builder.

        Args:
            config: Global configuration (drives the entity resolver).
        """
        self.config = config
        self.resolver = EntityResolver(config)
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        self._edge_keys: set[str] = set()

    # --------------------------------------------------------------- internals
    def _upsert_node(self, node: Node) -> str:
        """Insert ``node`` or merge it into an existing staged node.

        Args:
            node: The node to stage.

        Returns:
            The id of the staged node.
        """
        existing = self._nodes.get(node.id)
        if existing is None:
            self._nodes[node.id] = node
            return node.id
        # Merge aliases / attributes / provenance into the existing entry.
        for alias in [node.name, *node.aliases]:
            norm = normalize_text(alias)
            if (
                norm
                and norm != normalize_text(existing.name)
                and norm not in {normalize_text(a) for a in existing.aliases}
            ):
                existing.aliases.append(alias)
        for k, v in node.attributes.items():
            existing.attributes.setdefault(k, v)
        existing.provenance.extend(node.provenance)
        return existing.id

    def _node_id(self, node_type: NodeType, name: str, structural: Optional[dict] = None) -> str:
        """Compute the staging id for an entity node.

        Args:
            node_type: The entity's node type.
            name: The entity surface name.
            structural: Optional attribute dict; when it carries an
                ``inchikey``/``smiles`` for a compound, that key drives the id so
                synonymous spellings collapse pre-resolution.

        Returns:
            A deterministic node id.
        """
        if node_type == NodeType.COMPOUND and structural:
            ik = structural.get("inchikey")
            if ik:
                return _stable_id("node", "compound", "inchikey", str(ik))
            smi = structural.get("smiles")
            if smi:
                return _stable_id("node", "compound", "smiles", str(smi))
        return _stable_id("node", node_type.value, normalize_text(name))

    def _add_typed_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType,
        provenance: Provenance,
        attributes: Optional[dict] = None,
    ) -> None:
        """Stage a typed edge, de-duplicating identical (src,dst,type) edges.

        Args:
            source_id: Source node id.
            target_id: Target node id.
            edge_type: The edge type.
            provenance: Provenance for the edge.
            attributes: Optional edge attributes.
        """
        edge_id = _stable_id("edge", source_id, edge_type.value, target_id)
        if edge_id in self._edge_keys:
            # Same logical edge already present; just append provenance.
            for e in self._edges:
                if e.id == edge_id:
                    e.provenance.append(provenance)
                    if attributes:
                        e.attributes.update(attributes)
                    break
            return
        self._edge_keys.add(edge_id)
        self._edges.append(
            Edge(
                id=edge_id,
                source_id=source_id,
                target_id=target_id,
                type=edge_type,
                attributes=dict(attributes or {}),
                provenance=[provenance],
            )
        )

    @staticmethod
    def _predicate_to_edge_type(predicate: str, object_type: NodeType) -> EdgeType:
        """Map a triple predicate + object type to an :class:`EdgeType`.

        Args:
            predicate: The (free-text) triple predicate.
            object_type: The type of the triple's object node.

        Returns:
            The most specific applicable edge type.
        """
        pred = normalize_text(predicate)
        # The object's node type is the authoritative signal; fall back to the
        # free-text predicate only when the object type is non-specific.
        if object_type == NodeType.METHOD:
            return EdgeType.USES_METHOD
        if object_type == NodeType.ASSAY:
            return EdgeType.ASSAYED_BY
        if object_type == NodeType.PROPERTY:
            return EdgeType.HAS_PROPERTY
        if "propert" in pred:
            return EdgeType.HAS_PROPERTY
        if "method" in pred or "using" in pred:
            return EdgeType.USES_METHOD
        if "assay" in pred:
            return EdgeType.ASSAYED_BY
        if "mention" in pred:
            return EdgeType.MENTIONS
        return EdgeType.RELATED_TO

    # ------------------------------------------------------------------ public
    def add_triples(self, doc_id: str, triples: list[Triple]) -> None:
        """Add a document's triples to the builder.

        For each triple this stages: a :data:`NodeType.DOCUMENT` node for
        ``doc_id``; the subject and object entity nodes; a typed edge between
        them; and a :data:`EdgeType.REPORTED_IN` edge from the subject to the
        document. Quantitative triples (those carrying a ``value`` or ``unit``)
        also create a :data:`NodeType.MEASUREMENT` node linked from the object
        via :data:`EdgeType.MEASURED_AS` (or from the subject via
        :data:`EdgeType.HAS_VALUE` when there is no distinct object) and a
        ``REPORTED_IN`` edge to the document.

        Args:
            doc_id: Identifier of the source document.
            triples: The facts extracted from that document.
        """
        doc_node_id = _stable_id("node", NodeType.DOCUMENT.value, normalize_text(doc_id))
        self._upsert_node(
            Node(
                id=doc_node_id,
                type=NodeType.DOCUMENT,
                name=doc_id,
                attributes={"doc_id": doc_id},
            )
        )

        for index, triple in enumerate(triples):
            prov = triple.provenance
            # --- subject node ---
            subj_attrs: dict = {}
            subj_id = self._node_id(triple.subject_type, triple.subject, subj_attrs)
            self._upsert_node(
                Node(
                    id=subj_id,
                    type=triple.subject_type,
                    name=triple.subject,
                    attributes=subj_attrs,
                    provenance=[prov],
                )
            )
            # --- object node ---
            # Property/Assay/Method object nodes are shared by normalized name
            # (so "PCE" is one node across the corpus). A subject's own numeric
            # value is NOT read from this shared node's neighbours; instead it
            # lives on the dedicated per-subject Measurement node below, reached
            # via a HAS_VALUE edge from the subject and tagged with the property
            # name in its attributes. This matches the query traversal contract.
            obj_id = self._node_id(triple.object_type, triple.object, {})
            self._upsert_node(
                Node(
                    id=obj_id,
                    type=triple.object_type,
                    name=triple.object,
                    provenance=[prov],
                )
            )
            # --- subject -> object typed edge ---
            edge_type = self._predicate_to_edge_type(triple.predicate, triple.object_type)
            self._add_typed_edge(
                subj_id,
                obj_id,
                edge_type,
                prov,
                attributes={"predicate": triple.predicate, "confidence": triple.confidence},
            )
            # --- subject -> document provenance edge ---
            self._add_typed_edge(subj_id, doc_node_id, EdgeType.REPORTED_IN, prov)

            # --- measurement node for quantitative facts ---
            if triple.value is not None or triple.unit is not None:
                meas_id = _stable_id(
                    "meas",
                    doc_id,
                    str(index),
                    normalize_text(triple.subject),
                    normalize_text(triple.object),
                    "" if triple.value is None else repr(triple.value),
                    triple.unit or "",
                    triple.relation or "",
                )
                meas_name_parts = []
                if triple.relation:
                    meas_name_parts.append(triple.relation)
                if triple.value is not None:
                    meas_name_parts.append(_fmt_value(triple.value))
                if triple.unit:
                    meas_name_parts.append(triple.unit)
                meas_name = " ".join(meas_name_parts) or (triple.value_text or "measurement")
                self._upsert_node(
                    Node(
                        id=meas_id,
                        type=NodeType.MEASUREMENT,
                        name=meas_name,
                        attributes={
                            "value": triple.value,
                            "unit": triple.unit,
                            "relation": triple.relation,
                            "value_text": triple.value_text,
                            "property": triple.object,
                        },
                        provenance=[prov],
                    )
                )
                # Object (the property/assay) is measured as this value.
                self._add_typed_edge(obj_id, meas_id, EdgeType.MEASURED_AS, prov)
                # Subject also carries the value directly.
                self._add_typed_edge(subj_id, meas_id, EdgeType.HAS_VALUE, prov)
                # Measurement is reported in the document.
                self._add_typed_edge(meas_id, doc_node_id, EdgeType.REPORTED_IN, prov)

    def build(self) -> KnowledgeGraph:
        """Resolve staged entities and materialize the knowledge graph.

        Runs the :class:`EntityResolver` over the staged entity nodes (materials,
        compounds, properties, methods, assays), remaps edge endpoints to
        canonical ids, and inserts everything into a fresh
        :class:`KnowledgeGraph`. Two node kinds bypass the synonym resolver:

        * ``Document`` nodes — one per ``doc_id`` by construction.
        * ``Measurement`` nodes — quantitative facts that must never be
          name-merged (e.g. a fuzzy match between ``"22.1 %"`` and ``"22.5 %"``
          would wrongly fuse two different values and cross-link subjects). They
          are already de-duplicated exactly by value/unit/relation in their id.

        Returns:
            The populated, resolved :class:`KnowledgeGraph`.
        """
        pinned_types = {NodeType.DOCUMENT, NodeType.MEASUREMENT}
        pinned_nodes = [n for n in self._nodes.values() if n.type in pinned_types]
        entity_nodes = [n for n in self._nodes.values() if n.type not in pinned_types]

        result = self.resolver.resolve(entity_nodes)
        id_map: dict[str, str] = dict(result.id_map)
        # Pinned nodes map to themselves.
        for pn in pinned_nodes:
            id_map[pn.id] = pn.id

        kg = KnowledgeGraph()
        for node in result.merged_nodes:
            kg.add_node(node)
        for pn in pinned_nodes:
            kg.add_node(pn)

        # Remap and de-duplicate edges by (canonical src, type, canonical dst).
        seen_edges: dict[str, Edge] = {}
        for edge in self._edges:
            src = id_map.get(edge.source_id, edge.source_id)
            dst = id_map.get(edge.target_id, edge.target_id)
            if not kg.g.has_node(src) or not kg.g.has_node(dst):
                # An endpoint was dropped (should not happen); skip defensively.
                continue
            new_id = _stable_id("edge", src, edge.type.value, dst)
            if new_id in seen_edges:
                existing = seen_edges[new_id]
                existing.provenance.extend(edge.provenance)
                existing.attributes.update(edge.attributes)
                continue
            remapped = Edge(
                id=new_id,
                source_id=src,
                target_id=dst,
                type=edge.type,
                attributes=dict(edge.attributes),
                provenance=list(edge.provenance),
            )
            seen_edges[new_id] = remapped

        for edge in seen_edges.values():
            kg.add_edge(edge)

        logger.info(
            "Built knowledge graph: %d nodes, %d edges",
            kg.g.number_of_nodes(),
            kg.g.number_of_edges(),
        )
        return kg


def _fmt_value(value: float) -> str:
    """Format a numeric measurement value compactly and deterministically.

    Args:
        value: The numeric value.

    Returns:
        An integer-looking string for whole numbers, else a trimmed float.
    """
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))
