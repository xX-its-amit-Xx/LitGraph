# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Entity resolution: collapse synonymous nodes into canonical entities.

The :class:`EntityResolver` groups nodes by their stable
:meth:`~litgraph.graph.schema.Node.canonical_key` (so e.g. compounds with the
same InChIKey merge regardless of how they were spelled) and then, within each
:class:`~litgraph.graph.schema.NodeType`, performs a fuzzy synonym merge using
``rapidfuzz.fuzz.token_sort_ratio``.  Two names whose ratio meets
``config.graph.fuzzy_threshold`` are treated as the same entity (e.g.
``"MAPbI3"`` and ``"MAPbI 3"``).

This module imports only core dependencies and is safe to import anywhere.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from litgraph.config import LitGraphConfig, get_logger
from litgraph.graph.schema import Node, NodeType, Provenance, normalize_text

logger = get_logger(__name__)


class ResolutionResult(BaseModel):
    """Outcome of resolving a list of nodes into canonical entities.

    Attributes:
        merged_nodes: The deduplicated, canonical nodes (one per resolved
            entity), each carrying the union of aliases and provenance from the
            nodes that were merged into it.
        id_map: Mapping from every *original* node id to the id of the canonical
            node it was merged into.  Original ids that were already canonical
            map to themselves.
    """

    merged_nodes: list[Node] = Field(default_factory=list)
    id_map: dict[str, str] = Field(default_factory=dict)


class EntityResolver:
    """Merge synonymous nodes into canonical entities.

    Resolution is deterministic: nodes are first bucketed by
    :meth:`Node.canonical_key`, then buckets that share a node type are further
    collapsed when their names are fuzzily equivalent.  The representative id and
    name for a cluster are chosen by a stable ordering so repeated runs over the
    same input yield identical output.
    """

    def __init__(self, config: LitGraphConfig) -> None:
        """Initialize the resolver.

        Args:
            config: Global configuration; ``config.graph.fuzzy_threshold`` (a
                rapidfuzz score in ``[0, 100]``) controls the synonym merge.
        """
        self.config = config
        self.fuzzy_threshold: int = int(config.graph.fuzzy_threshold)

    def resolve(self, nodes: list[Node]) -> ResolutionResult:
        """Resolve ``nodes`` into canonical entities.

        Args:
            nodes: Candidate nodes, possibly containing duplicates/synonyms.

        Returns:
            A :class:`ResolutionResult` whose ``merged_nodes`` are the canonical
            entities and whose ``id_map`` maps each original node id onto the id
            of the canonical node it folded into.
        """
        id_map: dict[str, str] = {}
        if not nodes:
            return ResolutionResult(merged_nodes=[], id_map=id_map)

        # Stage 1: exact bucketing by canonical key. This already collapses
        # compounds sharing an InChIKey/SMILES and identically-normalized names.
        key_to_members: dict[str, list[Node]] = {}
        key_order: list[str] = []
        for node in nodes:
            key = node.canonical_key()
            if key not in key_to_members:
                key_to_members[key] = []
                key_order.append(key)
            key_to_members[key].append(node)

        # Each exact bucket becomes a provisional cluster. We track them per type
        # so the fuzzy pass only compares like-with-like.
        clusters_by_type: dict[NodeType, list[list[Node]]] = {}
        for key in key_order:
            members = key_to_members[key]
            node_type = members[0].type
            clusters_by_type.setdefault(node_type, []).append(members)

        merged_nodes: list[Node] = []
        for node_type in clusters_by_type:
            clusters = clusters_by_type[node_type]
            # Stage 2: fuzzy synonym merge within this type. Compounds that were
            # bucketed by a structural key (InChIKey/SMILES) are left as-is —
            # merging those by name would risk uniting genuinely distinct
            # molecules. Everything else is name-merged.
            fused = self._fuzzy_merge_clusters(node_type, clusters)
            for cluster in fused:
                canonical = self._build_canonical(cluster)
                merged_nodes.append(canonical)
                for member in cluster:
                    id_map[member.id] = canonical.id

        # Stable output ordering: by type value then canonical name.
        merged_nodes.sort(key=lambda n: (n.type.value, normalize_text(n.name), n.id))
        return ResolutionResult(merged_nodes=merged_nodes, id_map=id_map)

    def _fuzzy_merge_clusters(
        self, node_type: NodeType, clusters: list[list[Node]]
    ) -> list[list[Node]]:
        """Greedily merge name-equivalent clusters within a single type.

        Args:
            node_type: The node type shared by every cluster.
            clusters: Provisional clusters (each a list of nodes that already
                share an exact canonical key).

        Returns:
            A list of fused clusters; each fused cluster is the concatenation of
            one or more input clusters whose representative names are fuzzy
            matches.
        """
        from rapidfuzz import fuzz

        # Compounds resolved via a structural key carry one in their attributes;
        # do not let fuzzy name matching override structural identity.
        def has_structural_key(cluster: list[Node]) -> bool:
            attrs = cluster[0].attributes
            return node_type == NodeType.COMPOUND and bool(
                attrs.get("inchikey") or attrs.get("smiles")
            )

        # Deterministic processing order.
        ordered = sorted(clusters, key=lambda c: (normalize_text(c[0].name), c[0].id))
        fused: list[list[Node]] = []
        fused_names: list[str] = []
        fused_structural: list[bool] = []

        for cluster in ordered:
            cname = normalize_text(cluster[0].name)
            structural = has_structural_key(cluster)
            placed = False
            if not structural:
                for idx, existing_name in enumerate(fused_names):
                    if fused_structural[idx]:
                        continue
                    score = fuzz.token_sort_ratio(cname, existing_name)
                    if score >= self.fuzzy_threshold:
                        fused[idx].extend(cluster)
                        placed = True
                        break
            if not placed:
                fused.append(list(cluster))
                fused_names.append(cname)
                fused_structural.append(structural)
        return fused

    def _build_canonical(self, cluster: list[Node]) -> Node:
        """Construct the canonical node for a resolved cluster.

        The representative id/name come from the member with the longest name
        (ties broken by id), which favors the most descriptive spelling.  All
        aliases, attributes, and provenance from the cluster are merged.

        Args:
            cluster: One or more nodes representing the same entity.

        Returns:
            The single canonical :class:`Node` for the cluster.
        """
        # Representative: longest name first (most descriptive), id as tiebreak.
        representative = max(cluster, key=lambda n: (len(n.name), n.id))

        aliases: list[str] = []
        seen_aliases: set[str] = set()

        def add_alias(name: str) -> None:
            norm = normalize_text(name)
            if not norm or norm == normalize_text(representative.name):
                return
            if norm in seen_aliases:
                return
            seen_aliases.add(norm)
            aliases.append(name)

        merged_attributes: dict = {}
        merged_provenance: list[Provenance] = []
        prov_seen: set[tuple] = set()

        for member in cluster:
            add_alias(member.name)
            for alias in member.aliases:
                add_alias(alias)
            # Merge attributes; the representative's values take precedence, but
            # we backfill anything it is missing for richer canonical nodes.
            for attr_key, attr_val in member.attributes.items():
                if attr_key not in merged_attributes or merged_attributes[attr_key] in (
                    None,
                    "",
                ):
                    merged_attributes[attr_key] = attr_val
            for prov in member.provenance:
                prov_key = (
                    prov.doc_id,
                    prov.source_type,
                    prov.page,
                    prov.element_id,
                    prov.snippet,
                    prov.extractor,
                    prov.confidence,
                    (prov.bbox.x0, prov.bbox.y0, prov.bbox.x1, prov.bbox.y1, prov.bbox.page)
                    if prov.bbox
                    else None,
                )
                if prov_key in prov_seen:
                    continue
                prov_seen.add(prov_key)
                merged_provenance.append(prov)

        # Representative attributes win on conflict.
        merged_attributes.update(dict(representative.attributes))

        return Node(
            id=representative.id,
            type=representative.type,
            name=representative.name,
            aliases=aliases,
            attributes=merged_attributes,
            provenance=merged_provenance,
        )
