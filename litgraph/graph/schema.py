# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Typed knowledge-graph schema.

Defines the node/edge taxonomy, provenance, and the :class:`Triple` — the
common currency emitted by every extractor in :mod:`litgraph.extract` and
consumed by :mod:`litgraph.graph.builder`.  Pydantic-only; no graph backend
here (see :mod:`litgraph.graph.builder`).
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

from litgraph.ingest.types import BBox


class NodeType(str, Enum):
    DOCUMENT = "Document"
    COMPOUND = "Compound"
    MATERIAL = "Material"
    PROPERTY = "Property"
    METHOD = "Method"
    MEASUREMENT = "Measurement"
    ASSAY = "Assay"


class EdgeType(str, Enum):
    MENTIONS = "MENTIONS"
    HAS_PROPERTY = "HAS_PROPERTY"
    HAS_VALUE = "HAS_VALUE"
    MEASURED_AS = "MEASURED_AS"
    USES_METHOD = "USES_METHOD"
    REPORTED_IN = "REPORTED_IN"
    ASSAYED_BY = "ASSAYED_BY"
    RELATED_TO = "RELATED_TO"


SourceType = Literal["text", "figure", "table", "caption", "vlm", "llm", "fusion"]


def normalize_text(s: str) -> str:
    """Lowercase + collapse whitespace; the shared normalizer for keys/matching."""
    return " ".join((s or "").lower().split())


class Provenance(BaseModel):
    """Where a fact came from — always attached so answers are auditable."""

    doc_id: str
    source_type: SourceType = "text"
    page: Optional[int] = None
    element_id: Optional[str] = None  # id of the TextBlock/Figure/Table/Caption
    bbox: Optional[BBox] = None
    snippet: Optional[str] = None
    extractor: Optional[str] = None  # e.g. "mock-vlm", "chemdataextractor", "regex"
    confidence: float = 1.0


class Node(BaseModel):
    id: str
    type: NodeType
    name: str
    aliases: list[str] = Field(default_factory=list)
    attributes: dict = Field(default_factory=dict)
    provenance: list[Provenance] = Field(default_factory=list)

    def canonical_key(self) -> str:
        """Stable dedup key.

        Compounds prefer InChIKey, then SMILES (so synonyms collapse); every
        other type uses a ``type:normalized-name`` key.
        """
        if self.type == NodeType.COMPOUND:
            ik = self.attributes.get("inchikey")
            if ik:
                return f"compound:inchikey:{ik}"
            smi = self.attributes.get("smiles")
            if smi:
                return f"compound:smiles:{smi}"
        return f"{self.type.value.lower()}:{normalize_text(self.name)}"


class Edge(BaseModel):
    id: str
    source_id: str
    target_id: str
    type: EdgeType
    attributes: dict = Field(default_factory=dict)
    provenance: list[Provenance] = Field(default_factory=list)


class Triple(BaseModel):
    """A subject-predicate-object fact, optionally quantitative.

    Example: ``("perovskite X", MATERIAL, "power conversion efficiency",
    "PCE", PROPERTY, value=22.1, unit="%", relation="=")``.
    """

    subject: str
    subject_type: NodeType
    predicate: str
    object: str
    object_type: NodeType
    value: Optional[float] = None
    value_text: Optional[str] = None
    unit: Optional[str] = None
    relation: Optional[str] = None  # one of ">", "<", "=", "~", ">=", "<="
    confidence: float = 1.0
    provenance: Provenance

    def canonical_signature(self) -> tuple:
        """Normalized identity used for dedup (fusion) and eval matching."""
        return (
            normalize_text(self.subject),
            self.subject_type.value,
            normalize_text(self.predicate),
            normalize_text(self.object),
            self.object_type.value,
            self.unit.lower() if self.unit else None,
            self.relation,
        )


class GraphStats(BaseModel):
    n_nodes: int = 0
    n_edges: int = 0
    n_documents: int = 0
    nodes_by_type: dict = Field(default_factory=dict)
    edges_by_type: dict = Field(default_factory=dict)
