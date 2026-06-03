# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""The query engine: translate a question, dispatch a traversal, format output.

:class:`QueryEngine` ties :class:`~litgraph.query.nl2cypher.NL2CypherTranslator`
to the canned traversals in :mod:`litgraph.query.traversals` and returns a
:class:`QueryResult` carrying the answer text, structured rows, aggregated
provenance, and the originating :class:`~litgraph.query.nl2cypher.GraphQuery`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from pydantic import BaseModel, ConfigDict, Field

from litgraph.config import LitGraphConfig, get_logger
from litgraph.graph.schema import Provenance
from litgraph.query import traversals
from litgraph.query.nl2cypher import GraphQuery, NL2CypherTranslator
from litgraph.query.traversals import Answer

if TYPE_CHECKING:  # pragma: no cover - typing only; avoids importing builder
    from litgraph.graph.builder import KnowledgeGraph

_LOG = get_logger(__name__)


class QueryResult(BaseModel):
    """The full result of answering a natural-language question.

    Attributes:
        question: The original natural-language question.
        answer: A human-readable summary answer.
        rows: Structured per-result rows (each traversal answer's ``fields``).
        provenance: De-duplicated provenance backing the answer.
        query: The :class:`GraphQuery` that was executed.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    question: str
    answer: str
    rows: list[dict] = Field(default_factory=list)
    provenance: list[Provenance] = Field(default_factory=list)
    query: GraphQuery


class QueryEngine:
    """Answer natural-language questions over a :class:`KnowledgeGraph`."""

    def __init__(self, kg: "KnowledgeGraph", config: LitGraphConfig) -> None:
        """Initialise the engine.

        Args:
            kg: The knowledge graph to query.
            config: The active LitGraph configuration.
        """
        self.kg = kg
        self.config = config
        self.translator = NL2CypherTranslator(config)
        self._dispatch: dict[str, Callable[..., list[Answer]]] = {
            "materials_with_property_above": self._run_materials_above,
            "materials_with_property_below": self._run_materials_below,
            "compounds_with_assay_result": self._run_compounds_assay,
            "list_properties_of": self._run_list_properties,
        }

    # ------------------------------------------------------------------ ask --
    def ask(self, question: str) -> QueryResult:
        """Translate ``question`` and answer it against the graph.

        Args:
            question: A natural-language question about the graph.

        Returns:
            A :class:`QueryResult` with answer text, rows, and provenance.
        """
        query = self.translator.translate(question)
        if query.kind == "canned" and query.canned == "provenance_for":
            return self._answer_provenance(question, query)
        if query.kind == "canned" and query.canned in self._dispatch:
            answers = self._dispatch[query.canned](query)
            return self._format(question, query, answers)
        # No executable canned traversal — return an explanatory result so the
        # caller still gets the (display) Cypher and a clear message.
        _LOG.info("Question not mapped to an executable traversal: %r", question)
        return QueryResult(
            question=question,
            answer=(
                "I could not map this question to a supported graph query. "
                f"Suggested Cypher: {query.cypher}"
                if query.cypher
                else "I could not map this question to a supported graph query."
            ),
            rows=[],
            provenance=[],
            query=query,
        )

    # -------------------------------------------------------------- runners --
    def _run_materials_above(self, query: GraphQuery) -> list[Answer]:
        """Execute the ``materials_with_property_above`` traversal."""
        p = query.params
        return traversals.materials_with_property_above(
            self.kg,
            property_name=str(p.get("property_name", "")),
            threshold=float(p.get("threshold", 0.0)),
            unit=p.get("unit"),
            max_results=self.config.query.max_results,
            relation=str(p.get("relation", ">")),
        )

    def _run_materials_below(self, query: GraphQuery) -> list[Answer]:
        """Execute the ``materials_with_property_below`` traversal."""
        p = query.params
        return traversals.materials_with_property_below(
            self.kg,
            property_name=str(p.get("property_name", "")),
            threshold=float(p.get("threshold", 0.0)),
            unit=p.get("unit"),
            max_results=self.config.query.max_results,
            relation=str(p.get("relation", "<")),
        )

    def _run_compounds_assay(self, query: GraphQuery) -> list[Answer]:
        """Execute the ``compounds_with_assay_result`` traversal."""
        p = query.params
        return traversals.compounds_with_assay_result(
            self.kg,
            assay=str(p.get("assay", "")),
            relation=str(p.get("relation", ">")),
            threshold=float(p.get("threshold", 0.0)),
            unit=p.get("unit"),
            max_results=self.config.query.max_results,
        )

    def _run_list_properties(self, query: GraphQuery) -> list[Answer]:
        """Execute the ``list_properties_of`` traversal."""
        p = query.params
        return traversals.list_properties_of(
            self.kg, entity_name=str(p.get("entity_name", ""))
        )

    # ----------------------------------------------------------- formatting --
    def _answer_provenance(self, question: str, query: GraphQuery) -> QueryResult:
        """Build a :class:`QueryResult` for a provenance query.

        Args:
            question: The original question.
            query: The translated provenance :class:`GraphQuery`.

        Returns:
            A :class:`QueryResult` listing the entity's provenance.
        """
        entity = str(query.params.get("entity_name", ""))
        prov = traversals.provenance_for(self.kg, entity)
        rows = [pr.model_dump() for pr in prov]
        if prov:
            answer = f"'{entity}' has {len(prov)} provenance record(s)."
        else:
            answer = f"No provenance found for '{entity}'."
        return QueryResult(
            question=question,
            answer=answer,
            rows=rows,
            provenance=prov,
            query=query,
        )

    def _format(
        self, question: str, query: GraphQuery, answers: list[Answer]
    ) -> QueryResult:
        """Aggregate traversal answers into a :class:`QueryResult`.

        Args:
            question: The original question.
            query: The executed :class:`GraphQuery`.
            answers: The traversal output.

        Returns:
            A populated :class:`QueryResult`.
        """
        rows = [a.fields for a in answers]
        provenance = self._dedup_provenance(
            pr for a in answers for pr in a.provenance
        )
        if answers:
            lines = [a.text for a in answers]
            answer_text = "; ".join(lines)
        else:
            answer_text = "No matching results found."
        return QueryResult(
            question=question,
            answer=answer_text,
            rows=rows,
            provenance=provenance,
            query=query,
        )

    @staticmethod
    def _dedup_provenance(items) -> list[Provenance]:
        """Stable de-duplication of provenance records.

        Args:
            items: An iterable of :class:`Provenance` records.

        Returns:
            The records in first-seen order with duplicates removed.
        """
        seen: set[tuple] = set()
        out: list[Provenance] = []
        for pr in items:
            key = (
                pr.doc_id,
                pr.source_type,
                pr.page,
                pr.element_id,
                pr.snippet,
                pr.extractor,
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(pr)
        return out
