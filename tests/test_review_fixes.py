# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the adversarial-review findings.

Each test pins a specific correctness bug that was found and fixed, so it cannot
silently reappear.  All run on core dependencies with the deterministic mock
backends (no PDF/model/network).
"""
from __future__ import annotations

from litgraph.config import LitGraphConfig
from litgraph.extract.chem import extract_chem_entities, parse_measurement
from litgraph.extract.fusion import fuse
from litgraph.extract.ner import SciNER
from litgraph.extract.relations import extract_relations
from litgraph.extract.vlm import MockVLMBackend
from litgraph.graph.schema import NodeType, Provenance, Triple
from litgraph.ingest.types import BBox, Table, TextBlock
from litgraph.query.nl2cypher import NL2CypherTranslator


def _cfg() -> LitGraphConfig:
    return LitGraphConfig.default()


def _block(text: str, block_id: str = "d-p1-b0") -> TextBlock:
    return TextBlock(id=block_id, page=1, bbox=BBox(x0=0, y0=0, x1=1, y1=1, page=1), text=text)


def _triple(value: float) -> Triple:
    return Triple(
        subject="MAPbI3",
        subject_type=NodeType.MATERIAL,
        predicate="has_property",
        object="power conversion efficiency",
        object_type=NodeType.PROPERTY,
        value=value,
        unit="%",
        relation="=",
        provenance=Provenance(doc_id="d", source_type="text"),
    )


# --- chem.parse_measurement --------------------------------------------------
def test_nm_is_length_nM_is_molar() -> None:
    """'nm' (nanometre) and 'nM' (nanomolar) must not be conflated (case-sensitive)."""
    assert parse_measurement("750 nm").unit == "nm"
    assert parse_measurement("45 nM").unit == "nM"
    assert parse_measurement(">= 5 uM").unit == "µM"


def test_formula_digit_not_a_measurement() -> None:
    """A digit inside a chemical formula is not a value (the '3' in MAPbI3)."""
    assert parse_measurement("MAPbI3") is None
    assert parse_measurement("CsPbBr3") is None


def test_non_finite_value_rejected() -> None:
    """Overflow/non-finite magnitudes are rejected (invalid downstream scalars)."""
    assert parse_measurement("1e400 %") is None


def test_xref_not_tagged_as_compound() -> None:
    """'Figure 3a' is a cross-reference, not a compound; 'Compound 3a' is kept."""
    cfg = _cfg()
    assert "3a" not in [m.text for m in extract_chem_entities("Figure 3a shows it.", cfg)]
    assert "3a" in [m.text for m in extract_chem_entities("Compound 3a was made.", cfg)]


# --- relation extraction -----------------------------------------------------
def test_value_less_property_does_not_steal_next_value() -> None:
    """A property with no value must not grab the next property's measurement."""
    cfg = _cfg()
    ner = SciNER(cfg)
    b = _block("The perovskite showed a band gap and a power conversion efficiency of 22.1%.")
    triples = extract_relations([b], {b.id: ner.extract(b.text)}, cfg)
    band_gaps = [t for t in triples if t.object == "band gap"]
    assert all(t.value != 22.1 for t in band_gaps), [(t.object, t.value) for t in triples]


def test_band_gap_after_subject_still_extracted() -> None:
    """'<property> of <subject> was estimated at <value>' must still work."""
    cfg = _cfg()
    ner = SciNER(cfg)
    b = _block("The optical band gap of MAPbI3 was estimated at 1.55 eV.")
    triples = extract_relations([b], {b.id: ner.extract(b.text)}, cfg)
    bg = [t for t in triples if t.object == "band gap"]
    assert len(bg) == 1 and bg[0].value == 1.55 and bg[0].unit == "eV"


def test_ic50_subject_is_compound_not_assay() -> None:
    """An IC50 belongs to the inhibitor compound, not the assay target."""
    cfg = _cfg()
    ner = SciNER(cfg)
    b = _block("Compound 3a inhibited EGFR with an IC50 of 45 nM.")
    triples = extract_relations([b], {b.id: ner.extract(b.text)}, cfg)
    ic50 = [t for t in triples if t.object == "IC50"]
    assert ic50 and ic50[0].subject == "3a"


# --- fusion ------------------------------------------------------------------
def test_fusion_keeps_distinct_values() -> None:
    """Two different values of the same property are distinct facts, not dups."""
    fused = fuse([_triple(22.1)], [_triple(18.0)], _cfg())
    assert sorted(t.value for t in fused) == [18.0, 22.1]


def test_fusion_merges_identical_values() -> None:
    """The same fact from two modalities collapses to one (provenance merged)."""
    fused = fuse([_triple(22.1)], [_triple(22.1)], _cfg())
    assert len(fused) == 1


# --- nl2cypher ---------------------------------------------------------------
def test_comparison_word_boundary() -> None:
    """'under' must win over the 'over' embedded inside 'recovery'."""
    q = NL2CypherTranslator(_cfg()).translate("which materials have recovery under 10%")
    assert q.canned == "materials_with_property_below"
    assert q.params.get("property_name") != "rec"


def test_multiletter_unit_not_truncated() -> None:
    """'kcal/mol' must not be truncated to 'k' by the unit alternation."""
    q = NL2CypherTranslator(_cfg()).translate("compounds with binding energy below 100 kcal/mol")
    assert q.params.get("unit") == "kcal/mol"


# --- vlm table ---------------------------------------------------------------
def test_table_subject_column_detected_at_any_index() -> None:
    """The identifier column may not be first; subjects must still be compounds."""
    table = Table(
        id="t1",
        page=1,
        bbox=BBox(x0=0, y0=0, x1=1, y1=1, page=1),
        rows=[["IC50 (nM)", "Compound"], ["45", "3a"], ["120", "3b"]],
    )
    out = MockVLMBackend().understand_table(table, "", "[doc_id=d] [element_id=t1]")
    assert sorted({t.subject for t in out}) == ["3a", "3b"]


# --- ner ---------------------------------------------------------------------
def test_hyphenated_term_is_tagged() -> None:
    """A gazetteer term followed by a hyphen (e.g. 'MAPbI3-based') is tagged."""
    ents = SciNER(_cfg()).extract("MAPbI3-based perovskite devices")
    assert any(e.text == "MAPbI3" for e in ents)
