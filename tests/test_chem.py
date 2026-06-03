# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for :mod:`litgraph.extract.chem`.

These tests run with only the core dependencies installed: ``parse_measurement``
and the regex/gazetteer entity fallback need no heavy libraries, and the
fallback compound-normalization path is exercised by disabling RDKit via config.
The single RDKit-backed test is guarded with :func:`pytest.importorskip`.
"""
from __future__ import annotations

import pytest

from litgraph.config import LitGraphConfig
from litgraph.extract.chem import (
    ChemMention,
    ChemNormResult,
    MeasurementValue,
    extract_chem_entities,
    normalize_compound,
    parse_measurement,
)


@pytest.fixture()
def config() -> LitGraphConfig:
    """Return a default config (RDKit + CDE enabled per defaults)."""
    return LitGraphConfig.default()


@pytest.fixture()
def config_no_rdkit() -> LitGraphConfig:
    """Return a config with RDKit disabled to force the cleaning fallback."""
    cfg = LitGraphConfig.default()
    cfg.chem.use_rdkit = False
    return cfg


# ---------------------------------------------------------------------------
# parse_measurement — the DEMO ALIGNMENT strings.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,exp_value,exp_unit,exp_relation",
    [
        ("22.1%", 22.1, "%", None),
        ("1.55 eV", 1.55, "eV", None),
        ("0.79", 0.79, None, None),
        ("1.12 V", 1.12, "V", None),
        ("45 nM", 45.0, "nM", None),
        ("120 nM", 120.0, "nM", None),
        (">= 5 uM", 5.0, "µM", ">="),
    ],
)
def test_parse_measurement_demo_strings(
    text: str,
    exp_value: float,
    exp_unit: str | None,
    exp_relation: str | None,
) -> None:
    """Each demo measurement string parses to the expected value/unit/relation."""
    mv = parse_measurement(text)
    assert mv is not None, f"expected a parse for {text!r}"
    assert isinstance(mv, MeasurementValue)
    assert mv.value == pytest.approx(exp_value)
    assert mv.unit == exp_unit
    assert mv.relation == exp_relation
    assert mv.raw == text.strip()


def test_parse_measurement_unicode_relations() -> None:
    """Unicode comparison operators normalize to ASCII forms."""
    assert parse_measurement("≥ 5 uM").relation == ">="
    assert parse_measurement("≤ 10 nM").relation == "<="
    assert parse_measurement("~1.5 GPa").relation == "~"


def test_parse_measurement_more_units() -> None:
    """Additional domain units from the contract are recognised."""
    assert parse_measurement("3.2 mAh/g").unit == "mAh/g"
    assert parse_measurement("0.5 S/cm").unit == "S/cm"
    assert parse_measurement("300 K").unit == "K"


def test_parse_measurement_within_phrase() -> None:
    """A measurement embedded in a longer phrase is still recovered."""
    mv = parse_measurement("value of 22.1%")
    assert mv is not None
    assert mv.value == pytest.approx(22.1)
    assert mv.unit == "%"


def test_parse_measurement_scientific_and_signed() -> None:
    """Scientific notation and signs parse correctly."""
    assert parse_measurement("1e3 K").value == pytest.approx(1000.0)
    assert parse_measurement("-40 K").value == pytest.approx(-40.0)


@pytest.mark.parametrize("text", ["", "   ", "no numbers here", None])
def test_parse_measurement_no_number(text: str | None) -> None:
    """Strings without a number (or empty/None) yield ``None``."""
    assert parse_measurement(text) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# normalize_compound — fallback (no RDKit) and real (RDKit) paths.
# ---------------------------------------------------------------------------
def test_normalize_compound_fallback_when_rdkit_disabled(
    config_no_rdkit: LitGraphConfig,
) -> None:
    """With RDKit disabled, normalization returns the cleaned name, invalid."""
    res = normalize_compound("  benzene  ", config_no_rdkit)
    assert isinstance(res, ChemNormResult)
    assert res.is_valid is False
    assert res.canonical_name == "benzene"
    assert res.smiles is None
    assert res.inchikey is None
    assert res.input == "  benzene  "


def test_normalize_compound_fallback_cleans_punctuation(
    config_no_rdkit: LitGraphConfig,
) -> None:
    """The fallback strips surrounding punctuation and collapses whitespace."""
    res = normalize_compound("(3a),", config_no_rdkit)
    assert res.is_valid is False
    assert res.canonical_name == "3a"


def test_normalize_compound_invalid_smiles_is_graceful(
    config: LitGraphConfig,
) -> None:
    """An unparseable mention degrades to is_valid=False without raising."""
    pytest.importorskip("rdkit")
    res = normalize_compound("not a molecule", config)
    assert res.is_valid is False
    assert res.canonical_name == "not a molecule"


def test_normalize_compound_rdkit_canonicalizes() -> None:
    """With RDKit available, a valid SMILES yields canonical SMILES + InChIKey."""
    pytest.importorskip("rdkit")
    cfg = LitGraphConfig.default()
    res = normalize_compound("C1=CC=CC=C1", cfg)  # Kekulé benzene
    assert res.is_valid is True
    assert res.smiles == "c1ccccc1"  # aromatic canonical form
    assert res.canonical_name == "c1ccccc1"
    # InChIKey for benzene is deterministic.
    assert res.inchikey == "UHOVQNZJYSORNB-UHFFFAOYSA-N"


# ---------------------------------------------------------------------------
# extract_chem_entities — regex/gazetteer fallback (no CDE installed).
# ---------------------------------------------------------------------------
def test_extract_chem_entities_finds_demo_vocab(config: LitGraphConfig) -> None:
    """The fallback locates the demo material and compound mentions."""
    text = "The MAPbI3 perovskite film and compound 3a (with 3b) were studied."
    mentions = extract_chem_entities(text, config)
    surfaces = {m.text for m in mentions}
    assert "MAPbI3" in surfaces
    assert "3a" in surfaces
    assert "3b" in surfaces
    assert any(m.text.lower() == "perovskite" for m in mentions)


def test_extract_chem_entities_spans_are_correct(config: LitGraphConfig) -> None:
    """Reported offsets index back to the matched surface form."""
    text = "We synthesized 3a and 3b."
    mentions = extract_chem_entities(text, config)
    assert mentions, "expected at least one mention"
    for m in mentions:
        assert isinstance(m, ChemMention)
        assert text[m.start : m.end] == m.text


def test_extract_chem_entities_no_overlap_and_sorted(config: LitGraphConfig) -> None:
    """Mentions are position-ordered with no overlapping spans."""
    text = "MAPbI3 perovskite TiO2 3a 3b"
    mentions = extract_chem_entities(text, config)
    starts = [m.start for m in mentions]
    assert starts == sorted(starts)
    last_end = -1
    for m in mentions:
        assert m.start >= last_end
        last_end = m.end


def test_extract_chem_entities_empty_text(config: LitGraphConfig) -> None:
    """Empty input yields no mentions."""
    assert extract_chem_entities("", config) == []


def test_extract_chem_entities_attaches_norm(
    config_no_rdkit: LitGraphConfig,
) -> None:
    """Each mention carries a normalization result."""
    text = "compound 3a"
    mentions = extract_chem_entities(text, config_no_rdkit)
    assert mentions
    for m in mentions:
        assert m.norm is not None
        assert isinstance(m.norm, ChemNormResult)
