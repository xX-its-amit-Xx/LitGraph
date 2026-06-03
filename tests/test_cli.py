# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Unit tests for :mod:`litgraph.cli`.

These tests run with **core dependencies only** (typer, rich, pydantic,
networkx).  They exercise the parts of the CLI that do not pull in sibling
LitGraph submodules: the ``version`` command, the top-level ``--help`` screen,
and per-command ``--help`` screens.  Importing :mod:`litgraph.cli` must succeed
in a minimal environment, which is itself an assertion here.

All assertions keep stdout ASCII (the CI console is Windows ``cp1252``).
"""
from __future__ import annotations

import litgraph
from litgraph.cli import _build_demo_document, _provenance_lines, app
from typer.testing import CliRunner

runner = CliRunner()


def test_version_prints_version_and_exits_zero() -> None:
    """`litgraph version` prints the package version with exit code 0."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert litgraph.__version__ in result.stdout
    assert "litgraph" in result.stdout


def test_top_level_help_works() -> None:
    """`litgraph --help` exits 0 and lists every documented command."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("ingest", "extract", "build", "query", "eval", "demo", "version"):
        assert command in result.stdout


def test_no_args_shows_help() -> None:
    """Invoking with no arguments shows help (no_args_is_help=True)."""
    result = runner.invoke(app, [])
    # Typer exits with code 0 (or 2) for the auto-help screen; either way it
    # must surface the usage text rather than crashing.
    assert result.exit_code in (0, 2)
    assert "Usage" in result.stdout or "usage" in result.stdout


def test_each_command_help_works() -> None:
    """Every command exposes a working `--help` (no heavy imports triggered)."""
    for command in ("ingest", "extract", "build", "query", "eval", "demo", "version"):
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0, f"{command} --help failed: {result.stdout}"
        # The shared --config option should appear on config-aware commands.
        if command != "version":
            assert "--config" in result.stdout


def test_demo_help_mentions_out_dir() -> None:
    """The demo command documents its output directory option."""
    result = runner.invoke(app, ["demo", "--help"])
    assert result.exit_code == 0
    assert "--out-dir" in result.stdout


def test_build_demo_document_is_deterministic() -> None:
    """The synthetic demo document builder is deterministic and well-formed."""
    doc_a = _build_demo_document("demo01")
    doc_b = _build_demo_document("demo01")
    assert doc_a.model_dump() == doc_b.model_dump()
    assert doc_a.doc_id == "demo01"
    # Contains the quantitative facts the mock extractors should recover.
    assert "22.1%" in doc_a.full_text
    # One page with one figure and one caption.
    assert len(doc_a.pages) == 1
    assert sum(1 for _ in doc_a.iter_figures()) == 1
    assert sum(1 for _ in doc_a.iter_captions()) == 1


def test_provenance_lines_render_compactly() -> None:
    """Provenance rendering produces one ASCII-safe line per entry."""
    from litgraph.graph.schema import Provenance

    provs = [
        Provenance(
            doc_id="demo01",
            source_type="text",
            page=1,
            element_id="demo01-p1-b0",
            extractor="regex",
            snippet="A power conversion efficiency of 22.1%.",
        )
    ]
    lines = _provenance_lines(provs)
    assert len(lines) == 1
    assert "doc=demo01" in lines[0]
    assert "source=text" in lines[0]
    assert "page=1" in lines[0]
    assert "extractor=regex" in lines[0]


def test_cli_module_imports_without_heavy_deps() -> None:
    """Importing the CLI module must not require sibling/heavy submodules.

    The module is already imported at the top of this file; this test makes the
    expectation explicit and asserts the Typer app is exposed.
    """
    import litgraph.cli as cli_module

    assert hasattr(cli_module, "app")
    assert callable(cli_module.main)
