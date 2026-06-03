# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Shared, optional pytest fixtures for LitGraph tests.

These fixtures load the bundled synthetic ``demo01`` artifacts from ``data/``.
They are **optional**: other test modules are self-contained and must not assume
these fixtures exist. Tests that *do* want the demo document can request the
``demo_ingested_doc`` / ``demo_gold`` fixtures and will be skipped automatically
if the data files are missing (e.g. a partial checkout).

Fixtures:
    repo_root: Absolute path to the repository root.
    data_dir: Absolute path to the ``data/`` directory.
    demo_ingested_doc: The ``demo01`` document parsed into an ``IngestedDocument``.
    demo_gold: The raw ``demo01`` ground-truth mapping (gold triples + links).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from litgraph.ingest.types import IngestedDocument


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the absolute repository root (two levels up from this file)."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def data_dir(repo_root: Path) -> Path:
    """Return the absolute path to the ``data/`` directory."""
    return repo_root / "data"


@pytest.fixture
def demo_ingested_doc(data_dir: Path) -> IngestedDocument:
    """Load ``data/ingested/demo01.json`` into a validated ``IngestedDocument``.

    Skips the requesting test if the file is absent (keeps the suite green on a
    partial checkout without this data artifact).
    """
    path = data_dir / "ingested" / "demo01.json"
    if not path.exists():
        pytest.skip(f"missing demo ingested document: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return IngestedDocument.model_validate(payload)


@pytest.fixture
def demo_gold(data_dir: Path) -> dict:
    """Load ``data/ground_truth/demo01.json`` as a plain dict (gold annotations).

    Skips the requesting test if the file is absent.
    """
    path = data_dir / "ground_truth" / "demo01.json"
    if not path.exists():
        pytest.skip(f"missing demo ground truth: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
