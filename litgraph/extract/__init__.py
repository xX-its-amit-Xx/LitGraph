# SPDX-License-Identifier: GPL-3.0-or-later
"""Multimodal extraction: VLM figure/table understanding, chemistry NER,
relation extraction, and fusion into typed :class:`~litgraph.graph.schema.Triple`s.
"""
from __future__ import annotations

__all__ = [
    "get_vlm_backend",
    "VLMBackend",
    "MockVLMBackend",
    "normalize_compound",
    "extract_chem_entities",
    "parse_measurement",
    "SciNER",
    "extract_relations",
    "fuse",
]


def __getattr__(name: str):
    _map = {
        "get_vlm_backend": "vlm",
        "VLMBackend": "vlm",
        "MockVLMBackend": "vlm",
        "normalize_compound": "chem",
        "extract_chem_entities": "chem",
        "parse_measurement": "chem",
        "SciNER": "ner",
        "extract_relations": "relations",
        "fuse": "fusion",
    }
    if name in _map:
        import importlib

        mod = importlib.import_module(f"litgraph.extract.{_map[name]}")
        return getattr(mod, name)
    raise AttributeError(f"module 'litgraph.extract' has no attribute {name!r}")
