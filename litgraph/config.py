# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Typed configuration tree, YAML loading, seeding, and logging.

Every runtime knob lives in :class:`LitGraphConfig`.  All backends default to
``"mock"`` so the full pipeline runs offline, deterministically, with no GPU or
model downloads; swap in real backends via YAML (see ``config/default.yaml``).
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field


class IngestConfig(BaseModel):
    extract_images: bool = True
    min_image_area: float = 2500.0  # pt^2; skip tiny inline glyph images
    render_dpi: int = 200


class OCRConfig(BaseModel):
    enabled: bool = True
    engine: Literal["pytesseract", "doctr"] = "pytesseract"
    min_text_chars_for_skip: int = 40  # fewer chars on a page => treat as scanned
    language: str = "eng"


class FigureCaptionConfig(BaseModel):
    spatial_weight: float = 0.6
    semantic_weight: float = 0.4
    max_distance: float = 120.0  # max pt gap for a figure/caption candidate
    prefer_below: bool = True


class VLMConfig(BaseModel):
    backend: Literal["mock", "qwen2-vl", "hf"] = "mock"
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct"
    device: str = "auto"
    max_new_tokens: int = 512
    dtype: str = "auto"


class NERConfig(BaseModel):
    backend: Literal["mock", "scispacy", "spacy"] = "mock"
    spacy_model: str = "en_core_sci_sm"


class ChemConfig(BaseModel):
    use_rdkit: bool = True
    use_chemdataextractor: bool = True


class LLMConfig(BaseModel):
    backend: Literal["mock", "hf", "openai"] = "mock"
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    temperature: float = 0.0
    max_new_tokens: int = 512


class GraphConfig(BaseModel):
    backend: Literal["networkx", "neo4j"] = "networkx"
    fuzzy_threshold: int = 90  # rapidfuzz score (0-100) to merge synonyms
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4j"
    neo4j_database: str = "neo4j"


class QueryConfig(BaseModel):
    max_results: int = 50


class EvalConfig(BaseModel):
    run_ablation: bool = True
    fuzzy_match_threshold: int = 85  # rapidfuzz score to count a triple as matched


class LitGraphConfig(BaseModel):
    seed: int = 42
    log_level: str = "INFO"
    output_dir: str = "outputs"
    data_dir: str = "data"
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    figure_caption: FigureCaptionConfig = Field(default_factory=FigureCaptionConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    ner: NERConfig = Field(default_factory=NERConfig)
    chem: ChemConfig = Field(default_factory=ChemConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    query: QueryConfig = Field(default_factory=QueryConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @classmethod
    def default(cls) -> "LitGraphConfig":
        return cls()


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def load_config(path: Optional[Union[str, Path]] = None) -> LitGraphConfig:
    """Load defaults and deep-merge a YAML override file if ``path`` is given."""
    base = LitGraphConfig().model_dump()
    if path is not None:
        import yaml  # lazy; pyyaml is light but keep imports off the module path

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config file {path} must contain a YAML mapping at the top level.")
        base = _deep_merge(base, data)
    return LitGraphConfig.model_validate(base)


def set_global_seed(seed: int) -> None:
    """Seed Python and, if importable, numpy/torch — for reproducible runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # numpy not installed — fine
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:  # torch not installed — fine
        pass


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
