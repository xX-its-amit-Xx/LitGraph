# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Figure <-> caption linking.

Associates each :class:`~litgraph.ingest.types.Figure` with the most likely
:class:`~litgraph.ingest.types.Caption` using a weighted combination of a
*spatial* signal (a caption sitting directly below — or above — the figure with
horizontal overlap, within a maximum gap) and a *semantic* signal (token-overlap
between the figure's textual context and the caption text, plus a strong boost
when a ``"Figure N"`` reference near the figure matches the caption label).

Assignment is greedy and one-caption-per-figure: the highest-scoring
``(figure, caption)`` pairs are committed first, and each caption is consumed by
at most one figure.  Matched figures have their ``caption_id`` field
**mutated in place**.

This module depends only on the standard library, Pydantic, and other
``litgraph`` modules, so it imports with no heavy dependencies present.
"""
from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from litgraph.config import FigureCaptionConfig, LitGraphConfig, get_logger
from litgraph.ingest.types import BBox, Caption, Figure, IngestedDocument, TextBlock

_LOGGER = get_logger(__name__)

# A "Figure 3" / "Fig. 3" / "Figure3" style reference, capturing the number.
_FIG_REF_RE = re.compile(r"\bfig(?:ure)?\.?\s*(\d+)\b", re.IGNORECASE)
# Tokenizer: alphanumeric runs (keeps numbers, drops punctuation/whitespace).
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Strength of the label-match boost added to the semantic score when a figure's
# nearby context references the same "Figure N" as the candidate caption label.
_LABEL_BOOST = 0.5


class LinkingResult(BaseModel):
    """Outcome of a figure/caption linking pass.

    Attributes:
        links: One ``(figure_id, caption_id, score)`` triple per committed
            assignment, ordered by descending score then figure id.
        unmatched_figures: Ids of figures that received no caption (no candidate
            scored above zero).
        scores: Best achieved score per figure id (``0.0`` for unmatched
            figures), useful for diagnostics and thresholding downstream.
    """

    links: list[tuple[str, str, float]] = Field(default_factory=list)
    unmatched_figures: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)


def _tokenize(text: str) -> set[str]:
    """Lowercase a string into a set of alphanumeric tokens.

    Args:
        text: Arbitrary input text.

    Returns:
        The set of distinct lowercase alphanumeric tokens.
    """
    return set(_TOKEN_RE.findall((text or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two token sets.

    Args:
        a: First token set.
        b: Second token set.

    Returns:
        ``|a & b| / |a | b|`` in ``[0, 1]``; ``0.0`` when both sets are empty.
    """
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _label_number(label: Optional[str]) -> Optional[int]:
    """Extract the integer index from a caption label such as ``"Figure 1"``.

    Args:
        label: A caption label string, or ``None``.

    Returns:
        The parsed figure number, or ``None`` if the label has no figure index.
    """
    if not label:
        return None
    match = _FIG_REF_RE.search(label)
    if match:
        return int(match.group(1))
    return None


class FigureCaptionLinker:
    """Links figures to captions using spatial + semantic scoring.

    The linker is configured by :class:`~litgraph.config.FigureCaptionConfig`
    (weights, ``max_distance``, and the ``prefer_below`` toggle). It is stateless
    across documents; call :meth:`link` once per :class:`IngestedDocument`.
    """

    def __init__(self, config: LitGraphConfig) -> None:
        """Initialize the linker.

        Args:
            config: The active configuration; only ``config.figure_caption`` is
                consulted.
        """
        self.config: LitGraphConfig = config
        self.fc: FigureCaptionConfig = config.figure_caption

    # ------------------------------------------------------------------ #
    # Scoring components
    # ------------------------------------------------------------------ #
    def _spatial_score(self, fig_bbox: BBox, cap_bbox: BBox) -> float:
        """Spatial compatibility of a caption relative to a figure.

        Rewards a caption that lies directly below the figure (the common
        layout) — or above it — within ``max_distance`` points, requiring
        horizontal overlap so a caption in an adjacent column does not match.

        Args:
            fig_bbox: The figure's bounding box.
            cap_bbox: The candidate caption's bounding box.

        Returns:
            A score in ``[0, 1]``; ``0.0`` for off-page, horizontally disjoint,
            or too-distant captions.
        """
        if fig_bbox.page != cap_bbox.page:
            return 0.0

        # Horizontal overlap is required and modulates the score: a caption that
        # spans the full figure width scores higher than a barely-overlapping one.
        overlap = fig_bbox.horizontal_overlap(cap_bbox)
        if overlap <= 0.0:
            return 0.0
        denom = min(fig_bbox.width, cap_bbox.width)
        overlap_frac = overlap / denom if denom > 0 else 0.0
        overlap_frac = max(0.0, min(1.0, overlap_frac))

        # Signed vertical gap: positive => caption below the figure.
        signed_gap = fig_bbox.vertical_distance(cap_bbox)
        gap = abs(signed_gap)
        max_distance = self.fc.max_distance
        if max_distance <= 0 or gap > max_distance:
            return 0.0

        # Closer is better: linear falloff from 1.0 (touching) to 0.0 (at limit).
        proximity = 1.0 - (gap / max_distance)

        # Directional preference: a caption directly below scores at full weight;
        # an above caption is acceptable but penalized when ``prefer_below`` is
        # set; a caption whose box *overlaps* the figure body is unusual (e.g. an
        # in-figure text run) and is down-weighted so a clean below caption wins.
        overlapping = cap_bbox.y0 < fig_bbox.y1 and cap_bbox.y1 > fig_bbox.y0
        if overlapping:
            direction = 0.3
        elif signed_gap >= 0:  # directly below (or just touching) the figure
            direction = 1.0
        else:  # above the figure
            direction = 0.6 if self.fc.prefer_below else 1.0

        return proximity * overlap_frac * direction

    def _semantic_score(
        self,
        fig_context_tokens: set[str],
        fig_ref_numbers: set[int],
        caption: Caption,
    ) -> float:
        """Semantic compatibility between a figure's context and a caption.

        Combines Jaccard token overlap (figure context vs caption text) with a
        strong additive boost when the figure context references the same
        ``"Figure N"`` index as the caption label.

        Args:
            fig_context_tokens: Tokens drawn from text near the figure.
            fig_ref_numbers: Figure numbers referenced in that nearby context.
            caption: The candidate caption.

        Returns:
            A non-negative score (Jaccard in ``[0, 1]`` plus an optional boost).
        """
        cap_tokens = _tokenize(caption.text) | _tokenize(caption.label or "")
        jaccard = _jaccard(fig_context_tokens, cap_tokens)

        boost = 0.0
        label_num = _label_number(caption.label)
        if label_num is not None and label_num in fig_ref_numbers:
            boost = _LABEL_BOOST
        return jaccard + boost

    # ------------------------------------------------------------------ #
    # Context assembly
    # ------------------------------------------------------------------ #
    def _figure_context(
        self, figure: Figure, blocks_by_page: dict[int, list[TextBlock]]
    ) -> tuple[set[str], set[int]]:
        """Gather tokens and figure-number references near a figure.

        Looks at non-caption text blocks on the same page, weighting those
        closest to the figure most heavily (all are pooled into a token set).

        Args:
            figure: The figure whose context to assemble.
            blocks_by_page: Text blocks grouped by page number.

        Returns:
            A ``(tokens, referenced_figure_numbers)`` pair.
        """
        tokens: set[str] = set()
        ref_numbers: set[int] = set()
        candidates = blocks_by_page.get(figure.page, [])

        # Sort by vertical proximity to the figure so the nearest text dominates;
        # we pool the nearest few blocks to keep the context tight but informative.
        def _gap(block: TextBlock) -> float:
            return abs(figure.bbox.vertical_distance(block.bbox))

        ordered = sorted(candidates, key=_gap)
        for block in ordered[:6]:
            if block.kind == "caption":
                # Caption blocks are candidates themselves; their text should not
                # leak into the figure's own context.
                continue
            tokens |= _tokenize(block.text)
            for match in _FIG_REF_RE.finditer(block.text):
                ref_numbers.add(int(match.group(1)))
        return tokens, ref_numbers

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def link(self, doc: IngestedDocument) -> LinkingResult:
        """Link every figure in ``doc`` to its best caption.

        Computes a score for each ``(figure, caption)`` pair, then greedily
        commits the highest-scoring pairs such that each figure and each caption
        is used at most once.  Matched :class:`Figure` objects have their
        ``caption_id`` set in place (mutation).

        Args:
            doc: The ingested document to link.  Mutated: each matched figure's
                ``caption_id`` is assigned.

        Returns:
            A :class:`LinkingResult` describing the committed links, the best
            score per figure, and any figures left unmatched.
        """
        figures = list(doc.iter_figures())
        captions = list(doc.iter_captions())

        # Pre-group text blocks by page for figure-context assembly.
        blocks_by_page: dict[int, list[TextBlock]] = {}
        for block in doc.iter_text_blocks():
            blocks_by_page.setdefault(block.page, []).append(block)

        spatial_w = self.fc.spatial_weight
        semantic_w = self.fc.semantic_weight

        # Restrict each figure to figure-target captions on the same page; a
        # table caption should never bind to a figure.
        fig_candidate_caps: dict[str, list[Caption]] = {}
        for fig in figures:
            fig_candidate_caps[fig.id] = [
                c
                for c in captions
                if c.page == fig.page and c.target_kind == "figure"
            ]

        # Score every candidate pair.
        pair_scores: list[tuple[float, str, str]] = []  # (score, fig_id, cap_id)
        best_per_figure: dict[str, float] = {fig.id: 0.0 for fig in figures}

        for fig in figures:
            ctx_tokens, ref_numbers = self._figure_context(fig, blocks_by_page)
            for cap in fig_candidate_caps[fig.id]:
                spatial = self._spatial_score(fig.bbox, cap.bbox)
                semantic = self._semantic_score(ctx_tokens, ref_numbers, cap)
                score = spatial_w * spatial + semantic_w * semantic
                if score > best_per_figure[fig.id]:
                    best_per_figure[fig.id] = score
                if score > 0.0:
                    pair_scores.append((score, fig.id, cap.id))

        # Greedy assignment: highest score first; ties broken deterministically
        # by (figure id, caption id) so results are reproducible.
        pair_scores.sort(key=lambda t: (-t[0], t[1], t[2]))

        used_figures: set[str] = set()
        used_captions: set[str] = set()
        links: list[tuple[str, str, float]] = []
        fig_by_id: dict[str, Figure] = {fig.id: fig for fig in figures}

        for score, fig_id, cap_id in pair_scores:
            if fig_id in used_figures or cap_id in used_captions:
                continue
            used_figures.add(fig_id)
            used_captions.add(cap_id)
            fig_by_id[fig_id].caption_id = cap_id  # MUTATION
            links.append((fig_id, cap_id, score))

        unmatched = [fig.id for fig in figures if fig.id not in used_figures]
        result = LinkingResult(
            links=links,
            unmatched_figures=unmatched,
            scores={fig_id: best_per_figure[fig_id] for fig_id in best_per_figure},
        )
        _LOGGER.debug(
            "Linked %d/%d figure(s) to captions.", len(links), len(figures)
        )
        return result


def link_figures_to_captions(
    doc: IngestedDocument, config: LitGraphConfig
) -> LinkingResult:
    """Convenience wrapper around :class:`FigureCaptionLinker`.

    Args:
        doc: The ingested document to link (mutated in place).
        config: The active configuration.

    Returns:
        The :class:`LinkingResult` produced by :meth:`FigureCaptionLinker.link`.
    """
    return FigureCaptionLinker(config).link(doc)
