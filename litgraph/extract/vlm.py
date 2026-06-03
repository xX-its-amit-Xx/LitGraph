# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Vision-language understanding of figures and tables.

A :class:`VLMBackend` turns a figure (image + caption) or a recovered
:class:`~litgraph.ingest.types.Table` into quantitative
:class:`~litgraph.graph.schema.Triple` facts.  The default
:class:`MockVLMBackend` is fully deterministic and dependency-free: it parses
*figure captions* and *table cells* with regular expressions, which is exactly
the modality split that lets the multimodal pipeline out-recall the text-only
baseline (the mock text extractors read body text only).

The real :class:`Qwen2VLBackend` lazily loads ``transformers``/``torch`` and is
never imported at module load time, so importing this module only needs the
core dependencies.
"""
from __future__ import annotations

import abc
import re
from typing import Optional

from litgraph.config import LitGraphConfig, get_logger
from litgraph.graph.schema import NodeType, Provenance, Triple

_LOGGER = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Gazetteers (shared with the demo).  These are deliberately small and curated.
# --------------------------------------------------------------------------- #

# Canonical property name -> set of surface phrasings/abbreviations (lowercased).
_PROPERTY_ALIASES: dict[str, tuple[str, ...]] = {
    "power conversion efficiency": ("power conversion efficiency", "pce"),
    "band gap": ("band gap", "bandgap", "band-gap", "optical band gap", "eg"),
    "fill factor": ("fill factor", "ff"),
    "open-circuit voltage": (
        "open-circuit voltage",
        "open circuit voltage",
        "voc",
        "v_oc",
    ),
    "IC50": ("ic50", "ic-50", "ic 50"),
}

# Materials -> NodeType.MATERIAL ; compounds -> NodeType.COMPOUND.
_MATERIAL_NAMES: tuple[str, ...] = ("MAPbI3", "perovskite")
_COMPOUND_NAMES: tuple[str, ...] = ("3a", "3b")

# Longest-first so multi-word property names match before their abbreviations.
_PROPERTY_LOOKUP: list[tuple[str, str]] = sorted(
    ((alias, canon) for canon, aliases in _PROPERTY_ALIASES.items() for alias in aliases),
    key=lambda pair: len(pair[0]),
    reverse=True,
)


def _build_subject_lookup() -> list[tuple[str, NodeType]]:
    """Return ``(surface, node_type)`` subject candidates, longest surface first."""
    pairs: list[tuple[str, NodeType]] = []
    for name in _MATERIAL_NAMES:
        pairs.append((name, NodeType.MATERIAL))
    for name in _COMPOUND_NAMES:
        pairs.append((name, NodeType.COMPOUND))
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    return pairs


_SUBJECT_LOOKUP: list[tuple[str, NodeType]] = _build_subject_lookup()


def _parse_measurement(text: str):
    """Parse a measurement string, reusing :func:`chem.parse_measurement`.

    The chemistry slice owns the authoritative measurement parser; we import it
    lazily so this module imports with only core deps and so the two stay in
    sync.  If the chemistry module is not present yet (e.g. when this slice is
    exercised in isolation), fall back to an equivalent local regex parser.

    Args:
        text: A measurement fragment such as ``"22.1%"`` or ``"> 1.55 eV"``.

    Returns:
        An object exposing ``value``, ``unit`` and ``relation`` attributes, or
        ``None`` if nothing parseable was found.
    """
    try:
        from litgraph.extract.chem import parse_measurement

        return parse_measurement(text)
    except ImportError:
        return _fallback_parse_measurement(text)


# Units recognised by the local fallback parser (longest first for greedy match).
_FALLBACK_UNITS: tuple[str, ...] = (
    "mAh/g",
    "S/cm",
    "GPa",
    "µM",
    "uM",
    "nM",
    "eV",
    "°C",
    "%",
    "V",
    "K",
)
_FALLBACK_RELATIONS = ("≥", "≤", ">=", "<=", ">", "<", "=", "~")


class _FallbackMeasurement:
    """Minimal stand-in for ``chem.MeasurementValue`` used only as a fallback."""

    def __init__(
        self,
        value: Optional[float],
        unit: Optional[str],
        relation: Optional[str],
        raw: str,
    ) -> None:
        self.value = value
        self.unit = unit
        self.relation = relation
        self.raw = raw


def _fallback_parse_measurement(text: str) -> Optional[_FallbackMeasurement]:
    """Pure-``re`` measurement parser mirroring the chem-slice contract."""
    if not text:
        return None
    units_alt = "|".join(re.escape(u) for u in _FALLBACK_UNITS)
    rels_alt = "|".join(re.escape(r) for r in _FALLBACK_RELATIONS)
    pattern = re.compile(
        rf"(?P<rel>{rels_alt})?\s*"
        rf"(?P<num>[-+]?\d+(?:\.\d+)?)\s*"
        rf"(?P<unit>{units_alt})?",
        re.UNICODE,
    )
    match = pattern.search(text)
    if match is None or match.group("num") is None:
        return None
    try:
        value = float(match.group("num"))
    except ValueError:
        return None
    rel = match.group("rel")
    unit = match.group("unit")
    relation = rel.strip() if rel else "="
    return _FallbackMeasurement(value=value, unit=unit, relation=relation, raw=match.group(0).strip())


def _find_subjects(text: str) -> list[tuple[str, NodeType, int]]:
    """Find subject mentions in ``text`` with their position and node type."""
    found: list[tuple[str, NodeType, int]] = []
    lowered = text.lower()
    for surface, ntype in _SUBJECT_LOOKUP:
        start = lowered.find(surface.lower())
        if start >= 0:
            found.append((surface, ntype, start))
    found.sort(key=lambda item: item[2])
    return found


def _nearest_subject(
    subjects: list[tuple[str, NodeType, int]], position: int
) -> Optional[tuple[str, NodeType]]:
    """Return the subject whose mention is closest to ``position``."""
    if not subjects:
        return None
    best = min(subjects, key=lambda item: abs(item[2] - position))
    return (best[0], best[1])


def _iter_property_facts(text: str):
    """Yield ``(canonical_property, match_start, value_fragment)`` from ``text``.

    Recognises these phrasings (case-insensitive):
        * ``<property> (ABBR) of <value><unit>``
        * ``<property> of <subject> was estimated at <value> <unit>``
        * ``<property> of <value><unit>``
    """
    lowered = text.lower()
    for alias, canon in _PROPERTY_LOOKUP:
        for m in re.finditer(re.escape(alias), lowered):
            astart, aend = m.start(), m.end()
            # Window after the property phrase that may hold the value.
            tail = text[aend : aend + 80]
            # Skip an optional parenthetical abbreviation, e.g. "(Voc)".
            tail_stripped = re.sub(r"^\s*\([^)]*\)", "", tail)
            # Skip connective wording up to the number.
            value_window = _value_after_connector(tail_stripped)
            if value_window is None:
                continue
            yield (canon, astart, value_window)


def _value_after_connector(tail: str) -> Optional[str]:
    """Return the fragment that should contain a value after a property phrase.

    Strips leading connectors like ``of``, ``of <subject> was estimated at``,
    ``was``, ``is``, ``=`` so the remaining fragment starts at (or near) the
    number to be parsed.
    """
    # Verbs/connectors that can link a property (optionally via its subject) to
    # its numeric value: "of", "reaches", "shows", "exhibits", "measured at",
    # "= ", etc.  The clause-boundary truncation below keeps the broadened match
    # from over-reaching into the next clause.
    verb = (
        r"(?:was|is|are|were|reaches?|reached|reaching|shows?|showed|showing"
        r"|exhibits?|exhibited|exhibiting|displays?|displayed|measured(?:\s+(?:at|to\s+be))?"
        r"|found(?:\s+to\s+be)?|gives?|giving|yields?|yielded|of)"
    )
    connector = re.match(
        r"\s*(?:"
        r"of\s+[A-Za-z0-9_\-]+\s+was\s+estimated\s+at\s+"
        r"|of\s+[A-Za-z0-9_\-]+\s+" + verb + r"\s+"
        r"|of\s+"
        r"|was\s+estimated\s+at\s+"
        r"|" + verb + r"\s+"
        r"|[:=]\s*"
        r")",
        tail,
        re.IGNORECASE,
    )
    if connector is not None:
        candidate = tail[connector.end() :]
    else:
        candidate = tail
    # Require a number to appear early in the candidate window.
    if re.search(r"^[\s>~<≥≤=]*[-+]?\d", candidate) is None:
        return None
    # Truncate at the first clause boundary so a downstream measurement parser
    # cannot greedily absorb the next clause (e.g. ".. of 0.79 and an open-
    # circuit voltage" must not treat "and" as a unit).  Keep only the number
    # and its immediately-following token.
    clause = re.split(
        r"\s+(?:and|with|where|while|for|at)\s+|[;,]|\)|(?:\s\()",
        candidate,
        maxsplit=1,
    )[0]
    return clause.strip()


class VLMBackend(abc.ABC):
    """Abstract vision-language backend producing facts from figures/tables."""

    @abc.abstractmethod
    def understand_figure(
        self, image_path: Optional[str], caption_text: str, context: str
    ) -> list[Triple]:
        """Extract quantitative facts from a figure and its caption.

        Args:
            image_path: Path to the rendered figure image, or ``None``.
            caption_text: The figure caption text.
            context: Surrounding/body text providing extra subject hints.

        Returns:
            A list of :class:`Triple` facts (possibly empty).
        """
        raise NotImplementedError

    @abc.abstractmethod
    def understand_table(
        self, table: "Table", caption_text: str, context: str  # noqa: F821
    ) -> list[Triple]:
        """Extract quantitative facts from a table and its caption.

        Args:
            table: The recovered :class:`~litgraph.ingest.types.Table`.
            caption_text: The table caption text.
            context: Surrounding/body text providing extra subject hints.

        Returns:
            A list of :class:`Triple` facts (possibly empty).
        """
        raise NotImplementedError


class MockVLMBackend(VLMBackend):
    """Deterministic, dependency-free VLM backend.

    Parses figure captions and table cells with regular expressions to emit
    ``has_property`` triples.  Identical inputs always yield identical outputs.
    """

    extractor_name: str = "mock-vlm"

    def understand_figure(
        self, image_path: Optional[str], caption_text: str, context: str
    ) -> list[Triple]:
        """See :meth:`VLMBackend.understand_figure`.

        Reads the *caption* (the figure pixels are not needed by the mock) for
        ``<property> ... of <value><unit>`` patterns and pairs each property
        with the nearest material/compound mentioned in the caption (falling
        back to the surrounding context).
        """
        caption_text = caption_text or ""
        context = context or ""
        caption_subjects = _find_subjects(caption_text)
        context_subjects = _find_subjects(context)

        doc_id = self._doc_id_from_context(context)
        element_id = self._element_id_from_context(context)
        triples: list[Triple] = []
        seen: set[tuple] = set()

        for canon, position, value_fragment in _iter_property_facts(caption_text):
            measurement = _parse_measurement(value_fragment)
            if measurement is None or measurement.value is None:
                continue
            subject = _nearest_subject(caption_subjects, position) or _nearest_subject(
                context_subjects, position
            )
            if subject is None:
                continue
            triple = self._make_triple(
                subject_name=subject[0],
                subject_type=subject[1],
                property_name=canon,
                measurement=measurement,
                doc_id=doc_id,
                source_type="vlm",
                element_id=element_id,
                snippet=caption_text.strip(),
            )
            sig = triple.canonical_signature()
            if sig not in seen:
                seen.add(sig)
                triples.append(triple)
        return triples

    def understand_table(
        self, table: "Table", caption_text: str, context: str  # noqa: F821
    ) -> list[Triple]:
        """See :meth:`VLMBackend.understand_table`.

        Reads the header row for ``<Property> (<unit>)`` and then maps each data
        row ``[compound, value, ...]`` to a triple.  For the canonical demo
        table ``[["Compound","IC50 (nM)"], ["3a","45"], ["3b","120"]]`` this
        yields two ``IC50`` facts with unit ``nM``.
        """
        caption_text = caption_text or ""
        context = context or ""
        if table is None or not table.rows:
            return []

        header = table.rows[0]
        # Identify, for each column index, a (property, unit) descriptor.
        column_props: dict[int, tuple[str, Optional[str]]] = {}
        subject_col: Optional[int] = None
        for idx, cell in enumerate(header):
            canon, unit = self._parse_header_property(cell)
            if canon is not None:
                column_props[idx] = (canon, unit)
            elif subject_col is None and self._looks_like_subject_header(cell):
                # The identifier column may sit at any index, not just 0.
                subject_col = idx
        if not column_props:
            return []
        # No explicit subject header: use the first non-property column.
        if subject_col is None:
            non_prop = [i for i in range(len(header)) if i not in column_props]
            subject_col = non_prop[0] if non_prop else 0

        doc_id = self._doc_id_from_context(context)
        element_id = table.id or self._element_id_from_context(context)
        triples: list[Triple] = []
        seen: set[tuple] = set()

        for row in table.rows[1:]:
            if subject_col >= len(row):
                continue
            subject_name = (row[subject_col] or "").strip()
            if not subject_name:
                continue
            subject_type = self._subject_type_for(subject_name)
            for col_idx, (canon, unit) in column_props.items():
                if col_idx >= len(row):
                    continue
                cell_value = (row[col_idx] or "").strip()
                if not cell_value:
                    continue
                measurement = _parse_measurement(cell_value)
                if measurement is None or measurement.value is None:
                    continue
                effective_unit = measurement.unit or unit
                triple = self._make_triple(
                    subject_name=subject_name,
                    subject_type=subject_type,
                    property_name=canon,
                    measurement=measurement,
                    doc_id=doc_id,
                    source_type="table",
                    element_id=element_id,
                    snippet=" | ".join(c for c in row if c),
                    unit_override=effective_unit,
                )
                sig = triple.canonical_signature()
                if sig not in seen:
                    seen.add(sig)
                    triples.append(triple)
        return triples

    # ----------------------------- helpers -------------------------------- #

    def _make_triple(
        self,
        *,
        subject_name: str,
        subject_type: NodeType,
        property_name: str,
        measurement,
        doc_id: str,
        source_type: str,
        element_id: Optional[str],
        snippet: str,
        unit_override: Optional[str] = None,
    ) -> Triple:
        """Build a canonical ``has_property`` triple with VLM provenance."""
        unit = unit_override if unit_override is not None else measurement.unit
        relation = measurement.relation or "="
        provenance = Provenance(
            doc_id=doc_id,
            source_type=source_type,  # type: ignore[arg-type]
            element_id=element_id,
            snippet=snippet or None,
            extractor=self.extractor_name,
            confidence=0.85,
        )
        return Triple(
            subject=subject_name,
            subject_type=subject_type,
            predicate="has_property",
            object=property_name,
            object_type=NodeType.PROPERTY,
            value=measurement.value,
            unit=unit,
            relation=relation,
            confidence=0.85,
            provenance=provenance,
        )

    @staticmethod
    def _parse_header_property(cell: str) -> tuple[Optional[str], Optional[str]]:
        """Parse a header cell into ``(canonical_property, unit)``.

        Example: ``"IC50 (nM)"`` -> ``("IC50", "nM")``;
        ``"PCE (%)"`` -> ``("power conversion efficiency", "%")``.
        """
        if not cell:
            return (None, None)
        text = cell.strip()
        unit: Optional[str] = None
        unit_match = re.search(r"\(([^)]*)\)", text)
        if unit_match is not None:
            unit_candidate = unit_match.group(1).strip()
            if unit_candidate:
                unit = unit_candidate
            text = text[: unit_match.start()].strip()
        lowered = text.lower()
        for alias, canon in _PROPERTY_LOOKUP:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", lowered):
                return (canon, unit)
        return (None, unit)

    @staticmethod
    def _looks_like_subject_header(cell: str) -> bool:
        """Return whether a header cell names the subject column."""
        if not cell:
            return False
        return cell.strip().lower() in {
            "compound",
            "compounds",
            "material",
            "materials",
            "sample",
            "name",
            "id",
            "entry",
        }

    @staticmethod
    def _subject_type_for(name: str) -> NodeType:
        """Classify a subject surface form as MATERIAL or COMPOUND."""
        lowered = name.lower()
        for surface in _MATERIAL_NAMES:
            if surface.lower() == lowered:
                return NodeType.MATERIAL
        # Default unknown table subjects to COMPOUND (rows list compounds/samples).
        return NodeType.COMPOUND

    @staticmethod
    def _doc_id_from_context(context: str) -> str:
        """Extract a ``doc_id`` marker from context, defaulting to ``unknown``.

        Context may carry a ``[doc_id=...]`` tag injected by the pipeline; this
        keeps provenance attributable without coupling to the caller's shape.
        """
        m = re.search(r"\[doc_id=([^\]]+)\]", context or "")
        return m.group(1).strip() if m else "unknown"

    @staticmethod
    def _element_id_from_context(context: str) -> Optional[str]:
        """Extract an ``[element_id=...]`` marker from context if present."""
        m = re.search(r"\[element_id=([^\]]+)\]", context or "")
        return m.group(1).strip() if m else None


class Qwen2VLBackend(VLMBackend):
    """Real Qwen2-VL backend (lazy ``transformers``/``torch``).

    The model and its dependencies are loaded only when the backend is first
    used, so importing this module never requires the heavy stack.
    """

    def __init__(self, config: LitGraphConfig) -> None:
        """Store config; defer all heavy initialisation to first use.

        Args:
            config: The active LitGraph configuration (uses ``config.vlm``).
        """
        self._config = config
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        """Lazily import and instantiate the model + processor."""
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch  # noqa: F401
            from transformers import (  # type: ignore
                AutoProcessor,
                Qwen2VLForConditionalGeneration,
            )
        except ImportError as exc:  # heavy stack absent
            raise ImportError(
                "Qwen2-VL backend needs `pip install litgraph[vlm]`"
            ) from exc

        vlm = self._config.vlm
        dtype = "auto" if vlm.dtype == "auto" else vlm.dtype
        device_map = "auto" if vlm.device == "auto" else None
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            vlm.model_name,
            torch_dtype=dtype,
            device_map=device_map,
        )
        if device_map is None and vlm.device not in ("auto", "cpu"):
            self._model = self._model.to(vlm.device)
        self._processor = AutoProcessor.from_pretrained(vlm.model_name)

    def understand_figure(
        self, image_path: Optional[str], caption_text: str, context: str
    ) -> list[Triple]:
        """See :meth:`VLMBackend.understand_figure` (uses the live model)."""
        prompt = self._build_prompt(caption_text, context)
        raw = self._generate(image_path, prompt)
        return self._parse_json_facts(
            raw, source_type="vlm", doc_id=MockVLMBackend._doc_id_from_context(context)
        )

    def understand_table(
        self, table: "Table", caption_text: str, context: str  # noqa: F821
    ) -> list[Triple]:
        """See :meth:`VLMBackend.understand_table` (uses the live model)."""
        rendered = "\n".join("\t".join(r) for r in (table.rows if table else []))
        prompt = self._build_prompt(
            caption_text, f"{context}\nTABLE:\n{rendered}"
        )
        raw = self._generate(None, prompt)
        return self._parse_json_facts(
            raw, source_type="table", doc_id=MockVLMBackend._doc_id_from_context(context)
        )

    @staticmethod
    def _build_prompt(caption_text: str, context: str) -> str:
        """Construct the JSON-fact extraction prompt."""
        return (
            "You extract quantitative facts from scientific figures and tables. "
            "Return ONLY a JSON array of objects with keys "
            "subject, subject_type (Material|Compound), property, value (number), "
            "unit, relation (one of >,<,=,~,>=,<=). "
            f"Caption: {caption_text}\nContext: {context}"
        )

    def _generate(self, image_path: Optional[str], prompt: str) -> str:
        """Run the model on an optional image + prompt and return decoded text."""
        self._ensure_loaded()
        try:
            from PIL import Image  # type: ignore
            from qwen_vl_utils import process_vision_info  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Qwen2-VL backend needs `pip install litgraph[vlm]`"
            ) from exc

        content: list[dict] = []
        if image_path:
            content.append({"type": "image", "image": Image.open(image_path)})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(  # type: ignore[union-attr]
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(  # type: ignore[union-attr]
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)  # type: ignore[union-attr]
        generated = self._model.generate(  # type: ignore[union-attr]
            **inputs, max_new_tokens=self._config.vlm.max_new_tokens
        )
        trimmed = generated[:, inputs.input_ids.shape[1] :]
        decoded = self._processor.batch_decode(  # type: ignore[union-attr]
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return decoded[0] if decoded else ""

    @staticmethod
    def _parse_json_facts(raw: str, *, source_type: str, doc_id: str) -> list[Triple]:
        """Tolerantly parse a JSON array of fact objects into Triples."""
        import json

        if not raw:
            return []
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        payload = match.group(0) if match else raw
        try:
            data = json.loads(payload)
        except (ValueError, TypeError):
            return []
        if not isinstance(data, list):
            return []

        triples: list[Triple] = []
        type_map = {
            "material": NodeType.MATERIAL,
            "compound": NodeType.COMPOUND,
        }
        for item in data:
            if not isinstance(item, dict):
                continue
            subject = str(item.get("subject", "")).strip()
            prop = str(item.get("property", "")).strip()
            if not subject or not prop:
                continue
            subject_type = type_map.get(
                str(item.get("subject_type", "")).strip().lower(), NodeType.MATERIAL
            )
            value = item.get("value")
            try:
                value_f = float(value) if value is not None else None
            except (TypeError, ValueError):
                value_f = None
            unit = item.get("unit")
            relation = item.get("relation") or "="
            provenance = Provenance(
                doc_id=doc_id,
                source_type=source_type,  # type: ignore[arg-type]
                extractor="qwen2-vl",
                confidence=0.7,
            )
            triples.append(
                Triple(
                    subject=subject,
                    subject_type=subject_type,
                    predicate="has_property",
                    object=prop,
                    object_type=NodeType.PROPERTY,
                    value=value_f,
                    unit=str(unit) if unit else None,
                    relation=str(relation),
                    confidence=0.7,
                    provenance=provenance,
                )
            )
        return triples


def get_vlm_backend(config: LitGraphConfig) -> VLMBackend:
    """Return a VLM backend instance for ``config.vlm.backend``.

    Args:
        config: The active LitGraph configuration.

    Returns:
        A :class:`MockVLMBackend` for ``"mock"`` (the default), otherwise a
        lazily-loading :class:`Qwen2VLBackend`.

    Raises:
        ValueError: If ``config.vlm.backend`` is not a recognised value.
    """
    backend = config.vlm.backend
    if backend == "mock":
        return MockVLMBackend()
    if backend in ("qwen2-vl", "hf"):
        return Qwen2VLBackend(config)
    raise ValueError(f"Unknown VLM backend: {backend!r}")
