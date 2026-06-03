# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Progress-bar helper with graceful fallback (rich -> tqdm -> plain)."""
from __future__ import annotations

from typing import Iterable, Optional, TypeVar

T = TypeVar("T")


def progress(iterable: Iterable[T], desc: str = "", total: Optional[int] = None) -> Iterable[T]:
    """Return ``iterable`` wrapped in a progress bar if one is available.

    Uses :mod:`rich` then :mod:`tqdm`; if neither is installed, returns the
    iterable unchanged so core code never hard-depends on a progress library.
    """
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = None
    try:
        from rich.progress import track

        return track(iterable, description=desc or "working", total=total)
    except Exception:
        pass
    try:
        from tqdm import tqdm

        return tqdm(iterable, desc=desc, total=total)
    except Exception:
        return iterable
