# SPDX-License-Identifier: GPL-3.0-or-later
# LitGraph — Copyright (C) 2026 LitGraph contributors. GNU GPL v3.0.
"""Download a handful of real, open-access chemistry/materials papers as PDFs.

This helper fetches a small, curated set of **CC-BY** open-access articles from
the PubMed Central (PMC) Open Access subset into ``data/pdfs/`` so LitGraph has
realistic PDFs to run the full ``ingest -> graph -> query`` pipeline against, in
addition to the bundled synthetic ``demo01`` document.

How it works (the canonical PMC OA retrieval protocol):
    1. Resolve each PMCID through the PMC Open Access web service
       (``oa.fcgi``), which returns the authoritative download link for that
       article's package (a ``.tar.gz`` containing the PDF + XML, or a direct
       PDF link).  This avoids the public HTML article page, which is
       bot-protected and returns an interstitial rather than the PDF.
    2. Download the package from the returned ``href`` (FTP, with an HTTPS-mirror
       fallback) and extract the first ``.pdf`` it contains.
    3. Verify the ``%PDF`` magic header before saving.

Caveats (be honest):
    * Only articles in the PMC **Open Access subset** are retrievable this way;
      author-manuscript records are not.
    * Whether bytes actually arrive depends on your network egress to NCBI
      (some sandboxes block FTP). The function is best-effort: any article that
      fails is skipped with a warning and the rest continue.
    * Nothing in the pipeline depends on *these particular* files — drop any
      CC-BY (or otherwise redistributable) PDF into ``data/pdfs/`` and point the
      CLI at it.

Only the standard library is used, imported lazily inside :func:`fetch_all`.

Usage:
    python data/fetch_samples.py
    python data/fetch_samples.py --out-dir /path/to/pdfs
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

OA_SERVICE = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}"
USER_AGENT = "LitGraph-sample-fetcher/1.0 (+https://example.org/litgraph; research use)"


@dataclass(frozen=True)
class Sample:
    """One open-access article to fetch.

    Attributes:
        pmcid: PubMed Central identifier, e.g. ``"PMC6261268"``.
        filename: Local file name to save under the output directory.
        title: Human-readable title (used only for logging/attribution).
        license: License short code; every entry here is a CC-BY variant.
    """

    pmcid: str
    filename: str
    title: str
    license: str = "CC-BY"


# Curated CC-BY PMC Open Access articles spanning LitGraph's domains.  Each is
# resolved live via oa.fcgi at fetch time, so a moved/withdrawn article simply
# skips without breaking the others.
SAMPLES: list[Sample] = [
    Sample("PMC6261268", "pmc6261268_perovskite_solar.pdf",
           "Perovskite solar cells: progress and challenges (materials/photovoltaics)"),
    Sample("PMC5707528", "pmc5707528_materials.pdf",
           "Functional materials chemistry (synthesis and characterization)"),
    Sample("PMC7826147", "pmc7826147_drug_discovery.pdf",
           "Small-molecule drug discovery / medicinal chemistry"),
    Sample("PMC7551960", "pmc7551960_battery.pdf",
           "Lithium-ion / next-generation battery materials"),
    Sample("PMC7037107", "pmc7037107_materials_chemistry.pdf",
           "Functional materials chemistry (synthesis and characterization)"),
]


def _print(msg: str) -> None:
    """Print ASCII-only progress text (Windows cp1252 consoles choke on non-ASCII)."""
    print(msg, flush=True)


def _resolve_package(pmcid: str, timeout: int = 30) -> Optional[tuple[str, str]]:
    """Resolve a PMCID to its OA package via ``oa.fcgi``.

    Args:
        pmcid: The PubMed Central id.
        timeout: Per-request timeout in seconds.

    Returns:
        A ``(format, href)`` tuple (``format`` is ``"pdf"`` or ``"tgz"``), or
        ``None`` if the article is not in the OA subset / the service errored.
    """
    import re
    import urllib.request

    url = OA_SERVICE.format(pmcid=pmcid)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml = resp.read().decode("utf-8", "replace")
    if re.search(r"<error\b", xml):
        return None
    links = dict(
        (fmt, href)
        for fmt, href in re.findall(r'<link[^>]*format="([^"]+)"[^>]*href="([^"]+)"', xml)
    )
    if "pdf" in links:
        return "pdf", links["pdf"]
    if "tgz" in links:
        return "tgz", links["tgz"]
    return None


def _download_bytes(url: str, timeout: int = 90) -> bytes:
    """Download ``url`` (FTP or HTTP), trying an HTTPS mirror for ftp:// links."""
    import urllib.request

    candidates = [url]
    if url.startswith("ftp://ftp.ncbi.nlm.nih.gov/"):
        candidates.append(url.replace("ftp://ftp.ncbi.nlm.nih.gov/", "https://ftp.ncbi.nlm.nih.gov/"))
    last_exc: Optional[Exception] = None
    for candidate in candidates:
        try:
            req = urllib.request.Request(candidate, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - try the next candidate
            last_exc = exc
    raise last_exc if last_exc else OSError(f"could not download {url}")


def _pdf_from_package(fmt: str, blob: bytes) -> Optional[bytes]:
    """Return PDF bytes from a downloaded package (direct PDF or first PDF in a tgz)."""
    if fmt == "pdf":
        return blob if blob[:5].startswith(b"%PDF") else None
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        pdf_members = [m for m in tar.getmembers() if m.name.lower().endswith(".pdf")]
        if not pdf_members:
            return None
        extracted = tar.extractfile(pdf_members[0])
        if extracted is None:
            return None
        data = extracted.read()
        return data if data[:5].startswith(b"%PDF") else None


def fetch_one(sample: Sample, out_dir: Path) -> bool:
    """Download a single sample PDF if it is not already present (best-effort).

    Args:
        sample: The article to fetch.
        out_dir: Directory to write the PDF into (created if missing).

    Returns:
        ``True`` if the PDF is present on disk after the call, else ``False``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / sample.filename
    if target.exists() and target.stat().st_size > 0:
        _print(f"[skip] {sample.filename} already exists ({target.stat().st_size} bytes)")
        return True

    _print(f"[get ] {sample.pmcid} -> {sample.filename}")
    _print(f"       {sample.title}")
    try:
        resolved = _resolve_package(sample.pmcid)
        if resolved is None:
            _print(f"[warn] {sample.pmcid} not in the PMC OA subset (no package link); skipping")
            return False
        fmt, href = resolved
        blob = _download_bytes(href)
        pdf = _pdf_from_package(fmt, blob)
        if pdf is None:
            _print(f"[warn] {sample.pmcid}: package had no usable PDF; skipping")
            return False
        target.write_bytes(pdf)
        _print(f"[ok  ] saved {sample.filename} ({len(pdf)} bytes)")
        return True
    except Exception as exc:  # noqa: BLE001 - network is best-effort
        _print(f"[warn] failed to fetch {sample.pmcid}: {type(exc).__name__}: {exc}")
        return False


def fetch_all(out_dir: Path) -> int:
    """Fetch every curated sample into ``out_dir`` (idempotent, best-effort).

    Args:
        out_dir: Destination directory for the downloaded PDFs.

    Returns:
        The number of samples present on disk after the run.
    """
    _print("LitGraph sample fetcher - PMC Open Access (CC-BY) chemistry/materials papers")
    _print("Attribution: each PDF is (C) its respective authors, licensed CC-BY.")
    _print("See data/README.md for the per-article attribution + license requirement.")
    _print("You may substitute your own CC-BY PDFs in this directory.")
    _print("-" * 72)

    present = sum(1 for sample in SAMPLES if fetch_one(sample, out_dir))

    _print("-" * 72)
    _print(f"Done: {present}/{len(SAMPLES)} sample PDF(s) available in {out_dir}")
    if present < len(SAMPLES):
        _print(
            "Note: some articles were skipped (not in the OA subset, or your "
            "network blocks FTP/HTTPS to NCBI). The pipeline does not depend on "
            "these specific files - drop any CC-BY PDF into this folder instead."
        )
    return present


def main() -> None:
    """CLI entry point: parse ``--out-dir`` and fetch all samples."""
    parser = argparse.ArgumentParser(
        description="Download CC-BY open-access chemistry/materials PDFs into data/pdfs/."
    )
    default_out = Path(__file__).resolve().parent / "pdfs"
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out,
        help=f"Destination directory for PDFs (default: {default_out}).",
    )
    args = parser.parse_args()
    fetch_all(args.out_dir)


if __name__ == "__main__":
    main()
