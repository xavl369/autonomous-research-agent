"""The download_pdfs tool: archive the primary material a report rests on."""

import asyncio
import hashlib
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
from claude_agent_sdk import tool

from ..config import DOWNLOAD_CONCURRENCY, DOWNLOAD_HEADERS, MAX_PDF_BYTES
from ..provenance import Tier
from ..workspace import active_workspace
from .network import PublicOnlyTransport


def _filename_for(url: str) -> str:
    """Build a safe, collision-resistant ``papers/`` filename from a URL."""
    name = Path(unquote(urlparse(url).path)).name
    # Strip only a real .pdf suffix -- Path.stem would eat the ".12345" of an
    # arXiv id like 2401.12345 and collapse unrelated papers onto one name.
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")[:80] or "paper"
    # A short URL hash keeps two papers with the same stem (e.g. every arXiv "pdf")
    # from overwriting each other, and makes re-downloads idempotent.
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    return f"{stem}-{digest}.pdf"


async def _download_one(client: httpx.AsyncClient, url: str, dest_dir: Path) -> str:
    """Fetch a single PDF into ``dest_dir`` and return a one-line status."""
    if urlparse(url).scheme not in ("http", "https"):
        return f"skipped (not an http(s) URL): {url}"

    destination = dest_dir / _filename_for(url)
    if destination.exists():
        return f"already downloaded: {destination.name}  <- {url}"

    try:
        async with client.stream("GET", url) as response:
            response.raise_for_status()

            content_type = response.headers.get("content-type", "")
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
                total += len(chunk)
                if total > MAX_PDF_BYTES:
                    return f"skipped (larger than {MAX_PDF_BYTES // 1024 // 1024} MB): {url}"

            body = b"".join(chunks)
    except httpx.HTTPStatusError as exc:
        return f"failed (HTTP {exc.response.status_code}): {url}"
    except Exception as exc:
        return f"failed ({type(exc).__name__}: {exc}): {url}"

    # Content-type lies often enough that the magic bytes are the real check --
    # a paywall or cookie wall usually returns an HTML page with a 200.
    if not body.startswith(b"%PDF"):
        return f"skipped (not a PDF; content-type {content_type or 'unknown'}): {url}"

    # Write-then-rename, because parallel sub-researchers share this folder and two of
    # them can reach for the same URL at the same moment. os.replace is atomic, so the
    # loser of that race overwrites with identical bytes rather than leaving a torn file
    # that later reads as a corrupt PDF.
    staging = destination.with_name(f".{destination.name}.{os.urandom(4).hex()}.part")
    try:
        staging.write_bytes(body)
        os.replace(staging, destination)
    except OSError as exc:
        staging.unlink(missing_ok=True)
        return f"failed (writing {destination.name}: {exc}): {url}"
    return f"saved {destination.name} ({total // 1024} KB)  <- {url}"


@tool(
    "download_pdfs",
    "Download PDFs to the local ./papers folder. Pass the PDF URLs reported by web_search. "
    "Non-PDF responses (paywalls, HTML landing pages) are skipped, and URLs already "
    "downloaded are not fetched again.",
    {
        "type": "object",
        "properties": {
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Direct PDF URLs to download.",
            }
        },
        "required": ["urls"],
    },
)
async def download_pdfs(args: dict) -> dict:
    urls: list[str] = [u for u in dict.fromkeys(args.get("urls") or []) if u]
    if not urls:
        return {
            "content": [{"type": "text", "text": "No URLs supplied."}],
            "is_error": True,
        }

    papers_dir = active_workspace().papers_dir
    papers_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)

    async with httpx.AsyncClient(
        transport=PublicOnlyTransport(),
        follow_redirects=True,
        timeout=60.0,
        headers=DOWNLOAD_HEADERS,
    ) as client:

        async def guarded(url: str) -> str:
            async with semaphore:
                return await _download_one(client, url, papers_dir)

        statuses = await asyncio.gather(*(guarded(u) for u in urls))

    archived = [u for u, s in zip(urls, statuses) if s.startswith(("saved", "already"))]
    # A PDF that downloaded demonstrably exists, even if the agent never read it.
    active_workspace().record_sources(archived, Tier.FOUND)
    saved = len(archived)
    header = f"{saved}/{len(urls)} PDF(s) available in {papers_dir}:"
    return {
        "content": [{"type": "text", "text": "\n".join([header, *statuses])}],
        "is_error": saved == 0,
    }
