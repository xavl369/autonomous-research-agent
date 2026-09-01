"""The tool layer: URL heuristics, filename safety, and the PDF download path.

These are the functions that handle untrusted input -- model-chosen filenames and
arbitrary URLs from search results -- so they are tested against the hostile cases
explicitly, not just the happy path.
"""

import asyncio
import re
from pathlib import Path

import httpx
import pytest

from research_agent.tools.credibility import _is_credible, _pdf_url_for
from research_agent.tools.downloads import _download_one, _filename_for
from research_agent.tools.reports import _safe_report_name


# --- filename safety ---------------------------------------------------------------

@pytest.mark.parametrize(
    "supplied",
    ["../../evil.md", "/etc/passwd", r"C:\Windows\system32\x.md", "sub/dir/x.md",
     "....//....//x.md", r"..\..\x.md"],
)
def test_report_names_cannot_escape_their_directory(supplied):
    """The model chooses this string, so it is untrusted input."""
    safe = _safe_report_name(supplied)
    assert "/" not in safe and "\\" not in safe
    assert not safe.startswith(".")
    assert Path(safe).name == safe


def test_report_name_gains_an_extension_and_is_bounded():
    assert _safe_report_name("no-extension").endswith(".md")
    assert _safe_report_name("").endswith(".md")
    assert len(_safe_report_name("a" * 500 + ".md")) <= 120


def test_report_name_keeps_a_reasonable_name_intact():
    assert _safe_report_name("congestion-pricing-20260901.md") == "congestion-pricing-20260901.md"


# --- URL heuristics ----------------------------------------------------------------

def test_arxiv_abstract_pages_resolve_to_their_pdf_sibling():
    assert _pdf_url_for("https://arxiv.org/abs/2401.12345") == "https://arxiv.org/pdf/2401.12345"


@pytest.mark.parametrize("url", ["https://example.com/paper.pdf", "https://x.org/pdf/thing"])
def test_pdf_urls_are_recognised(url):
    assert _pdf_url_for(url) == url


def test_non_pdf_urls_are_not_invented():
    assert _pdf_url_for("https://example.com/article") is None


@pytest.mark.parametrize(
    "url,credible",
    [("https://nature.com/articles/x", True),
     ("https://cam.ac.uk/paper", True),        # whole-TLD heuristic
     ("https://cdc.gov/report", True),
     ("https://nber.org/papers/w1", True),     # cross-field body
     ("https://contentfarm.example/post", False)],
)
def test_credibility_flags(url, credible):
    assert _is_credible(url) is credible


def test_arxiv_ids_are_not_truncated_into_a_shared_filename():
    """Path.stem would eat the '.12345' and collapse unrelated papers onto one name."""
    name = _filename_for("https://arxiv.org/pdf/2401.12345")
    assert name.startswith("2401.12345-")


def test_filenames_are_url_unique():
    a = _filename_for("https://a.example/paper.pdf")
    b = _filename_for("https://b.example/paper.pdf")
    assert a != b, "same-stem papers from different URLs must not collide"


# --- downloading -------------------------------------------------------------------

PDF = b"%PDF-1.4\n" + b"payload" * 1000
HTML = b"<html><body>Please sign in to continue</body></html>"


async def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("slow.pdf"):
        await asyncio.sleep(0.05)  # widen the window for the race test
        return httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})
    if path.endswith("paywall.pdf"):
        # A cookie wall commonly returns HTML with a 200 and a plausible header.
        return httpx.Response(200, content=HTML, headers={"content-type": "application/pdf"})
    if path.endswith("missing.pdf"):
        return httpx.Response(404)
    return httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})


@pytest.fixture
def client():
    return httpx.AsyncClient(transport=httpx.MockTransport(_handler), follow_redirects=True)


@pytest.mark.asyncio
async def test_a_real_pdf_is_saved_intact(client, tmp_path):
    async with client:
        url = "https://example.test/papers/good.pdf"
        assert (await _download_one(client, url, tmp_path)).startswith("saved")
        assert (tmp_path / _filename_for(url)).read_bytes() == PDF


@pytest.mark.asyncio
async def test_redownloading_short_circuits(client, tmp_path):
    async with client:
        url = "https://example.test/papers/good.pdf"
        await _download_one(client, url, tmp_path)
        assert (await _download_one(client, url, tmp_path)).startswith("already downloaded")


@pytest.mark.asyncio
async def test_html_behind_a_pdf_content_type_is_rejected(client, tmp_path):
    """Magic bytes, not the header: the header lies often enough to be useless."""
    async with client:
        status = await _download_one(client, "https://example.test/a/paywall.pdf", tmp_path)
    assert status.startswith("skipped (not a PDF")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,prefix",
    [("https://example.test/a/missing.pdf", "failed (HTTP 404)"),
     ("file:///etc/passwd", "skipped (not an http(s) URL)")],
)
async def test_bad_urls_are_reported_not_raised(client, tmp_path, url, prefix):
    async with client:
        assert (await _download_one(client, url, tmp_path)).startswith(prefix)


@pytest.mark.asyncio
async def test_concurrent_downloads_of_one_url_leave_one_intact_file(client, tmp_path):
    """Parallel sub-researchers share a folder and can want the same URL at once.

    Without the write-then-rename this leaves a torn file that later reads as corrupt.
    """
    url = "https://example.test/papers/slow.pdf"
    async with client:
        statuses = await asyncio.gather(*(_download_one(client, url, tmp_path) for _ in range(6)))

    assert all(s.startswith(("saved", "already")) for s in statuses)
    assert (tmp_path / _filename_for(url)).read_bytes() == PDF
    assert len(list(tmp_path.glob("slow*"))) == 1
    assert list(tmp_path.glob(".*part")) == [], "staging files must not survive"
