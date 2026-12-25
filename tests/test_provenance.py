"""Citation provenance: tracing a report's links back to what the tools returned.

The URL matching is tested against the forms real reports actually use -- PMC's two hosts,
DOIs behind publisher pages, arXiv's abs/pdf pair -- because a missed match reads as a
made-up citation, and a false match would hide one.
"""

import json

import pytest

from research_agent.provenance import (
    MAX_UNTRACED_IN_META,
    CitationAudit,
    SourceLedger,
    Tier,
    audit_citations,
    extract_urls,
    url_keys,
)
from research_agent.tools.downloads import download_pdfs
from research_agent.tools.extract import web_extract
from research_agent.tools.search import web_search
from research_agent.workspace import RunWorkspace, activate


def same_source(a: str, b: str) -> bool:
    return bool(url_keys(a) & url_keys(b))


# --- matching ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "a,b",
    [
        ("https://example.org/paper", "http://www.example.org/paper/"),
        ("https://example.org/paper#results",
         "https://example.org/paper?utm_source=x&utm_medium=y"),
        ("https://example.org/p?b=2&a=1", "https://example.org/p?a=1&b=2"),
        ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5001999/",
         "https://pmc.ncbi.nlm.nih.gov/articles/PMC5001999"),
        ("https://doi.org/10.3389/fendo.2024.1373426",
         "https://www.frontiersin.org/journals/endocrinology/articles/"
         "10.3389/fendo.2024.1373426/full"),
        ("https://link.springer.com/content/pdf/10.1007/s11930-023-00380-z.pdf",
         "https://link.springer.com/article/10.1007/s11930-023-00380-z"),
        ("https://arxiv.org/abs/2401.12345v2", "http://arxiv.org/pdf/2401.12345.pdf"),
        ("https://pubmed.ncbi.nlm.nih.gov/8638359/", "https://www.ncbi.nlm.nih.gov/pubmed/8638359"),
        ("https://europepmc.org/abstract/MED/8638359", "https://pubmed.ncbi.nlm.nih.gov/8638359"),
    ],
)
def test_one_source_at_two_addresses_matches(a, b):
    assert same_source(a, b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("https://arxiv.org/abs/2401.12345", "https://arxiv.org/abs/2401.1234"),
        ("https://doi.org/10.1000/abc", "https://doi.org/10.1000/abd"),
        ("https://pmc.ncbi.nlm.nih.gov/articles/PMC5001999",
         "https://pmc.ncbi.nlm.nih.gov/articles/PMC5001992"),
        ("https://example.org/p?id=1", "https://example.org/p?id=2"),
        ("https://example.org/a", "https://example.com/a"),
    ],
)
def test_different_sources_do_not_match(a, b):
    """A false match would pass off a made-up citation as a retrieved one."""
    assert not same_source(a, b)


@pytest.mark.parametrize("url", ["ftp://example.org/x", "mailto:a@b.org", "https://", "", "text"])
def test_anything_but_a_web_address_has_no_keys(url):
    assert url_keys(url) == set()


# --- finding the citations in a report ----------------------------------------------

def test_markdown_links_and_bare_urls_are_both_citations():
    text = (
        "See [Smith 2021](https://a.org/x) and https://b.org/y. Also <https://c.org/z>, "
        "(https://d.org/w), **https://e.org/v** and | https://f.org/u |."
    )
    assert extract_urls(text) == [
        "https://a.org/x", "https://b.org/y", "https://c.org/z",
        "https://d.org/w", "https://e.org/v", "https://f.org/u",
    ]


def test_balanced_parentheses_stay_part_of_the_url():
    text = (
        "[Noise](https://en.wikipedia.org/wiki/Noise_(electronics)) and "
        '[t](https://a.org/x "Title")'
    )
    assert extract_urls(text) == [
        "https://en.wikipedia.org/wiki/Noise_(electronics)",
        "https://a.org/x",
    ]


def test_a_url_cited_twice_is_listed_once():
    assert extract_urls("[a](https://a.org/x) ... [again](https://a.org/x)") == ["https://a.org/x"]


# --- the ledger --------------------------------------------------------------------

def test_a_closer_look_promotes_and_nothing_demotes():
    ledger = SourceLedger()
    ledger.record(["https://a.org/x"], Tier.MENTIONED)
    ledger.record(["https://a.org/x/"], Tier.READ)
    ledger.record(["https://a.org/x"], Tier.FOUND)
    assert ledger.tier_of("http://www.a.org/x") is Tier.READ
    assert ledger.tier_of("https://b.org/y") is None


def test_the_ledger_ignores_what_is_not_a_web_address():
    ledger = SourceLedger()
    ledger.record([None, "", "ftp://a.org/x"], Tier.READ)
    assert len(ledger) == 0


def test_the_ledger_saves_closest_read_first(tmp_path):
    ledger = SourceLedger()
    ledger.record(["https://a.org/mentioned"], Tier.MENTIONED)
    ledger.record(["https://a.org/read"], Tier.READ)
    ledger.save(tmp_path / "sources.json")
    saved = json.loads((tmp_path / "sources.json").read_text(encoding="utf-8"))
    assert list(saved.items()) == [
        ("https://a.org/read", "read"), ("https://a.org/mentioned", "mentioned"),
    ]


# --- the audit ---------------------------------------------------------------------

def test_the_audit_counts_each_source_once_by_tier():
    ledger = SourceLedger()
    ledger.record(["https://a.org/x"], Tier.READ)
    ledger.record(["https://b.org/y"], Tier.FOUND)
    ledger.record(["https://c.org/z"], Tier.MENTIONED)
    report = (
        "[A](https://a.org/x) and [A again](https://a.org/x/), [B](https://b.org/y), "
        "[C](https://c.org/z), [D](https://d.org/made-up)"
    )
    audit = audit_citations(report, ledger)
    assert (audit.cited, audit.read, audit.found, audit.mentioned) == (4, 1, 1, 1)
    assert audit.untraced == ["https://d.org/made-up"]
    assert audit.traced == 3 and not audit.verified


def test_run_json_gets_every_count_but_a_clipped_list():
    audit = CitationAudit(cited=30, untraced=[f"https://x.org/{i}" for i in range(30)])
    meta = audit.as_meta()
    assert meta["untraced"] == 30
    assert len(meta["untraced_urls"]) == MAX_UNTRACED_IN_META


# --- the tools record what they returned --------------------------------------------

class FakeTavily:
    def search(self, **kwargs):
        return {
            "results": [
                {
                    "title": "A paper",
                    "url": "https://arxiv.org/abs/2401.12345",
                    "content": "As reported in https://ref.org/cited-in-snippet.",
                    "score": 0.9,
                }
            ]
        }

    def extract(self, urls, **kwargs):
        return {
            "results": [{"url": urls[0], "raw_content": "Body linking https://ref.org/in-body"}],
            "failed_results": [{"url": urls[1], "error": "403"}],
        }


@pytest.fixture
def run(tmp_path, monkeypatch):
    fake = FakeTavily()
    monkeypatch.setattr("research_agent.tools.search._get_tavily_client", lambda: fake)
    monkeypatch.setattr("research_agent.tools.extract._get_tavily_client", lambda: fake)
    workspace = RunWorkspace(tmp_path)
    with activate(workspace):
        yield workspace


@pytest.mark.asyncio
async def test_search_results_are_found_and_their_snippet_links_mentioned(run):
    await web_search.handler({"query": "q"})
    assert run.sources.tier_of("https://arxiv.org/abs/2401.12345") is Tier.FOUND
    assert run.sources.tier_of("https://ref.org/cited-in-snippet") is Tier.MENTIONED


@pytest.mark.asyncio
async def test_only_what_extract_returned_counts_as_read(run):
    await web_extract.handler({"urls": ["https://a.org/read", "https://a.org/paywalled"]})
    assert run.sources.tier_of("https://a.org/read") is Tier.READ
    assert run.sources.tier_of("https://a.org/paywalled") is None
    assert run.sources.tier_of("https://ref.org/in-body") is Tier.MENTIONED


@pytest.mark.asyncio
async def test_only_pdfs_that_downloaded_are_recorded(run, monkeypatch):
    async def fake_download(client, url, dest_dir):
        return f"saved x.pdf (1 KB)  <- {url}" if "good" in url else f"failed (HTTP 404): {url}"

    monkeypatch.setattr("research_agent.tools.downloads._download_one", fake_download)
    await download_pdfs.handler({"urls": ["https://a.org/good.pdf", "https://a.org/bad.pdf"]})
    assert run.sources.tier_of("https://a.org/good.pdf") is Tier.FOUND
    assert run.sources.tier_of("https://a.org/bad.pdf") is None


@pytest.mark.asyncio
async def test_outside_a_run_recording_is_a_silent_no_op(monkeypatch):
    """Stages 1-3 have no run, and their tools must work exactly as before."""
    monkeypatch.setattr("research_agent.tools.search._get_tavily_client", lambda: FakeTavily())
    result = await web_search.handler({"query": "q"})
    assert not result.get("is_error")
    assert "https://arxiv.org/abs/2401.12345" in result["content"][0]["text"]
