"""Which sources count as credible, and how to find the PDF behind a result.

Pure functions over URLs -- no I/O, no SDK, no configuration. That keeps the ranking
heuristic cheap to test and cheap to reason about, which matters because it is the only
thing standing between the agent and a report cited to content farms.
"""

import re
from urllib.parse import urlparse

# Journals, preprint servers, indexes and public-health bodies. Results from these hosts
# are flagged (and, with scholarly_only, are the only hosts searched).
CREDIBLE_DOMAINS = [
    "arxiv.org",
    "biorxiv.org",
    "medrxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "europepmc.org",
    "semanticscholar.org",
    "openreview.net",
    "ssrn.com",
    "nature.com",
    "science.org",
    "cell.com",
    "pnas.org",
    "thelancet.com",
    "nejm.org",
    "bmj.com",
    "jamanetwork.com",
    "sciencedirect.com",
    "link.springer.com",
    "onlinelibrary.wiley.com",
    "journals.plos.org",
    "frontiersin.org",
    "mdpi.com",
    "tandfonline.com",
    "academic.oup.com",
    "jstor.org",
    "cochranelibrary.com",
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "nih.gov",
    "who.int",
    "cdc.gov",
    # Cross-field bodies -- the list above skews science/health, which under-serves an
    # agent that also researches economics, policy, law and history.
    "nber.org",
    "oecd.org",
    "worldbank.org",
    "imf.org",
    "un.org",
    "europa.eu",
    "iea.org",
    "brookings.edu",
    "rand.org",
    "pewresearch.org",
    "nationalarchives.gov.uk",
    "loc.gov",
]

# Whole-TLD heuristic: universities, government bodies and international organisations
# are credible in every field, and enumerating them by hostname is hopeless.
CREDIBLE_SUFFIXES = (".edu", ".gov", ".ac.uk", ".edu.au", ".int", ".gov.uk")

def _host_of(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def _is_credible(url: str) -> bool:
    host = _host_of(url)
    if host.endswith(CREDIBLE_SUFFIXES):
        return True
    return any(host == d or host.endswith("." + d) for d in CREDIBLE_DOMAINS)


def _pdf_url_for(url: str) -> str | None:
    """Return a direct PDF URL for ``url``, or None if it doesn't point at a PDF.

    Most matches are literal ``.pdf`` paths. arXiv is special-cased because search
    engines return the abstract page, which has a PDF sibling at a predictable path.
    """
    parsed = urlparse(url)
    path = parsed.path
    lower = path.lower()

    if lower.endswith(".pdf"):
        return url

    if _host_of(url) == "arxiv.org":
        match = re.match(r"^/(?:abs|pdf)/(.+?)(?:\.pdf)?/?$", path)
        if match:
            return f"https://arxiv.org/pdf/{match.group(1)}"

    if "/pdf/" in lower or lower.endswith("/pdf"):
        return url

    return None
