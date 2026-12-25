"""Citation provenance: which of a report's links trace back to something the agent retrieved.

The completion gate proves a report exists. This proves something narrower and just as
objective: that every URL the report cites turned up in a tool result during the run. On
the page a made-up citation looks exactly like a real one, and a reader cannot check a
link that traces to nothing the agent retrieved -- so the check is a set lookup against
what the tools actually returned, not a judgement asked of a model.

The tools record into a ``SourceLedger`` held by the active run (see ``workspace``); the
gate audits the finished report against it. Everything here is pure except
``SourceLedger.save``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit


class Tier(IntEnum):
    """How close the agent got to a source. A URL keeps the highest tier it reached."""

    MENTIONED = 1  # appeared inside a snippet or document the agent was shown
    FOUND = 2  # a search result, its PDF sibling, or a PDF that actually downloaded
    READ = 3  # web_extract returned its content


# run.json is read by the UI on every rerun; a report with hundreds of bad links should not
# bloat it. The count is always exact -- only the list is clipped.
MAX_UNTRACED_IN_META = 20

_TRACKING_PARAMS = {"fbclid", "gclid", "mc_cid", "mc_eid"}

# The same paper is reachable at many addresses: doi.org and the publisher, PMC's old and
# new hosts, arXiv's abs/ and pdf/ pages. Scholarly identifiers let those match each other,
# which is what keeps a correct citation from reading as untraced over a cosmetic difference.
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s?#\"'<>]+)", re.IGNORECASE)
_DOI_SUFFIX = re.compile(
    r"(?:/(?:full|abstract|pdf|epdf|html|fulltext|summary)|\.pdf)$", re.IGNORECASE
)
_PMC = re.compile(r"\bPMC(\d{5,9})\b", re.IGNORECASE)
_PUBMED = re.compile(r"^(?:pubmed\.ncbi\.nlm\.nih\.gov/|ncbi\.nlm\.nih\.gov/pubmed/)(\d+)$")
_EUROPEPMC_MED = re.compile(r"^europepmc\.org/(?:abstract|article)/med/(\d+)$", re.IGNORECASE)
_ARXIV = re.compile(
    r"^(?:export\.)?arxiv\.org/(?:abs|pdf|html)/"
    r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?(?:\.pdf)?$",
    re.IGNORECASE,
)

# Characters that end a URL in running text or markdown. ``]`` ends a link label, ``|`` a
# table cell; quotes and angle brackets delimit autolinks and titles.
_URL = re.compile(r"https?://[^\s<>\"'`|\]]+", re.IGNORECASE)
_TRAILING = ".,;:!?*~"


def _canonical(host: str, path: str, query: str) -> str:
    """Scheme, ``www.``, trailing slash, fragment and tracking parameters are cosmetic."""
    params = sorted(
        (k, v)
        for k, v in parse_qsl(query, keep_blank_values=True)
        if not (k.lower().startswith("utm_") or k.lower() in _TRACKING_PARAMS)
    )
    key = f"url:{host}{path}"
    return f"{key}?{urlencode(params)}" if params else key


def _doi(text: str) -> str | None:
    match = _DOI.search(text)
    if not match:
        return None
    doi = match.group(1).rstrip(_TRAILING)
    # Publishers hang views off the DOI (/full, /pdf, .pdf); strip them all, repeatedly.
    while True:
        trimmed = _DOI_SUFFIX.sub("", doi)
        if trimmed == doi:
            return doi.lower()
        doi = trimmed


def url_keys(url: str) -> set[str]:
    """Every key under which ``url`` can match another address for the same source.

    Two URLs refer to the same source when their key sets intersect. Anything that is not
    an http(s) URL with a host has no keys, and so can never be traced.
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return set()
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return set()

    host = parts.hostname.lower()
    if host.startswith("www."):
        host = host[4:]
    path = unquote(parts.path).rstrip("/")
    keys = {_canonical(host, path, parts.query)}

    location = host + path
    if doi := _doi(unquote(f"{path}?{parts.query}")):
        keys.add(f"doi:{doi}")
    if pmc := _PMC.search(path):
        keys.add(f"pmc:{pmc.group(1)}")
    if pmid := (_PUBMED.match(location) or _EUROPEPMC_MED.match(location)):
        keys.add(f"pmid:{pmid.group(1)}")
    if arxiv := _ARXIV.match(location):
        keys.add(f"arxiv:{arxiv.group(1).lower()}")
    return keys


def _trim(url: str) -> str:
    """Drop sentence punctuation and markdown syntax that the URL pattern swallowed."""
    while url:
        if url[-1] in _TRAILING:
            url = url[:-1]
        elif url[-1] == ")" and url.count(")") > url.count("("):
            # The close of a markdown link or a parenthetical, not part of the URL. A
            # balanced pair -- Wikipedia's Foo_(bar) -- is kept.
            url = url[:-1]
        else:
            break
    return url


def extract_urls(text: str) -> list[str]:
    """Every http(s) URL in ``text``, in order of first appearance, without duplicates.

    Covers markdown link targets, autolinks and bare URLs alike, since all of them are
    citations as far as a reader is concerned.
    """
    urls: dict[str, None] = {}
    for match in _URL.finditer(text or ""):
        url = _trim(match.group(0))
        if url_keys(url):
            urls.setdefault(url, None)
    return list(urls)


class SourceLedger:
    """Every URL the tools showed the agent during one run, at the highest tier it reached."""

    def __init__(self) -> None:
        self._by_url: dict[str, Tier] = {}
        self._by_key: dict[str, Tier] = {}

    def record(self, urls: Iterable[str | None], tier: Tier) -> None:
        """Note ``urls`` at ``tier``. A source is promoted by a closer look, never demoted."""
        for url in urls:
            keys = url_keys(url) if url else set()
            if not keys:
                continue
            if tier > self._by_url.get(url, 0):
                self._by_url[url] = tier
            for key in keys:
                if tier > self._by_key.get(key, 0):
                    self._by_key[key] = tier

    def tier_of(self, url: str) -> Tier | None:
        """How close the agent got to ``url`` -- or None if nothing it retrieved matches."""
        tiers = [self._by_key[k] for k in url_keys(url) if k in self._by_key]
        return max(tiers) if tiers else None

    def __len__(self) -> int:
        return len(self._by_url)

    def save(self, path: Path) -> None:
        """Write the ledger as ``{url: tier}``, closest-read first, for later inspection."""
        ordered = sorted(self._by_url.items(), key=lambda item: (-item[1], item[0]))
        data = {url: tier.name.lower() for url, tier in ordered}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class CitationAudit:
    """How a report's citations trace back to the run's ledger. Advisory, not a gate."""

    cited: int = 0
    read: int = 0
    found: int = 0
    mentioned: int = 0
    untraced: list[str] = field(default_factory=list)

    @property
    def traced(self) -> int:
        return self.cited - len(self.untraced)

    @property
    def verified(self) -> bool:
        return not self.untraced

    def as_meta(self) -> dict[str, Any]:
        """The compact form stored in run.json."""
        return {
            "cited": self.cited,
            "read": self.read,
            "found": self.found,
            "mentioned": self.mentioned,
            "untraced": len(self.untraced),
            "untraced_urls": self.untraced[:MAX_UNTRACED_IN_META],
        }


def audit_citations(report_text: str, ledger: SourceLedger) -> CitationAudit:
    """Classify every source the report cites by how close the agent got to it.

    A source counts once however many times it is linked -- inline and again in the
    Sources list, or under PMC's old and new hosts.
    """
    audit = CitationAudit()
    seen: set[str] = set()
    for url in extract_urls(report_text):
        keys = url_keys(url)
        if keys & seen:
            continue
        seen |= keys
        audit.cited += 1
        tier = ledger.tier_of(url)
        if tier is None:
            audit.untraced.append(url)
        elif tier is Tier.READ:
            audit.read += 1
        elif tier is Tier.FOUND:
            audit.found += 1
        else:
            audit.mentioned += 1
    return audit
