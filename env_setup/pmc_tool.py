"""Europe PMC full-text tool: fetch one open-access PubMed Central article and parse its JATS XML.

Offered to agents as ``europe_pmc_fulltext`` when ``tools.europe_pmc.enabled`` is true. Every HTTP
request goes through ``_get``, so tests can replace it.
"""

import json
import re
from typing import Any
from xml.etree import ElementTree as ET

import requests
from pydantic import BaseModel, ConfigDict, Field

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"

# Hits scanned when a DOI or PMID is looked up.
_ID_SEARCH_PAGE_SIZE = 5
_PMCID_RE = re.compile(r"^PMC\d+$")
# The parsed text fields counted against max_chars, in the order they are kept.
_CAPPED_FIELDS = (
    "title",
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusion",
)

# ---------------- parsing helpers (namespace-safe) ----------------


def _preclean(xml: str) -> str:
    """Remove problematic DOCTYPE declarations to make XML parsing tolerant.

    Args:
        xml: Raw XML string to sanitize.

    Returns:
        XML string with DOCTYPE removed.
    """
    # Be tolerant to DOCTYPE/odd PIs
    xml = re.sub(r"<!DOCTYPE[^>]*>", "", xml, flags=re.IGNORECASE)
    return xml


def _strip_tree_namespaces(root: ET.Element) -> None:
    """Strip namespaces from tags/attributes in-place for easier traversal.

    Args:
        root: Root element of the parsed XML tree.
    """
    for elem in root.iter():
        if "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]
        elif ":" in elem.tag:
            elem.tag = elem.tag.split(":", 1)[1]
        new_attrib = {}
        for k, v in elem.attrib.items():
            if "}" in k:
                k = k.split("}", 1)[1]
            elif ":" in k:
                k = k.split(":", 1)[1]
            new_attrib[k] = v
        elem.attrib.clear()
        elem.attrib.update(new_attrib)


def _text(node: ET.Element | None) -> str:
    """Flatten an element's text content, collapsing whitespace.

    Args:
        node: Element to extract text from.

    Returns:
        Normalized text string; empty if node is None.
    """
    if node is None:
        return ""
    txt = "".join(node.itertext())
    return re.sub(r"[ \t\r\f\v]+", " ", txt).strip()


def _join_paragraphs(elems: list[ET.Element]) -> str:
    """Join paragraph-like elements into a double-newline separated string.

    Args:
        elems: List of paragraph elements.

    Returns:
        Concatenated text with blank lines between non-empty paragraphs.
    """
    parts = []
    for e in elems:
        t = _text(e)
        if t:
            parts.append(t)
    return "\n\n".join(parts).strip()


def _normalize_title(s: str) -> str:
    """Lowercase and strip punctuation for section title comparison.

    Args:
        s: Raw title string.

    Returns:
        Normalized, alphanumeric + space-only title.
    """
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _classify_section(title: str) -> str:
    """Map section titles to coarse buckets.

    Args:
        title: Section title text.

    Returns:
        Bucket name such as 'methods', 'results', 'discussion', etc.
    """
    t = _normalize_title(title)
    if any(
        w in t
        for w in [
            "methods",
            "materials and methods",
            "participants",
            "experimental procedures",
            "methods and materials",
        ]
    ):
        return "methods"
    if "results" in t:
        return "results"
    if "discussion" in t or "general discussion" in t:
        return "discussion"
    if "conclusion" in t or "conclusions" in t:
        return "conclusion"
    if "introduction" in t or "background" in t or t == "intro":
        return "introduction"
    return "other"


def _collect_section_text(sec: ET.Element) -> tuple[str, str]:
    """Extract title and concatenated text for a JATS section element.

    Subsections are included in place, each under its own title.

    Args:
        sec: Section element (`<sec>`) node.

    Returns:
        Tuple of (section_title, section_text).
    """
    title_el = sec.find("./title")
    title = _text(title_el) or "Untitled section"
    blocks: list[str] = []
    for child in sec:
        if child.tag == "title":
            continue
        if child.tag == "sec":
            sub_title = _text(child.find("./title"))
            _, sub_text = _collect_section_text(child)
            if sub_text:
                blocks.append(f"{sub_title}\n\n{sub_text}" if sub_title else sub_text)
        elif child.tag in {"p", "disp-quote"}:
            blocks.append(_text(child))
        elif child.tag == "list":
            items = [_text(li) for li in child.findall("./list-item")]
            items = [i for i in items if i]
            if items:
                blocks.append("\n".join(f"- {i}" for i in items))
        elif child.tag in {"fig", "table-wrap"}:
            cap_txt = _text(child.find("./caption"))
            if cap_txt:
                blocks.append(f"[Figure/Table] {cap_txt}")
        else:
            maybe = _text(child)
            if maybe and len(maybe.split()) > 3:
                blocks.append(maybe)
    return title, "\n\n".join([b for b in blocks if b]).strip()


def _find_pub_date(meta: ET.Element) -> ET.Element | None:
    """Pick the article's publication date: electronic, then print, then the first listed.

    Args:
        meta: The ``article-meta`` element.

    Returns:
        The chosen ``pub-date`` element, or None if the article lists none.
    """
    for path in ('./pub-date[@pub-type="epub"]', './pub-date[@pub-type="ppub"]', "./pub-date"):
        found = meta.find(path)
        if found is not None:
            return found
    return None


def parse_jats(xml_str: str) -> dict[str, Any]:
    """Parse JATS XML into structured sections/metadata.

    Args:
        xml_str: Raw JATS XML string.

    Returns:
        Dictionary containing article metadata and section texts.
    """
    xml = _preclean(xml_str)
    root = ET.fromstring(xml)  # parse with namespaces intact
    _strip_tree_namespaces(root)  # now strip

    out: dict[str, Any] = {
        "metadata": {},
        "title": "",
        "abstract": "",
        "introduction": "",
        "methods": "",
        "results": "",
        "discussion": "",
        "conclusion": "",
        "other_sections": {},
    }

    meta = root.find("./front/article-meta")
    if meta is not None:
        for aid in meta.findall("./article-id"):
            t = (aid.attrib.get("pub-id-type") or "").lower()
            if t in {"pmcid", "pmid", "doi", "publisher-id"}:
                out["metadata"][t] = (aid.text or "").strip()

        jmeta = root.find("./front/journal-meta")
        if jmeta is not None:
            jtitle = jmeta.find("./journal-title-group/journal-title")
            if jtitle is not None:
                out["metadata"]["journal"] = _text(jtitle)

        pub_date = _find_pub_date(meta)
        if pub_date is not None:
            y = (pub_date.findtext("year") or "").strip()
            m = (pub_date.findtext("month") or "").strip()
            d = (pub_date.findtext("day") or "").strip()
            out["metadata"]["pub_date"] = "-".join([p for p in (y, m, d) if p])

    out["title"] = _text(root.find("./front/article-meta/title-group/article-title"))

    abstracts = meta.findall("./abstract") if meta is not None else []
    if abstracts:
        abs_texts = []
        for ab in abstracts:
            ps = ab.findall("./p")
            abs_texts.append(_join_paragraphs(ps) if ps else _text(ab))
        out["abstract"] = "\n\n".join([t for t in abs_texts if t]).strip()

    body = root.find("./body")
    if body is not None:
        for sec in body.findall("./sec"):
            sec_title, sec_text = _collect_section_text(sec)
            bucket = _classify_section(sec_title)
            if bucket == "other":
                out["other_sections"][sec_title] = (
                    out["other_sections"].get(sec_title, "")
                    + ("\n\n" if sec_title in out["other_sections"] else "")
                    + sec_text
                ).strip()
            else:
                out[bucket] = (out[bucket] + "\n\n" + sec_text).strip() if out[bucket] else sec_text

    out["other_sections"] = {k: v for k, v in out["other_sections"].items() if v.strip()}
    return out


def _cap_parsed(parsed: dict[str, Any], max_chars: int) -> tuple[dict[str, Any], bool]:
    """Cap the total length of the parsed text fields at ``max_chars``.

    Fields are kept in the order of ``_CAPPED_FIELDS``, then ``other_sections`` in document order.
    The field that crosses the cap is cut and later fields are dropped. Metadata is not counted.

    Args:
        parsed: Output of ``parse_jats``.
        max_chars: Most characters of text to keep.

    Returns:
        The capped copy, and whether any text was cut or dropped.
    """
    budget = max(0, int(max_chars))
    truncated = False
    out = dict(parsed)
    for field in _CAPPED_FIELDS:
        text = str(out.get(field) or "")
        if len(text) > budget:
            text = text[:budget]
            truncated = True
        out[field] = text
        budget -= len(text)
    others: dict[str, str] = {}
    for title, text in (parsed.get("other_sections") or {}).items():
        if len(text) > budget:
            text = text[:budget]
            truncated = True
        if text:
            others[title] = text
        budget -= len(text)
    out["other_sections"] = others
    return out, truncated


# ---------------- resolve/fetch helpers ----------------


def _get(url: str, params: dict[str, Any] | None, timeout: float) -> requests.Response:
    """Send one GET request to Europe PMC.

    Args:
        url: Request URL.
        params: Query parameters, encoded by ``requests``.
        timeout: Seconds before the request fails.

    Returns:
        The HTTP response, whatever its status.
    """
    return requests.get(url, params=params, timeout=timeout)


def _first_pmcid(query: str, page_size: int, timeout: float) -> str | None:
    """Search Europe PMC and return the PMCID of the first hit that has one.

    Args:
        query: Europe PMC search query.
        page_size: Number of hits to scan.
        timeout: Seconds before the request fails.

    Returns:
        The first PMCID among the hits, or None.

    Raises:
        RuntimeError: If the search responds with a non-200 status.
    """
    r = _get(
        f"{EPMC}/search",
        {"query": query, "format": "json", "pageSize": page_size},
        timeout,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Europe PMC search HTTP {r.status_code}")
    for hit in r.json().get("resultList", {}).get("result", []):
        if hit.get("pmcid"):
            return str(hit["pmcid"])
    return None


def _resolve_pmcid(
    *,
    pmcid: str | None,
    doi: str | None,
    pmid: str | None,
    query: str | None,
    page_size: int,
    timeout: float,
) -> str | None:
    """Resolve a PMCID from direct identifiers or a fallback open-access search.

    Args:
        pmcid: Explicit PMCID if known.
        doi: DOI used for lookup when PMCID absent.
        pmid: PMID used for lookup when PMCID absent.
        query: Open-access search query used when no identifier resolves.
        page_size: Number of open-access hits to scan for ``query``.
        timeout: Seconds before each request fails.

    Returns:
        PMCID string if found; otherwise None.
    """
    if pmcid:
        return pmcid
    if doi:
        found = _first_pmcid(f'DOI:"{doi.strip()}"', _ID_SEARCH_PAGE_SIZE, timeout)
        if found:
            return found
    if pmid:
        found = _first_pmcid(f"EXT_ID:{pmid.strip()} AND SRC:MED", _ID_SEARCH_PAGE_SIZE, timeout)
        if found:
            return found
    if query:
        return _first_pmcid(f"OPEN_ACCESS:Y AND ({query})", page_size, timeout)
    return None


def _normalize_pmcid(pmcid: str) -> str:
    """Return a PMCID in the form ``PMC1234567``, accepting a bare number or lower case.

    Args:
        pmcid: PMCID as the agent gave it.

    Returns:
        The normalized PMCID; the caller checks that it is well formed.
    """
    value = pmcid.strip().upper()
    return f"PMC{value}" if value.isdigit() else value


# ---------------- Pydantic args & tool ----------------


class EuropePMCFulltextArgs(BaseModel):
    """Fetch and parse the full text of one open-access PubMed Central article."""

    # Agents often write IDs as JSON numbers (a PMID of 31986264, a PMCID of 1234567).
    model_config = ConfigDict(coerce_numbers_to_str=True)

    pmcid: str | None = Field(default=None, description="PMCID like 'PMC1234567'")
    doi: str | None = Field(default=None, description="DOI, used to find the PMCID")
    pmid: str | None = Field(default=None, description="PubMed ID, used to find the PMCID")
    query: str | None = Field(
        default=None,
        description="Free-text search used when no ID is given; the first open-access hit is fetched",
    )


def _fulltext(
    *,
    pmcid: str | None,
    doi: str | None,
    pmid: str | None,
    query: str | None,
    page_size: int,
    max_chars: int,
    timeout: float,
) -> dict[str, Any]:
    """Resolve a PMCID, download its full text, parse the JATS and cap the text.

    Args:
        pmcid: Explicit PMCID to fetch.
        doi: DOI used for lookup if PMCID absent.
        pmid: PMID used for lookup if PMCID absent.
        query: Open-access search query used when no identifier resolves.
        page_size: Number of open-access hits to scan for ``query``.
        max_chars: Most characters of parsed text to return.
        timeout: Seconds before each request fails.

    Returns:
        The tool's result: ``status`` ``ok``, ``no_pmc_fulltext`` or ``error``, with its fields.
    """
    if not any((pmcid, doi, pmid, query)):
        return {"status": "error", "error": "give pmcid, doi, pmid or query"}
    if pmcid:
        pmcid = _normalize_pmcid(pmcid)
        if not _PMCID_RE.match(pmcid):
            return {"status": "error", "error": "pmcid must look like PMC1234567"}
    try:
        resolved = _resolve_pmcid(
            pmcid=pmcid,
            doi=doi,
            pmid=pmid,
            query=query,
            page_size=max(1, min(50, int(page_size))),
            timeout=timeout,
        )
        if not resolved:
            return {
                "status": "no_pmc_fulltext",
                "reason": "Could not find a PMCID for given inputs.",
            }

        source_url = f"{EPMC}/{resolved}/fullTextXML"
        r = _get(source_url, None, timeout)
        if r.status_code == 404:
            return {
                "status": "no_pmc_fulltext",
                "reason": f"no open-access full text for {resolved}",
            }
        if r.status_code != 200:
            raise RuntimeError(f"Europe PMC fullTextXML HTTP {r.status_code} for {resolved}")
        parsed, truncated = _cap_parsed(parse_jats(r.text), max_chars)
        return {
            "status": "ok",
            "pmcid": resolved,
            "source_url": source_url,
            "parsed": parsed,
            "truncated": truncated,
            "cite_as": f"[PMC: {resolved}]",
        }

    except Exception as e:
        return {"status": "error", "error": repr(e)}


def europe_pmc_fulltext_tool_impl(
    pmcid: str | None = None,
    doi: str | None = None,
    pmid: str | None = None,
    query: str | None = None,
    *,
    page_size: int = 10,
    max_chars: int = 20000,
    http_timeout_seconds: float = 30.0,
) -> str:
    """Fetch one open-access PubMed Central article and return it as a JSON string.

    Never raises: HTTP, parse and lookup failures come back as ``status`` ``error`` or
    ``no_pmc_fulltext``.

    Args:
        pmcid: Explicit PMCID to fetch.
        doi: DOI used for lookup if PMCID absent.
        pmid: PMID used for lookup if PMCID absent.
        query: Open-access search query used when no identifier resolves.
        page_size: Number of open-access hits to scan for ``query`` (1-50).
        max_chars: Most characters of parsed text to return.
        http_timeout_seconds: Seconds before each request fails.

    Returns:
        JSON with ``status``; when it is ``ok``, also ``pmcid``, ``source_url``, ``parsed``,
        ``truncated`` and ``cite_as``.
    """
    result = _fulltext(
        pmcid=pmcid,
        doi=doi,
        pmid=pmid,
        query=query,
        page_size=page_size,
        max_chars=max_chars,
        timeout=float(http_timeout_seconds),
    )
    return json.dumps(result, ensure_ascii=False)
