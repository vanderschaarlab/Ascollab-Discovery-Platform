"""The Europe PMC full-text tool on its own, with every HTTP request replaced (U1-U10)."""

import json

import pytest
import requests

import env_setup.pmc_tool as pmc_tool
from env_setup.pmc_tool import (
    EPMC,
    _classify_section,
    _normalize_title,
    europe_pmc_fulltext_tool_impl,
    parse_jats,
)

_JATS = """<?xml version="1.0"?>
<!DOCTYPE article>
<article>
  <front>
    <journal-meta><journal-title-group><journal-title>Test Journal</journal-title></journal-title-group></journal-meta>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC123</article-id>
      <title-group><article-title>Structured Test Article</article-title></title-group>
      <abstract><p>Abstract text.</p></abstract>
      <pub-date><year>2025</year><month>01</month><day>02</day></pub-date>
    </article-meta>
  </front>
  <body>
    <sec><title>Introduction</title><p>Intro text.</p></sec>
    <sec><title>Methods</title><p>Method text.</p></sec>
    <sec><title>Results</title><p>Result text.</p></sec>
    <sec><title>Other Notes</title><p>Other text.</p></sec>
  </body>
</article>
"""

_TEXT_FIELDS = (
    "title",
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusion",
)


def _jats_with_dates(dates: str) -> str:
    return f"""<article><front><article-meta>
      <title-group><article-title>Dated</article-title></title-group>{dates}
    </article-meta></front></article>"""


def _long_jats() -> str:
    para = "Sentence about kidney cancer survival and pathway activity. " * 8
    sections = "".join(
        f"<sec><title>{title}</title><p>{para}</p><p>{para}</p></sec>"
        for title in ("Introduction", "Methods", "Results", "Discussion", "Limitations")
    )
    return f"""<article><front><article-meta>
      <article-id pub-id-type="pmcid">PMC999</article-id>
      <title-group><article-title>A Long Article</article-title></title-group>
      <abstract><p>{para}</p></abstract>
    </article-meta></front><body>{sections}</body></article>"""


class _Response:
    def __init__(self, status_code: int, text: str):
        self.status_code = status_code
        self.text = text

    def json(self):
        return json.loads(self.text)


class _FakeEuropePMC:
    """Stands in for ``pmc_tool._get``: records each request and returns canned bodies."""

    def __init__(self, *, hits=None, fulltext=_JATS, fulltext_status=200, error=None):
        self.hits = [{"pmcid": "PMC123"}] if hits is None else hits
        self.fulltext = fulltext
        self.fulltext_status = fulltext_status
        self.error = error
        self.calls: list[tuple[str, dict | None, float]] = []

    def __call__(self, url, params, timeout):
        self.calls.append((url, params, timeout))
        if self.error is not None:
            raise self.error
        if url.endswith("/fullTextXML"):
            return _Response(self.fulltext_status, self.fulltext)
        return _Response(200, json.dumps({"resultList": {"result": self.hits}}))

    @property
    def searches(self):
        return [c for c in self.calls if c[0] == f"{EPMC}/search"]

    @property
    def fetches(self):
        return [c for c in self.calls if c[0].endswith("/fullTextXML")]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail any request that bypasses ``_get``; the suite has no network guard of its own."""

    def _refuse(*args, **kwargs):
        pytest.fail("a unit test reached the network; replace pmc_tool._get")

    monkeypatch.setattr(requests, "get", _refuse)
    monkeypatch.setattr(requests.Session, "request", _refuse)


@pytest.fixture
def fake_epmc(monkeypatch):
    def _install(**kwargs) -> _FakeEuropePMC:
        fake = _FakeEuropePMC(**kwargs)
        monkeypatch.setattr(pmc_tool, "_get", fake)
        return fake

    return _install


def _call(**kwargs) -> dict:
    return json.loads(europe_pmc_fulltext_tool_impl(**kwargs))


# U1
def test_parse_jats_extracts_metadata_and_sections():
    parsed = parse_jats(_JATS)

    assert parsed["metadata"]["pmcid"] == "PMC123"
    assert parsed["metadata"]["journal"] == "Test Journal"
    assert parsed["metadata"]["pub_date"] == "2025-01-02"
    assert parsed["title"] == "Structured Test Article"
    assert parsed["abstract"] == "Abstract text."
    assert parsed["methods"] == "Method text."
    assert parsed["other_sections"] == {"Other Notes": "Other text."}


def test_parse_jats_keeps_subsection_text():
    xml = """<article><body><sec><title>Materials and methods</title>
      <sec><title>Data retrieval</title><p>Cohort text.</p></sec>
      <sec><title>Statistical analysis</title><p>Cox text.</p></sec>
    </sec></body></article>"""

    parsed = parse_jats(xml)

    assert (
        parsed["methods"] == "Data retrieval\n\nCohort text.\n\nStatistical analysis\n\nCox text."
    )


# U2
def test_section_title_normalization_and_classification():
    assert _normalize_title("Methods & Materials!") == "methods materials"
    assert _classify_section("General Discussion") == "discussion"
    assert _classify_section("Unknown") == "other"


# U3
def test_pub_date_prefers_epub_then_ppub():
    epub = '<pub-date pub-type="epub"><year>2024</year><month>05</month></pub-date>'
    ppub = '<pub-date pub-type="ppub"><year>2023</year><month>11</month></pub-date>'

    both = parse_jats(_jats_with_dates(ppub + epub))
    only_ppub = parse_jats(_jats_with_dates(ppub))

    assert both["metadata"]["pub_date"] == "2024-05"
    assert only_ppub["metadata"]["pub_date"] == "2023-11"


# U4
def test_lookup_by_pmcid_fetches_without_searching(fake_epmc):
    fake = fake_epmc()

    out = _call(pmcid="PMC123")

    assert out["status"] == "ok"
    assert fake.calls == [(f"{EPMC}/PMC123/fullTextXML", None, 30.0)]


# U5
def test_lookup_by_doi_quotes_the_doi(fake_epmc):
    fake = fake_epmc(hits=[{"pmcid": "PMC456"}])

    out = _call(doi="10.1016/S0140-6736(20)30183-5")

    assert fake.searches[0][1]["query"] == 'DOI:"10.1016/S0140-6736(20)30183-5"'
    assert fake.fetches == [(f"{EPMC}/PMC456/fullTextXML", None, 30.0)]
    assert out["pmcid"] == "PMC456"


def test_lookup_by_pmid(fake_epmc):
    fake = fake_epmc(hits=[{"pmcid": "PMC789"}])

    out = _call(pmid="31986264")

    assert fake.searches[0][1]["query"] == "EXT_ID:31986264 AND SRC:MED"
    assert fake.fetches[0][0] == f"{EPMC}/PMC789/fullTextXML"
    assert out["pmcid"] == "PMC789"


# U6
def test_lookup_by_query_scans_open_access_hits(fake_epmc):
    fake = fake_epmc(hits=[{"id": "1"}, {"pmcid": ""}, {"pmcid": "PMC321"}])

    out = _call(query="renal cell carcinoma", page_size=7)

    params = fake.searches[0][1]
    assert params["query"] == "OPEN_ACCESS:Y AND (renal cell carcinoma)"
    assert params["pageSize"] == 7
    assert out["pmcid"] == "PMC321"


# U7
def test_no_hit_with_a_pmcid_gives_no_pmc_fulltext(fake_epmc):
    fake = fake_epmc(hits=[{"id": "1"}, {"id": "2"}])

    out = _call(query="nothing open access")

    assert out["status"] == "no_pmc_fulltext"
    assert fake.fetches == []


# U8
def test_no_arguments_is_an_error_without_requests(fake_epmc):
    fake = fake_epmc()

    out = _call()

    assert out == {"status": "error", "error": "give pmcid, doi, pmid or query"}
    assert fake.calls == []


# U9
@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"fulltext_status": 404}, "no_pmc_fulltext"),
        ({"fulltext_status": 500}, "error"),
        ({"error": requests.Timeout("timed out")}, "error"),
    ],
)
def test_http_failures_come_back_as_a_status(fake_epmc, kwargs, status):
    fake_epmc(**kwargs)

    out = _call(pmcid="PMC123")

    assert out["status"] == status
    if status == "no_pmc_fulltext":
        assert out["reason"] == "no open-access full text for PMC123"


# U10
def test_output_is_json_and_capped(fake_epmc):
    fake_epmc(fulltext=_long_jats())

    capped = _call(pmcid="PMC999", max_chars=200)
    full = _call(pmcid="PMC999")

    assert set(capped) == {"status", "pmcid", "source_url", "parsed", "truncated", "cite_as"}
    assert capped["parsed"]["title"] == "A Long Article"
    parsed = capped["parsed"]
    total = sum(len(parsed[f]) for f in _TEXT_FIELDS) + sum(
        len(v) for v in parsed["other_sections"].values()
    )
    assert total <= 200
    assert capped["truncated"] is True
    assert full["truncated"] is False
    assert full["parsed"]["other_sections"]["Limitations"]
