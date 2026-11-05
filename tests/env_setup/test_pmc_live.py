"""Live smoke test of the Europe PMC full-text tool as ``make_tools`` builds it (L1-L2).

Needs the network. Europe PMC can take tens of seconds per request, so the tests allow more time
than the run default.
"""

import json

import pytest

pytestmark = pytest.mark.integration

# An open-access article (Frontiers in Pharmacology, 2023) whose methods and results are split
# into subsections.
PMCID = "PMC9846485"


def _tool():
    from env_setup.tools import make_tools

    return make_tools({"europe_pmc_fulltext": {"http_timeout_seconds": 120}})["europe_pmc_fulltext"]


def test_fetches_a_known_open_access_article():
    out = json.loads(_tool().invoke({"pmcid": PMCID}))

    assert out["status"] == "ok", out
    parsed = out["parsed"]
    assert parsed["title"] and parsed["abstract"]
    assert parsed["methods"] or parsed["results"]
    assert out["cite_as"] == f"[PMC: {PMCID}]"


def test_fetches_the_first_open_access_hit_for_a_query():
    out = json.loads(_tool().invoke({"query": "renal cell carcinoma survival"}))

    assert out["status"] == "ok", out
    assert out["pmcid"].startswith("PMC")
