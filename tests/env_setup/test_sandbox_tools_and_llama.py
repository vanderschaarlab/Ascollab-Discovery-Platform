import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import env_setup.pmc_tool as pmc_tool
import env_setup.tools as tools_mod
from env_setup.llama_emulation import is_llama_backend, make_llama_auto_tools_prompt
from env_setup.sandbox_tools import (
    _emit_arxiv_code,
    _emit_search_agent_registry_code,
)
from env_setup.tools import (
    _extract_query,
    _with_defaults,
    literature_tools_cfg,
    make_tools,
    retrieve_tool_signatures,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_emit_arxiv_code_bakes_configuration_and_signature():
    code, sig = _emit_arxiv_code({"top_k_results": 2})

    assert "_ARXIV_CFG = {'top_k_results': 2}" in code
    assert "def search_arxiv(query: str) -> str:" in sig


def test_emit_registry_signatures():
    registry_code, registry_sig = _emit_search_agent_registry_code({})

    assert "registry_query_tool" in registry_code
    assert "establish_collaboration" in registry_sig


def test_tool_defaults_and_query_extraction():
    defaults = _with_defaults("arxiv", {"top_k_results": 1})

    assert defaults["top_k_results"] == 1
    assert "load_max_docs" in defaults
    assert _extract_query({"query": "rna", "pmcid": "PMC1"}) == "rna"
    assert "PMC1" in _extract_query({"pmcid": "PMC1"})


def test_europe_pmc_tool_takes_its_settings_from_config(monkeypatch):
    seen = []
    queries = []

    class _Response:
        status_code = 200
        text = '{"resultList": {"result": []}}'

        def json(self):
            return json.loads(self.text)

    def fake_get(url, params, timeout):
        seen.append((params, timeout))
        return _Response()

    monkeypatch.setattr(pmc_tool, "_get", fake_get)
    monkeypatch.setattr(tools_mod, "record_tool_query", lambda tool, q: queries.append((tool, q)))
    tool = make_tools(
        {"europe_pmc_fulltext": {"page_size": 7, "max_chars": 500, "http_timeout_seconds": 5}}
    )["europe_pmc_fulltext"]

    out = json.loads(tool.invoke({"query": "kidney cancer"}))

    assert list(tool.args_schema.model_fields) == ["pmcid", "doi", "pmid", "query"]
    assert seen == [
        ({"query": "OPEN_ACCESS:Y AND (kidney cancer)", "format": "json", "pageSize": 7}, 5.0)
    ]
    assert queries == [("europe_pmc_fulltext", "kidney cancer")]
    assert out["status"] == "no_pmc_fulltext"


@pytest.mark.parametrize(
    ("args", "first_request"),
    [
        # IDs written as JSON numbers are used as strings.
        ({"pmid": 31986264}, ("/search", "EXT_ID:31986264 AND SRC:MED")),
        ({"pmcid": 1234567}, ("/PMC1234567/fullTextXML", None)),
        # A bare string goes to the first field, pmcid.
        ("PMC123", ("/PMC123/fullTextXML", None)),
        ("kidney cancer", None),
    ],
)
def test_europe_pmc_tool_handles_the_argument_shapes_agents_write(monkeypatch, args, first_request):
    requests_seen = []

    class _Response:
        status_code = 200
        text = '{"resultList": {"result": []}}'

        def json(self):
            return json.loads(self.text)

    def fake_get(url, params, timeout):
        requests_seen.append((url.removeprefix(pmc_tool.EPMC), (params or {}).get("query")))
        return _Response()

    monkeypatch.setattr(pmc_tool, "_get", fake_get)
    tool = make_tools({"europe_pmc_fulltext": {}})["europe_pmc_fulltext"]

    out = json.loads(tool.invoke(args))

    if first_request is None:
        assert out == {"status": "error", "error": "pmcid must look like PMC1234567"}
        assert requests_seen == []
    else:
        assert requests_seen[0] == first_request


def test_europe_pmc_signature_names_only_the_agent_args():
    sig = retrieve_tool_signatures({"europe_pmc_fulltext": {}})["europe_pmc_fulltext"]["signature"]

    assert "def europe_pmc_fulltext(" in sig
    for arg in ("pmcid", "doi", "pmid", "query"):
        assert f"{arg}: Optional[str] = None" in sig
    assert "include_xml" not in sig and "page_size" not in sig


def test_literature_tools_cfg_matches_system_main_defaults():
    yaml_tools = OmegaConf.load(REPO_ROOT / "sys_config" / "ascollab.yaml").tools
    yaml_tools.europe_pmc.enabled = True

    assert literature_tools_cfg({}) == {
        "arxiv": {"top_k_results": 3, "load_max_docs": 5, "doc_content_chars_max": None}
    }
    assert literature_tools_cfg({"arxiv": {"enabled": False}}) == {}
    both = literature_tools_cfg(yaml_tools)
    assert list(both) == ["arxiv", "europe_pmc_fulltext"]
    assert both["arxiv"] == {"top_k_results": 3, "load_max_docs": 5, "doc_content_chars_max": None}
    assert both["europe_pmc_fulltext"] == {
        "page_size": 10,
        "max_chars": 20000,
        "http_timeout_seconds": 30.0,
    }


def test_llama_backend_detection_and_prompt_constraints():
    class Llm:
        azure_deployment = "llama-70b"

    assert is_llama_backend(Llm()) is True
    prompt = make_llama_auto_tools_prompt("Base prompt", valid_agent_ids=["agent_01"])

    assert "Base prompt" in prompt
    assert "agent_01" in prompt
    assert 'Action: {"tool": "<tool_name>"' in prompt


def test_llama_detection_covers_both_providers():
    from langchain_openai import AzureChatOpenAI, ChatOpenAI

    def azure(deployment):
        # Built offline; no request is made.
        return AzureChatOpenAI(
            azure_deployment=deployment,
            azure_endpoint="https://example.invalid",
            api_key="not-a-key",
            api_version="2024-12-01-preview",
        )

    assert is_llama_backend(azure("Llama-3.3-70B-Instruct")) is True
    assert is_llama_backend(azure("gpt-5")) is False
    openai_llama = ChatOpenAI(model="meta-llama-3.1-70b-instruct", api_key="not-a-key")
    assert is_llama_backend(openai_llama) is True
    assert is_llama_backend(ChatOpenAI(model="gpt-4o", api_key="not-a-key")) is False
