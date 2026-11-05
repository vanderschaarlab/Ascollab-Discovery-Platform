from collections.abc import Mapping
from typing import Any

from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.utilities.arxiv import ArxivAPIWrapper
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from env_setup.langchain_tools import (
    agent_search_tool,
    communicate_tool,
    establish_collaboration_tool,
    paper_search_tool,
)
from env_setup.pmc_tool import EuropePMCFulltextArgs, europe_pmc_fulltext_tool_impl
from env_setup.sandbox_tools import (
    _emit_arxiv_code,
    _emit_europe_pmc_code,
    _emit_search_agent_registry_code,
)
from system.trackers import record_tool_query

SUPPORTED_TOOLS = {
    "arxiv",
    "search_internal_archive",
    "search_agent_registry",
    "establish_collaboration",
    "communicate_with_collaborator",
    "europe_pmc_fulltext",
}


DEFAULTS = {
    "arxiv": {
        "top_k_results": 10,
        "load_max_docs": 10,
        "doc_content_chars_max": None,
    },
    "search_internal_archive": {},
    "search_agent_registry": {},
    "establish_collaboration": {},
    "communicate_with_collaborator": {},
    "europe_pmc_fulltext": {
        "page_size": 10,
        "max_chars": 20000,
        "http_timeout_seconds": 30,
    },
}


def _with_defaults(name: str, cfg: dict | None) -> dict:
    """Return cfg with defaults filled in for our three params, if absent."""
    params = dict(cfg or {})
    for k, v in DEFAULTS[name].items():
        params.setdefault(k, v)  # only set if key missing
    return params


def retrieve_tool_signatures(tools_cfg: dict) -> dict[str, dict[str, str]]:
    """Return code/signature strings for tools for prompt display."""
    tools: dict[str, dict[str, str]] = {}

    for name, cfg in tools_cfg.items():
        if name not in SUPPORTED_TOOLS:
            raise ValueError(f"Unsupported tool: {name}")

        params = _with_defaults(name, cfg)

        if name == "arxiv":
            code, sig = _emit_arxiv_code(params)

        elif name == "search_internal_archive":
            code, sig = _emit_search_agent_registry_code(params)

        elif name == "europe_pmc_fulltext":
            code, sig = _emit_europe_pmc_code()

        else:
            code, sig = "# No code available for this tool.", "No signature available."

        tools[name] = {"code": code, "signature": sig}

    return tools


def _extract_query(payload: Any) -> str:
    """Best-effort extraction of a human-readable query string from tool inputs."""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in ("query", "q", "text", "keywords", "term", "search"):
            val = payload.get(key)
            if isinstance(val, str):
                return val
        # fall back to something informative but bounded
        try:
            import json

            return json.dumps(
                {
                    k: v
                    for k, v in payload.items()
                    if k
                    in (
                        "query",
                        "q",
                        "text",
                        "keywords",
                        "term",
                        "search",
                        "pmcid",
                        "doi",
                        "pmid",
                        "query",
                        "page_size",
                    )
                }
            )[:500]
        except Exception:
            pass
    return repr(payload)[:500]


def make_tools(tools_cfg: dict) -> dict[str, StructuredTool]:
    """Instantiate StructuredTools according to a config dictionary.

    Args:
        tools_cfg: Mapping of tool name to configuration parameters.

    Returns:
        Dictionary of tool name to StructuredTool instances.

    Raises:
        ValueError: If an unsupported tool name is provided.
    """
    tools: dict[str, StructuredTool] = {}

    for name, cfg in tools_cfg.items():
        if name not in SUPPORTED_TOOLS:
            raise ValueError(f"Unsupported tool: {name}")

        params = _with_defaults(name, cfg)

        if name == "arxiv":
            wrapper = ArxivAPIWrapper(**params)
            underlying = ArxivQueryRun(api_wrapper=wrapper)

            def _run_arxiv(query: str, _underlying=underlying) -> str:
                try:
                    record_tool_query("arxiv", query)
                except Exception:
                    pass
                return _underlying.run({"query": query})

            class _ArxivArgs(BaseModel):
                query: str = Field(..., description="arXiv query string")

            tools[name] = StructuredTool.from_function(
                name="arxiv",
                func=_run_arxiv,
                args_schema=_ArxivArgs,
                description="Search arXiv and return a text summary of top results.",
            )
        elif name == "search_internal_archive":
            base = paper_search_tool  # existing StructuredTool

            # Wrap while preserving schema
            def _run_internal_archive(_base=base, **kwargs):
                try:
                    record_tool_query("search_internal_archive", _extract_query(kwargs))
                except Exception:
                    pass
                # delegate with the same input shape
                return _base.invoke(kwargs)

            tools[name] = StructuredTool.from_function(
                name=getattr(base, "name", "search_internal_archive"),
                func=_run_internal_archive,
                args_schema=getattr(base, "args_schema", None),
                description=getattr(base, "description", "Search the internal paper archive."),
            )

        elif name == "search_agent_registry":
            base = agent_search_tool  # existing StructuredTool

            def _run_agent_registry(_base=base, **kwargs):
                try:
                    record_tool_query("search_agent_registry", _extract_query(kwargs))
                except Exception:
                    pass
                return _base.invoke(kwargs)

            tools[name] = StructuredTool.from_function(
                name=getattr(base, "name", "search_agent_registry"),
                func=_run_agent_registry,
                args_schema=getattr(base, "args_schema", None),
                description=getattr(
                    base,
                    "description",
                    "Search the agent registry for candidate collaborators/reviewers.",
                ),
            )

        elif name == "europe_pmc_fulltext":
            # Named parameters, so a bare-string input (LangChain passes it to the first field)
            # arrives as `pmcid` and the tool's own check reports it.
            def _run_epmc(
                pmcid: str | None = None,
                doi: str | None = None,
                pmid: str | None = None,
                query: str | None = None,
                *,
                _params=params,
            ) -> str:
                given = {"pmcid": pmcid, "doi": doi, "pmid": pmid, "query": query}
                kwargs = {k: v for k, v in given.items() if v is not None}
                try:
                    record_tool_query("europe_pmc_fulltext", _extract_query(kwargs))
                except Exception:
                    pass
                return europe_pmc_fulltext_tool_impl(
                    **kwargs,
                    page_size=int(_params["page_size"]),
                    max_chars=int(_params["max_chars"]),
                    http_timeout_seconds=float(_params["http_timeout_seconds"]),
                )

            tools[name] = StructuredTool.from_function(
                name="europe_pmc_fulltext",
                func=_run_epmc,
                args_schema=EuropePMCFulltextArgs,
                description=(
                    "Fetch the full text of one open-access PubMed Central article from Europe PMC "
                    "by pmcid, doi or pmid, or the first open-access hit for a free-text query; "
                    "returns JSON with status, pmcid, parsed sections, truncated and cite_as."
                ),
            )

        elif name == "establish_collaboration":  # NEW
            tools[name] = establish_collaboration_tool

        elif name == "communicate_with_collaborator":
            # unchanged (no query to log)
            tools[name] = communicate_tool

        else:
            raise ValueError(f"No implementation for tool: {name}")

    return tools


def literature_tools_cfg(tool_cfg: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Return the literature tools a run offers, built from its ``tools`` config block.

    ``system.main`` and the golden harness both call this, so the tools the golden tests check
    are the ones a run gets.

    Args:
        tool_cfg: The run's ``tools`` config; missing keys take their defaults.

    Returns:
        ``tools_cfg`` entries: ``arxiv`` unless ``tools.arxiv.enabled`` is false, then
        ``europe_pmc_fulltext`` when ``tools.europe_pmc.enabled`` is true.
    """
    tool_cfg = tool_cfg or {}
    out: dict[str, dict[str, Any]] = {}
    arxiv_cfg = tool_cfg.get("arxiv", {}) or {}
    if bool(arxiv_cfg.get("enabled", True)):
        out["arxiv"] = {
            "top_k_results": int(arxiv_cfg.get("top_k_results", 3)),
            "load_max_docs": int(arxiv_cfg.get("load_max_docs", 5)),
            "doc_content_chars_max": arxiv_cfg.get("doc_content_chars_max", None),
        }
    pmc_cfg = tool_cfg.get("europe_pmc", {}) or {}
    if bool(pmc_cfg.get("enabled", False)):
        defaults = DEFAULTS["europe_pmc_fulltext"]
        out["europe_pmc_fulltext"] = {
            "page_size": int(pmc_cfg.get("page_size", defaults["page_size"])),
            "max_chars": int(pmc_cfg.get("max_chars", defaults["max_chars"])),
            "http_timeout_seconds": float(
                pmc_cfg.get("http_timeout_seconds", defaults["http_timeout_seconds"])
            ),
        }
    return out
