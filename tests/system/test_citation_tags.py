import json

import pytest

import env_setup.pmc_tool as pmc_tool
from agents.research.primary_agent_utils import nature_style_example_template
from agents.research.research_team import _final_report_citation_nudge_lines
from stores.private_paper_archive import PrivatePaperArchive
from system.citation_tags import (
    STRICT_CITATION_SCHEMA_PROMPT_BLOCK,
    citation_tag_formats,
    parse_citation_tags,
    pmc_tags_enabled,
    review_citation_schema_nudge,
    rewrite_plot_citation_tags,
    set_pmc_tags_enabled,
    strict_citation_schema_prompt_block,
    validate_citation_tags,
)
from system.snapshot_utils import _build_citation_snapshot_metadata
from system.trackers import SessionStatsRegistry

TODAYS_COUNT_KEYS = {"total", "valid", "invalid", "archive", "arxiv", "code", "plot"}
TODAYS_TAG_FORMATS = [
    "[Archive: paper_id]",
    "[Arxiv: paper title | author | year]",
    "[Code: brief description]",
    "[Plot: plot_token]",
]


def test_parse_citation_tags_valid_examples():
    text = (
        "Finding A [Archive: paper_t02_agent_03]. "
        "Finding B [Arxiv: BRCA signaling | Smith et al. | 2024]. "
        "Finding C [Code: differential expression test]."
    )
    tags = parse_citation_tags(text)
    assert len(tags) == 3
    assert all(tag["valid"] for tag in tags)
    assert [tag["type"] for tag in tags] == ["archive", "arxiv", "code"]


def test_validate_citation_tags_invalid_arxiv_shape():
    text = "Unsupported tag [Arxiv: title | author]."
    verdict = validate_citation_tags(text)
    assert verdict["is_valid"] is False
    assert any("arxiv tag must be" in err for err in verdict["errors"])


def test_validate_citation_tags_invalid_code_word_count():
    text = "Tag [Code: this description has six words exactly]."
    verdict = validate_citation_tags(text)
    assert verdict["is_valid"] is False
    assert any("<= 5 words" in err for err in verdict["errors"])


def test_validate_citation_tags_require_at_least_one():
    verdict = validate_citation_tags("No tags here.", require_at_least_one=True)
    assert verdict["is_valid"] is False
    assert "at least one citation tag is required" in verdict["errors"]


def test_validate_citation_tags_archive_status_check():
    text = "Reference [Archive: paper_t03_agent_04]."
    verdict = validate_citation_tags(
        text,
        known_archive_status_by_id={"paper_t03_agent_04": "rejected"},
        require_accepted_archive_ids=True,
    )
    assert verdict["is_valid"] is False
    assert any("non-accepted" in err for err in verdict["errors"])


def test_unknown_archive_id_is_recorded_but_not_enforced_in_phase_1(caplog):
    """Fabricated ids are counted via a log line, not an error."""
    text = "Real [Archive: p1]. Fake [Archive: p_ghost]."

    with caplog.at_level("WARNING", logger="system.citation_tags"):
        verdict = validate_citation_tags(
            text,
            known_archive_status_by_id={"p1": "accepted"},
            require_accepted_archive_ids=True,
        )

    assert verdict["is_valid"] is True
    records = [r for r in caplog.records if "[citation][unknown_archive_ids]" in r.getMessage()]
    assert len(records) == 1
    assert "p_ghost" in records[0].getMessage()


def test_unknown_archive_id_is_an_error_in_phase_2():
    text = "Real [Archive: p1]. Fake [Archive: p_ghost]."

    verdict = validate_citation_tags(
        text,
        known_archive_status_by_id={"p1": "accepted"},
        require_accepted_archive_ids=True,
        unknown_archive_ids_are_errors=True,
    )

    assert verdict["is_valid"] is False
    assert len([err for err in verdict["errors"] if "p_ghost" in err]) == 1
    assert not any("p1]" in err for err in verdict["errors"])


def test_empty_archive_still_runs_the_unknown_id_check(caplog):
    """The check used to be skipped entirely on an empty archive."""
    with caplog.at_level("WARNING", logger="system.citation_tags"):
        lenient = validate_citation_tags(
            "Fabricated [Archive: p_ghost].",
            known_archive_status_by_id={},
            require_accepted_archive_ids=True,
        )
    strict = validate_citation_tags(
        "Fabricated [Archive: p_ghost].",
        known_archive_status_by_id={},
        require_accepted_archive_ids=True,
        unknown_archive_ids_are_errors=True,
    )

    assert lenient["is_valid"] is True
    assert any("[citation][unknown_archive_ids]" in r.getMessage() for r in caplog.records)
    assert strict["is_valid"] is False


def test_validate_citation_tags_code_evidence_requires_successful_exec_when_enabled():
    text = "Empirical support [Code: pilot regression]."
    verdict = validate_citation_tags(
        text,
        require_backed_code_tags=True,
        successful_code_executions_current_iteration=0,
        code_script="print('no run')",
    )
    assert verdict["is_valid"] is False
    assert any("successful execute_code run" in err for err in verdict["errors"])


def test_validate_citation_tags_code_evidence_requires_script_when_enabled():
    text = "Empirical support [Code: pilot regression]."
    verdict = validate_citation_tags(
        text,
        require_backed_code_tags=True,
        successful_code_executions_current_iteration=1,
        code_script="",
    )
    assert verdict["is_valid"] is False
    assert any("non-empty code_script" in err for err in verdict["errors"])


def test_validate_citation_tags_code_evidence_backed_when_enabled():
    text = "Empirical support [Code: pilot regression]."
    verdict = validate_citation_tags(
        text,
        require_backed_code_tags=True,
        successful_code_executions_current_iteration=2,
        code_script="print('ran')",
    )
    assert verdict["is_valid"] is True
    code_evidence = verdict.get("code_evidence", {})
    assert code_evidence.get("code_tag_count") == 1
    assert code_evidence.get("is_backed") is True


def test_parse_citation_tags_valid_plot_tag():
    text = "Figure evidence [Plot: agent_01_sid-sid_job-job_cell-2_step-5_img-01.png]."
    tags = parse_citation_tags(text)
    assert len(tags) == 1
    assert tags[0]["type"] == "plot"
    assert tags[0]["valid"] is True
    assert tags[0]["plot_filename"] == "agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"


def test_validate_citation_tags_rejects_unknown_plot_filename_when_required():
    text = "Figure evidence [Plot: unknown_plot.png]."
    verdict = validate_citation_tags(
        text,
        known_plot_filenames=["agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"],
        require_known_plot_filenames=True,
    )
    assert verdict["is_valid"] is False
    assert any("unknown plot citation token" in err for err in verdict["errors"])


def test_validate_citation_tags_rejects_legacy_canonical_plot_token_after_cutover():
    text = "Figure evidence [Plot: plot_t03_agent_01_s02_i01]."
    verdict = validate_citation_tags(
        text,
        known_plot_filenames=["agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"],
        require_known_plot_filenames=True,
    )
    assert verdict["is_valid"] is False
    assert any("unknown plot citation token" in err for err in verdict["errors"])


def test_parse_citation_tags_normalizes_plot_filename_from_path_and_quotes():
    text = "Figure evidence [Plot: `plots\\\\agent_01_sid-sid_job-job_cell-2_step-5_img-01.png`]."
    tags = parse_citation_tags(text)
    assert len(tags) == 1
    assert tags[0]["valid"] is True
    assert tags[0]["plot_filename"] == "agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"


def test_validate_citation_tags_accepts_normalized_plot_filename_variants():
    text = "Figure evidence [Plot: plots/agent_01_sid-sid_job-job_cell-2_step-5_img-01.png.]."
    verdict = validate_citation_tags(
        text,
        known_plot_filenames=["agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"],
        require_known_plot_filenames=True,
    )
    assert verdict["is_valid"] is True
    assert verdict["valid_plot_filenames"] == ["agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"]


def test_validate_citation_tags_requires_at_least_one_plot_tag_when_enabled():
    verdict = validate_citation_tags(
        "No plot citation here.",
        require_at_least_one_plot_tag=True,
    )
    assert verdict["is_valid"] is False
    assert any(
        "at least one [Plot: ...] citation tag is required" in err for err in verdict["errors"]
    )


def test_validate_citation_tags_accepts_plot_handles_with_mapping():
    text = "Figure evidence [Plot: plot_ab12cd34]."
    verdict = validate_citation_tags(
        text,
        known_plot_filenames=["agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"],
        known_plot_handles=["plot_ab12cd34"],
        plot_handle_to_filename={
            "plot_ab12cd34": "agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"
        },
        require_known_plot_filenames=True,
    )
    assert verdict["is_valid"] is True
    assert verdict["valid_plot_handles"] == ["plot_ab12cd34"]
    assert verdict["valid_plot_filenames"] == ["agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"]


def test_rewrite_plot_citation_tags_prefers_handle_tokens():
    original = "Figure evidence [Plot: plots/agent_01_sid-sid_job-job_cell-2_step-5_img-01.png]."
    rewritten = rewrite_plot_citation_tags(
        original,
        known_plot_filenames=["agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"],
        known_plot_handles=["plot_ab12cd34"],
        plot_handle_to_filename={
            "plot_ab12cd34": "agent_01_sid-sid_job-job_cell-2_step-5_img-01.png"
        },
        prefer_plot_handles=True,
    )
    assert rewritten["changed"] is True
    assert "[Plot: plot_ab12cd34]" in rewritten["text"]
    assert rewritten["replacements"]


# ---------------- [PMC: ...] tag (C1-C8) ----------------


class _Response:
    def __init__(self, status_code: int, text: str):
        self.status_code = status_code
        self.text = text


_PMC_JATS = """<article><front><article-meta>
  <title-group><article-title>Fetched</article-title></title-group>
</article-meta></front></article>"""


@pytest.mark.parametrize(("status_code", "status"), [(200, "ok"), (404, "no_pmc_fulltext")])
def test_tool_output_names_the_pmc_tag_only_when_ok(monkeypatch, status_code, status):
    monkeypatch.setattr(
        pmc_tool, "_get", lambda url, params, timeout: _Response(status_code, _PMC_JATS)
    )

    out = json.loads(pmc_tool.europe_pmc_fulltext_tool_impl(pmcid="PMC123"))

    assert out["status"] == status
    if status == "ok":
        assert out["cite_as"] == "[PMC: PMC123]"
    else:
        assert "cite_as" not in out


def test_pmc_tag_is_not_parsed_while_switch_is_off():
    base = "Finding [Arxiv: BRCA signaling | Smith | 2024]."
    verdict = validate_citation_tags(base + " Also [PMC: PMC123].")

    assert pmc_tags_enabled() is False
    assert [t["type"] for t in verdict["tags"]] == ["arxiv"]
    assert set(verdict["counts"]) == TODAYS_COUNT_KEYS
    assert verdict == validate_citation_tags(base)


def test_pmc_tag_is_parsed_while_switch_is_on():
    set_pmc_tags_enabled(True)

    verdict = validate_citation_tags("Prior result [PMC: PMC123].")

    assert verdict["is_valid"] is True
    [tag] = verdict["tags"]
    assert (tag["type"], tag["valid"], tag["pmcid"]) == ("pmc", True, "PMC123")
    assert verdict["counts"]["pmc"] == 1


@pytest.mark.parametrize("raw", ["[PMC: 123]", "[PMC: PMC12 | Smith]", "[PMC: pmc12]"])
def test_malformed_pmc_tags_are_invalid(raw):
    set_pmc_tags_enabled(True)

    verdict = validate_citation_tags(f"Prior result {raw}.")

    assert verdict["is_valid"] is False
    assert verdict["errors"] == [f"{raw}: pmc tag must contain only a PMCID like PMC1234567"]


def test_prompt_text_is_unchanged_while_switch_is_off():
    assert strict_citation_schema_prompt_block() == STRICT_CITATION_SCHEMA_PROMPT_BLOCK
    assert citation_tag_formats() == TODAYS_TAG_FORMATS
    assert review_citation_schema_nudge() == (
        "Your citations must use the exact schema:\n"
        "[Archive: paper_id]\n"
        "[Arxiv: paper title | author | year]\n"
        "[Code: brief description]\n"
        "[Plot: plot_token]\n"
        "Where [Code: ...] must be <= 5 words."
    )
    assert _final_report_citation_nudge_lines() == [
        "Your final report citation tags are invalid.",
        "You must use exact in-line tags only:",
        "[Archive: paper_id]",
        "[Arxiv: paper title | author | year]",
        "[Code: brief description]",
        "[Plot: plot_token]",
        "For [Code: ...], use at most 5 words.",
    ]
    assert "[PMC:" not in nature_style_example_template()


def test_prompt_text_names_the_pmc_tag_while_switch_is_on():
    set_pmc_tags_enabled(True)

    assert "[PMC: pmcid]" in strict_citation_schema_prompt_block()
    assert "[PMC: pmcid]" in review_citation_schema_nudge()
    assert "[PMC: pmcid]" in _final_report_citation_nudge_lines()
    assert "[PMC: <pmcid>]" in nature_style_example_template()


def test_snapshot_citation_metadata_counts_pmc_only_while_switch_is_on(private_paper_factory):
    paper = private_paper_factory(manuscript="Result [Arxiv: T | A | 2024] and [PMC: PMC123].")

    def build():
        return _build_citation_snapshot_metadata(
            iteration=1,
            paper_metadata=[paper],
            private_archive=PrivatePaperArchive(),
            session_stats_registry=SessionStatsRegistry(),
            require_research_tags=False,
            require_review_tags=False,
        )

    off = build()
    set_pmc_tags_enabled(True)
    on = build()

    assert set(off["research"]["totals"]) == TODAYS_COUNT_KEYS
    assert set(off["review"]["totals"]) == TODAYS_COUNT_KEYS
    assert set(off["schema"]) == {"archive", "arxiv", "code"}
    assert set(on["research"]["totals"]) == TODAYS_COUNT_KEYS | {"pmc"}
    assert on["schema"]["pmc"] == "[PMC: pmcid]"
    assert on["research"]["totals"]["pmc"] == 1
    assert on["research"]["entries"][0]["counts"]["pmc"] == 1


def test_switch_turned_on_in_one_test():
    set_pmc_tags_enabled(True)
    assert pmc_tags_enabled() is True


def test_switch_is_off_again_in_the_next_test():
    assert pmc_tags_enabled() is False
