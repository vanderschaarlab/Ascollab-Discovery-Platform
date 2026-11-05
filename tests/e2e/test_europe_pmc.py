"""End-to-end: with tools.europe_pmc.enabled=true, agents can fetch an article and cite it.

The fake pipeline replaces ``pmc_tool._get``, so no call reaches Europe PMC.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.e2e import harness

CONDITION = "01__ascollab__kirc"


def _run(workdir: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    overrides = [*harness.conditions()[CONDITION]["overrides"], "tools.europe_pmc.enabled=true"]
    fixture = harness.run_condition(overrides, workdir)
    assert fixture["exit_code"] == 0, fixture.get("error")
    expected = json.loads((harness.FIXTURE_DIR / f"{CONDITION}.json").read_text(encoding="utf-8"))
    [run_dir] = sorted((workdir / "snapshots").glob("*"))
    assert len(list(run_dir.glob("iteration_*"))) == harness.ROUNDS
    return fixture, expected, run_dir


def _events(run_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for timeline in sorted(run_dir.glob("iteration_*/timelines/*.jsonl"))
        for line in timeline.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _papers(run_dir: Path) -> list[dict[str, Any]]:
    """Every paper of the run, from the last round's private archive."""
    last = sorted(run_dir.glob("iteration_*"))[-1]
    data = json.loads((last / "private_archive_data.json").read_text(encoding="utf-8"))
    return [p for group in data["papers"] for p in (group if isinstance(group, list) else [group])]


def _external_papers_read(paper: dict[str, Any]) -> int:
    return paper["review_metrics"]["support"]["external_papers_read"]


def test_europe_pmc_tool_and_tag_work_in_a_run(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "E2E_RESEARCH_FIRST_ACTION",
        json.dumps({"tool": "europe_pmc_fulltext", "args": {"pmcid": "PMC123"}}),
    )
    monkeypatch.setenv("E2E_RESEARCH_REPORT_EXTRA", "2. [PMC: PMC123]\n")
    fixture, expected, run_dir = _run(tmp_path / "run")

    calls, before = fixture["llm_calls"], expected["llm_calls"]
    # Every session took one extra step, for the tool call, and still wrote its paper.
    sessions = before["persona_expertise"] * harness.ROUNDS
    assert calls["research"] == before["research"] + sessions
    assert fixture["accepted"] == expected["accepted"]

    tool_results = [
        e
        for e in _events(run_dir)
        if e.get("kind") == "tool_result_other" and e.get("tool") == "europe_pmc_fulltext"
    ]
    assert len(tool_results) == sessions
    assert all('"status": "ok"' in e["observation"] for e in tool_results)

    for it_dir in sorted(run_dir.glob("iteration_*")):
        meta = json.loads((it_dir / "snapshot_metadata.json").read_text(encoding="utf-8"))
        entries = meta["citation_tags"]["research"]["entries"]
        assert entries
        for entry in entries:
            assert entry["counts"]["pmc"] == 1
            [pmc_tag] = [t for t in entry["tags"] if t["type"] == "pmc"]
            assert pmc_tag["valid"] is True and pmc_tag["value"] == "PMC123"

    # The fake agents call no other literature tool, so each paper read exactly one.
    papers = _papers(run_dir)
    assert len(papers) == sessions
    assert [_external_papers_read(p) for p in papers] == [1] * sessions


def test_collaborators_and_reviewers_can_use_the_tool(tmp_path, monkeypatch):
    action = json.dumps(
        {"tool": "europe_pmc_fulltext", "args": {"query": "kidney cancer survival"}}
    )
    monkeypatch.setenv("E2E_COLLABORATOR_FIRST_ACTION", action)
    monkeypatch.setenv("E2E_REVIEWER_FIRST_ACTION", action)
    fixture, expected, run_dir = _run(tmp_path / "run")

    calls, before = fixture["llm_calls"], expected["llm_calls"]
    # Every collaborator reply and every review took one extra step, and still finished.
    assert calls["collaborator"] == 2 * before["collaborator"]
    assert calls["reviewer"] == 2 * before["reviewer"]
    assert calls["research"] == before["research"]
    assert fixture["accepted"] == expected["accepted"]

    events = _events(run_dir)
    # The fake collaborator reports the status its call returned in its feedback to the author.
    feedback = [
        e["response"]
        for e in events
        if e.get("kind") == "tool_result_communicate_with_collaborator"
    ]
    assert len(feedback) == before["collaborator"]
    assert all(f.endswith("Tool status: ok.") for f in feedback)
    # A reviewer's turns record the messages it saw, the tool's observation among them.
    reviews_with_result = {
        (e["iteration"], e["paper_id"], e["reviewer_id"])
        for e in events
        if e.get("kind") == "think"
        and "reviewer_id" in e
        and any('"status": "ok"' in str(m) for m in e.get("messages") or [])
    }
    assert len(reviews_with_result) == before["reviewer"]

    # Collaborators' calls count toward the paper's external_papers_read; reviewers' do not.
    papers = _papers(run_dir)
    assert any(p["collab_agent_ids"] for p in papers)
    assert [_external_papers_read(p) for p in papers] == [
        1 if p["collab_agent_ids"] else 0 for p in papers
    ]
