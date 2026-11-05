"""Golden tests: every experiment condition resolves to its recorded config, tools and prompts.

A failure means a change altered what an experiment would do. If the change is intended, run
``GOLDEN_UPDATE=1 pytest tests/golden`` and commit the fixture diff with an explanation.
"""

from __future__ import annotations

import os

import pytest

from tests.golden import harness

CONDITIONS = harness.collect_conditions()
UPDATE = os.environ.get("GOLDEN_UPDATE") == "1"


def test_every_condition_has_a_fixture_and_no_fixture_is_stale():
    fixture_ids = {p.stem for p in harness.FIXTURE_DIR.glob("*.json")}
    if UPDATE:
        harness.FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        for stale in fixture_ids - set(CONDITIONS):
            (harness.FIXTURE_DIR / f"{stale}.json").unlink()
        return
    assert fixture_ids == set(CONDITIONS)


@pytest.mark.parametrize("fixture_id", sorted(CONDITIONS))
def test_condition_matches_golden_fixture(fixture_id):
    spec = CONDITIONS[fixture_id]
    fixture = harness.build_fixture(spec["config_name"], spec["overrides"])
    harness.assert_no_secrets(fixture)
    text = harness.dump(fixture)
    path = harness.FIXTURE_DIR / f"{fixture_id}.json"
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return
    assert path.exists(), f"missing fixture {path.name}; run GOLDEN_UPDATE=1"
    assert path.read_text(encoding="utf-8") == text, (
        f"{fixture_id} changed; review the diff and regenerate with GOLDEN_UPDATE=1"
    )


@pytest.mark.parametrize(
    ("mode", "narrowed"),
    [("default", False), ("experimental", True), ("Experimental", True)],
)
def test_reviewer_prompt_metrics_are_chosen_as_system_main_does(mode, narrowed):
    # system.main narrows the reviewer prompt to the allowlist only in experimental mode, after
    # normalising the mode; otherwise the prompt lists every metric.
    cfg = harness.compose(
        "ascollab",
        [f"review.metrics_pipeline={mode}", "review.metrics_allowlist=[support.lines_of_code]"],
    )
    prompt = harness._reviewer_prompt(cfg)
    assert "metrics.support.lines_of_code" in prompt
    assert ("metrics.soundness.internal_consistency_score" not in prompt) is narrowed


@pytest.mark.parametrize("mode", ["none", "off", "disabled"])
def test_reviewer_prompt_has_no_metrics_guidance_when_metrics_are_off(mode):
    cfg = harness.compose("ascollab", [f"review.metrics_pipeline={mode}"])
    prompt = harness._reviewer_prompt(cfg)
    assert "METRICS" not in prompt and "metric values" not in prompt
    assert "justify the Overall Recommendation." in prompt


@pytest.mark.parametrize("fixture_id", sorted(CONDITIONS))
def test_europe_pmc_is_off_in_every_condition(fixture_id):
    spec = CONDITIONS[fixture_id]
    assert not any("europe_pmc" in o for o in spec["overrides"])
    fixture = harness.build_fixture(spec["config_name"], spec["overrides"])
    assert "europe_pmc_fulltext" not in fixture["tools"]["primary"]
    assert "europe_pmc_fulltext" not in fixture["tools"]["collab"]
    for kind in ("research", "reviewer", "metareviewer"):
        prompt = fixture["prompts"][kind]
        assert isinstance(prompt, str), (kind, prompt)
        assert "europe_pmc_fulltext" not in prompt and "[PMC:" not in prompt, kind


def test_europe_pmc_is_offered_when_enabled_and_off_again_for_the_next_condition():
    from system.citation_tags import pmc_tags_enabled

    on = harness.compose(
        "ascollab",
        [
            "tools.europe_pmc.enabled=true",
            "research.prior_papers.enabled=true",
            "research.full_citing=true",
            "review.require_assertion_justification=true",
        ],
    )
    task, _collab = harness._task_config(on)
    for tools in (task.primary_agent_tools, task.collab_agent_tools):
        names = list(tools)
        assert names.index("europe_pmc_fulltext") == names.index("arxiv") + 1
    research = harness._research_prompt(on, task)
    line = task.primary_agent_tools["europe_pmc_fulltext"].tool_signature
    assert line in research
    assert all(f'"{arg}"' in line for arg in ("pmcid", "doi", "pmid", "query"))
    assert "[PMC: pmcid]" in research
    reviewer = harness._reviewer_prompt(on)
    assert "[PMC: pmcid]" in reviewer and "the europe_pmc_fulltext tool" in reviewer

    off = harness.build_fixture("ascollab", [])
    assert pmc_tags_enabled() is False
    assert "[PMC:" not in off["prompts"]["research"] + off["prompts"]["reviewer"]
