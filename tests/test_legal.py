import copy

import pytest

from pta.adapters.datasets import registry
from pta.agents import editor, legal, packager, reviewer


def test_api_notices_follow_the_datasets():
    assert registry.notices(["cpi_u"]) == [registry.BLS_API_NOTICE]
    assert registry.notices(["oews_metro_median", "acs_metro_rent", "cpi_u"]) == [registry.BLS_API_NOTICE, registry.CENSUS_API_NOTICE]
    assert registry.notices(["hud_rent50"]) == [] and registry.notices([]) == []
    # every dataset served by the BLS or Census API is covered
    for d, ds in registry.DATASETS.items():
        if any(s.url.startswith(("https://api.bls.gov/", "https://api.census.gov/")) for s in ds.sources):
            assert registry.notices([d]), d


def test_description_carries_required_notices(sample_plan):
    meta = {d: {"title": d, "publisher": "P", "last": "2026-09"} for d in ("cpi_u", "acs_metro_rent")}
    man = {"datasets": {d: {"retrieved": "2026-12-03"} for d in meta}}
    d = packager.build_description(sample_plan, man, meta)
    assert registry.BLS_API_NOTICE in d and registry.CENSUS_API_NOTICE in d
    assert legal.description_terms(d, meta) == []
    # each line once, before the AI-voice notice
    assert d.count(registry.BLS_API_NOTICE) == 1 and d.index(registry.CENSUS_API_NOTICE) < d.index(packager.AI_DISCLOSURE)


def test_description_terms_catches_a_missing_notice(sample_plan):
    meta = {"cpi_u": {"title": "CPI-U", "publisher": "BLS", "last": "2026-09"}}
    d = packager.build_description(sample_plan, {"datasets": {"cpi_u": {"retrieved": "2026-12-03"}}}, meta)
    assert any("BLS.gov cannot vouch" in e for e in legal.description_terms(d.replace(registry.BLS_API_NOTICE, ""), meta))
    assert any("AI-generated" in e for e in legal.description_terms(d.replace(packager.AI_DISCLOSURE, ""), meta))
    assert any("Not financial advice" in e for e in legal.description_terms(d.replace(packager.NOT_ADVICE, ""), meta))
    assert any("https://" in e for e in legal.description_terms(d + "\nhttps://example.com/x\n", meta))


@pytest.mark.parametrize("text, hit", [
    ("The BLS recommends saving more.", "bls recommends"),
    ("Numbers endorsed by the Census Bureau.", "endorsed by the census bureau"),
    ("This is official BLS advice.", "official bls advice"),
])
def test_endorsement_wording_is_caught(sample_plan, text, hit):
    p = copy.deepcopy(sample_plan)
    p["script"][1]["cap"] = text
    assert any(hit in e for e in legal.endorsement(p))


@pytest.mark.parametrize("field, text, hit", [
    ("cap", "Check the link in the description.", "link in the description"),
    ("cap", "This video is sponsored by nobody.", "sponsored"),
    ("cap", "Use code SAVE10.", "use code"),
    ("description", "More at https://example.com", "https://"),
])
def test_commercial_wording_is_caught(sample_plan, field, text, hit):
    p = copy.deepcopy(sample_plan)
    if field == "description":
        p["description"] = text
    else:
        p["script"][1][field] = text
    assert any(hit in e for e in legal.commercial(p))


@pytest.mark.parametrize("text", ["You should pay off that card first.", "Don't rent in this city.", "This is risk-free.",
                                  "This trick will save you a fortune.", "Three tax hacks the BLS data hides."])
def test_advice_wording_is_caught(sample_plan, text):
    p = copy.deepcopy(sample_plan)
    p["script"][1]["say"] = p["script"][1]["cap"] = text
    assert reviewer.check_language(p)["advice"]


def test_shipped_sample_plans_pass_the_legal_checks(sample_plan):
    assert legal.endorsement(sample_plan) == [] and legal.commercial(sample_plan) == []
    assert not reviewer.check_language(sample_plan)["advice"]


def test_editor_can_report_legal_issues_and_they_reject():
    assert "legal" in editor.KINDS and "legal" in editor.TEXT_KINDS
    assert reviewer.EDITOR_CHECKS["legal"] == ("legal_risk", "policy")
