import json

import pytest

from pta.adapters import http
from pta.adapters.datasets import registry, store

BLS = json.dumps({"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"seriesID": "CUUR0000SA0", "data": (
    [{"year": "2026", "period": f"M{m:02d}", "value": str(330 + m)} for m in range(1, 10)]
    + [{"year": "2025", "period": f"M{m:02d}", "value": "-" if m == 10 else str(320 + m)} for m in range(1, 13)]
    + [{"year": "2025", "period": "M13", "value": "325.0"}])}]}}).encode()
CSV = ("Date,Index,Inflation\n" + "\n".join(f"2025-{m:02d}-01,{320 + m},0.1" for m in range(1, 13)) + "\n2026-01-01,,\n").encode()


def test_parsers():
    s = registry.parse_bls_api(BLS)
    assert s["2026-09"] == 339 and "2025-10" not in s and len(s) == 20 and "2025-13" not in s
    assert registry.parse_datahub_cpi(CSV)["2025-12"] == 332
    with pytest.raises(ValueError):
        registry.parse_bls_api(b'{"status":"REQUEST_NOT_PROCESSED","message":["limit"]}')


def test_fetch_falls_back_to_mirror_and_records_provenance(env, con):
    def fake_get(url):
        if "api.bls.gov" in url:
            raise http.FetchError("403 blocked")
        return CSV
    meta = store.fetch("cpi_u", con, _get=fake_get)
    assert meta["is_primary_source"] is False and "githubusercontent" in meta["fetched_from"]
    assert meta["last"] == "2025-12" and len(meta["sha256"]) == 64 and meta["retrieved"]
    series, m2 = store.load("cpi_u")
    assert series["2025-01"] == 321 and m2 == meta
    assert con.execute("SELECT usd FROM cost_ledger WHERE provider='dataset:cpi_u'").fetchone()[0] == 0


def test_fetch_fails_when_every_source_fails(env):
    def down(url):
        raise http.FetchError("down")
    with pytest.raises(http.FetchError, match="all sources failed"):
        store.fetch("cpi_u", _get=down)


def test_http_retries_three_times_then_gives_up(monkeypatch):
    calls, sleeps = [], []

    def boom(req, timeout):
        calls.append(1)
        raise TimeoutError("slow")
    monkeypatch.setattr(http.urllib.request, "urlopen", boom)
    with pytest.raises(http.FetchError):
        http.get("https://example.invalid/x", _sleep=sleeps.append)
    assert len(calls) == 3 and sleeps == [2.0, 4.0]


def test_oews_series_ids_and_parser():
    assert registry.oews_series_id("29-1141", "35620") == "OEUM003562000000029114113"
    body = json.loads(registry.oews_request_body())
    assert len(body["seriesid"]) == 25 and len(set(body["seriesid"])) == 25
    doc = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [
        {"seriesID": "OEUM003562000000029114113", "data": [{"year": "2025", "period": "A01", "value": "111111"}]},
        {"seriesID": "OEUM003310000000025202113", "data": [{"year": "2025", "period": "A01", "value": "-"}]},
        {"seriesID": "OEUM002642000000053303213", "data": []}]}}
    series, period = registry.parse_oews_api(json.dumps(doc).encode())  # synthetic values, layout only
    assert series == {"29-1141@35620": 111111.0} and period == "May 2025"
    doc["Results"]["series"][1]["data"][0].update(year="2024", value="5")
    with pytest.raises(ValueError, match="one OEWS reference year"):
        registry.parse_oews_api(json.dumps(doc).encode())


def _xlsx(rows):
    import io
    import zipfile
    def cell(r, c, v):
        ref = f"{chr(65 + c)}{r + 1}"
        return f'<c r="{ref}"><v>{v}</v></c>' if isinstance(v, (int, float)) else f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>'
    xml = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
           + "".join(f'<row r="{r + 1}">' + "".join(cell(r, c, v) for c, v in enumerate(row)) + "</row>" for r, row in enumerate(rows))
           + "</sheetData></worksheet>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", xml)
    return buf.getvalue()


def test_hud_rent50_parser_prefers_principal_city_area():
    head = ["cbsasub", "areaname", "rent_50_0", "rent_50_1", "rent_50_2", "rent_50_3", "rent_50_4"]
    raw = _xlsx([head,  # synthetic values, layout only
                 ["METRO35620MM5600", "Jersey City, NJ HUD Metro FMR Area", 1, 2, 3, 4, 5],
                 ["METRO35620MM5601", "New York, NY HUD Metro FMR Area", 10, 20, 30, 40, 50],
                 ["METRO99999M99999", "Elsewhere, ZZ MSA", 7, 7, 7, 7, 7]])
    series, period = registry.parse_hud_rent50(raw)
    assert series["35620:br1"] == 20 and series["35620:br4"] == 50 and len(series) == 5 and period == "FY2027"
    with pytest.raises(ValueError, match="unexpected HUD columns"):
        registry.parse_hud_rent50(_xlsx([["a", "b"], [1, 2]]))


def test_hud_rent50_non_xlsx_reply_says_what_it_was():
    page = b"<!DOCTYPE html><html><head><title>Access Denied</title></head><body>blocked</body></html>"
    with pytest.raises(ValueError, match=r"not an xlsx/zip: \d+ bytes of HTML \(Access Denied\)"):
        registry.parse_hud_rent50(page)
    with pytest.raises(ValueError, match="not an xlsx/zip: 0 bytes"):
        registry.parse_hud_rent50(b"")


def test_cross_section_fetch_posts_body_and_records_period(env, con):
    seen = {}

    def fake_get(url, data=None):
        seen["data"] = data
        return json.dumps({"status": "REQUEST_SUCCEEDED", "Results": {"series": [
            {"seriesID": registry.oews_series_id(o, "35620"), "data": [{"year": "2025", "period": "A01", "value": str(50000 + i)}]}
            for i, o in enumerate(registry.OEWS_OCCUPATIONS)]}}).encode()
    meta = store.fetch("oews_metro_median", con, _get=fake_get)
    assert json.loads(seen["data"])["seriesid"] and meta["last"] == "May 2025" and meta["rows"] == 5


def _cpi_sources(tamper=None):
    import json as _j
    months = {f"2020-{m:02d}": 250.0 + m for m in range(1, 13)} | {"2021-01": 263.0}
    api = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"data": [
        {"year": k[:4], "period": "M" + k[5:], "value": f"{v:.3f}"} for k, v in months.items()]}]}}
    rows = {"1913-01": 9.8, **months}
    if tamper:
        rows[tamper] += 0.1
    rows.pop("2021-01")  # mirror lags the publisher by a month
    csv_ = "Date,Index,Inflation\n" + "".join(f"{k}-01,{v},\n" for k, v in rows.items())
    return lambda url: _j.dumps(api).encode() if "api.bls.gov" in url else csv_.encode()


def test_primary_window_is_extended_with_cross_checked_mirror(env, con):
    meta = store.fetch("cpi_u", con, _get=_cpi_sources())
    series, _ = store.load("cpi_u")
    assert series["1913-01"] == 9.8 and series["2021-01"] == 263.0
    assert meta["primary_check"]["overlap_rows"] == 12 and meta["primary_check"]["mismatches"] == 0


def test_mirror_that_disagrees_with_publisher_is_rejected(env, con):
    meta = store.fetch("cpi_u", con, _get=_cpi_sources(tamper="2020-05"))
    series, _ = store.load("cpi_u")
    assert meta["is_primary_source"] is True and meta["primary_check"] is None and "1913-01" not in series


def test_acs_rent_sends_key_without_storing_it(env, con, monkeypatch):
    import json as _j
    monkeypatch.setenv("CENSUS_API_KEY", "secret123")
    seen = []
    head = ["NAME", "B25064_001E", "B25031_002E", "B25031_003E", "B25031_004E", "B25031_005E", "B25031_006E", "metro"]

    def fake_get(url):
        seen.append(url)
        return _j.dumps([head, ["New York", "1900", "1700", "1800", "2100", "2400", "-666666666", "35620"]]).encode()
    meta = store.fetch("acs_metro_rent", con, _get=fake_get)
    series, _ = store.load("acs_metro_rent")
    assert seen[0].endswith("&key=secret123") and "secret123" not in _j.dumps(meta)
    assert series["35620:br1"] == 1800 and "35620:br4" not in series and meta["last"].startswith("ACS ")
    monkeypatch.delenv("CENSUS_API_KEY")
    with pytest.raises(http.FetchError, match="CENSUS_API_KEY is not set"):
        store.fetch("acs_metro_rent", _get=fake_get)


def test_http_errors_mask_api_keys():
    assert http._safe("https://x/data?get=A&key=abc123 failed") == "https://x/data?get=A&key=*** failed"


def test_electricity_datasets_come_from_the_bls_api():
    from pta.adapters.datasets import registry
    raw = json.dumps({"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"data": [
        {"year": "2026", "period": "M10", "value": "0.190"}, {"year": "2026", "period": "M13", "value": "0.18"},
        {"year": "2025", "period": "M10", "value": "-"}]}]}}).encode()
    for ds, series in (("cpi_electricity", "CUUR0000SEHF01"), ("avg_price_electricity", "APU000072610"),
                       ("cpi_apparel", "CUUR0000SAA"), ("cpi_furnishings", "CUUR0000SAH3"), ("cpi_new_vehicles", "CUUR0000SETA01")):
        d = registry.DATASETS[ds]
        assert d.sources[0].url.startswith("https://api.bls.gov/publicAPI/v2/timeseries/data/" + series + "?")
        assert d.publisher == "U.S. Bureau of Labor Statistics" and "shutdown" in d.caveats
        assert d.sources[0].parse(raw) == {"2026-10": 0.19}  # annual average and missing month left out


def test_bls_get_sends_the_key_only_when_set(monkeypatch, tmp_path):
    raw = json.dumps({"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"data": [
        {"year": "2026", "period": f"M{m:02d}", "value": "1.0"} for m in range(1, 13)]}]}}).encode()
    asked = []

    def get(url, data=None):
        asked.append(url)
        return raw
    monkeypatch.delenv("BLS_API_KEY", raising=False)
    store.fetch("cpi_apparel", _get=get)
    monkeypatch.setenv("BLS_API_KEY", "abcdef123456")
    store.fetch("cpi_apparel", _get=get)
    assert "registrationkey" not in asked[0] and asked[1].endswith("&registrationkey=abcdef123456")
    monkeypatch.delenv("CENSUS_API_KEY", raising=False)
    with pytest.raises(Exception):  # a required key still stops the source
        store.fetch("acs_metro_rent", _get=get)


def test_every_registered_dataset_is_in_the_rights_ledger():
    # s007 was held 4 times on 12-04 because BLS series were fetched with no ledger entry
    from pathlib import Path
    ids = {r["asset_id"] for r in json.loads((Path(__file__).parent.parent / "rights" / "ledger.json").read_text())}
    assert not [k for k in registry.DATASETS if f"dataset:{k}" not in ids]
