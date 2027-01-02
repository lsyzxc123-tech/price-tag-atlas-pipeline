"""Dataset registry: where each series comes from, its license, and how to parse it.

Sources are tried in order. The first entry is the primary (official) source;
later entries are free mirrors used only when the primary is unreachable.
Every fetch stores the raw file, its sha256, the URL used and the retrieval date,
so a video's numbers can be traced to an exact file (CLAUDE.md 3: 출처·조회일 기록).
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass
from typing import Callable
from xml.etree import ElementTree as ET

Series = dict[str, float]  # key -> value. Time series use "YYYY-MM"; cross-sections use their own keys (see below).


def parse_bls_api(raw: bytes) -> Series:
    doc = json.loads(raw)
    if doc.get("status") != "REQUEST_SUCCEEDED":
        raise ValueError(f"BLS API status: {doc.get('status')} {doc.get('message')}")
    out: Series = {}
    for row in doc["Results"]["series"][0]["data"]:
        p = row["period"]
        if p.startswith("M") and p != "M13" and row["value"] not in ("-", ""):
            out[f"{row['year']}-{p[1:]}"] = float(row["value"])
    return out


def parse_datahub_cpi(raw: bytes) -> Series:
    out: Series = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        if row["Index"]:
            out[row["Date"][:7]] = float(row["Index"])
    return out


# ---- BLS OEWS (wages by occupation and metro area) --------------------------------------
# Series ID layout (https://www.bls.gov/help/hlpforma.htm#OE): "OE" + "U" + area type "M" +
# 7-digit area + 6-digit industry (000000 = all) + 6-digit SOC + 2-digit data type (13 = annual median).
# Dataset key: "<SOC>@<CBSA>", e.g. s('oews_metro_median', '29-1141@35620').
OEWS_OCCUPATIONS = {
    "29-1141": "Registered nurses",
    "25-2021": "Elementary school teachers, except special education",
    "53-3032": "Heavy and tractor-trailer truck drivers",
    "15-1252": "Software developers",
    "41-2031": "Retail salespersons",
}
METROS = {  # CBSA code -> short name used on screen
    "35620": "New York", "31080": "Los Angeles", "16980": "Chicago", "26420": "Houston", "33100": "Miami",
}


def oews_series_id(soc: str, cbsa: str, datatype: str = "13") -> str:
    return f"OEUM00{cbsa}000000{soc.replace('-', '')}{datatype}"


def oews_request_body() -> bytes:
    ids = [oews_series_id(o, a) for o in OEWS_OCCUPATIONS for a in METROS]  # 25 = unregistered API limit per query
    body: dict = {"seriesid": ids}
    if key := os.environ.get("BLS_API_KEY"):  # free registration key: 500 queries/day instead of 25 per shared IP
        body["registrationkey"] = key
    return json.dumps(body).encode()


def parse_oews_api(raw: bytes) -> tuple[Series, str]:
    doc = json.loads(raw)
    if doc.get("status") != "REQUEST_SUCCEEDED":
        raise ValueError(f"BLS API status: {doc.get('status')} {doc.get('message')}")
    out: Series = {}
    years = set()
    for ser in doc["Results"]["series"]:
        m = re.fullmatch(r"OEUM00(\d{5})000000(\d{2})(\d{4})13", ser["seriesID"])
        if not m or not ser["data"]:
            continue
        row = max(ser["data"], key=lambda r: r["year"])
        v = row["value"].replace(",", "")
        if not re.fullmatch(r"\d+(\.\d+)?", v):  # "-", "*", "#": not published or top-coded
            continue
        out[f"{m.group(2)}-{m.group(3)}@{m.group(1)}"] = float(v)
        years.add(row["year"])
    if len(years) != 1:
        raise ValueError(f"expected one OEWS reference year, got {sorted(years)}")
    return out, f"May {years.pop()}"


# ---- HUD 50th percentile (median) rents by FMR area ----------------------------------------
# Dataset key: "<CBSA>:br<bedrooms>", e.g. s('hud_rent50', '35620:br1'). Where HUD splits a metro
# into several FMR areas, the row whose name starts with the metro's principal city is used.
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _describe_payload(raw: bytes) -> str:
    """Short, safe description of a non-xlsx reply (size, kind, page title) so a failed run says why."""
    head = raw[:2048].lstrip().lower()
    if head.startswith((b"<!doctype html", b"<html")):
        m = re.search(rb"<title[^>]*>(.{0,80}?)</title>", raw[:4096], re.I | re.S)
        title = re.sub(r"[^\w .,:;()/-]", "?", m.group(1).decode("utf-8", "replace").strip()) if m else "no title"
        return f"{len(raw)} bytes of HTML ({title})"
    return f"{len(raw)} bytes, starts with {raw[:4].hex() or 'nothing'}"


def read_xlsx_rows(raw: bytes) -> list[list[str]]:
    """First worksheet of an .xlsx as rows of strings (standard library only)."""
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise ValueError(f"download is not an xlsx/zip: {_describe_payload(raw)}") from None
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    sheet = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[0]
    rows = []
    for row in ET.fromstring(z.read(sheet)).iter(f"{{{_NS['m']}}}row"):
        cells: dict[int, str] = {}
        for c in row.findall("m:c", _NS):
            col = 0
            for ch in re.match(r"[A-Z]+", c.get("r", "A")).group(0):
                col = col * 26 + ord(ch) - 64
            v = c.find("m:v", _NS)
            if c.get("t") == "s" and v is not None:
                cells[col - 1] = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                cells[col - 1] = "".join(t.text or "" for t in c.iter(f"{{{_NS['m']}}}t"))
            elif v is not None:
                cells[col - 1] = v.text or ""
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return rows


def parse_hud_rent50(raw: bytes) -> tuple[Series, str]:
    rows = [r for r in read_xlsx_rows(raw) if r]
    head = [h.strip().lower() for h in rows[0]]
    beds = {int(m.group(1)): i for i, h in enumerate(head) if (m := re.fullmatch(r"rent_?50_?([0-4])(?:br)?", h))}
    code = next((i for i, h in enumerate(head) if h in ("cbsasub", "hud_area_code", "fmr_area", "metro_code")), None)
    name = next((i for i, h in enumerate(head) if h in ("areaname", "hud_area_name", "area_name")), None)
    if len(beds) != 5 or code is None or name is None:
        raise ValueError(f"unexpected HUD columns: {head}")
    out: Series = {}
    for r in rows[1:]:
        r = r + [""] * (len(head) - len(r))
        m = re.match(r"METRO(\d{5})", r[code])
        if not m or m.group(1) not in METROS:
            continue
        cbsa = m.group(1)
        principal = r[name].startswith(METROS[cbsa])
        if f"{cbsa}:br1" in out and not principal:
            continue  # keep the principal-city FMR area when a metro has several
        for n, i in beds.items():
            out[f"{cbsa}:br{n}"] = float(r[i])
    return out, "FY2027"


# ---- Census ACS 1-year median gross rent by metro area ---------------------------------------
# Tables B25064 (all units) and B25031 (by bedrooms). Dataset key: "<CBSA>:all" or "<CBSA>:br<0-4>",
# e.g. s('acs_metro_rent', '35620:br1'). Gross rent = contract rent plus utilities.
ACS_YEAR = 2024
_ACS_VARS = {"B25064_001E": "all", "B25031_002E": "br0", "B25031_003E": "br1", "B25031_004E": "br2",
             "B25031_005E": "br3", "B25031_006E": "br4"}
ACS_URL = (f"https://api.census.gov/data/{ACS_YEAR}/acs/acs1?get=NAME,{','.join(_ACS_VARS)}"
           f"&for=metropolitan%20statistical%20area/micropolitan%20statistical%20area:{','.join(METROS)}")


def parse_acs_rent(raw: bytes) -> tuple[Series, str]:
    try:
        rows = json.loads(raw)
    except ValueError:
        raise ValueError("Census API did not return JSON (missing or invalid key?)") from None
    head = rows[0]
    geo = len(head) - 1  # the geography code is the last column
    out: Series = {}
    for r in rows[1:]:
        for var, label in _ACS_VARS.items():
            v = r[head.index(var)]
            if v is not None and float(v) > 0:  # negative codes mean "not available"
                out[f"{r[geo]}:{label}"] = float(v)
    return out, f"ACS {ACS_YEAR} 1-year"


# ---- Census ACS 1-year rent, income and rent burden by state -----------------------------------
# Tables B25064 (median gross rent), B19013 (median household income) and B25071 (median gross rent as a percentage
# of household income, renter households). Dataset key: "<postal>:<measure>", e.g. s('acs_state', 'CA:burden').
# Measures: rent (dollars a month), income (dollars a year), burden (percent). One request, the same key as
# acs_metro_rent. Staged: not in DATASETS until the owner approves its use (see STAGED_DATASETS below).
STATES = {  # FIPS -> (postal code, name on screen); 50 states, DC and Puerto Rico
    "01": ("AL", "Alabama"), "02": ("AK", "Alaska"), "04": ("AZ", "Arizona"), "05": ("AR", "Arkansas"),
    "06": ("CA", "California"), "08": ("CO", "Colorado"), "09": ("CT", "Connecticut"), "10": ("DE", "Delaware"),
    "11": ("DC", "District of Columbia"), "12": ("FL", "Florida"), "13": ("GA", "Georgia"), "15": ("HI", "Hawaii"),
    "16": ("ID", "Idaho"), "17": ("IL", "Illinois"), "18": ("IN", "Indiana"), "19": ("IA", "Iowa"),
    "20": ("KS", "Kansas"), "21": ("KY", "Kentucky"), "22": ("LA", "Louisiana"), "23": ("ME", "Maine"),
    "24": ("MD", "Maryland"), "25": ("MA", "Massachusetts"), "26": ("MI", "Michigan"), "27": ("MN", "Minnesota"),
    "28": ("MS", "Mississippi"), "29": ("MO", "Missouri"), "30": ("MT", "Montana"), "31": ("NE", "Nebraska"),
    "32": ("NV", "Nevada"), "33": ("NH", "New Hampshire"), "34": ("NJ", "New Jersey"), "35": ("NM", "New Mexico"),
    "36": ("NY", "New York"), "37": ("NC", "North Carolina"), "38": ("ND", "North Dakota"), "39": ("OH", "Ohio"),
    "40": ("OK", "Oklahoma"), "41": ("OR", "Oregon"), "42": ("PA", "Pennsylvania"), "44": ("RI", "Rhode Island"),
    "45": ("SC", "South Carolina"), "46": ("SD", "South Dakota"), "47": ("TN", "Tennessee"), "48": ("TX", "Texas"),
    "49": ("UT", "Utah"), "50": ("VT", "Vermont"), "51": ("VA", "Virginia"), "53": ("WA", "Washington"),
    "54": ("WV", "West Virginia"), "55": ("WI", "Wisconsin"), "56": ("WY", "Wyoming"), "72": ("PR", "Puerto Rico"),
}
_ACS_STATE_VARS = {"B25064_001E": "rent", "B19013_001E": "income", "B25071_001E": "burden"}
ACS_STATE_URL = (f"https://api.census.gov/data/{ACS_YEAR}/acs/acs1?get=NAME,{','.join(_ACS_STATE_VARS)}"
                 "&for=state:*")


def parse_acs_state(raw: bytes) -> tuple[Series, str]:
    try:
        rows = json.loads(raw)
    except ValueError:
        raise ValueError("Census API did not return JSON (missing or invalid key?)") from None
    if not isinstance(rows, list) or not rows or "state" not in rows[0]:
        raise ValueError("unexpected Census response: no 'state' column")
    head = rows[0]
    missing = [v for v in _ACS_STATE_VARS if v not in head]
    if missing:
        raise ValueError(f"unexpected Census columns, missing {missing}")
    out: Series = {}
    for r in rows[1:]:
        fips = r[head.index("state")]
        if fips not in STATES:
            continue  # a geography we do not name on screen
        postal = STATES[fips][0]
        for var, label in _ACS_STATE_VARS.items():
            v = r[head.index(var)]
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            # negative codes (-666666666 and the like) mean "not available"; B25071 is capped at 50.0 ("50.0+")
            if x > 0 and x == x and x != float("inf"):
                out[f"{postal}:{label}"] = x
    return out, f"ACS {ACS_YEAR} 1-year"


@dataclass(frozen=True)
class Source:
    url: str
    parse: Callable  # bytes -> Series, or (Series, period label) for cross-sections
    note: str
    body: Callable[[], bytes] | None = None  # POST body builder; None = GET
    key_env: str | None = None  # env var holding an API key, sent as &key=; never stored or logged
    key_param: str = "key"  # query parameter the key goes in
    key_optional: bool = False  # True: without the variable the request goes out keyless (BLS: lower daily limit)


# free registration key when set: 500 queries a day instead of 25 per shared runner IP
BLS_KEY = {"key_env": "BLS_API_KEY", "key_param": "registrationkey", "key_optional": True}


@dataclass(frozen=True)
class Dataset:
    id: str
    title: str
    publisher: str
    landing_url: str
    license: str
    sources: tuple[Source, ...]
    caveats: str = ""
    min_rows: int = 12
    extend_history: bool = False  # primary serves a recent window only; older rows come from a cross-checked mirror


DATASETS: dict[str, Dataset] = {
    "cpi_u": Dataset(
        id="cpi_u",
        title="CPI-U, U.S. city average, all items, NSA (CUUR0000SA0, 1982-84=100)",
        publisher="U.S. Bureau of Labor Statistics",
        landing_url="https://www.bls.gov/cpi/",
        license="U.S. Government work, public domain (mirror: ODC-PDDL-1.0)",
        sources=(
            Source("https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SA0?startyear=2017&endyear=2026",
                   parse_bls_api, "BLS Public API v2 (10-year window without a key)"),
            Source("https://raw.githubusercontent.com/datasets/cpi-us/main/data/cpiai.csv",
                   parse_datahub_cpi, "datahub.io core/cpi-us mirror of the BLS API, full history"),
        ),
        extend_history=True,
        caveats="2025-10 was not collected (federal shutdown); compute year-over-year by date, never by row offset.",
    ),
    "cpi_electricity": Dataset(
        id="cpi_electricity",
        title="CPI-U, U.S. city average, electricity, NSA (CUUR0000SEHF01, 1982-84=100)",
        publisher="U.S. Bureau of Labor Statistics",
        landing_url="https://www.bls.gov/cpi/",
        license="U.S. Government work, public domain",
        sources=(Source("https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SEHF01?startyear=2017&endyear=2026",
                        parse_bls_api, "BLS Public API v2, 10-year window", **BLS_KEY),),
        caveats="An index of the price of residential electricity, not a bill: it does not count how much power a home uses. "
                "2025-10 was not collected (federal shutdown); compute year-over-year by date, never by row offset.",
    ),
    "avg_price_electricity": Dataset(
        id="avg_price_electricity",
        title="Average price, electricity per kWh, U.S. city average (APU000072610), U.S. dollars",
        publisher="U.S. Bureau of Labor Statistics",
        landing_url="https://www.bls.gov/cpi/factsheets/average-prices.htm",
        license="U.S. Government work, public domain",
        sources=(Source("https://api.bls.gov/publicAPI/v2/timeseries/data/APU000072610?startyear=2017&endyear=2026",
                        parse_bls_api, "BLS Public API v2, 10-year window", **BLS_KEY),),
        caveats="Average price per kilowatt-hour paid by urban households, including fees and taxes; a national average, "
                "not a state or utility rate. 2025-10 was not collected (federal shutdown).",
    ),
    "cpi_apparel": Dataset(
        id="cpi_apparel",
        title="CPI-U, U.S. city average, apparel, NSA (CUUR0000SAA)",
        publisher="U.S. Bureau of Labor Statistics",
        landing_url="https://www.bls.gov/cpi/",
        license="U.S. Government work, public domain",
        sources=(Source("https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SAA?startyear=2017&endyear=2026",
                        parse_bls_api, "BLS Public API v2, 10-year window", **BLS_KEY),),
        caveats="A price index for this item group, not a price in dollars; the index base differs between items, so compare "
                "percentage changes, never index levels across items. 2025-10 was not collected (federal shutdown); compute "
                "changes by date, never by row offset.",
    ),
    "cpi_furnishings": Dataset(
        id="cpi_furnishings",
        title="CPI-U, U.S. city average, household furnishings and operations, NSA (CUUR0000SAH3)",
        publisher="U.S. Bureau of Labor Statistics",
        landing_url="https://www.bls.gov/cpi/",
        license="U.S. Government work, public domain",
        sources=(Source("https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SAH3?startyear=2017&endyear=2026",
                        parse_bls_api, "BLS Public API v2, 10-year window", **BLS_KEY),),
        caveats="A price index for this item group, not a price in dollars; the index base differs between items, so compare "
                "percentage changes, never index levels across items. 2025-10 was not collected (federal shutdown); compute "
                "changes by date, never by row offset.",
    ),
    "cpi_new_vehicles": Dataset(
        id="cpi_new_vehicles",
        title="CPI-U, U.S. city average, new vehicles, NSA (CUUR0000SETA01)",
        publisher="U.S. Bureau of Labor Statistics",
        landing_url="https://www.bls.gov/cpi/",
        license="U.S. Government work, public domain",
        sources=(Source("https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SETA01?startyear=2017&endyear=2026",
                        parse_bls_api, "BLS Public API v2, 10-year window", **BLS_KEY),),
        caveats="A price index for this item group, not a price in dollars; the index base differs between items, so compare "
                "percentage changes, never index levels across items. 2025-10 was not collected (federal shutdown); compute "
                "changes by date, never by row offset.",
    ),
    "oews_metro_median": Dataset(
        id="oews_metro_median",
        title="Occupational Employment and Wage Statistics, annual median wage by occupation and metropolitan area",
        publisher="U.S. Bureau of Labor Statistics",
        landing_url="https://www.bls.gov/oes/",
        license="U.S. Government work, public domain",
        sources=(Source("https://api.bls.gov/publicAPI/v2/timeseries/data/", parse_oews_api,
                        "BLS Public API v2, POST, 25 series (5 occupations x 5 metros); 25 queries/day without a key",
                        body=oews_request_body),),
        caveats="Median of wage-and-salary workers in the metro area; excludes the self-employed. Annual = hourly x 2,080 except "
                "where BLS publishes annual-only wages (e.g. teachers).",
        min_rows=5,
    ),
    "hud_rent50": Dataset(
        id="hud_rent50",
        title="HUD 50th Percentile Rent Estimates by FMR area, FY2027",
        publisher="U.S. Department of Housing and Urban Development",
        landing_url="https://www.huduser.gov/portal/datasets/50per.html",
        license="U.S. Government work, public domain",
        sources=(Source("https://www.huduser.gov/portal/datasets/50thper/FY2027_FMR_50_area.xlsx", parse_hud_rent50,
                        "HUD USER, area-level Excel file (link read on the dataset page 2026-11-30)"),),
        caveats="Median gross rent (rent plus utilities) estimated by HUD for standard-quality units; these are not Fair Market "
                "Rents. A metro can contain several HUD FMR areas; the principal-city area is used.",
        min_rows=5,
    ),
    "acs_metro_rent": Dataset(
        id="acs_metro_rent",
        title=f"American Community Survey {ACS_YEAR} 1-year, median gross rent by metropolitan area (B25064, B25031)",
        publisher="U.S. Census Bureau",
        landing_url="https://www.census.gov/programs-surveys/acs",
        license="U.S. Government work, public domain",
        sources=(Source(ACS_URL, parse_acs_rent, "Census Data API, key required", key_env="CENSUS_API_KEY"),),
        caveats="Survey estimate with a margin of error. Gross rent includes utilities and covers all occupied rental units, "
                "not only units currently on the market, so it runs below asking rents.",
        min_rows=5,
    ),
}


# Datasets that are built and tested but not used by the daily run or the planner yet: `pta fetch <id>` can cache them
# for an offline look, nothing else reads them. Moving an entry into DATASETS is the switch, and needs the owner's
# approval (PTA evaluation freeze, 2026-12).
STAGED_DATASETS: dict[str, Dataset] = {
    "acs_state": Dataset(
        id="acs_state",
        title=f"American Community Survey {ACS_YEAR} 1-year, median gross rent, median household income and rent as a "
              "share of income by state (B25064, B19013, B25071)",
        publisher="U.S. Census Bureau",
        landing_url="https://www.census.gov/programs-surveys/acs",
        license="U.S. Government work, public domain",
        sources=(Source(ACS_STATE_URL, parse_acs_state, "Census Data API, key required", key_env="CENSUS_API_KEY"),),
        caveats="Survey estimates with a margin of error. Rent is gross rent (rent plus utilities) of all occupied rental "
                "units, below asking rents. Income is household income of all households, not only renters, so rent "
                "divided by income is not the burden: use the burden measure, which is computed per renter household and "
                "is capped at 50 percent. A state figure hides large differences between its cities.",
        min_rows=100,  # 52 areas x 3 measures; far fewer means a partial or wrong response
    ),
}


def lookup(dataset_id: str) -> Dataset:
    """A registered or staged dataset by id (KeyError if neither)."""
    return DATASETS[dataset_id] if dataset_id in DATASETS else STAGED_DATASETS[dataset_id]

# Notices the data providers' API terms require wherever their data is shown (checked 2026-12-05 KST):
# BLS API terms (https://www.bls.gov/developers/termsOfService.htm): this sentence must be "clearly stated" and the
# retrieval date cited; Census Data API terms (https://www.census.gov/data/developers/terms-of-service.html, page not
# reachable from the build environment; wording as published in the terms and quoted by Census-API client libraries).
BLS_API_NOTICE = ("BLS.gov cannot vouch for the data or analyses derived from these data after the data have been "
                  "retrieved from BLS.gov.")
CENSUS_API_NOTICE = "This product uses the Census Bureau Data API but is not endorsed or certified by the Census Bureau."
API_NOTICES = {"https://api.bls.gov/": BLS_API_NOTICE, "https://api.census.gov/": CENSUS_API_NOTICE}


def notices(dataset_ids) -> list[str]:
    """The required notices for these datasets, once each, in a fixed order. A dataset counts when any of its
    sources is the provider's API (a mirror fallback does not remove the duty: the primary is the API)."""
    out = []
    for prefix, text in API_NOTICES.items():
        if any(s.url.startswith(prefix) for d in dataset_ids if d in DATASETS for s in DATASETS[d].sources) and text not in out:
            out.append(text)
    return out
