"""Fetch, cache and load datasets."""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
from pathlib import Path

from ...core import budget, config
from ...core.hashing import sha256_bytes
from ...core.log import get_logger
from .. import http
from .registry import DATASETS, Series

log = get_logger("datasets")


def _dir() -> Path:
    d = config.DATA_DIR / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(dataset_id: str, con: sqlite3.Connection | None = None, *, _get=http.get) -> dict:
    """Download a dataset from the first reachable source and cache it. Returns its metadata."""
    ds = DATASETS[dataset_id]
    errors = []
    for i, src in enumerate(ds.sources):
        try:
            url = src.url
            if src.key_env and os.environ.get(src.key_env):
                url += f"&{src.key_param}=" + os.environ[src.key_env]
            elif src.key_env and not src.key_optional:
                raise ValueError(f"{src.key_env} is not set")
            raw = _get(url, data=src.body()) if src.body else _get(url)
            parsed = src.parse(raw)
            series, period = parsed if isinstance(parsed, tuple) else (parsed, None)
            if len(series) < ds.min_rows:
                raise ValueError(f"only {len(series)} rows parsed")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{src.url}: {e}")
            log.warning(f"source {i} failed for {dataset_id}: {e}")
            continue
        check = None
        if i == 0 and ds.extend_history:
            # The primary source only serves a recent window. Take older history from a mirror,
            # but only if every overlapping value is identical to the publisher's.
            ext = _extend(ds, series, _get)
            if ext:
                series, raw_mirror, check = ext
                (_dir() / f"{ds.id}.primary.raw").write_bytes(raw)
                check["primary_sha256"] = sha256_bytes(raw)
                raw = raw_mirror
        meta = {
            "dataset": ds.id, "title": ds.title, "publisher": ds.publisher,
            "landing_url": ds.landing_url, "license": ds.license, "caveats": ds.caveats,
            "fetched_from": check["history_from"] if check else src.url, "source_note": src.note,
            "is_primary_source": i == 0 and check is None, "primary_check": check,
            "retrieved": dt.date.today().isoformat(), "sha256": sha256_bytes(raw),
            "first": period or min(series), "last": period or max(series), "rows": len(series),
        }
        (_dir() / f"{ds.id}.raw").write_bytes(raw)
        (_dir() / f"{ds.id}.json").write_text(json.dumps({"meta": meta, "series": series}, indent=1, sort_keys=True))
        if con is not None:
            budget.record(con, f"dataset:{ds.id}", 0.0, units=len(raw), note=src.url)
        return meta
    raise http.FetchError(f"all sources failed for {dataset_id}: " + " | ".join(errors))


def _extend(ds, primary: Series, _get) -> tuple[Series, bytes, dict] | None:
    for src in ds.sources[1:]:
        try:
            raw = _get(src.url)
            mirror = src.parse(raw)
        except Exception as e:  # noqa: BLE001
            log.warning(f"history mirror failed for {ds.id}: {e}")
            continue
        overlap = sorted(set(primary) & set(mirror))
        diffs = [k for k in overlap if abs(primary[k] - mirror[k]) > 1e-6]
        extra = [k for k in mirror if k >= min(primary) and k not in primary]
        if diffs or extra or len(overlap) < ds.min_rows:
            log.warning(f"mirror for {ds.id} rejected: {len(diffs)} differing, {len(extra)} unknown, {len(overlap)} overlapping")
            continue
        return ({**mirror, **primary}, raw, {
            "against": ds.sources[0].url, "history_from": src.url, "overlap_rows": len(overlap), "mismatches": 0,
            "overlap_first": overlap[0], "overlap_last": overlap[-1], "primary_only_rows": len(set(primary) - set(mirror)),
        })
    return None


def load(dataset_id: str) -> tuple[Series, dict]:
    p = _dir() / f"{dataset_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"dataset {dataset_id} not cached; run `pta fetch {dataset_id}`")
    doc = json.loads(p.read_text())
    return doc["series"], doc["meta"]
