"""plan.json loading: schema validation, data-point evaluation and @ref resolution."""
from __future__ import annotations

import copy
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable

import jsonschema

from . import calc
from .adapters.datasets.registry import Series
from .core import config
from .core.hashing import sha256_json

SCHEMA_PATH = config.ROOT / "contracts" / "plan.schema.json"


def round_half_up(v: float, decimals: int) -> float:
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(repr(v)).quantize(q, rounding=ROUND_HALF_UP))


def load_raw(path: str | Path) -> dict:
    plan = json.loads(Path(path).read_text())
    jsonschema.validate(plan, json.loads(SCHEMA_PATH.read_text()))
    ids = [line["id"] for line in plan["script"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate script line ids")
    return plan


def fill_values(plan: dict, loader: Callable[[str], Series]) -> dict:
    """Planner step: compute every data point from its expr. Returns a new plan."""
    plan = copy.deepcopy(plan)
    for dp in plan["data_points"].values():
        if "expr" in dp:
            dp["value"] = round(calc.evaluate(dp["expr"], loader), 6)
    return plan


def dp_value(dp: dict) -> float:
    return float(dp["literal"]) if "literal" in dp else float(dp["value"])


def _resolve(node, dps: dict):
    if isinstance(node, str) and node.startswith("@"):
        name, _, dec = node[1:].partition("|")
        if name not in dps:
            raise KeyError(f"unknown data point reference {node}")
        v = dp_value(dps[name])
        if dec != "":
            v = round_half_up(v, int(dec))
            return int(v) if int(dec) == 0 else v
        return v
    if isinstance(node, dict):
        return {k: _resolve(v, dps) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(v, dps) for v in node]
    return node


def resolve(plan: dict) -> dict:
    """Replace "@name" / "@name|decimals" in scene specs with data point values."""
    for name, dp in plan["data_points"].items():
        if "literal" not in dp and "value" not in dp:
            raise ValueError(f"data point {name} has no value; run `pta fill` first")
    out = copy.deepcopy(plan)
    for line in out["script"]:
        line["scene"] = _resolve(line["scene"], plan["data_points"])
    return out


def plan_hash(plan: dict) -> str:
    return sha256_json(plan)


def script_text(plan: dict) -> str:
    return " ".join(line["cap"] for line in plan["script"])
