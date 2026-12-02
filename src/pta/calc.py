"""Numbers are computed here, never by an LLM (SYSTEM_SPEC 6.2).

A plan's data point carries an `expr` such as
    s('cpi_u','2026-09') / s('cpi_u','2020-01') * 100
The Planner fills `value` by evaluating it; the Reviewer re-evaluates it against
the cached dataset and rejects any mismatch.
"""
from __future__ import annotations

import ast
import operator as op
from typing import Callable

from .adapters.datasets.registry import Series

_UN = {ast.USub: op.neg, ast.UAdd: op.pos}


class ExprError(ValueError):
    pass


def _pow(a, b):
    """Powers are for compounding (rates and years). A huge exponent in a model-written plan would hang the run."""
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or abs(b) > 200 or abs(a) > 1e6:
        raise ExprError("power out of range")
    return op.pow(a, b)


_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: _pow}


def shift_month(ym: str, months: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    n = y * 12 + (m - 1) + months
    return f"{n // 12:04d}-{n % 12 + 1:02d}"


def pct_change(series: Series, ym: str, months: int = 12) -> float:
    """Percent change vs the same month `months` earlier, matched by date (gaps raise KeyError)."""
    return (series[ym] / series[shift_month(ym, -months)] - 1) * 100


def annual_avg(series: Series, year: int) -> float:
    """Average of the 12 monthly values of a calendar year. Incomplete years raise KeyError."""
    return sum(series[f"{int(year):04d}-{m:02d}"] for m in range(1, 13)) / 12


def down_years(series: Series, first: int, last: int) -> list[int]:
    """Years in [first, last] whose annual average is below the previous year's."""
    return [y for y in range(int(first), int(last) + 1) if annual_avg(series, y) < annual_avg(series, y - 1)]


def evaluate(expr: str, loader: Callable[[str], Series]) -> float:
    """Evaluate an arithmetic expression over dataset lookups. No names, attributes or imports."""

    def s(ds: str, ym: str) -> float:
        series = loader(ds)
        if ym not in series:
            raise ExprError(f"{ds} has no value for {ym}")
        return series[ym]

    funcs: dict[str, Callable] = {
        "s": s,
        "yoy": lambda ds, ym: pct_change(loader(ds), ym, 12),
        "pct": lambda a, b: (a / b - 1) * 100,
        "neg_months": lambda ds, a, b: sum(1 for ym in sorted(loader(ds)) if a <= ym <= b
                                           and shift_month(ym, -12) in loader(ds) and pct_change(loader(ds), ym) < 0),
        "avg": lambda ds, year: annual_avg(loader(ds), year),
        "down_years": lambda ds, first, last: len(down_years(loader(ds), first, last)),
        "last_down_year": lambda ds, first, last: max(down_years(loader(ds), first, last)),
        "round": round, "abs": abs, "min": min, "max": max,
    }

    def ev(node: ast.AST):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            a, b = ev(node.left), ev(node.right)
            if isinstance(a, str) or isinstance(b, str):  # text is only ever an argument of a lookup
                raise ExprError("arithmetic on text")
            return _BIN[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
            return _UN[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs and not node.keywords:
            return funcs[node.func.id](*[ev(a) for a in node.args])
        raise ExprError(f"unsupported expression element: {ast.dump(node)[:80]}")

    try:
        out = ev(ast.parse(expr, mode="eval"))
    except (SyntaxError, KeyError, ZeroDivisionError, TypeError, OverflowError) as e:
        raise ExprError(f"{expr!r}: {e}") from e
    if not isinstance(out, (int, float)):
        raise ExprError(f"{expr!r} did not produce a number")
    return float(out)


def paycheck_vs_rent(annual_wage: float, monthly_rent: float, *, tax_rate: float | None = None) -> dict:
    """Core arithmetic of the default angle: a median paycheck against a median rent.

    Gross figures are facts; anything after tax is an estimate and must be labelled so
    on screen together with the assumption used (SYSTEM_SPEC 6.2 rule 2).
    """
    if annual_wage <= 0 or monthly_rent < 0:
        raise ValueError("wage must be > 0 and rent >= 0")
    monthly_gross = annual_wage / 12
    out = {
        "monthly_gross": monthly_gross,
        "rent_share_gross_pct": monthly_rent / monthly_gross * 100,
        "left_after_rent_gross": monthly_gross - monthly_rent,
        "work_hours_for_rent": monthly_rent / (annual_wage / 2080),
        "rent_burdened": monthly_rent / monthly_gross > 0.30,  # HUD cost-burden threshold
    }
    if tax_rate is not None:
        net = monthly_gross * (1 - tax_rate)
        out.update({"monthly_net_est": net, "rent_share_net_est_pct": monthly_rent / net * 100,
                    "left_after_rent_net_est": net - monthly_rent})
    return out
