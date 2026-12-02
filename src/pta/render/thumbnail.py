"""Long-form thumbnails, drawn in code from the plan (no generated images).

The big number is a data point reference (`"@name|decimals"`), so it is the same recomputed value the
video shows. Two layouts of the same facts are made for the A/B comparison:
A = paper background, left aligned (the channel look). B = ink background, centred, label in a red band.
The same plan always gives the same two files.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from .. import plan as planmod
from ..core.hashing import sha256_file
from . import style
from .style import CREAM, INK, MUTED, RED, SS, Canvas

SIZE = (1280, 720)
VARIANTS = ("A", "B")
MAX_BYTES = 2 * 1024 * 1024  # thumbnails.set limit
MARGIN = 72
BRAND = "PRICE TAG ATLAS"
ASSET_IDS = style.FONT_ASSET_IDS


def number_text(plan: dict) -> str:
    """The big number exactly as drawn: prefix + value rounded to the referenced digits + suffix."""
    spec = plan["thumbnail"]
    v = planmod._resolve(spec["number"], plan["data_points"])
    dec = int(spec["number"].rpartition("|")[2])
    return f"{spec.get('prefix', '')}{abs(v):,.{dec}f}{spec.get('suffix', '')}"


def _fit(text: str, weight: str, max_w: float, size: int, floor: int = 24) -> int:
    while size > floor and style.font(size * SS, weight).getlength(text) / SS > max_w:
        size -= 2
    return size


def _width(text: str, weight: str, size: int) -> float:
    return style.font(size * SS, weight).getlength(text) / SS


def render(plan: dict, variant: str = "A") -> Image.Image:
    spec = plan["thumbnail"]
    w, h = SIZE
    num, label, kicker = number_text(plan), spec["label"].upper(), spec.get("kicker", "").upper()
    inner = w - 2 * MARGIN
    if variant == "A":
        c = Canvas(w, h)
        if kicker:
            c.rect(MARGIN, 76, MARGIN + 22, 98, fill=RED)
            c.text(MARGIN + 38, 87, kicker, _fit(kicker, "SemiBold", inner - 38, 40), fill=MUTED, weight="SemiBold", anchor="lm")
        size = _fit(num, "Black", inner, 330)
        c.text(MARGIN - size * 0.03, 318, num, size, fill=INK, anchor="lm")
        c.rect(MARGIN, 478, MARGIN + min(_width(num, "Black", size), inner), 496, fill=RED)
        c.text(MARGIN, 572, label, _fit(label, "Bold", inner, 74), fill=INK, weight="Bold", anchor="lm")
        c.text(w - MARGIN, 668, BRAND, 24, fill=MUTED, weight="SemiBold", anchor="rm")
    elif variant == "B":
        c = Canvas(w, h, inverted=True)
        if kicker:
            c.text(w / 2, 92, kicker, _fit(kicker, "SemiBold", inner, 40), fill=(170, 164, 152), weight="SemiBold", anchor="mm")
        size = _fit(num, "Black", inner, 350)
        c.text(w / 2, 318, num, size, fill=CREAM, anchor="mm")
        ls = _fit(label, "Bold", inner - 80, 66)
        half = _width(label, "Bold", ls) / 2 + 40
        c.rect(w / 2 - half, 520, w / 2 + half, 628, fill=RED, rad=10)
        c.text(w / 2, 574, label, ls, fill=CREAM, weight="Bold", anchor="mm")
        c.text(w / 2, 678, BRAND, 22, fill=(170, 164, 152), weight="SemiBold", anchor="mm")
    else:
        raise ValueError(f"unknown thumbnail variant {variant!r}")
    return c.im.resize(SIZE, Image.LANCZOS)


def build(plan: dict, out_dir: Path) -> dict:
    """Write thumb_a.jpg and thumb_b.jpg. Returns {variant: {"file", "sha256"}}."""
    out = {}
    for v in VARIANTS:
        path = out_dir / f"thumb_{v.lower()}.jpg"
        render(plan, v).save(path, "JPEG", quality=92, subsampling=0, optimize=False)
        if path.stat().st_size > MAX_BYTES:
            raise RuntimeError(f"{path.name} is over the 2 MB thumbnail limit")
        out[v] = {"file": path.name, "sha256": sha256_file(path)}
    return out
