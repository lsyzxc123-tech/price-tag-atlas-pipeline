"""Legal and platform-rule checks (owner, 2026-12-05: "a video must have no legal problem"). Code-only, no API call.
`reviewer.preflight` runs them before rendering and `reviewer.review` runs them on the finished video; every one is
of kind "policy", so a hit makes the verdict REJECT. `publisher.gate` checks the stored description once more.

  endorsement       words that make a data publisher look like it endorses, approves or recommends something
                    (BLS API terms forbid misrepresenting their content; Census API terms forbid implying endorsement)
  commercial        links, sponsor, affiliate or promo-code wording: the upload declares no paid promotion, so a
                    video that carries any is outside what the channel may publish without the owner
  description_terms the description must carry every notice the data providers' API terms require, the AI-voice
                    line and the not-advice line

What code cannot read (statements about real, named people or companies, trademarks, advice phrased without the
listed words) is the editor pass's `legal` issue kind (editor.py).
"""
from __future__ import annotations

import re

from ..adapters.datasets import registry
from . import prechecks

AGENCY = r"(the )?(bls|bureau of labor statistics|census( bureau)?|hud|u\.s\. government|federal government|government|" \
         r"department of housing( and urban development)?)"
ENDORSE = [rf"\b(endorsed|approved|certified|recommended|verified|backed|sponsored) by {AGENCY}\b",
           rf"\b{AGENCY} (endorses|approves|recommends|certifies|says you should|wants you to)\b",
           r"\bofficial (bls|census|hud|government) (advice|recommendation|partner|channel)\b",
           r"\bin partnership with (the )?(bls|census|hud)\b"]
COMMERCIAL = [r"https?://", r"\bwww\.", r"\b[a-z0-9-]+\.(com|net|io|co|ly|me)/", r"\bsponsor(ed|ship)?\b",
              r"\baffiliate\b", r"\b(promo|discount|coupon) code\b", r"\buse (my |our )?code\b", r"\bpaid (partnership|promotion)\b",
              r"\blink (is )?in (the )?(bio|description)\b", r"\b(sign up|subscribe) (at|on) (my|our) (site|website|newsletter)\b",
              r"\b#ad\b", r"\bad:\s"]


def _find(pats: list[str], texts: list[tuple[str, str]]) -> list[str]:
    out = []
    for where, text in texts:
        for p in pats:
            out += [f"{where}: {m.group(0)!r}" for m in re.finditer(p, (text or "").lower())]
    return out


def _texts(plan: dict) -> list[tuple[str, str]]:
    th = plan.get("thumbnail") or {}
    return prechecks._texts(plan) + [("cta", plan.get("cta", "")), ("thumbnail", f"{th.get('label', '')} {th.get('kicker', '')}"),
                                     ("hashtags", " ".join(plan.get("hashtags", [])))]


def endorsement(plan: dict) -> list[str]:
    return _find(ENDORSE, _texts(plan))


def commercial(plan: dict) -> list[str]:
    return _find(COMMERCIAL, [(w, t) for w, t in _texts(plan) if w != "hashtags"])


def description_terms(description: str, dataset_ids) -> list[str]:
    from .. import lang
    need = registry.notices(dataset_ids) + [lang.get()["package"]["ai_disclosure"], lang.get()["package"]["not_advice"]]
    return [f"description lacks required notice {n[:60]!r}" for n in need if n not in description] + \
        [f"description: {h}" for h in _find(COMMERCIAL, [("text", description)])]
