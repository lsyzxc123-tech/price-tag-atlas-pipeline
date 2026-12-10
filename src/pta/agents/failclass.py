"""Which part of the pipeline a failed review points at (shadow only: nothing here decides a rewrite).

A review finding reads "<check>: <evidence>". The check name says where the cause usually lives. `visual_qa` can come from
the renderer or from a scene the plan specified, so alone it stays "render_or_script" until a human or a later rule
separates them; it is never treated as proof that the script is fine."""
from __future__ import annotations

SCRIPT = {"word_count", "claims_sourced", "narration_matches_caption", "spelling", "banned_phrases", "advice_language",
          "fake_anecdote", "titles", "intro_delivers", "promise_kept", "curiosity", "originality", "unique_insight",
          "legal_risk", "text_hygiene", "commercial", "endorsement", "description_terms", "ai_disclosure"}
DATA = {"data_freshness", "data_period", "numbers_vs_source", "primary_source", "rights", "scene_values", "packaging_numbers",
        "source_on_screen"}
RENDER = {"layout_overflow", "frozen_picture", "container", "numbers_settled", "caption_length", "caption_words", "artifact_hash"}
VOICE = {"loudness", "narration_gaps", "caption_sync"}
AMBIGUOUS = {"visual_qa", "numbers_in_context"}  # a wrong picture: renderer, or a scene the plan asked for


def classify(findings: list[str]) -> str:
    """One of: script, data, render, voice, render_or_script, mixed, unknown."""
    names = {f.split(":", 1)[0].strip() for f in findings if f.strip()}
    if not names:
        return "unknown"
    kinds = set()
    for n in names:
        kinds.add("script" if n in SCRIPT else "data" if n in DATA else "render" if n in RENDER else
                  "voice" if n in VOICE else "render_or_script" if n in AMBIGUOUS else "unknown")
    return kinds.pop() if len(kinds) == 1 else "mixed"
