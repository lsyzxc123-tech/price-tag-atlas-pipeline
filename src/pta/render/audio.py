"""Soundtrack: narration + self-synthesised beat and effects. No third-party audio is used,
so there is nothing to license (rights ledger asset `audio:synth-in-house`).

Phone speakers play almost nothing below about 250 Hz. The first version kept the music in the kick and
bass, so on a phone the video sounded like bare narration (owner feedback, 2026-12-01). Every part now has
energy a phone can play: a plucked line, brighter keys, clicks on the drums, and chimes when a number lands.
"""
from __future__ import annotations

import numpy as np

SR = 24000
# A few bass-root / chord sets so consecutive videos do not share the same loop.
PROGRESSIONS = [
    [(55.0, [220, 261.63, 329.63, 392]), (43.65, [174.61, 220, 261.63, 329.63]),
     (65.41, [196, 261.63, 329.63, 392]), (49.0, [196, 246.94, 293.66, 392])],
    [(49.0, [196, 246.94, 293.66, 369.99]), (41.2, [164.81, 196, 246.94, 329.63]),
     (55.0, [220, 261.63, 329.63, 392]), (36.71, [146.83, 220, 293.66, 369.99])],
    [(43.65, [174.61, 220, 261.63, 349.23]), (58.27, [233.08, 293.66, 349.23, 440]),
     (49.0, [196, 233.08, 293.66, 392]), (65.41, [196, 261.63, 329.63, 392])],
]


# Chord-tone index for each eighth note of a bar (None = rest). Two bars alternate.
ARP = [[0, None, 2, 1, None, 3, 2, None], [0, 2, None, 3, 1, None, 2, 3]]
MUSIC_GAIN = 0.23
MUSIC_DUCK = 0.60  # share of the music taken away while the narrator speaks


CREST_DB = 10.5  # peak allowed above the gated RMS; lets the encoder reach -14 LUFS at -1.5 dBTP with plain gain


def limit(x: np.ndarray, crest_db: float = CREST_DB) -> np.ndarray:
    """Look-ahead peak limiter. Only the brief peaks (about 1% of samples) are turned down.

    The synthetic voice peaks about 20 dB above its average. With that much headroom the encoder could not
    reach the loudness target by gain alone and fell back to a dynamic mode that landed at -15.1 LUFS once
    breathing gaps were added (review FAIL on the s003 re-render, 2026-12-01).
    """
    win = SR // 10
    frames = x[: len(x) // win * win].reshape(-1, win)
    power = (frames ** 2).mean(axis=1)
    gated = power[power > power.max() * 1e-4]  # ignore near-silent blocks, as loudness meters do
    ceiling = float(np.sqrt(gated.mean())) * 10 ** (crest_db / 20)
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(x), 1e-9))
    look = SR // 200  # 5 ms: the gain is already down when the peak arrives
    g = need.copy()
    for k in range(1, look + 1):  # sliding minimum over +-look samples
        g[k:] = np.minimum(g[k:], need[:-k])
        g[:-k] = np.minimum(g[:-k], need[k:])
    # smooth the steps of the gain curve; the result is never above the gain that is needed
    held = g.copy()
    for k in range(1, look + 1):
        held[k:] = np.minimum(held[k:], g[:-k])
        held[:-k] = np.minimum(held[:-k], g[k:])
    smooth = np.convolve(np.pad(held, look, mode="edge"), np.ones(look) / look, "same")[look:-look]
    return x * np.minimum(smooth, g)


def _t(sec: float) -> np.ndarray:
    return np.arange(int(sec * SR)) / SR


class _Kit:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def kick(self):
        t = _t(0.35)
        f = 50 + 90 * np.exp(-t * 30)
        click = np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 400) * 0.25  # the part of a kick a phone can play
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9) + click

    def snare(self):
        t = _t(0.2)
        n = self.rng.standard_normal(len(t))
        n = n - np.convolve(n, np.ones(6) / 6, "same")
        return (0.5 * n + 0.3 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 22)

    def hat(self):
        t = _t(0.05)
        n = self.rng.standard_normal(len(t))
        n = n - np.convolve(n, np.ones(3) / 3, "same")
        return n * np.exp(-t * 90) * 0.35

    def bass(self, f, sec):
        t = _t(sec)
        x = np.tanh(1.5 * np.sin(2 * np.pi * f * t)) + 0.45 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t * 3)
        return x * np.minimum(1, t * 60) * np.exp(-t * 1.2)

    def keys(self, fs, sec):
        t = _t(sec)
        x = sum((np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) + 0.15 * np.sin(2 * np.pi * 3 * f * t))
                * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)) for f in fs) / len(fs)
        return x * np.minimum(1, t * 20) * np.exp(-t * 0.9)

    def pluck(self, f, sec=0.32):
        t = _t(sec)
        x = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 12) + 0.2 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t * 25)
        return x * np.minimum(1, t * 400) * np.exp(-t * 11)

    def chime(self, step=0):
        """Short two-note bell for "the number has landed". `step` moves it up the scale so bars do not sound alike."""
        f = 1046.5 * 2 ** ([0, 4, 7, 12][step % 4] / 12)
        t = _t(0.55)
        x = np.sin(2 * np.pi * f * t) + 0.45 * np.sin(2 * np.pi * 2.01 * f * t) * np.exp(-t * 9) + 0.2 * np.sin(2 * np.pi * 3.02 * f * t) * np.exp(-t * 16)
        return x * np.minimum(1, t * 500) * np.exp(-t * 8) * 0.22

    def whoosh(self, sec=0.3, g=0.25):
        n = self.rng.standard_normal(int(sec * SR))
        n = np.convolve(n, np.ones(30) / 30, "same")
        return n * np.sin(np.linspace(0, np.pi, len(n))) ** 2 * g

    def thump(self):
        t = _t(0.5)
        knock = np.sin(2 * np.pi * 320 * t) * np.exp(-t * 45) * 0.5 + self.rng.standard_normal(len(t)) * np.exp(-t * 220) * 0.18
        return np.sin(2 * np.pi * (40 + 60 * np.exp(-t * 20)) * t) * np.exp(-t * 7) + knock

    def blip(self, f):
        t = _t(0.06)
        return np.sin(2 * np.pi * f * t) * np.exp(-t * 70) * 0.15

    def rip(self):
        n = self.rng.standard_normal(int(0.4 * SR))
        env = np.abs(np.convolve(self.rng.standard_normal(len(n)), np.ones(200) / 200, "same"))
        return n * env * np.exp(-np.arange(len(n)) / SR * 5) * 1.2


class _Fx:
    """Effects of the dynamic layer, from their own seeded generator (the music kit's sequence stays untouched)."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(1000 + seed)

    def swish(self, sec: float = 0.28) -> np.ndarray:
        """Air moving past: noise through a band that sweeps up then down, loudest in the middle."""
        n = int(sec * SR)
        x = self.rng.standard_normal(n)
        out, lo = np.zeros(n), 0.0
        k = np.linspace(0, 1, n)
        a = 0.04 + 0.5 * np.sin(np.pi * k) ** 1.5  # one-pole low-pass whose cutoff rises and falls
        for i in range(n):
            lo += a[i] * (x[i] - lo)
            out[i] = lo
        hp = np.diff(out, prepend=0.0)  # keep the hiss, drop the rumble
        return hp * np.sin(np.pi * k) ** 2 * 0.9


def mix(plan: dict, tl: dict, voice_clips: list[np.ndarray], seed: int = 3) -> dict[str, np.ndarray]:
    """Returns {"mix", "voice"} mono float arrays at SR."""
    total, starts = tl["total"], tl["starts"]
    n = int(total * SR)
    voice, sfx, music = np.zeros(n), np.zeros(n), np.zeros(n)
    kit = _Kit(seed)

    def put(buf, at, x, g=1.0):
        a = int(at * SR)
        if 0 <= a < n:
            x = x[: n - a]
            buf[a:a + len(x)] += g * x

    for s, clip in zip(starts, voice_clips):
        put(voice, s, clip)

    types = [line["scene"]["type"] for line in plan["script"]]
    drops = [(starts[i] - 0.05, tl["ends"][i]) for i, ty in enumerate(types) if ty == "rehook"]
    in_drop = lambda t: any(a <= t < b for a, b in drops)  # noqa: E731

    m = plan.get("music", {})
    beat = 60 / m.get("bpm", 96)
    prog = PROGRESSIONS[m.get("progression", 0) % len(PROGRESSIONS)]
    full_from = starts[min(m.get("full_from", 2), len(starts) - 1)] - 0.05
    t, bar = 0.0, 0
    while t < total:
        root, chord = prog[bar % 4]
        for k in range(8):
            tt = t + k * beat / 2
            if in_drop(tt) or (tt < full_from and k % 2):
                continue
            put(music, tt, kit.hat(), 0.5 if k % 2 else 0.8)
        for k in range(4):
            tt = t + k * beat
            if in_drop(tt):
                continue
            if k in (0, 2) or (k == 3 and bar % 2):
                put(music, tt, kit.kick(), 0.9)
            if k in (1, 3) and tt >= full_from:
                put(music, tt, kit.snare(), 0.45)
        if not in_drop(t):
            put(music, t, kit.bass(root, 4 * beat), 0.35)
            put(music, t, kit.keys(chord, 4 * beat), 0.30)
        for k, idx in enumerate(ARP[bar % len(ARP)]):  # plucked line, an octave above the chord
            tt = t + k * beat / 2
            if in_drop(tt) or idx is None or (tt < full_from and k % 2):
                continue
            put(music, tt, kit.pluck(chord[idx] * 2), 0.20)
        t += 4 * beat
        bar += 1

    dynamic = plan.get("motion") == "dynamic"
    for i in range(1, len(types)):  # whoosh into every new kind of scene
        if types[i] != types[i - 1] and types[i] != "rehook" and not dynamic:
            put(sfx, starts[i] - 0.12, kit.whoosh())
    if dynamic:  # L2: a swish on every cut, under the wipe (render/frames.py); its own generator, so nothing else moves
        fx = _Fx(seed)
        for i in range(1, len(types)):
            put(sfx, starts[i] - 0.14, fx.swish(0.28), 0.9)
    for e in tl["events"]:
        kind, g = e.get("sfx"), e.get("gain", 1.0)
        if kind == "thump":
            put(sfx, e["at"], kit.thump(), g)
        elif kind == "rip":
            put(sfx, e["at"], kit.rip(), g)
        elif kind == "chime":
            put(sfx, e["at"], kit.chime(e.get("step", 0)), g)
        elif kind == "rise":  # ticks climbing while a bar grows
            cnt = max(3, int(e["secs"] * 11))
            for j in range(cnt):
                put(sfx, e["at"] + e["secs"] * j / cnt, kit.blip(620 + 520 * j / cnt), g)
        elif kind == "tick":  # L1 kinetic scenes: one short tick per word or digit
            put(sfx, e["at"], kit.blip(e.get("f", 800)), g * 1.6)
        elif kind == "swish":
            put(sfx, e["at"], _Fx(seed + 1).swish(e.get("secs", 0.3)), g)
        elif kind == "blips":
            cnt = e["n"]
            for j in range(cnt):
                put(sfx, e["at"] + e["secs"] * (1 - (1 - (j + 1) / cnt) ** (1 / 3)), kit.blip(e["f0"] + j * e["df"]))

    # duck the music under the voice, fade the tail
    env = np.convolve((np.abs(voice) > 0.008).astype(float), np.ones(SR // 5) / (SR // 5), "same")
    duck = 1 - MUSIC_DUCK * np.clip(env * 2, 0, 1)
    music *= MUSIC_GAIN * duck * np.clip((total - np.arange(n) / SR) / 0.6, 0, 1)
    out = limit(voice + sfx * 0.8 + music)
    out /= max(1.0, np.abs(out).max() / 0.95)
    return {"mix": out, "voice": voice}
