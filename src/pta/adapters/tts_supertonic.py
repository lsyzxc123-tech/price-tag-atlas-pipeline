"""Supertonic 3 voice (Supertone Inc.), run on the CPU through sherpa-onnx (Apache-2.0). Prototype, 2026-12-10.

Model: the int8 ONNX export sherpa-onnx publishes as a GitHub release asset
(k2-fsa/sherpa-onnx, tag tts-models, sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2, archive sha256 pinned in
scripts/get_models_ko.sh), unpacked into MODEL_DIR/supertonic-3-int8. Every file is checked against the hashes below
before the model loads. 31 languages including Korean; 10 voice styles (sid 0-4 measure as higher voices, 5-9 lower).

Licence: the archive carries Supertone's MIT licence for the code; the weights' own licence is OpenRAIL-M per the model
card (commercial use allowed with use restrictions), read 2026-12-10 from secondary sources only because the model host
is not reachable from this build environment. Re-read the model card before any publishing use; until then the rights
ledger has no entry for it, so the rights check refuses videos made with it.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..core import config
from ..core.hashing import sha256_bytes, sha256_file
from .tts_kokoro import SR, _trim

DIRNAME = "supertonic-3-int8"
FILES_SHA256 = {
    "duration_predictor.int8.onnx": "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
    "text_encoder.int8.onnx": "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
    "vector_estimator.int8.onnx": "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd",
    "vocoder.int8.onnx": "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152",
    "unicode_indexer.bin": "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30",
    "voice.bin": "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8",
    "tts.json": "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09",
}


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    """To the engine's rate with FFmpeg's resampler (a plain interpolation from 44.1 kHz would alias)."""
    if sr == SR:
        return x
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
                          "-af", f"aresample={SR}:resampler=soxr" if _has_soxr() else f"aresample={SR}",
                          "-f", "f32le", "-"], input=np.asarray(x, dtype="<f4").tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").astype("float64")


def _has_soxr() -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-h", "filter=aresample"], capture_output=True, text=True).stdout
    return "soxr" in out


class SupertonicTTS:
    name = "supertonic-3-int8"

    def __init__(self, sid: int = 0, lang: str = "ko", steps: int = 5, model_dir: Path | None = None, threads: int = 4,
                 timed: bool = True):
        import sherpa_onnx
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is needed to resample the voice")
        d = Path(model_dir or config.MODEL_DIR) / DIRNAME
        for f, sha in FILES_SHA256.items():
            if not (d / f).exists() or sha256_file(d / f) != sha:
                raise RuntimeError(f"{d / f}: missing or not the pinned file; run scripts/get_models_ko.sh")
        m = sherpa_onnx.OfflineTtsModelConfig()
        m.supertonic = sherpa_onnx.OfflineTtsSupertonicModelConfig(
            duration_predictor=str(d / "duration_predictor.int8.onnx"), text_encoder=str(d / "text_encoder.int8.onnx"),
            vector_estimator=str(d / "vector_estimator.int8.onnx"), vocoder=str(d / "vocoder.int8.onnx"),
            tts_json=str(d / "tts.json"), unicode_indexer=str(d / "unicode_indexer.bin"), voice_style=str(d / "voice.bin"))
        m.num_threads = threads
        self._tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=m))
        self.sid, self.lang, self.steps, self.timed = sid, lang, steps, timed
        self.voice = f"sid{sid}"
        self.cache = config.DATA_DIR / "tts_cache"
        self.cache.mkdir(parents=True, exist_ok=True)

    def take(self, text: str, speed: float = 1.0) -> np.ndarray:
        """One fresh take, not cached (the model starts from random noise: every take differs a little)."""
        import sherpa_onnx
        g = sherpa_onnx.GenerationConfig()
        g.sid, g.speed, g.num_steps, g.extra = self.sid, float(speed), self.steps, {"lang": self.lang}
        a = self._tts.generate(text, g)
        return _trim(_resample(np.asarray(a.samples, dtype="float64"), a.sample_rate))

    def cache_path(self, text: str, speed: float = 1.0) -> Path:
        key = sha256_bytes(f"{self.name}|{self.voice}|{self.lang}|{self.steps}|{speed:.3f}|{text}".encode())
        return self.cache / f"{key}.wav"

    def keep(self, text: str, speed: float, x: np.ndarray) -> None:
        """Make `x` the take used from now on for this text (a checked retake replaces a bad one)."""
        import soundfile as sf
        sf.write(self.cache_path(text, speed), x, SR, subtype="PCM_16")

    def synth(self, text: str, speed: float = 1.0) -> np.ndarray:
        """The first take of every (voice, settings, text) is kept in the cache and reused, so a re-render is
        identical (as with Kokoro)."""
        import soundfile as sf
        p = self.cache_path(text, speed)
        if not p.exists():
            self.keep(text, speed, self.take(text, speed))
        return sf.read(p, dtype="float64")[0]

    def synth_timed(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, list[float]]:
        """(audio, start second of every word of `text`).

        The model gives no word times, and captions estimated over a whole line drifted off the voice (12-10 review:
        "sync is off"). So each sentence is synthesised on its own and joined with a fixed breath: every sentence start
        is then known exactly. Inside a sentence, each comma pause is found in the audio (the silence nearest to where
        the text says it should be) and anchors the next word; the words between anchors share the time by their
        spoken length. A caption chunk change that falls at a sentence start or after a comma is therefore on the
        voice; one inside a phrase is still an estimate, to within part of a word.
        """
        if not self.timed:  # the first prototype's way: one take per line, captions estimated (kept to measure against)
            return self.synth(text, speed), None
        from ..render.subtitles import pauses
        sentences = [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]
        gap = np.zeros(int(SENTENCE_GAP / max(speed, 0.5) * SR))
        audio, starts, t = [], [], 0.0
        for k, sent in enumerate(sentences):
            if k:
                audio.append(gap)
                t += len(gap) / SR
            clip = self.synth(sent, speed)
            starts += [t + w for w in _word_starts(sent.split(), len(clip) / SR, pauses(clip, SR))]
            audio.append(clip)
            t += len(clip) / SR
        x = np.concatenate(audio)
        assert len(starts) == len(text.split())
        return x, [round(s, 3) for s in starts]


SENTENCE_GAP = 0.24  # seconds of silence between two sentences of one line (at speed 1)


def _weight(word: str) -> float:
    """Spoken length of a word: Hangul syllables and Latin letters/2, a digit as two syllables."""
    return max(1.0, len(re.findall(r"[가-힣]", word)) + len(re.findall(r"[A-Za-z]", word)) / 2 + 2 * len(re.findall(r"\d", word)))


def _word_starts(words: list[str], dur: float, gaps: list[list[float]]) -> list[float]:
    """Word starts inside one synthesised sentence: comma pauses anchor, the rest shares time by spoken length."""
    w = np.array([_weight(x) for x in words])
    est = np.concatenate([[0.0], np.cumsum(w)[:-1]]) / w.sum() * dur  # first guess, ignoring pauses
    cuts = [i + 1 for i, x in enumerate(words[:-1]) if x[-1] in ",;:"]
    anchors = {0: (0.0, None)}  # word index -> (start, end of the part before it)
    free = list(gaps)
    for i in cuts:
        if not free:
            break
        g = min(free, key=lambda g: abs((g[0] + g[1]) / 2 - est[i]))
        if abs((g[0] + g[1]) / 2 - est[i]) > 0.8:
            continue
        free = [x for x in free if x[0] > g[0]]
        anchors[i] = (float(g[1]), float(g[0]))
    idx = sorted(anchors)
    out = [0.0] * len(words)
    for a, b in zip(idx, idx[1:] + [len(words)]):
        t0 = anchors[a][0]
        t1 = anchors[b][1] if b < len(words) else dur
        part = w[a:b]
        offs = np.concatenate([[0.0], np.cumsum(part)[:-1]]) / part.sum() * max(t1 - t0, 0.05)
        out[a:b] = list(t0 + offs)
    return out
