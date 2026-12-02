"""Local Kokoro-82M TTS (Apache-2.0 weights) via kokoro-onnx (MIT). Cost: $0, recorded in the ledger.

`FakeTTS` produces deterministic placeholder tones for dev/tests where the 325 MB model is absent.
There is no paid fallback: if Kokoro is unavailable the job fails (SYSTEM_SPEC 9.2).

Word times. The model decides how many frames every phoneme lasts before it makes any sound; the released
graph keeps that number inside. `_timed_session` names it as a second output of the same graph, so one run
gives the audio (unchanged, sample for sample) and when each phoneme is spoken. Captions are then put on the
words themselves instead of on an estimate (measured 2026-12-02 on 66 narration lines: after every pause of
0.2 s or more a word start lies within 0.10 s of the voice coming back, median 0.04 s).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf

from ..core import budget, config
from ..core.hashing import sha256_bytes, sha256_file
from ..core.log import get_logger

log = get_logger("tts")
SR = 24000
DEFAULT_VOICE = "af_heart"  # owner-delegated choice, 2026-11-30
MODEL_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
MODEL_SHA256 = {
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
ASSET_IDS = ["model:kokoro-82m-v1.0", "voice:kokoro-af_heart", "lib:kokoro-onnx", "lib:onnx"]


DURATION_NODE = "/encoder/Clip_output_0"  # frames per phoneme in kokoro-v1.0.onnx (sha256 pinned above)
STRESS = "ˈˌ"


def _trim_at(x: np.ndarray) -> tuple[int, int]:
    idx = np.where(np.abs(x) > 0.01)[0]
    if len(idx) == 0:
        raise RuntimeError("TTS returned silence")
    return max(int(idx[0]) - 300, 0), int(idx[-1]) + 600


def _trim(x: np.ndarray) -> np.ndarray:
    a, b = _trim_at(x)
    return x[a:b]


def timing_ready() -> bool:
    """Whether word times can be had here, without loading the model."""
    try:
        import onnx  # noqa: F401
        from kokoro_onnx import Kokoro
        return hasattr(Kokoro, "create_timed")
    except Exception:  # noqa: BLE001
        return False


def _timed_session(model: Path):
    """The same model with its per-phoneme frame counts as a second output named "duration", which is the name
    kokoro-onnx looks for. Returns None when that cannot be done; captions then use the estimate."""
    try:
        import onnx
        import onnxruntime as rt

        m = onnx.load(str(model))
        if not any(DURATION_NODE in n.output for n in m.graph.node):
            return None
        m.graph.node.append(onnx.helper.make_node("Identity", [DURATION_NODE], ["duration"], name="pta_duration"))
        m.graph.output.append(onnx.helper.make_tensor_value_info("duration", onnx.TensorProto.FLOAT, None))
        sess = rt.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        sess._model_path = str(model)
        return sess
    except Exception as e:  # noqa: BLE001
        log.warning(f"word times unavailable, captions will be estimated: {type(e).__name__}: {e}")
        return None


def align(want: str, got: str) -> list[int]:
    """For every character of `want`, the index in `got` it lines up with (edit distance, cheapest path).
    A character with no partner points at the next one that has."""
    n, m = len(want), len(got)
    cost = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[:, 0], cost[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        row, prev, w = cost[i], cost[i - 1], want[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + (w != got[j - 1]), prev[j] + 1, row[j - 1] + 1)
    out, i, j = [m] * n, n, m
    while i > 0:
        if j > 0 and cost[i, j] == cost[i - 1, j - 1] + (want[i - 1] != got[j - 1]):
            i, j = i - 1, j - 1
            out[i] = j
        elif j > 0 and cost[i, j] == cost[i, j - 1] + 1:
            j -= 1
        else:
            i -= 1
            out[i] = j
    return out


def word_starts(words: list[str], spoken: list[tuple[str, float, float]]) -> list[float]:
    """When each word starts. `words`: the phonemes of every word of the text, said on its own. `spoken`:
    (phoneme, start, end) of the whole line as the model said it. In a sentence the voice runs words together
    ("out of" is one word to it) and changes sounds at the joins, so the two are lined up sound by sound."""
    skip = " " + STRESS
    want, first = "", []
    for w in words:
        first.append(len(want))
        want += "".join(c for c in w if c not in skip)
    keep = [k for k, (p, _, _) in enumerate(spoken) if p not in skip]
    at = align(want, "".join(spoken[k][0] for k in keep))
    out, last = [], 0.0
    for f in first:
        j = at[f] if f < len(at) else len(keep)
        if j >= len(keep):
            t = spoken[-1][2]
        else:
            k = keep[j]
            while k > 0 and spoken[k - 1][0] in STRESS:  # the stress mark before a vowel belongs to the word
                k -= 1
            t = spoken[k][1]
        last = max(last, t)
        out.append(round(last, 3))
    return out


class KokoroTTS:
    name = "kokoro-82m-v1.0"

    def __init__(self, voice: str = DEFAULT_VOICE, model_dir: Path | None = None, verify: bool = True, timed: bool = True):
        from kokoro_onnx import Kokoro  # imported lazily: optional dependency

        d = Path(model_dir or config.MODEL_DIR)
        for f in MODEL_FILES:
            if not (d / f).exists():
                raise FileNotFoundError(f"{d / f} missing; see README 'Kokoro model files'")
            if verify and sha256_file(d / f) != MODEL_SHA256[f]:
                raise RuntimeError(f"{f}: sha256 differs from the version in the rights ledger")
        self.voice = voice
        sess = _timed_session(d / MODEL_FILES[0]) if timed and hasattr(Kokoro, "create_timed") else None
        self._plain_model = lambda: Kokoro(str(d / MODEL_FILES[0]), str(d / MODEL_FILES[1]))
        self._k = Kokoro.from_session(sess, str(d / MODEL_FILES[1])) if sess is not None else self._plain_model()
        self._plain = None if sess is not None else self._k
        self.timed = bool(sess is not None and getattr(self._k, "has_timings", False))
        self.cache = config.DATA_DIR / "tts_cache"
        self.cache.mkdir(parents=True, exist_ok=True)

    def _one_batch(self, text: str) -> bool:
        """Long text is synthesised in parts with a pause at each join; the timed call would drop that pause."""
        try:
            ph = " ".join(self._k.tokenizer.phonemize(text, "en-us").split())
            return len(self._k._split_phonemes(ph)) == 1
        except Exception:  # noqa: BLE001
            return False

    def synth_timed(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, list[float] | None]:
        """(audio, start second of every word of `text`). The word list is None when the model gave no timings."""
        key = sha256_bytes(f"{self.name}|{self.voice}|{speed:.3f}|{text}".encode())
        p, pw = self.cache / f"{key}.wav", self.cache / f"{key}.words.json"
        timed = self.timed and self._one_batch(text)
        if p.exists() and (pw.exists() or not timed):
            return sf.read(p, dtype="float64")[0], (json.loads(pw.read_text())["starts"] if pw.exists() else None)
        starts = None
        if timed:
            # pauses of 0 leave the audio exactly as the plain call makes it
            samples, sr, spoken = self._k.create_timed(text, voice=self.voice, speed=speed, lang="en-us",
                                                       sentence_pause=0.0, clause_pause=0.0)
        else:
            # the untimed model: on the timed one the library would add pauses of its own after every mark
            self._plain = self._plain or self._plain_model()
            (samples, sr), spoken = self._plain.create(text, voice=self.voice, speed=speed, lang="en-us"), []
        if sr != SR:
            raise RuntimeError(f"unexpected sample rate {sr}")
        x = np.asarray(samples, dtype="float64")
        a, b = _trim_at(x)
        if spoken:
            words = text.split()
            said = [(t.phoneme, min(max(t.start - a / SR, 0.0), (b - a) / SR), min(max(t.end - a / SR, 0.0), (b - a) / SR))
                    for t in spoken]
            starts = word_starts([self._k.tokenizer.phonemize(w, "en-us") for w in words], said)
            pw.write_text(json.dumps({"words": len(words), "starts": starts}))
        sf.write(p, x[a:b], SR, subtype="PCM_16")
        return sf.read(p, dtype="float64")[0], starts  # read back so cached and fresh runs are identical

    def synth(self, text: str, speed: float = 1.0) -> np.ndarray:
        return self.synth_timed(text, speed)[0]


class FakeTTS:
    """Deterministic stand-in: a soft tone whose length follows the word count."""
    name, voice = "fake-tts", "none"

    def synth(self, text: str, speed: float = 1.0) -> np.ndarray:
        dur = max(0.6, len(text.split()) * 0.33 / speed)
        t = np.arange(int(dur * SR)) / SR
        return 0.05 * np.sin(2 * np.pi * 180 * t) * np.minimum(1, (dur - t) * 20)

    def synth_timed(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, list[float]]:
        """Words evenly spaced over the tone, so dev and test runs take the same caption path as a real voice."""
        x, n = self.synth(text, speed), max(1, len(text.split()))
        return x, [round(k * (len(x) / SR) / n, 3) for k in range(n)]


def synth_lines_timed(tts, lines: list[dict], con: sqlite3.Connection | None = None,
                      video_id: str | None = None) -> tuple[list[np.ndarray], list[list[float] | None]]:
    """(clips, word starts per line). A line's word starts are None when the engine gives no timings."""
    made = [tts.synth_timed(line["say"], float(line.get("speed", 1.0))) if hasattr(tts, "synth_timed")
            else (tts.synth(line["say"], float(line.get("speed", 1.0))), None) for line in lines]
    clips = [c for c, _ in made]
    if con is not None:
        budget.record(con, f"tts:{tts.name}", 0.0, units=sum(len(c) for c in clips) / SR, video_id=video_id,
                      note=f"voice={tts.voice}, local, seconds in units")
    return clips, [w for _, w in made]


def synth_lines(tts, lines: list[dict], con: sqlite3.Connection | None = None, video_id: str | None = None) -> list[np.ndarray]:
    return synth_lines_timed(tts, lines, con, video_id)[0]
