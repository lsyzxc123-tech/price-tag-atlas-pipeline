"""Stand-in voice for languages the production voice does not speak yet (prototype, 2026-12-10).

eSpeak NG (GPL-3.0 program, run as a separate process; its audio output is not covered by the GPL) speaks Korean
with a formant synthesiser: clearly robotic, but with real syllable timing, pauses and length, which is what a layout
and caption-timing prototype needs. It is NOT a publishing voice: rights/ledger.json does not list it, so the rights
check refuses any video made with it. The Korean voice candidates (Supertonic 3, MeloTTS-Korean) could not be fetched
from this build environment (Hugging Face blocked); see docs in the pull request.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .tts_kokoro import SR, _trim


class EspeakTTS:
    name = "espeak-ng-standin"

    def __init__(self, voice: str = "ko", rate: int = 165):
        if not shutil.which("espeak-ng"):
            raise RuntimeError("espeak-ng is not installed")
        self.voice, self.rate = voice, rate

    def synth(self, text: str, speed: float = 1.0) -> np.ndarray:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.wav"
            subprocess.run(["espeak-ng", "-v", self.voice, "-s", str(int(self.rate * speed)), "-w", str(p), "--", text],
                           check=True, capture_output=True)
            x, sr = sf.read(p, dtype="float64")
        if x.ndim > 1:
            x = x.mean(axis=1)
        n = int(round(len(x) * SR / sr))  # to the engine's rate (linear: a stand-in, not a master)
        y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x) * 0.8
        return _trim(y)

    def synth_timed(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, None]:
        return self.synth(text, speed), None  # no word times: captions use the estimate on the voice's own clock
