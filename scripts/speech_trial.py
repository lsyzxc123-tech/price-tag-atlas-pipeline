"""Runner trial for the speech round trip (P2). Not part of the pipeline: run by hand (workflow `speech-trial`).

Synthesizes the lines in scripts/speech_trial_lines.json (made-up channel-style sentences, no real scripts) with the channel voice,
transcribes each clip with faster-whisper base.en int8, and prints one JSON summary: model revision and file hashes (so they can
be pinned), clean-line mismatch, injected-error misses by kind, word-time sanity, run time and peak memory.
"""
from __future__ import annotations

import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from pta.agents import speechcheck as sc
from pta.adapters import tts_kokoro


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    lines = json.loads(Path(__file__).with_name("speech_trial_lines.json").read_text())
    t0 = time.perf_counter()
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    path = snapshot_download("Systran/faster-whisper-base.en")
    files = {p.name: sha(p) for p in sorted(Path(path).iterdir()) if p.is_file() or p.is_symlink()}
    info = {"snapshot": Path(path).resolve().name, "files": files, "download_s": round(time.perf_counter() - t0, 1)}
    t0 = time.perf_counter()
    model = WhisperModel(path, device="cpu", compute_type="int8")
    info["load_s"] = round(time.perf_counter() - t0, 1)
    tts = tts_kokoro.KokoroTTS()
    out = {"model": info, "clean": [], "inj": []}
    audio_s = asr_s = 0.0
    onset_err, end_err, bad_order = [], [], 0

    def run(text: str):
        nonlocal audio_s, asr_s, bad_order
        x = np.asarray(tts.synth(text, 1.0), dtype="float32")
        sr = tts_kokoro.SR
        wav = Path("/tmp/trial.wav")
        import soundfile as sf
        sf.write(wav, x, sr)
        t = time.perf_counter()
        segs, _ = model.transcribe(str(wav), language="en", word_timestamps=True, beam_size=5, condition_on_previous_text=False)
        words = [(w.word.strip(), float(w.start), float(w.end)) for s in segs for w in (s.words or [])]
        asr_s += time.perf_counter() - t
        dur = len(x) / sr
        audio_s += dur
        if words:
            loud = np.where(np.abs(x) > 0.02)[0]
            if len(loud):
                onset_err.append(abs(words[0][1] - loud[0] / sr))
                end_err.append(abs(words[-1][2] - loud[-1] / sr))
            bad_order += any(b[1] < a[1] or b[1] < 0 or b[2] > dur + 0.5 for a, b in zip(words, words[1:]))
        run.end = float(loud[-1] / sr) if len(loud) else None
        run.words = words
        return words

    samples = []
    import collections
    kinds = collections.Counter()
    missed = []
    for it in lines["clean"]:
        words = run(it["say"])
        d = sc.compare([it["say"]], words, run.end)["diffs"]
        kinds["tail_suspect" if any(x["kind"] == "tail_suspect" for x in d) else ("other" if d else "none")] += 1
        if d and len(samples) < 8:
            samples.append({"say": it["say"], "heard_words": [w for w, _, _ in words], "diffs": d})
        out["clean"].append({"id": it["id"], "diffs": len(d), "critical": sum(x["critical"] for x in d)})
    for it in lines["injected"]:
        d = sc.compare([it["orig"]], run(it["say"]), run.end)["diffs"]
        if not d or not any(x["critical"] for x in d):
            missed.append({"cat": it["cat"], "orig": it["orig"], "say": it["say"], "heard_words": [w for w, _, _ in run.words]})
        out["inj"].append({"id": it["id"], "cat": it["cat"], "diffs": len(d), "critical": sum(x["critical"] for x in d)})
    out["samples"] = samples
    out["missed_injected"] = missed
    out["clean_diff_kinds"] = dict(kinds)
    try:
        from huggingface_hub import HfApi
        rev = Path(path).resolve().name
        info_ = HfApi().model_info("Systran/faster-whisper-base.en", revision=rev, files_metadata=True)
        lfs = {f.rfilename: (f.lfs.sha256 if getattr(f, "lfs", None) else None) for f in info_.siblings}
        out["hf_reported_sha256"] = {k: v for k, v in lfs.items() if v}
        pinned = {l.split()[1]: l.split()[0] for l in (Path(__file__).with_name("whisper_model.sha256")).read_text().splitlines() if l.strip()}
        out["hf_vs_pinned_model_bin"] = bool(lfs.get("model.bin")) and lfs.get("model.bin") == pinned.get("model.bin")
    except Exception as e:  # noqa: BLE001
        out["hf_reported_sha256"] = f"unavailable: {type(e).__name__}"
    cl, ij = out.pop("clean"), out.pop("inj")
    cats = {}
    for x in ij:
        c = cats.setdefault(x["cat"], [0, 0, 0])
        c[0] += 1; c[1] += x["diffs"] == 0; c[2] += x["critical"] == 0
    out["summary"] = {
        "clean_lines": len(cl), "clean_any_diff": sum(x["diffs"] > 0 for x in cl), "clean_critical_diff": sum(x["critical"] > 0 for x in cl),
        "injected": len(ij), "missed_no_diff": sum(x["diffs"] == 0 for x in ij), "missed_no_critical_diff": sum(x["critical"] == 0 for x in ij),
        "by_kind[n,no_diff,no_critical]": cats,
        "word_time": {"onset_err_mean_s": round(float(np.mean(onset_err)), 3), "end_err_mean_s": round(float(np.mean(end_err)), 3),
                      "onset_err_p95_s": round(float(np.percentile(onset_err, 95)), 3), "lines_with_bad_order": bad_order},
        "audio_s": round(audio_s, 1), "asr_s": round(asr_s, 1), "rtf": round(asr_s / audio_s, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
