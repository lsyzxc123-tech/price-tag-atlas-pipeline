from pta.agents import analysis, speechcheck as sc


def words(text, step=0.4):
    return [(w, i * step, i * step + 0.3) for i, w in enumerate(text.split())]


LINES = ["A nurse in Houston earns eighty four thousand dollars a year.", "Rent went up zero point four percent, and wages did not keep up."]


def test_norm_spells_digits_like_the_script_says_them():
    assert sc.norm("$84,000") == "eighty four thousand dollars".split()
    assert sc.norm("0.4%") == "zero point four percent".split()
    assert sc.norm("1970s") == ["nineteen", "seventies"]
    assert sc.norm("In 1914, 111 years [BUZZER]") == "in nineteen fourteen one hundred eleven years".split()
    assert sc.norm("2009") == "two thousand nine".split()


def test_clean_reading_has_no_difference():
    heard = words("A nurse in Houston earns $84,000 a year. Rent went up 0.4% and wages did not keep up.")
    assert sc.compare(LINES, heard)["diffs"] == []


def test_each_injected_error_kind_is_a_critical_difference_with_a_time():
    cases = {
        "amount": "A nurse in Houston earns forty eight thousand dollars a year. Rent went up zero point four percent, and wages did not keep up.",
        "city": "A nurse in Austin earns eighty four thousand dollars a year. Rent went up zero point four percent, and wages did not keep up.",
        "unit": "A nurse in Houston earns eighty four thousand dollars a month. Rent went up zero point four percent, and wages did not keep up.",
        "decimal": "A nurse in Houston earns eighty four thousand dollars a year. Rent went up four point zero percent, and wages did not keep up.",
        "negation": "A nurse in Houston earns eighty four thousand dollars a year. Rent went up zero point four percent, and wages did keep up.",
        "omitted": "A nurse in Houston earns dollars a year. Rent went up zero point four percent, and wages did not keep up.",
    }
    for name, text in cases.items():
        d = sc.compare(LINES, words(text))["diffs"]
        assert d and any(x["critical"] for x in d), name
        assert all(x["t_end"] >= x["t"] >= 0 for x in d)
    assert sc.compare(LINES, words(cases["negation"]))["diffs"][0]["line"] == 1


def test_minor_difference_is_not_critical():
    d = sc.compare(["The thing is simple."], words("The thing was simple."))["diffs"]
    assert d and not d[0]["critical"]


def test_item_is_na_without_the_recognizer_and_warn_with_evidence(tmp_path):
    import numpy as np
    import soundfile as sf
    sf.write(tmp_path / "voice.wav", np.zeros(2400), 24000)
    plan = {"script": [{"say": s} for s in LINES]}

    def missing(_):
        raise ImportError("faster_whisper")
    na = analysis.pronunciation_item(tmp_path, plan, missing)
    assert na["result"] == "NA" and "faster-whisper" in na["reason"]
    bad = analysis.pronunciation_item(tmp_path, plan, lambda _: words("A nurse in Austin earns eighty four thousand dollars a year."))
    assert bad["result"] == "WARN" and bad["evidence"][0]["t"] >= 0
    ok = analysis.pronunciation_item(tmp_path, plan, lambda _: words("A nurse in Houston earns $84,000 a year. Rent went up 0.4% and wages did not keep up."))
    assert ok["result"] == "PASS" and ok["evidence"]
    assert analysis.pronunciation_item(tmp_path / "none", plan, missing)["result"] == "NA"


def test_missing_model_folder_is_na_and_never_downloads(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    sf.write(tmp_path / "voice.wav", np.zeros(2400), 24000)
    monkeypatch.setenv("PTA_MODEL_DIR", str(tmp_path / "nomodels"))
    plan = {"script": [{"say": s} for s in LINES]}
    r = analysis.pronunciation_item(tmp_path, plan)  # real transcribe: package or folder missing, either way NA
    assert r["result"] == "NA" and r["reason"]


def test_number_pieces_from_faster_whisper_are_glued_back():
    pieces = [("That", 0, .2), ("is", .2, .4), ("$2", .4, .9), (",100", .9, 1.3), ("a", 1.3, 1.4), ("month,", 1.4, 1.8), ("up", 2, 2.2), ("2", 2.3, 2.5), (".7%,", 2.5, 3), ("0", 3, 3.1), (".4", 3.1, 3.3), ("%", 3.3, 3.5)]
    assert [w for w, _, _ in sc.glue_fragments(pieces)] == ["That", "is", "$2,100", "a", "month,", "up", "2.7%,", "0.4%"]
    heard = pieces[:2] + pieces[2:6]
    assert sc.compare(["That is two thousand one hundred dollars a month"], heard)["diffs"] == []
    assert sc.compare(["Rent went up two point seven percent and zero point four percent"], [("Rent", 0, .1), ("went", .1, .2), ("up", .2, .3), ("2", .3, .4), (".7%,", .4, .5), ("and", .5, .6), ("0", .6, .7), (".4", .7, .8), ("%", .8, .9)])["diffs"] == []


def test_a_hanging_recognizer_costs_only_this_item(tmp_path):
    import time
    import numpy as np
    import soundfile as sf
    sf.write(tmp_path / "voice.wav", np.zeros(2400), 24000)
    r = analysis.pronunciation_item(tmp_path, {"script": [{"say": "hi"}]}, lambda _: time.sleep(5), timeout=0.2)
    assert r["result"] == "NA" and "still running" in r["reason"]


def test_talk_after_the_voice_stopped_is_labelled_not_deleted():
    heard = words("A nurse in Houston earns $84,000 a year.") + [("they", 6.0, 6.2), ("have", 6.2, 6.4), ("the", 6.4, 6.5), ("bigger", 6.5, 6.9), ("range", 6.9, 7.2)]
    line = ["A nurse in Houston earns eighty four thousand dollars a year."]
    r = sc.compare(line, heard, speech_end=4.0)
    assert [d["kind"] for d in r["diffs"]] == ["tail_suspect"] and not r["diffs"][0]["critical"] and "bigger" in r["diffs"][0]["heard"]
    assert sc.compare(line, heard)["diffs"][0]["kind"] == "other"  # no end time known: nothing is labelled
    spoken_late = heard[:-5] + [("slowly", 3.0, 3.5)]
    assert sc.compare(line, spoken_late, speech_end=4.0)["diffs"][0]["kind"] == "other"  # inside the speech: not a tail
    num = words("A nurse in Houston earns $84,000 a year.") + [("ten", 6.0, 6.2), ("percent", 6.2, 6.5)]
    d = sc.compare(line, num, speech_end=4.0)["diffs"][0]
    assert d["kind"] == "tail_suspect" and d["critical"]  # numbers and units after the end still count


def test_pronunciation_item_keeps_transcript_and_splits_the_kinds(tmp_path):
    import numpy as np
    import soundfile as sf
    x = np.zeros(24000 * 5, dtype="float32")
    x[:24000] = 0.3  # voice for the first second only
    sf.write(tmp_path / "voice.wav", x, 24000)
    plan = {"script": [{"say": "Rent went up zero point four percent."}]}
    heard = [("Rent", 0.0, .2), ("went", .2, .4), ("up", .4, .6), ("0", .6, .7), (".4%.", .7, 1.0), ("Thanks", 3.0, 3.3), ("Max", 3.3, 3.6)]
    it = analysis.pronunciation_item(tmp_path, plan, lambda _: heard)
    assert it["result"] == "PASS" and "tail_suspect (talk after the voice stopped): 1" in it["unit"]
    assert it["transcript"].endswith("Thanks Max") and it["speech_end_s"] == 1.0 and "peak_rss_mb" in it["recognizer_run"]
    assert any(e.get("kind") == "tail_suspect" for e in it["evidence"])


def test_known_misses_are_kept_as_regression_cases():
    """Real runner results (2026-12-09): when the voice says a number word twice ("six six hundred") faster-whisper writes the
    number once, so the round trip sees no difference. These stay on record; if a change starts catching them, this test fails
    on purpose so the report's miss rate is updated."""
    import json
    from pathlib import Path
    cases = json.loads((Path(__file__).parent / "speech_regressions.json").read_text())
    assert len(cases) >= 4
    for c in cases:
        assert c["cat"] == "number_repeated" and c["orig"] != c["say"]
        d = sc.compare([c["orig"]], [(w, i * .3, i * .3 + .2) for i, w in enumerate(c["heard_words"])])["diffs"]
        assert not any(x["critical"] for x in d), c["say"]
