import sys
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rfsl_reports import asr, audio, diarize, docx_reports, formants, lexicon  # noqa: E402
from rfsl_reports.roman import romanise  # noqa: E402

SR = audio.SR_LPC


def vowel(targets, f0=110, seconds=0.4):
    x = np.zeros(int(seconds * SR))
    x[(np.arange(0, seconds - 0.001, 1 / f0) * SR).astype(int)] = 1
    x = lfilter([1], [1, -0.97], x)
    for f, b in zip((*targets, 4500), (60, 90, 130, 180, 250)):
        r = np.exp(-np.pi * b / SR)
        x = lfilter([1], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x)
    return x / np.abs(x).max() + 1e-4 * np.random.default_rng(0).standard_normal(len(x))


@pytest.mark.parametrize("target", [(300, 2300, 3000, 3700), (700, 1200, 2500, 3500), (450, 2000, 2700, 3650)])
def test_known_formants_are_recovered(target):
    got = formants.compare_word(vowel(target), vowel(target, 130), 5500, 5500)
    assert all(abs(r["hz"] - f) < 30 for r, f in zip(got["question"], target))
    assert all(h["tick"] for h in got["history"])


def test_different_vowels_do_not_tick():
    got = formants.compare_word(vowel((300, 2300, 3000, 3700)), vowel((700, 1200, 2500, 3500)), 5500, 5500)
    assert [h["tick"] for h in got["history"][:2]] == [False, False]


def test_formants_above_phone_band_are_not_reported():
    got = formants.compare_word(vowel((500, 1500, 2500, 3500)), vowel((500, 1500, 2500, 3500)), 3400, 5500)
    assert got["question"][3]["hz"] is None and not got["history"][3]["tick"]


def test_silence_gives_no_values():
    got = formants.compare_word(np.zeros(3000), vowel((500, 1500, 2500, 3500)), 5500, 5500)
    assert all(r["hz"] is None for r in got["question"])


def test_spelling_variants_match():
    assert asr.normalise("फ़ोन") == asr.normalise("फोन")
    assert asr.normalise("यहाँ") == asr.normalise("यहां")


def test_duration_sheet_layout(tmp_path):
    case = dict(ml_case="1", cr_no="2", speaker="A", police_station="P", question_label="Q", specimen_label="S")
    span = {"start": 0.12, "end": 0.54}
    docx_reports.duration_sheet(tmp_path / "a.docx", case, [{"word": "x", "priority": "Low", "use": True, "question": span, "specimen": span}],
                                [{"name": "f", "sha256": "a" * 64, "md5": "b" * 32}])
    t = Document(tmp_path / "a.docx").tables[1]
    assert len(t.rows) == 14
    assert [c.text for c in t.rows[2].cells] == ["1", "x"] + ["00:00.120", "00:00.540", "0.420 s"] * 2


def test_spoken_syllables():
    expected = {"महत्वपूर्ण": 4, "उत्साहित": 3, "बहुत": 2, "सबसे": 2, "जीतने": 2, "वापस": 2, "प्रयास": 2, "बाद": 1, "कर": 1,
                "है": 1, "कि": 1, "नहीं": 2, "आणि": 2, "अधिकारी": 4, "फ़ोन": 1}
    assert {w: asr.syllables(w) for w in expected} == expected


def test_long_words_come_first():
    assert [asr.priority(w) for w in ("महत्वपूर्ण", "बहुत", "कर", "है", "कि", "मैं", "important", "country", "make", "ask")] == \
        ["High", "Medium", "Low", "Low", "Low", "Low", "High", "Medium", "Low", "Low"]
    say = lambda *ws: [{"text": w, "confidence": 0.9, "start": i, "end": i + 0.4} for i, w in enumerate(ws)]
    words = asr.common_words(say("है", "बहुत", "अधिकारी", "कि"), say("कि", "है", "अधिकारी", "बहुत"), limit=3)
    assert [w["word"] for w in words][:2] == ["adhikari", "bahut"]
    assert [w["use"] for w in words] == [True, True, True, False]


def test_score_tables(tmp_path):
    scores = [dict(speaker="SPEAKER_00", seconds=9.0, words=3, matched=6, measured=8, cosine=0.61),
              dict(speaker="SPEAKER_01", seconds=0.4, words=0, matched=0, measured=0, cosine=None)]
    doc = docx_reports._document()
    docx_reports.score_tables(doc, scores, "SPEAKER_00", (0.60, 0.45), False)
    rows = [[c.text for c in r.cells] for t in doc.tables for r in t.rows]
    assert ["SPEAKER_00", "9.0 s", "61.0%", "Match"] in rows
    assert ["SPEAKER_00", "3", "6 of 8", "75.0%", "61.0%"] in rows
    assert ["SPEAKER_01", "0", "-", "-", "-"] in rows


class FitsEverywhere:
    """Stands in for the recogniser: `fits` lists the spellings that match the sound of the other recording."""
    def __init__(self, fits):
        self.fits = fits

    def spot(self, heard, text, near=None):
        return (-0.5 if text in self.fits else -6.0), 0.0, 0.9


def pair_up(q, s, fits):
    word = lambda t: [{"text": t, "confidence": 0.9, "start": 0.0, "end": 0.9}]
    return asr.common_words(word(q), word(s), recogniser=FitsEverywhere(fits))


@pytest.mark.parametrize("q,s", [("प्रदूषण", "प्रदुशन"), ("ठंड", "ठन्ड"), ("ठंड", "थंड"), ("दिल्ली", "दिली"),
                                 ("दल्ली", "धिल्ली"), ("प्रदूशन", "प्रडूशन"), ("ठाइंड", "ठंड")])
def test_same_word_with_two_spellings_is_paired_and_marked(q, s):
    found = pair_up(q, s, {q, s})
    assert len(found) == 1 and found[0]["check"]
    if romanise(q) != romanise(s):
        assert romanise(q) in found[0]["check"] and romanise(s) in found[0]["check"]


def test_different_words_are_not_paired():
    assert pair_up("दिल्ली", "बिल्ली", set()) == []                 # close spelling, but the sound does not fit
    assert pair_up("प्रदूषण", "अधिकारी", {"प्रदूषण", "अधिकारी"}) == []      # spelling not close
    assert pair_up("दूसरे", "दूसरी", {"दूसरे", "दूसरी"}) == []
    assert pair_up("घर", "कर", {"घर", "कर"}) == []


def test_same_spelling_is_not_marked():
    assert pair_up("दिल्ली", "दिल्ली", set())[0]["check"] == ""


@pytest.mark.parametrize("word,letters", [
    ("प्रदूषण", "pradushan"), ("बहुत", "bahut"), ("दिल्ली", "dilli"), ("कि", "ki"), ("ठंड", "thand"), ("है", "hai"), ("सबसे", "sabse"),
    ("कर", "kar"), ("काम", "kaam"), ("महाराष्ट्र", "maharashtra"), ("अच्छा", "achha"), ("आणि", "ani"), ("school", "school")])
def test_words_are_written_in_english_letters(word, letters):
    assert romanise(word) == letters


def test_two_words_with_the_same_english_letters_are_not_both_used():
    say = lambda *ws: [{"text": w, "confidence": 0.95, "start": i, "end": i + 0.4} for i, w in enumerate(ws)]
    words = asr.common_words(say("की", "कि"), say("कि", "की"))
    assert [w["word"] for w in words] == ["ki", "ki"] and [w["use"] for w in words] == [True, False]


def test_unsure_words_are_marked():
    word = lambda **k: [{"text": "बहुत", "confidence": 0.99, "start": 0.0, "end": 0.5, **k}]
    mark = lambda **k: asr.common_words(word(**k), word())[0]["check"]
    assert mark() == ""
    assert mark(confidence=0.6) == "question: not heard clearly"
    assert mark(heard="बहुद") == "question: sounded like bahud"
    assert mark(unlisted=True) == "question: not in the word list"


def test_misheard_word_is_near_the_right_one_in_the_list():
    known = lexicon.Lexicon()
    for heard, right in (("ठाइंड", "ठंड"), ("दल्ली", "दिल्ली"), ("धिल्ली", "दिल्ली"), ("प्रडूशन", "प्रदूषण")):
        assert right in [known.spelling[i] for i in known.close_to(asr.normalise(heard))]


def voices(n, each, spread=0.6, seed=0):
    rng = np.random.default_rng(seed)
    centre = np.linalg.qr(rng.standard_normal((192, n)))[0].T
    x = np.repeat(centre, each, 0) + spread * rng.standard_normal((n * each, 192)) / np.sqrt(192)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("people", [1, 2, 3])
def test_number_of_speakers_is_found(people):
    labels = diarize.group(voices(people, 6), np.full(people * 6, 2.0))
    assert len(set(labels)) == people and all(len(set(labels[i * 6:i * 6 + 6])) == 1 for i in range(people))


def test_turns_never_grow_into_another_voice():
    a, b = diarize._widen([[(1.0, 2.0), (2.5, 3.0)], [(3.1, 4.0)]], [(4.05, 4.5)], 10.0)
    assert len(a) == 1 and a[0][0] == pytest.approx(0.85) and a[0][1] <= b[0][0]      # its own short pause is kept
    assert b[0][1] <= 4.05


def test_times_map_back_to_the_recording():
    turns = [(1.0, 2.0), (5.0, 7.0)]
    assert len(diarize.extract(np.ones(8000), 1000, turns)) == 3400                    # 1 s, gap, 2 s, gap
    assert diarize.in_recording(0.5, turns) == pytest.approx(1.5)
    assert diarize.in_recording(1.7, turns) == pytest.approx(5.5)


def test_verdict():
    person = lambda name, c: dict(speaker=name, cosine=c)
    say = lambda *p: docx_reports.verdict_text([person(f"SPEAKER_{i:02d}", c) for i, c in enumerate(p)], (0.60, 0.45))
    assert say(0.10, 0.71, 0.2).startswith("Match: SPEAKER_01.") and "Also close" not in say(0.10, 0.71, 0.2)
    assert say(0.10, 0.31).startswith("No match.") and say(0.5, 0.7).count("Also close: SPEAKER_00 (50.0%, not certain)") == 1
    assert say(0.16, 0.55).startswith("Not certain: SPEAKER_01.") and "examiner must decide" in say(0.16, 0.55)
    assert say(None).startswith("Not decided")


def test_limits():
    got = [docx_reports.result(c, (0.60, 0.45)) for c in (0.6, 0.5996, 0.5994, 0.45, 0.4494, -0.1, None)]
    assert got == ["Match", "Match", "Not certain", "Not certain", "No match", "No match", "-"]


def test_hesitation_after_a_word_is_not_part_of_it():
    sound = 0.3 * np.sin(2 * np.pi * 200 * np.arange(2 * audio.SR_WORDS) / audio.SR_WORDS)
    sound[int(1.6 * audio.SR_WORDS):] = 0
    word = asr._place_boundaries([{"text": "है", "confidence": 0.9, "first": 0.5, "last": 0.6}], sound)[0]
    assert word["end"] <= 0.96


def test_a_wrong_correction_in_one_recording_does_not_lose_the_word():
    word = lambda t, h: [{"text": t, "heard": h, "confidence": 0.9, "start": 0.0, "end": 0.9}]
    fits = FitsEverywhere({"प्रदूषण", "प्रदूशन", "प्रडूशन"})                 # प्रदर्शन does not fit the sound
    found = asr.common_words(word("प्रदर्शन", "प्रदूशन"), word("प्रदूषण", "प्रडूशन"), recogniser=fits)
    assert [p["word"] for p in found] == ["pradushan"] and found[0]["check"]


def test_case01_pradushan_is_paired():
    """v3 lost this word: only the question side was corrected."""
    q = [{"text": "प्रदूषण", "heard": "प्रदूशन", "confidence": 0.62, "start": 10.785, "end": 11.369}]
    s = [{"text": "प्रडयूशन", "unlisted": True, "confidence": 0.88, "start": 4.25, "end": 4.794}]

    class Fits(FitsEverywhere):
        def spot(self, heard, text, near=None):
            score = {"प्रदूशन": -1.2, "प्रडयूशन": -1.2, "प्रदूषण": -2.8}[text]        # the listed spelling fits a little worse
            return score, near[0] + 6, near[1] - 6

    found = asr.common_words(q, s, recogniser=Fits(()))
    assert [p["word"] for p in found] == ["pradushan"]


def test_scores_are_percentages():
    import make_reports
    assert [docx_reports.percent(v) for v in (0.7963, -0.04, 1.0, None)] == ["79.6%", "0.0%", "100.0%", "-"]
    assert [make_reports.as_fraction(t) for t in ("0.45", "45", "45%", "98%")] == [0.45, 0.45, 0.45, 0.98]


def test_sure_words_come_before_doubtful_ones_of_the_same_priority():
    side = {"start": 0.0, "end": 0.5, "confidence": 0.9}
    pair = lambda word, level, check: {"word": word, "priority": level, "check": check, "question": side, "specimen": side}
    words = asr.by_priority([pair("hai", "Low", ""), pair("samasyanchi", "High", "not heard clearly"), pair("lagane", "High", "")])
    assert [w["word"] for w in words] == ["lagane", "samasyanchi", "hai"]


def test_similar_groups_are_joined_relative_to_the_noise():
    rng = np.random.default_rng(0)
    people = np.linalg.qr(rng.standard_normal((64, 3)))[0].T
    for noise in (0.05, 0.12):                                   # clear and noisy pieces of three people
        pieces = np.repeat(people, 20, 0) + noise * rng.standard_normal((60, 64))
        labels = diarize.group(pieces / np.linalg.norm(pieces, axis=1, keepdims=True), np.full(60, 2.5))
        assert len(set(labels)) == 3 and all(len(set(labels[i:i + 20])) == 1 for i in (0, 20, 40))


def test_even_background_talk_is_not_a_person():
    voice = np.eye(4)
    piece = lambda k, clear, speech=(0.8, 0.95): {"parts": [(k * 10.0, k * 10 + 2.5)], "seconds": 2.5, "clear": clear, "voice": voice[k], "speech": speech}
    labels = diarize.assign([piece(0, 6.0), piece(1, -0.5), piece(2, 5.0, (0.1, 0.4))])
    assert list(labels) == [0, diarize.BACKGROUND, diarize.BACKGROUND]


def test_only_speech_parts_are_read():
    assert asr.with_room([(10, 12), (13, 14), (100, 103)], 103.1) == [[9.7, 14.3], [99.7, 103.1]]


def test_very_short_speech_is_not_called_no_match():
    assert docx_reports.result(0.40, (0.6, 0.45), 3.0) == "Not certain"
    assert docx_reports.result(0.25, (0.6, 0.45), 3.0) == "No match"
    assert docx_reports.result(0.40, (0.6, 0.45), 30.0) == "No match"
    scores = [{"speaker": "SPEAKER_00", "cosine": 0.42, "seconds": 60.0}, {"speaker": "SPEAKER_01", "cosine": 0.40, "seconds": 3.0}]
    assert docx_reports.verdict_text(scores, (0.6, 0.45)).startswith("Not certain: SPEAKER_01")
