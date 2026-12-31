import csv
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from rfsl_reports import audio, diarize, joined

SR = 22050


def test_merge_joins_only_touching_parts():
    assert joined.merge([(5, 6), (0, 2), (1.5, 3)]) == [(0, 3), (5, 6)]


def test_plan_gives_places_in_both_files():
    rows = joined.plan([(1.0, 3.0), (10.0, 11.0)], 0.5)
    assert np.allclose(rows, [(1, 3, 0, 2), (10, 11, 2.5, 3.5)])


@pytest.mark.parametrize("pause", [0.0, 0.3])
def test_joined_file_holds_the_original_sound(tmp_path, pause):
    y = np.random.default_rng(0).normal(0, 0.1, (SR * 12, 2))
    path = tmp_path / "केस 1.wav"
    sf.write(path, y, SR, subtype="PCM_16")
    rows = joined.plan([(1.0, 3.0), (10.0, 11.0)], pause)
    source = joined.Source(path)
    source.write(tmp_path / "a.wav", rows, pause)
    source.close()
    z, sr = sf.read(tmp_path / "a.wav")
    assert sr == SR and z.shape[1] == 2
    for s, e, a, b in rows:
        edge = 0.02                                             # the cuts are faded for 5 ms
        want = y[round((s + edge) * SR):round((e - edge) * SR)]
        got = z[round((a + edge) * SR):][:len(want)]
        assert np.abs(want - got).max() < 1e-3


def test_two_similar_voices_that_answer_each_other_stay_apart():
    """The segmentation model hears two voices in every window; without that, the two groups are joined."""
    rng = np.random.default_rng(1)
    axes = np.linalg.qr(rng.normal(size=(192, 192)))[0]
    voices, local = [], []
    for window in range(20):
        for v in range(2):                                      # alike by 0.50 within a person and 0.34 between the two
            voices.append(0.34 ** 0.5 * axes[0] + 0.16 ** 0.5 * axes[1 + v] + 0.5 ** 0.5 * axes[3 + len(voices)])
            local.append([(window, v)])
    voices, weight = np.array(voices), np.full(40, 2.5)
    assert diarize.group(voices, weight).max() == 0
    labels = diarize.group(voices, weight, local)
    assert labels.max() == 1 and len(set(labels[::2])) == 1


def test_recording_that_is_missing_gives_a_clear_message():
    done = subprocess.run([sys.executable, "separate_speakers.py", "no such file.mp3"], capture_output=True, text=True)
    assert done.returncode and "Not found" in done.stderr


def test_mp3_silence_above_the_cut_off_is_filled():
    y = 0.1 * np.sin(2 * np.pi * 300 * np.arange(16000) / 16000)
    high = lambda x: np.abs(np.fft.rfft(x * np.hanning(len(x))))[7600:].mean()
    z = diarize.sixteen_bit(y)
    assert high(z) > 100 * high(y) and np.abs(z - y).max() <= 1 / 65536 + 1e-9
    assert np.array_equal(diarize.sixteen_bit(z), z)


def test_long_recordings_on_windows(monkeypatch):
    """There numpy counts in 32 bits by default. The speech detector's result must still be read at the right time."""
    class Rising:
        calls = 0

        def run(self, _, inputs):
            self.calls += 1
            return np.array([[self.calls]]), inputs["h"], inputs["c"]

    plain = np.arange
    monkeypatch.setattr(diarize.np, "arange", lambda *a, **k: plain(*a, **(k or {"dtype": np.int32})))
    finder = diarize.Diarizer.__new__(diarize.Diarizer)
    finder.speech = Rising()
    minutes = 40
    heard = finder.speech_probability(np.zeros(minutes * 60 * 16000, np.int8), minutes * 6000)
    assert heard[0] == 1 and (np.diff(heard) >= 0).all() and heard[-1] == minutes * 60 * 16000 // 512


def _voice(rng, centre, spread=0.35):
    v = centre + spread * rng.standard_normal(len(centre)) / np.sqrt(len(centre))
    return v / np.linalg.norm(v)


def _person(rng, centre, start, count, clear, window=None):
    return [dict(parts=[(start + 4 * i, start + 4 * i + 2.0)], seconds=2.0, clear=clear, speech=(0.9, 0.99),
                 voice=_voice(rng, centre), local=[(int(start + 4 * i) // 5, 0)]) for i in range(count)]


def test_a_group_must_be_clear_to_be_a_person():
    from rfsl_reports import diarize
    rng = np.random.default_rng(1)
    a, b = np.eye(64)[0], np.eye(64)[1]
    people = _person(rng, a, 0, 6, 5.0)
    assert diarize.assign(people + _person(rng, b, 100, 2, diarize.PERSON - 1)).max() == 0
    assert diarize.assign(people + _person(rng, b, 100, 2, diarize.PERSON + 1)).max() == 1


def test_group_is_divided_when_two_voices_are_heard_in_the_same_windows():
    from rfsl_reports import diarize
    rng = np.random.default_rng(2)
    a, b = np.eye(64)[0], (np.eye(64)[0] + 0.5 * np.eye(64)[1]) / np.sqrt(1.25)
    voices = np.array([_voice(rng, c, 0.2) for _ in range(12) for c in (a, a, b, b)])
    local = [[(w, k)] for w in range(12) for k in (0, 0, 1, 1)]
    together = np.zeros(48, int)
    weight = np.full(48, 2.0)
    assert len(set(diarize.part(voices, weight, local, together.copy()))) == 2
    assert len(set(diarize.part(voices, weight, [[(w, 0)] for w in range(12) for _ in range(4)], together.copy()))) == 1


def test_near_voice_trees_are_complete():
    from rfsl_reports import diarize
    for tree in diarize.NEAR["trees"]:
        for which, _, left, right, _, leaf in tree:
            assert leaf or (0 <= which < 13 and 0 < left < len(tree) and 0 < right < len(tree))


def test_eight_kilohertz_sound_is_recognised():
    from scipy.signal import resample_poly
    from rfsl_reports import diarize
    y = 0.05 * np.random.default_rng(3).standard_normal(16000 * 20).astype(np.float32)
    assert not diarize.narrow_band(y)
    assert diarize.narrow_band(diarize.sixteen_bit(resample_poly(resample_poly(y, 1, 2), 2, 1)))


def test_voices_that_a_phone_makes_alike_are_kept_apart():
    from rfsl_reports import diarize
    rng = np.random.default_rng(4)
    a, b = np.eye(256)[0], np.eye(256)[1]
    line = 0.55 * np.eye(256)[2]
    voices = np.array([_voice(rng, c + line, 1.0) for c in (a, b) for _ in range(20)])
    voices /= np.linalg.norm(voices, axis=1, keepdims=True)
    weight = np.full(40, 2.5)
    assert len(set(diarize.group(voices, weight, None, narrow=True))) == 2


def _tone(rate, seconds=3.0, peak=0.5):
    """A tone at 440 Hz with a click-free start, and silence before 1 s, to see that times stay right."""
    t = np.arange(int(rate * seconds)) / rate
    return peak * np.sin(2 * np.pi * 440 * t) * np.clip((t - 1) * 50, 0, 1)


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 32000, 44100, 48000, 88200, 96000])
def test_every_rate_becomes_22050(tmp_path, rate):
    sf.write(tmp_path / "a.wav", np.stack([_tone(rate)] * 2, 1), rate, subtype="PCM_24")
    y, sr = audio.load(tmp_path / "a.wav")
    want = _tone(22050)
    assert sr == 22050 and abs(len(y) - len(want)) <= 2
    n = min(len(y), len(want))
    assert np.abs(y[:n] - want[:n])[200:-200].max() < 0.005     # the same sound, equally loud, at the same time
    source = joined.Source(tmp_path / "a.wav")
    source.write(tmp_path / "b.wav", joined.plan([(1.2, 2.2)]))
    source.close()
    z, sr = sf.read(tmp_path / "b.wav")
    assert sr == 22050 and z.shape == (22050, 2) and np.abs(z[200:-200, 0] - want[round(1.2 * 22050):][:22050][200:-200]).max() < 0.005


def test_sound_above_the_new_limit_does_not_fold_back(tmp_path):
    t = np.arange(96000 * 2) / 96000
    sf.write(tmp_path / "a.wav", 0.5 * np.sin(2 * np.pi * 14000 * t), 96000, subtype="PCM_24")
    assert np.abs(audio.load(tmp_path / "a.wav")[0][500:-500]).max() < 0.001


def test_loud_recordings_are_turned_down_and_not_cut_off(tmp_path):
    loud = _tone(44100, peak=1.4)
    sf.write(tmp_path / "a.wav", np.stack([loud, loud], 1), 44100, subtype="FLOAT")
    y, _ = audio.load(tmp_path / "a.wav")
    assert np.abs(y).max() <= 1 and np.abs(y - _tone(22050, peak=audio.LOUDEST)[:len(y)])[200:-200].max() < 0.005
    source = joined.Source(tmp_path / "a.wav")
    source.write(tmp_path / "b.wav", joined.plan([(1.2, 2.2)]))
    source.close()
    assert np.abs(sf.read(tmp_path / "b.wav")[0][200:-200, 0] - _tone(22050, peak=audio.LOUDEST)[round(1.2 * 22050):][:22050][200:-200]).max() < 0.005


def test_hashes_are_those_of_the_files(tmp_path):
    import hashlib
    for name in ("केस.mp3", "SPEAKER_00.wav"):
        (tmp_path / name).write_bytes(name.encode())
    audio.write_hashes(tmp_path / "hashes.txt", [("RECORDING", [("Recording", tmp_path / "केस.mp3")]),
                                                 ("JOINED", [("SPEAKER_00", tmp_path / "SPEAKER_00.wav")])])
    text = (tmp_path / "hashes.txt").read_text(encoding="utf-8-sig")
    for name in ("केस.mp3", "SPEAKER_00.wav"):
        assert name in text and all(h(name.encode()).hexdigest() in text for h in (hashlib.sha256, hashlib.md5))


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 96000])
def test_the_user_can_choose_the_rate(tmp_path, rate):
    sf.write(tmp_path / "a.wav", _tone(44100), 44100, subtype="PCM_24")
    source = joined.Source(tmp_path / "a.wav", rate)
    source.write(tmp_path / "b.wav", joined.plan([(1.2, 2.2)]))
    source.close()
    z, sr = sf.read(tmp_path / "b.wav")
    edge = rate // 100
    assert sr == rate and len(z) == rate
    assert np.abs(z[edge:-edge] - _tone(rate)[round(1.2 * rate):][:rate][edge:-edge]).max() < 0.005


def test_rates_that_are_not_allowed(tmp_path):
    sf.write(tmp_path / "a.wav", _tone(16000), 16000)
    for rate in (0, 4000, 192000):
        with pytest.raises(ValueError):
            joined.Source(tmp_path / "a.wav", rate)


def test_every_part_is_saved_with_its_hash(tmp_path):
    import separate_speakers
    sf.write(tmp_path / "a.wav", _tone(22050), 22050, subtype="PCM_24")
    folder = tmp_path / "SPEAKER_00_parts"
    folder.mkdir()
    (folder / "part_009.wav").write_bytes(b"old")
    source = joined.Source(tmp_path / "a.wav")
    rows = joined.plan([(1.1, 1.6), (2.0, 2.5)])
    source.write(tmp_path / "j.wav", rows)
    files = separate_speakers.save_parts(source, rows, folder, "SPEAKER_00")
    source.close()
    assert sorted(p.name for p in folder.iterdir()) == ["hashes.txt", "part_001.wav", "part_002.wav"]
    text, whole = (folder / "hashes.txt").read_text(encoding="utf-8-sig"), sf.read(tmp_path / "j.wav")[0]
    for (_, file), (_, _, a, b) in zip(files, rows):
        assert audio.file_hashes(file)["sha256"] in text
        part = sf.read(file)[0]
        assert np.array_equal(part, whole[round(a * 22050):][:len(part)]) and len(part) == round((b - a) * 22050)
