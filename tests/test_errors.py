import errno
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from rfsl_reports import audio, errors, joined


@pytest.fixture(autouse=True)
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(errors.save, "__defaults__", (tmp_path / "errors.log", ""))
    return tmp_path / "errors.log"


def windows(number, name=None):
    error = PermissionError(errno.EACCES, "denied", name)
    error.winerror = number
    return error


@pytest.mark.parametrize("error, code, said", [
    (MemoryError(), "E07", "memory"),
    (RuntimeError("onnxruntime: Failed to allocate memory for requested buffer"), "E07", "memory"),
    (OSError(errno.ENOSPC, "No space left on device", "a.wav"), "E08", "a.wav"),
    (FileNotFoundError(errno.ENOENT, "missing", "ffmpeg"), "E06", "FFmpeg"),
    (FileNotFoundError(errno.ENOENT, "missing", "a.mp3"), "E01", "a.mp3"),
    (windows(32, "LPC RESULTS_.docx"), "E09", "LPC RESULTS_.docx"),
    (subprocess.CalledProcessError(1, "ffmpeg", stderr=b"x\nInvalid data found"), "E02", "Invalid data found"),
    (subprocess.CalledProcessError(1, "ffmpeg", stderr=b"No space left on device"), "E08", "no space"),
    (RuntimeError("Load model from voice4.onnx failed:Protobuf parsing failed."), "E06", "voice4.onnx"),
    (ImportError("No module named 'sherpa_onnx'"), "E06", "sherpa_onnx"),
    (IndexError("list index out of range"), "E99", "IndexError: list index out of range")])
def test_every_kind_of_error_is_explained(error, code, said):
    errors.at("Testing")
    problem = errors.explain(error)
    assert problem.code == code and said in problem.what and problem.step == "Testing" and problem.todo
    assert errors.explain(problem) is problem


def test_the_log_has_the_details_and_keeps_older_errors(log):
    def fails():
        errors.at("Counting")
        raise IndexError("here")
    for _ in range(2):
        with pytest.raises(SystemExit) as stop:
            errors.guard(fails, "9.9")
    assert "ERROR E99" in str(stop.value) and "Counting" in str(stop.value) and "Traceback" not in str(stop.value)
    text = log.read_text(encoding="utf-8")
    assert text.count("ERROR E99") == 2 and "Traceback" in text and "in fails" in text and "version 9.9" in text


@pytest.mark.parametrize("rate, accepted", [(7999, False), (8000, True), (96000, True), (96001, False), (192000, False)])
def test_only_recordings_from_8_to_96_khz_are_accepted(tmp_path, rate, accepted):
    sf.write(tmp_path / "a.wav", np.zeros(rate), rate)
    for opened in (audio.load, joined.Source):
        if accepted:
            opened(tmp_path / "a.wav")
        else:
            with pytest.raises(errors.Problem) as stop:
                opened(tmp_path / "a.wav")
            assert stop.value.code == "E03" and f"{rate:,} Hz" in stop.value.what


def test_files_that_are_not_recordings(tmp_path):
    (tmp_path / "text.mp3").write_text("hello " * 1000)
    (tmp_path / "empty.wav").write_bytes(b"")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:d=1", str(tmp_path / "picture.mp4")], check=True)
    for name in ("text.mp3", "empty.wav", "picture.mp4"):
        with pytest.raises(errors.Problem) as stop:
            audio.load(tmp_path / name)
        assert stop.value.code == "E02", name


def test_the_program_says_what_is_wrong(tmp_path, monkeypatch):
    import separate_speakers
    sf.write(tmp_path / "a.wav", np.zeros(192000), 192000)
    monkeypatch.setattr(sys, "argv", ["separate_speakers.py", str(tmp_path / "a.wav"), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit) as stop:
        separate_speakers.main()
    assert all(x in str(stop.value) for x in ("ERROR E03", "Opening the recording", "192,000 Hz", "8,000 to 96,000", "errors.log"))
