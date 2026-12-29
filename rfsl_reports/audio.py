"""Decoding, hashing and resampling. Source files are only ever read."""
import hashlib
import json
import subprocess
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR_WORDS = 22050   # clue-word timing (spec step 9)
SR_LPC = 11025     # LPC and spectrograms (spec step 10)


def file_hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
            md5.update(block)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,sample_rate,channels,bits_per_sample:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    if not info.get("streams"):
        raise ValueError(f"No audio stream found in {path}")
    s = info["streams"][0]
    return {"codec": s.get("codec_name"), "sample_rate": int(s["sample_rate"]),
            "channels": int(s["channels"]), "bit_depth": s.get("bits_per_sample") or None,
            "duration_s": float(info["format"].get("duration", 0))}


def load(path):
    """Decode any audio or video file FFmpeg can read to mono, at its own rate or at 22,050 Hz if that is higher.

    Nothing in the reports needs more than 22,050 Hz, and an hour at 48,000 Hz would need gigabytes of memory.
    """
    sr = probe(path)["sample_rate"]
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "a:0", "-ac", "1", "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    y = np.frombuffer(raw, dtype="<f4")
    return (resample(y, sr, SR_WORDS), SR_WORDS) if sr > SR_WORDS else (y, sr)


def resample(y, sr, target):
    """Polyphase resampling with an anti-aliasing filter."""
    if sr == target:
        return y
    g = gcd(int(sr), int(target))
    return resample_poly(y, target // g, sr // g)


def save_pcm16(path, y, sr):
    sf.write(str(path), np.clip(y, -1, 1), sr, subtype="PCM_16")


def band_limit(y, sr):
    """Highest frequency (Hz) that still carries speech energy.

    Telephone audio stored at a high sample rate has nothing useful above about
    3.4 kHz, so formants "found" there are artefacts and must not be reported.
    """
    n = 1024
    if len(y) < n:
        return sr / 2
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::n // 2]
    frames = frames[::max(1, len(frames) // 12000)]            # a sample is enough for a long recording
    power = (np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2)
    level = power.sum(1)
    power = power[level >= np.quantile(level, 0.5)].mean(0)
    db = 10 * np.log10(power + 1e-20)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    smooth = np.convolve(db, np.ones(9) / 9, "same")
    step = sr / n
    # A channel cut-off is a sudden drop after which nothing comes back. Find the sharpest one.
    best, cut = 20.0, sr / 2
    for f in np.arange(3000, min(sr / 2, 6000) - 500, 50):
        below = db[int((f - 500) / step):int((f - 100) / step)].mean()
        above = smooth[int((f + 300) / step):-5].max()
        if below - above > best:
            best, cut = below - above, float(f)
    return cut
