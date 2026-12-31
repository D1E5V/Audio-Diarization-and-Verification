"""Decoding, hashing and resampling. Source files are only ever read."""
import datetime
import hashlib
import json
import subprocess
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .errors import Problem, explain

SR_WORDS = 22050   # every recording is converted to this, unless the user asks for another rate; clue-word timing (spec step 9)
RATES = (8000, 96000)      # recordings from the first to the last are accepted, and the saved audio can have any of them
SR_LPC = 11025     # LPC and spectrograms (spec step 10)
LOUDEST = 0.999    # highest peak of a working copy; 1.0 is the most that a 16-bit file can hold


def file_hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
            md5.update(block)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def write_hashes(path, sections):
    """A .txt with the size, SHA-256 and MD5 of files. `sections` is a list of (title, [(what it is, file), ...])."""
    lines = ["HASH VALUES", f"Made on {datetime.datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}", ""]
    for title, files in sections:
        lines += [title, ""]
        for what, file in files:
            h = file_hashes(file)
            lines += [f"{what}: {file.name}", f"  Size     {file.stat().st_size} bytes", f"  SHA-256  {h['sha256']}", f"  MD5      {h['md5']}", ""]
    example = sections[-1][1][0][1].name if sections[-1][1] else "file.wav"
    lines += ["If a file is changed in any way, its hash value changes. To check a file on Windows:", f'  certutil -hashfile "{example}" SHA256']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def run(command):
    """FFmpeg's output. If it fails, the error says why."""
    try:
        return subprocess.run(command, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise explain(error) from error


def probe(path):
    """What kind of recording this is. A clear error if it cannot be used."""
    if not Path(path).is_file():
        raise Problem("E01", f"Not found: {path}")
    out = run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,sample_rate,channels,bits_per_sample:format=duration",
         "-of", "json", str(path)])
    info = json.loads(out.decode("utf-8", "replace") or "{}")
    s = (info.get("streams") or [{}])[0]
    if not int(s.get("sample_rate") or 0) or not int(s.get("channels") or 0):
        raise Problem("E02", f"There is no sound in this file, so it is not a recording: {path}")
    rate = int(s["sample_rate"])
    if not RATES[0] <= rate <= RATES[1]:
        raise Problem("E03", f"The recording has {rate:,} Hz: {path}")
    return {"codec": s.get("codec_name"), "sample_rate": int(s["sample_rate"]),
            "channels": int(s["channels"]), "bit_depth": s.get("bits_per_sample") or None,
            "duration_s": float(info.get("format", {}).get("duration") or 0)}


def decode(path, target, mono=False, rate=SR_WORDS):
    """FFmpeg arguments that open any audio or video file as float sound at `rate`, whatever its own rate is.

    Mono is the plain average of the channels. FFmpeg's own mix (-ac 1) can make a stereo MP3 1.41 times louder, which is
    more than a 16-bit file can hold.
    """
    n = probe(path)["channels"]
    mix = ["pan=mono|c0=" + "+".join(f"{1 / n:.9f}*c{i}" for i in range(n))] if mono and n > 1 else []
    steps = ["aformat=sample_fmts=fltp", *mix, f"aresample={rate}:filter_size=64:cutoff=0.96"]
    return ["ffmpeg", "-v", "error", "-i", str(path), "-map", "a:0", "-af", ",".join(steps), "-c:a", "pcm_f32le", *target]


def gain(peak):
    """A loud MP3 can go over the top of the scale. It is turned down as a whole, so that nothing is cut off."""
    return LOUDEST / peak if peak > LOUDEST else 1.0


def load(path):
    """The working copy of a recording: mono at 22,050 Hz. FFmpeg converts it on the way, so an hour at 96 kHz fits in memory."""
    raw = run(decode(path, ["-f", "f32le", "-"], mono=True))
    y = np.frombuffer(raw, dtype="<f4")
    level = gain(float(max(y.max(), -y.min()))) if len(y) else 1.0
    return (y if level == 1.0 else y * np.float32(level)), SR_WORDS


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
