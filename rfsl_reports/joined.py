"""One audio file per speaker: every part where that person speaks, joined in time order."""
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio
from .errors import Problem

FADE = 0.005            # seconds at each cut, so that joins do not click


def merge(turns):
    """Stretches in time order; those that touch or overlap become one."""
    out = []
    for s, e in sorted(turns):
        if out and s <= out[-1][1] + 0.01:
            out[-1][1] = max(e, out[-1][1])
        else:
            out.append([s, e])
    return [tuple(t) for t in out]


def plan(turns, pause=0.3):
    """For each part: start and end in the recording, start and end in the joined file."""
    rows, at = [], 0.0
    for s, e in turns:
        rows.append((s, e, at, at + e - s))
        at += e - s + pause
    return rows


class Source:
    """The recording at 22,050 Hz, or at `rate`, with all its channels, read piece by piece to save memory."""

    def __init__(self, path, rate=audio.SR_WORDS):
        if not audio.RATES[0] <= rate <= audio.RATES[1]:
            raise Problem("E10", f"The sampling rate must be from {audio.RATES[0]} to {audio.RATES[1]} Hz")
        self.folder = tempfile.TemporaryDirectory(prefix="recording-", ignore_cleanup_errors=True)
        wav = Path(self.folder.name) / "recording.wav"
        audio.run(audio.decode(path, ["-rf64", "auto", str(wav)], rate=rate))
        self.file = sf.SoundFile(wav)
        self.level = audio.gain(max((float(np.abs(b).max()) for b in self.file.blocks(1 << 20, dtype="float32")), default=0.0))

    def close(self):
        self.file.close()
        self.folder.cleanup()

    def write(self, path, rows, pause=0.3):
        """Saves the parts of one speaker, with `pause` seconds of silence between them."""
        rate, channels = self.file.samplerate, self.file.channels
        silence = np.zeros((round(pause * rate), channels), np.float32)
        fade = round(FADE * rate)
        with sf.SoundFile(path, "w", rate, channels, subtype="PCM_16") as out:
            for i, (s, e, _, _) in enumerate(rows):
                self.file.seek(min(round(s * rate), len(self.file)))
                part = self.file.read(round((e - s) * rate), dtype="float32", always_2d=True) * np.float32(self.level)
                n = min(fade, len(part) // 2)
                if n:
                    ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
                    part[:n] *= ramp
                    part[-n:] *= ramp[::-1]
                if i:
                    out.write(silence)
                out.write(part)
