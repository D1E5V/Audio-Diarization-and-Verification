#!/usr/bin/env python3
"""Finds who speaks when, and joins all parts of each speaker into one audio file.

    python separate_speakers.py recording.mp3                       every speaker
    python separate_speakers.py recording.mp3 --speaker SPEAKER_00  only this speaker's audio
    python separate_speakers.py recording.mp3 --keep-overlap        also keep parts where others speak at the same time

It makes a folder (speakers/<name of the recording>) with:
    SPEAKER_00.wav        everything this speaker says, in time order
    SPEAKER_00_parts.csv  where each part is in the recording and in the joined file
    timeline.csv          who speaks when, with overlapping and unclear speech
    speakers.json, .rttm  the same for other software
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from rfsl_reports import audio, diarize, joined, voice

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


def clock(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


class TooShort(ValueError):
    """The recording has less than half a second of audio."""


def find_speakers(path):
    """{"speakers": {...}, "overlap": [...], "overlap_of": {...}, "unclear": [...]}, times in seconds."""
    y, sr = audio.load(path)
    if len(y) < sr * 0.5:
        raise TooShort("The recording has less than half a second of audio.")
    model = voice.VoiceModel(MODELS / "ecapa.onnx", [MODELS / f"voice{i}.onnx" for i in (2, 3, 4)])
    finder = diarize.Diarizer(MODELS / "segmentation.onnx", MODELS / "speech.onnx", model.together)
    found = finder.analyse(audio.resample(y, sr, 16000))
    tidy = lambda turns: [(round(float(s), 3), round(float(e), 3)) for s, e in turns]
    return {"seconds": round(len(y) / sr, 3), **{k: {n: tidy(t) for n, t in v.items()} if isinstance(v, dict) else tidy(v) for k, v in found.items()}}


def join_speaker(source, found, speaker, path, keep_overlap=False, pause=0.3):
    """Writes the joined audio of one speaker. Returns its parts: start and end in the recording, start and end in the file."""
    turns = found["speakers"][speaker] + (found["overlap_of"].get(speaker, []) if keep_overlap else [])
    rows = joined.plan(joined.merge(turns), pause)
    source.write(path, rows, pause)
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="any audio or video file FFmpeg can read")
    ap.add_argument("--out", type=Path, help="folder for the results")
    ap.add_argument("--speaker", help="join only this speaker, e.g. SPEAKER_00")
    ap.add_argument("--keep-overlap", action="store_true", help="also keep the parts where someone else speaks at the same time")
    ap.add_argument("--pause", type=float, default=0.3, help="seconds of silence between the parts (0 for none)")
    a = ap.parse_args()
    if a.pause < 0:
        ap.error("--pause cannot be negative")
    if not a.recording.exists():
        sys.exit(f"Not found: {a.recording}")
    for name in ("ecapa", "voice2", "voice3", "voice4", "segmentation", "speech"):
        if not (MODELS / f"{name}.onnx").exists():
            sys.exit(f"A model file is missing: {MODELS / (name + '.onnx')}")
    out = a.out or HERE / "speakers" / a.recording.stem
    out.mkdir(parents=True, exist_ok=True)

    began = time.time()
    saved = out / "speakers.json"
    try:
        print("Reading the recording ...", flush=True)
        sha256 = audio.file_hashes(a.recording)["sha256"]
        found = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
        if found.get("sha256") == sha256 and found.get("version") == diarize.VERSION:
            print("The speakers of this recording were already found, so that result is used again.")
        else:
            print("Finding the speakers. An hour of audio takes some minutes ...", flush=True)
            found = {"recording": a.recording.name, "sha256": sha256, "version": diarize.VERSION, **find_speakers(a.recording)}
        source = joined.Source(a.recording)
    except TooShort as short:
        sys.exit(str(short))
    except (subprocess.CalledProcessError, ValueError, KeyError):
        sys.exit(f"This is not a recording that can be opened: {a.recording}")

    saved.write_text(json.dumps(found, indent=1), encoding="utf-8")
    speakers = found["speakers"]
    rows = [(s, e, name) for name, turns in speakers.items() for s, e in turns]
    rows += [(s, e, "overlap: " + (" + ".join(n for n, t in found["overlap_of"].items() if any(x < e and y > s for x, y in t)) or "unknown"))
             for s, e in found["overlap"]] + [(s, e, "unclear, please listen") for s, e in found["unclear"]]
    write_csv(out / "timeline.csv", ["start", "end", "seconds", "who"], [(clock(s), clock(e), f"{e - s:.2f}", who) for s, e, who in sorted(rows)])
    with open(out / "speakers.rttm", "w", encoding="utf-8") as f:
        for s, e, name in sorted((s, e, n) for n, t in speakers.items() for s, e in t):
            f.write(f"SPEAKER {a.recording.stem.replace(' ', '_')} 1 {s:.3f} {e - s:.3f} <NA> <NA> {name} <NA> <NA>\n")
    if not speakers:
        source.close()
        print("No clear speech was found." + (" See timeline.csv for places to listen to." if found["unclear"] else ""))
        return
    if a.speaker and a.speaker not in speakers:
        source.close()
        sys.exit(f"{a.speaker} was not found. Speakers in this recording: {', '.join(speakers)}")

    print(f"\n{len(speakers)} speaker{'s' * (len(speakers) > 1)} in {clock(found['seconds'])[:8]}:")
    for name in speakers:
        if a.speaker and name != a.speaker:
            continue
        parts = join_speaker(source, found, name, out / f"{name}.wav", a.keep_overlap, a.pause)
        write_csv(out / f"{name}_parts.csv", ["part", "start in recording", "end in recording", "start in joined file", "end in joined file"],
                  [(i, *map(clock, p)) for i, p in enumerate(parts, 1)])
        print(f"  {name}: {len(parts)} parts, {sum(e - s for s, e, _, _ in parts):.0f} s, first at {clock(parts[0][0])[:8]}  ->  {name}.wav")
    source.close()
    both = sum(e - s for s, e in found["overlap"])
    if both:
        print(f"  {both:.0f} s where two people speak at once were {'kept' if a.keep_overlap else 'left out (add --keep-overlap to keep them)'}")
    if found["unclear"]:
        print(f"  {sum(e - s for s, e in found['unclear']):.0f} s of faint or unclear speech were given to nobody, see timeline.csv")
    print(f"\nSaved in {out}  ({(time.time() - began) / 60:.1f} min)")


if __name__ == "__main__":
    main()
