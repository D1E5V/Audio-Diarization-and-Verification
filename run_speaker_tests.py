#!/usr/bin/env python3
"""Runs the long test recordings through the speaker separation and compares the result with the correct answers.

    python run_speaker_tests.py              five quick ones
    python run_speaker_tests.py W04 X05      only these
    python run_speaker_tests.py --all        every recording that is unzipped (several hours without a GPU)

Unzip the dataset into the recordings folder first. The results are saved in speakers/tests/summary.csv.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from separate_speakers import HERE, find_speakers

QUICK = ["W01", "W05", "W07", "W10", "V01"]
OUT = HERE / "speakers" / "tests"
COLUMNS = ["recording", "minutes", "noise", "speakers", "speakers found", "count right", "sentences", "sentences given to the right speaker",
           "error rate (DER)", "run time (min)"]
NEAR_EDGE = 0.25        # seconds beside each start and end that are not scored, as is usual for DER


def find_dataset():
    """{name: (sound file, answers file)} for everything unzipped in the recordings folder."""
    sound = {p.stem: p for p in (HERE / "recordings").rglob("*.flac")}
    found = {p.stem: (sound[p.stem], p) for p in sorted((HERE / "recordings").rglob("answers/*.json")) if p.stem in sound}
    return found or sys.exit(f"The dataset was not found. Unzip it into {HERE / 'recordings'}")


def grid(turns, frames):
    out = np.zeros(frames, bool)
    for s, e in turns:
        out[round(s * 100):round(e * 100)] = True
    return out


def compare(truth, speakers, seconds):
    """(people, people found, sentences, sentences given to the right speaker, DER or None if nobody speaks)."""
    talk, frames = truth["talk"], int(seconds * 100) + 1
    people = sorted({t["speaker"] for t in talk})
    if not people:
        return 0, len(speakers), 0, 0, None
    spoken = np.array([grid([x for t in talk if t["speaker"] == p for x in t["speech"]], frames) for p in people])
    heard = np.array([grid(t, frames) for t in speakers.values()]).reshape(len(speakers), frames)
    scored = np.ones(frames, bool)
    for t in talk:
        for x in t["speech"]:
            for at in x:
                scored[max(0, int((at - NEAR_EDGE) * 100)):int((at + NEAR_EDGE) * 100)] = False
    shared = spoken.astype(np.float32) @ heard.astype(np.float32).T
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(-shared)) if shared[i, j] > 0]
    owner = {people[i]: j for i, j in pairs}
    right = sum(t["speaker"] in owner and heard[owner[t["speaker"]]][grid(t["speech"], frames)].mean() >= 0.5 for t in talk)
    said, found = spoken[:, scored].sum(0), heard[:, scored].sum(0)
    good = sum((spoken[i, scored] & heard[j, scored] for i, j in pairs), np.zeros(scored.sum(), int))
    return len(people), len(speakers), len(talk), int(right), float((np.maximum(said, found) - good).sum() / max(said.sum(), 1))


def main():
    asked = [a.upper() for a in sys.argv[1:] if not a.startswith("--")]
    dataset = find_dataset()
    names = list(dataset) if "--all" in sys.argv else asked or [n for n in QUICK if n in dataset] or list(dataset)[:3]
    missing = [n for n in names if n not in dataset]
    if missing:
        sys.exit(f"Not unzipped yet: {', '.join(missing)}. Here now: {', '.join(dataset)}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(names, 1):
        sound, answers = dataset[name]
        truth = json.loads(answers.read_text(encoding="utf-8"))
        print(f"[{i} of {len(names)}] {name}: {truth['minutes']} minutes, please wait ...", flush=True)
        began = time.time()
        found = find_speakers(sound)
        people, got, sentences, right, der = compare(truth, found["speakers"], found["seconds"])
        minutes = (time.time() - began) / 60
        rows.append([name, truth["minutes"], ", ".join(dict.fromkeys(truth["noise"])), people, got, "yes" if people == got else "NO",
                     sentences, right, "-" if der is None else f"{der:.1%}", f"{minutes:.1f}"])
        print(f"  {'RIGHT' if people == got else 'WRONG'}: {got} speaker{'s' * (got != 1)} found, {people} is correct. "
              f"Sentences given to the right speaker: {right} of {sentences}  [{minutes:.1f} min]", flush=True)
        with open(OUT / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([COLUMNS, *rows])
    print(f"\nSpeaker count right in {sum(r[5] == 'yes' for r in rows)} of {len(rows)}\nSaved in {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
