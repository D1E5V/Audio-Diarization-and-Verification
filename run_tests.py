#!/usr/bin/env python3
"""Runs the test recordings through make_reports.py and marks each case PASS or FAIL.

    python run_tests.py              the four most important cases
    python run_tests.py --all        all 18 cases
    python run_tests.py 05 07        only these cases

The reports are saved in reports/tests, one folder per case, with a summary in reports/tests/summary.txt.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from rfsl_reports import likelihood

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "tests"
FIRST = ["02", "04", "18", "12"]
Q, S = "{}_question.wav", "{}_specimen.wav"
M4A = "09_\u0915\u0947\u0938 \u0928\u092e\u0942\u0928\u093e (question) #1.m4a"
NOT_AUDIO, NO_SPEECH, TOO_SHORT = "not a recording", "No speech was found", "less than half a second"
# case: what it is, question, specimen, speakers, allowed answers, speaker who must be the closest, message to expect
CASES = {
    "01": ("Hindi, same person", Q, S, 1, ["Match"], None, None),
    "02": ("Hindi, 2 speakers, right man", Q, S, 2, ["Match"], "SPEAKER_01", None),
    "03": ("Hindi, 3 speakers", Q, S, 3, ["Match"], "SPEAKER_02", None),
    "04": ("Hindi, 2 speakers, WRONG man", Q, S, 2, ["No match", "Not certain"], None, None),
    "05": ("Marathi, 2 speakers", Q, S, 2, ["Match"], "SPEAKER_00", None),
    "06": ("English, 2 speakers", Q, S, 2, ["Match"], "SPEAKER_00", None),
    "07": ("Marathi, 3 speakers, 5 minutes", Q, S, 3, ["Match"], "SPEAKER_01", None),
    "08": ("Phone quality, right man", "08_question.mp3", S, 2, ["Match", "Not certain"], "SPEAKER_01", None),
    "09": ("Hindi file name, M4A and OGG", M4A, "09_specimen.ogg", 1, ["Match"], None, None),
    "10": ("Same file on both sides", "10_same_file.wav", "10_same_file.wav", 1, ["Match"], None, None),
    "11": ("Silence", "11_silence.wav", "01_specimen.wav", None, None, None, NO_SPEECH),
    "12": ("Not a recording", "12_not_audio.wav", "01_specimen.wav", None, None, None, NOT_AUDIO),
    "13": ("Too short", "13_too_short.wav", "01_specimen.wav", None, None, None, TOO_SHORT),
    "14": ("Cut off, under 2 seconds", "14_cut_off.wav", "01_specimen.wav", 1, ["Not decided"], None, None),
    "15": ("Tone without a voice", "15_tone_no_speech.wav", "01_specimen.wav", None, None, None, NO_SPEECH),
    "16": ("Hindi against English", "01_question.wav", "06_specimen.wav", 1, ["No match"], None, None),
    "17": ("Hindi, different woman", "01_question.wav", "03_specimen.wav", 1, ["No match", "Not certain"], None, None),
    "18": ("Marathi, same sentences", Q, S, 1, ["Match"], None, None),
}


def find_audio():
    """The folder with the test recordings, wherever the test kit was unzipped inside this project."""
    for place in (HERE / "recordings", HERE / "testkit"):
        for found in sorted(place.rglob("02_question.wav")):
            if (found.parent / "18_question.wav").exists():
                return found.parent
    sys.exit("The test recordings were not found. Unzip the newest exe-test-kit.zip (it has 18_question.wav) "
             f"into {HERE / 'recordings'}")


def judge(case, folder, printed):
    """The problems found (none is a pass) and one line on what came out."""
    _, _, _, speakers, answers, closest, message = CASES[case]
    if message:
        said = message in printed and "Traceback" not in printed
        return [] if said else [f"expected the message '{message}'"], "clear message, no report" if said else "no clear message"
    record = folder / "analysis_record.json"
    if not record.exists():
        return ["it stopped before the end, see log.txt"], "no result"
    log = json.loads(record.read_text(encoding="utf-8"))
    found = log["speakers"]
    answer = next((a for a in ("Not certain", "Not decided", "No match", "Match") if log["verdict"].startswith(a)), "?")
    scores = {s: r["score"]["ratio"] for s, r in found.items()}
    top = max(scores, key=lambda s: (-9 if scores[s] is None else scores[s], found[s]["score"]["cosine"] or -9))
    shown = "-" if scores[top] is None else f"{likelihood.text(scores[top])}, cosine {max(found[top]['score']['cosine'], 0):.1%}"
    problems = []
    if len(found) != speakers:
        problems.append(f"{len(found)} speakers, expected {speakers}")
    if answer not in answers:
        problems.append(f"answer is {answer}, expected {' or '.join(answers)}")
    if closest and top != closest:
        problems.append(f"closest is {top}, expected {closest}")
    used = [w for w in found[top]["words"] if w["use"]]
    high = sum(w["priority"] == "High" for w in used)
    marked = sum(bool(w["check"]) for w in used)
    if marked > 3:
        problems.append(f"{marked} clue words are marked *, expected 3 at most")
    if case == "18" and (len(used) != 12 or high < 7):        # the other High words of this case are not heard clearly enough
        problems.append(f"{len(used)} clue words, {high} of them High, expected 12 and at least 7")
    return problems, f"{len(found)} speaker{'s' * (len(found) > 1)}, {answer} {shown} ({top}), {len(used)} clue words, {high} High"


def main():
    asked = sys.argv[1:]
    cases = list(CASES) if "--all" in asked else asked or FIRST
    unknown = [c for c in cases if c not in CASES]
    if unknown:
        sys.exit(f"Unknown case: {' '.join(unknown)}. Use 01 to 18, or --all.")
    audio = find_audio()
    print(f"Test recordings: {audio}")
    lines = []
    for n, case in enumerate(cases, 1):
        name, question, specimen, *_ = CASES[case]
        print(f"[{n} of {len(cases)}] Case {case}: {name} ...", flush=True)
        folder = OUT / case
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        began = time.time()
        run = subprocess.run([sys.executable, str(HERE / "make_reports.py"), "--question", str(audio / question.format(case)),
                              "--specimen", str(audio / specimen.format(case)), "--speaker", "Test", "--out", str(folder)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        printed = run.stdout.decode("utf-8", "replace")
        (folder / "log.txt").write_text(printed, encoding="utf-8")
        problems, result = judge(case, folder, printed)
        line = f"{'FAIL' if problems else 'PASS'}  {case}  {name}: {result}  [{time.time() - began:.0f} s]"
        line += "".join(f"\n      - {p}" for p in problems)
        print("  " + line, flush=True)
        lines.append(line)
    passed = sum(x.startswith("PASS") for x in lines)
    summary = "\n".join(lines) + f"\n\n{passed} of {len(lines)} passed\n"
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + "=" * 70 + "\n" + summary + f"Saved in {OUT}")


if __name__ == "__main__":
    main()
