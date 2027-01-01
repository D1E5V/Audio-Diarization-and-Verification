#!/usr/bin/env python3
"""Create the three RFSL Nanded reports from a question and a specimen recording.

    python make_reports.py --question q.wav --specimen s.wav --speaker "Name" --out case1

The software finds by itself how many people speak in the question recording. With one
speaker the reports go straight into the output folder. With more, each speaker gets a
folder (case1/SPEAKER_00, case1/SPEAKER_01 ...) with their own three reports.

Check the words and times in clue_words.csv, correct them if needed, then add
--words case1 to the same command to rebuild the reports from the corrected list.
A * marks a word the software is not certain of: listen, then clear its "check" cell.
"""
import argparse
import csv
import datetime
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from rfsl_reports import asr, audio, diarize, docx_reports, errors, figure, formants, language, likelihood, voice
from rfsl_reports.roman import romanise

HERE = Path(__file__).resolve().parent
DURATION, HISTORY, LPC = "Final clueword duration sheet.docx", "FORMANT HISTORY PATTERN.docx", "LPC RESULTS_.docx"
TALLY = "WORD TALLY.docx"
LONG = 120                 # seconds; in longer recordings only the parts with speech are written down
COLUMNS = ["use", "priority", "word", "question_start", "question_end", "specimen_start", "specimen_end",
           "question_confidence", "specimen_confidence", "check", "original_script"]


def safe(name):
    return re.sub(r"[^\w.-]+", "_", name).strip("_")


def write_words(path, pairs):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for p in pairs:
            q, s = p["question"], p["specimen"]
            w.writerow(["yes" if p["use"] else "no", p["priority"], p["word"], *(f"{v:.3f}" for v in (q["start"], q["end"], s["start"], s["end"])),
                        *(f"{x['confidence']:.0%}" if x.get("confidence") is not None else "" for x in (q, s)), p.get("check", ""), p.get("script", "")])


def write_tally(path, pairs):
    """Every shared word with how often, and every time, it was said. High priority first."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["priority", "word", "times_in_question", "times_in_specimen", "check", "when_in_question", "when_in_specimen", "original_script"])
        for p in pairs:
            q, s = p["said"]["question"], p["said"]["specimen"]
            when = lambda said: " ".join(docx_reports.clock(x["start"]) + ("*" if x["check"] else "") for x in said)
            w.writerow([p["priority"], p["word"], len(q), len(s), p.get("check", ""), when(q), when(s), p.get("script", "")])


def count_again(pairs, path):
    """After the examiner has checked clue_words.csv, the words are counted again in heard_words.csv."""
    heard = {"question": {}, "specimen": {}}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                text = r["original_script"] or r["word"]
                word = {"text": text, "start": float(r["start"]), "end": float(r["end"]), "confidence": as_fraction(r["confidence"])}
                heard[r["recording"]].setdefault(asr.spoken(text), []).append({**word, "check": r["check"]})
    for p in pairs:
        p["said"] = {side: asr.every_time(p["script"] or p["word"], words, p[side]) for side, words in heard.items()}


def write_heard(path, tracks):
    """Everything the software heard, so that a missed word can be found and added by hand."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["recording", "word", "start", "end", "confidence", "check", "original_script"])
        for side, words in tracks.items():
            for x in words:
                w.writerow([side, romanise(x["text"]), f"{x['start']:.3f}", f"{x['end']:.3f}", f"{x['confidence']:.0%}",
                            asr.doubt(x), x["text"]])


def write_transcript(path, lines, specimen, name, left_out=()):
    """Who said what and when, in English letters. A * follows each word that needs a check."""
    say = lambda words: " ".join(romanise(w["text"]) + ("*" if asr.doubt(w) else "") for w in words)
    with open(path, "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write("Written by software. Listen to the recording before relying on it.\n* = the software is not certain of this word.\n\n")
        f.write(f"QUESTION RECORDING: {name['question']}\n")
        for start, end, who, words in sorted(lines, key=lambda x: x[0]):
            f.write(f"[{docx_reports.clock(start)} - {docx_reports.clock(end)}] {who}: {say(words)}\n")
        if left_out:
            f.write("\nNOT WRITTEN DOWN. Listen to these places in the question recording:\n")
            for start, end, why in sorted(left_out):
                f.write(f"[{docx_reports.clock(start)} - {docx_reports.clock(end)}] {why}\n")
        f.write(f"\nSPECIMEN RECORDING: {name['specimen']}\n{say(specimen)}\n")


def by_turn(words, turns, spoken=None):
    """Split one speaker's words into their turns, with times in the original recording.

    With `spoken` the words already have the times of the original recording.
    """
    if spoken is not None:
        lines = []
        for w in words:
            if lines and w["start"] - lines[-1][-1]["end"] < 1.5:
                lines[-1].append(w)
            else:
                lines.append([w])
        return [(g[0]["start"], g[-1]["end"], g) for g in lines]
    groups = {}
    for w in words:
        at = diarize.in_recording((w["start"] + w["end"]) / 2, turns)
        n = next((i for i, (s, e) in enumerate(turns) if s - 0.01 <= at <= e + 0.01), len(turns) - 1)
        groups.setdefault(n, []).append(w)
    clip = lambda t, n: min(max(diarize.in_recording(t, turns), turns[n][0]), turns[n][1])
    return [(clip(g[0]["start"], n), clip(g[-1]["end"], n), g) for n, g in groups.items()]


def as_fraction(text):
    """0.45, 45 and 45% all mean 0.45."""
    text = str(text).strip()
    value = float(text.rstrip("% "))
    return value / 100 if text.endswith("%") or value > 1 else value


def read_words(path, limits):
    pairs = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            if not (r.get("word") or "").strip():
                continue
            script = (r.get("original_script") or "").strip()
            if romanise(script) != r["word"].strip():            # the word was corrected by hand
                script = ""
            level = (r.get("priority") or "").strip().capitalize() or asr.priority(script or r["word"])
            if level not in asr.PRIORITIES:
                raise errors.Problem("E10", f"{path} line {n}: priority must be High, Medium or Low")
            pair = {"word": romanise(r["word"].strip()), "script": script, "priority": level, "check": (r.get("check") or "").strip(),
                    "use": (r.get("use") or "yes").strip().lower() not in ("no", "n", "0", "false")}
            for side in ("question", "specimen"):
                try:
                    a, b = float(r[f"{side}_start"]), float(r[f"{side}_end"])
                except (TypeError, ValueError, KeyError):
                    raise errors.Problem("E10", f"{path} line {n}: the {side} start and end must be numbers in seconds")
                if not 0 <= a < b <= limits[side] + 0.001:
                    raise errors.Problem("E10", f"{path} line {n}: {side} times {a}-{b} are not inside the track (0-{limits[side]:.3f} s)")
                conf = r.get(f"{side}_confidence")
                pair[side] = {"start": round(a, 3), "end": round(b, 3), "confidence": as_fraction(conf) if conf else None}
            pairs.append(pair)
    return asr.by_priority(pairs)


def separate(path, y, sr, sha256, finder, previous):
    """Who speaks when. A rebuild reuses the first run's result, so checked word times stay valid."""
    if previous and previous.get("separation") and previous["files"]["question"]["sha256"] == sha256:
        return {s: [tuple(t) for t in turns] for s, turns in previous["separation"].items()}, previous.get("left_out", [])
    found = finder.analyse(audio.resample(y, sr, 16000))
    if not found["speakers"]:
        maybe = ", ".join(f"{docx_reports.clock(a)}-{docx_reports.clock(b)}" for a, b in found["unclear"][:20])
        raise errors.Problem("E05", f"No speech was found in {path}" + (f". Listen to these places: {maybe}" if maybe else ""))
    times = lambda t: [(round(a, 3), round(b, 3)) for a, b in t]
    left_out = [(a, b, "two people speak at once") for a, b in times(found["overlap"]) if b - a >= 0.5]
    left_out += [(a, b, "unclear, please listen") for a, b in times(found["unclear"]) if b - a >= 0.5]
    return {s: times(t) for s, t in found["speakers"].items()}, left_out


def progress(what):
    """Prints how far the slow part is, every tenth."""
    shown = [0]

    def show(share):
        if share < 1 and int(share * 10) > shown[0]:
            shown[0] = int(share * 10)
            print(f"  {what}: {shown[0] * 10}%", flush=True)
    return show


def tag_of(unit, several):
    return unit if several else "the speaker"


class Stopwatch:
    """How long each step takes. A step that comes back, such as the words of a second speaker, is added up."""

    def __init__(self):
        self.last, self.laps = time.monotonic(), {}

    def lap(self, step):
        now = time.monotonic()
        self.laps[step] = self.laps.get(step, 0) + now - self.last
        self.last = now

    def table(self, lengths):
        clock = lambda s: f"{int(s) // 60:4d} min {int(s) % 60:02d} s"
        rows = [(f"Length of the {side} recording", s) for side, s in lengths.items()] + list(self.laps.items())
        rows.append(("TOTAL TIME TAKEN", sum(self.laps.values())))
        return "\n".join(["TIME", *(f"  {name:40s}{clock(s)}" for name, s in rows)])


def main():
    errors.guard(work, diarize.VERSION)


def work():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--question", required=True, help="crime recording (any format FFmpeg can read)")
    ap.add_argument("--specimen", required=True, help="control recording of the known speaker")
    ap.add_argument("--out", required=True, help="folder for the reports")
    ap.add_argument("--question-speaker", help="write reports only for this speaker, e.g. SPEAKER_01")
    ap.add_argument("--words", help="rebuild from checked clue words: the earlier output folder, or one CSV file")
    ap.add_argument("--max-words", type=int, default=12)
    ap.add_argument("--match", type=float, default=likelihood.MATCH, help="likelihood ratio from which it is a match")
    ap.add_argument("--no-match", type=float, default=likelihood.NO_MATCH,
                    help="likelihood ratio below which it is no match; in between the result is Not certain")
    ap.add_argument("--formant-limit", type=float, nargs="+", metavar="PERCENT",
                    help="largest difference for a tick, in percent: one number for all formants, or four for F1 F2 F3 F4")
    ap.add_argument("--average", action="store_true", help="also show a plain average of LPC match and cosine similarity")
    ap.add_argument("--asr-model", default=str(HERE / "models" / "asr-1b"), help="speech recognition model folder")
    ap.add_argument("--word-counts", default=str(HERE / "models" / "language"), help="folder with the Hindi and Marathi word counts")
    ap.add_argument("--english-model", default=str(HERE / "models" / "english"), help="Whisper turbo folder, for English speech")
    ap.add_argument("--speaker-model", default=str(HERE / "models" / "segmentation.onnx"), help="pyannote segmentation model")
    ap.add_argument("--speech-model", default=str(HERE / "models" / "speech.onnx"), help="Silero speech detector")
    ap.add_argument("--more-voice-models", nargs="*", default=[str(HERE / "models" / f"voice{i}.onnx") for i in (2, 3, 4)],
                    help="voice models that help to separate the speakers")
    ap.add_argument("--other-voices", default=str(HERE / "models" / "voices.npz"), help="settings for the likelihood ratio")
    ap.add_argument("--voice-model", default=str(HERE / "models" / "ecapa.onnx"), help="ECAPA voice model")
    for name in ("ml-case", "cr-no", "police-station", "speaker"):
        ap.add_argument(f"--{name}", default="")
    ap.add_argument("--question-exhibit", default="Ex-1")
    ap.add_argument("--specimen-exhibit", default="Ex-3")
    a = ap.parse_args()
    if a.no_match > a.match:
        ap.error("--no-match cannot be higher than --match")
    limits = (a.match, a.no_match)
    if a.formant_limit:
        if len(a.formant_limit) not in (1, 4) or not all(0 < x < 100 for x in a.formant_limit):
            ap.error("--formant-limit needs one number, or four for F1 F2 F3 F4, in percent")
        formants.SETTINGS["match_tolerance"] = [x / 100 for x in a.formant_limit * (4 // len(a.formant_limit))]

    for needed in (a.voice_model, a.speaker_model, a.speech_model, a.other_voices, *a.more_voice_models):
        if not Path(needed).exists():
            raise errors.Problem("E06", f"A model file is missing: {needed}")
    if a.words and not Path(a.words).exists():
        raise errors.Problem("E01", f"Not found: {a.words}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    previous = None
    if a.words and (Path(a.words) / "analysis_record.json").exists():
        previous = json.loads((Path(a.words) / "analysis_record.json").read_text(encoding="utf-8"))

    sources = {"question": Path(a.question), "specimen": Path(a.specimen)}
    log = {"created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "files": {}, "speakers": {}}
    tracks = {}
    for side, path in sources.items():
        errors.at(f"Opening the {side} recording")
        log["files"][side] = {**audio.probe(path), "name": path.name, **audio.file_hashes(path)}
        tracks[side] = audio.load(path)
        if len(tracks[side][0]) < tracks[side][1] * 0.5:
            raise errors.Problem("E04", f"The {side} recording has less than half a second of audio.")

    y, sr = tracks["question"]
    ys, srs = tracks["specimen"]
    errors.at("Loading the models")
    model = voice.VoiceModel(a.voice_model, a.more_voice_models)
    compare = likelihood.Likelihood(a.other_voices)
    finder = diarize.Diarizer(a.speaker_model, a.speech_model, model.together, model.quick)
    clock = Stopwatch()
    print("Finding the speakers ...", flush=True)
    errors.at("Finding the speakers in the question recording")
    turns, left_out = separate(sources["question"], y, sr, log["files"]["question"]["sha256"], finder, previous)
    log["separation"], log["left_out"] = turns, left_out
    several = len(turns) > 1
    print(f"  {len(turns)} speaker{'s' if several else ''} found in the question recording: "
          + ", ".join(f"{s} {sum(e - b for b, e in t):.0f} s" for s, t in turns.items()))
    if a.question_speaker and a.question_speaker not in turns:
        raise errors.Problem("E10", f"{a.question_speaker} was not found. Speakers in this recording: {', '.join(turns)}")
    if several and a.words and not Path(a.words).is_dir():
        raise errors.Problem("E10", "This recording has several speakers, so give --words the earlier output folder, not one CSV file.")
    errors.at("Finding the speech in the specimen recording")
    # One speaker: the recording is used as it is, so times are those of the original file.
    units = {s: (diarize.extract(y, sr, t) if several else y, diarize.extract(y, sr, t, gap=0)) for s, t in turns.items()}
    if not previous or previous["files"]["specimen"]["sha256"] != log["files"]["specimen"]["sha256"] or "specimen_speech" not in previous:
        in_specimen = finder.turns(audio.resample(ys, srs, 16000))
        if not in_specimen:
            raise errors.Problem("E05", f"No speech was found in {sources['specimen']}")
        length = lambda t: sum(e - b for b, e in t)
        known = max(in_specimen.values(), key=length)           # the specimen has one person: anything else is background
    else:
        in_specimen, known = previous["specimen_speakers"], [tuple(t) for t in previous["specimen_speech"]]
    count = in_specimen if isinstance(in_specimen, int) else len(in_specimen)
    log["specimen_speakers"], log["specimen_speech"] = count, [(round(b, 3), round(e, 3)) for b, e in known]
    if count > 1:
        print(f"  NOTE: the specimen recording seems to have {count} speakers. Only the one who speaks most is used. "
              "It must have only the known speaker, so listen to it.")

    clock.lap("Finding the speakers")
    errors.at("Preparing the voices")
    embed = lambda x, rate: model.prints(audio.resample(x, rate, 16000)) if len(x) >= voice.MIN_SECONDS * rate else None
    specimen_voice = embed(diarize.extract(ys, srs, known, gap=0), srs)
    band_q, band_s = (min(audio.band_limit(x, rate), log["files"][side]["sample_rate"] / 2)     # nothing above the original's own limit
                      for x, rate, side in ((y, sr, "question"), (ys, srs, "specimen")))
    log["files"]["question"]["usable_band_hz"], log["files"]["specimen"]["usable_band_hz"] = round(band_q), round(band_s)
    s22 = audio.resample(ys, srs, audio.SR_WORDS)
    s11 = audio.resample(s22, audio.SR_WORDS, audio.SR_LPC)
    recogniser = heard_specimen = words_known = english = None
    lines = []
    specimen_track = f"{a.specimen_exhibit}_Specimen_{safe(sources['specimen'].stem)}.wav"

    scores, ready = [], []
    for unit, (joined, speech) in units.items():
        folder = out / unit if several else out
        working = folder / "working"
        working.mkdir(parents=True, exist_ok=True)
        errors.at(f"Saving the audio of {tag_of(unit, several)}")
        q22 = audio.resample(joined, sr, audio.SR_WORDS)
        tag = unit if several else safe(a.speaker) or "Speaker"
        track = f"{a.question_exhibit}_seg_{safe(sources['question'].stem)}_ques_{tag}.wav"
        audio.save_pcm16(working / track, q22, audio.SR_WORDS)
        audio.save_pcm16(working / specimen_track, s22, audio.SR_WORDS)

        errors.at("Reading the checked word list" if a.words else f"Writing down the words of {tag_of(unit, several)}")
        checked = Path(a.words) if a.words else None
        if checked and checked.is_dir():
            checked = checked / unit / "clue_words.csv" if several else checked / "clue_words.csv"
            if not checked.exists():
                raise errors.Problem("E01", f"Not found: {checked}")
        record = {"track": {"name": track, **audio.file_hashes(working / track)}, "specimen_track": specimen_track}
        if checked:
            found = read_words(checked, {"question": len(q22) / audio.SR_WORDS, "specimen": len(s22) / audio.SR_WORDS})
            count_again(found, checked.with_name("heard_words.csv"))
            record["clue_words"] = f"checked file: {checked}"
        else:
            if recogniser is None:
                if not Path(a.asr_model, "tokens.txt").exists():
                    raise errors.Problem("E06", f"The speech recognition model is missing: {a.asr_model} (see README)")
                recogniser, words_known = asr.Recogniser(a.asr_model), language.load(a.word_counts)
                english = asr.english_recogniser(a.english_model)
                print("Writing down the words. This is the slow part ...", flush=True)
                clock.lap("Reports, pictures and voice comparison")
                heard_specimen = log["specimen_transcript"] = recogniser.words(
                    s22, words_known, english, known if len(ys) > LONG * srs else None, progress("specimen recording"))
                clock.lap("Words of the specimen recording")
            clock.lap("Reports, pictures and voice comparison")
            only = turns[unit] if not several and len(y) > LONG * sr else None
            heard = recogniser.words(q22, words_known, english, only, progress(tag)) if len(q22) >= audio.SR_WORDS * 0.5 else []
            clock.lap("Words of the question recording")
            lines += [(s, e, unit, g) for s, e, g in by_turn(heard, turns[unit] if several else [(0, len(y) / sr)], only)]
            found = asr.common_words(heard, heard_specimen, a.max_words, recogniser=recogniser)
            record.update(clue_words="automatic, not yet checked by an examiner", transcript=heard)
            write_words(folder / "clue_words.csv", found)
            write_heard(folder / "heard_words.csv", {"question": heard, "specimen": heard_specimen})

        if several:                                            # the tally gives times in the original recording
            for p in found:
                for x in p["said"]["question"]:
                    x["start"], x["end"] = (round(diarize.in_recording(x[k], turns[unit]), 3) for k in ("start", "end"))
        write_tally(folder / "word_tally.csv", found)
        record["tally"] = asr.tally(found)
        errors.at(f"Measuring the words and comparing the voice of {tag_of(unit, several)}")
        used = [p for p in found if p["use"]]
        q11 = audio.resample(q22, audio.SR_WORDS, audio.SR_LPC)
        wanted = not a.question_speaker or unit == a.question_speaker
        for i, p in enumerate(used, 1):
            cut = [x[round(p[side]["start"] * audio.SR_LPC):round(p[side]["end"] * audio.SR_LPC)]
                   for x, side in ((q11, "question"), (s11, "specimen"))]
            p["lpc"] = formants.compare_word(*cut, band_q, band_s)
            if wanted:
                p["figure"] = str(working / f"word_{i:02d}.png")
                figure.draw(p["figure"], *cut, p["lpc"], band_q, band_s)
        unit_voice = embed(speech, sr)
        pairs = [(h, q, c) for p in used for h, q, c in zip(p["lpc"]["history"], p["lpc"]["question"], p["lpc"]["control"])]
        score = {"speaker": unit, "seconds": len(speech) / sr, "words": len(used),
                 "matched": sum(h["tick"] for h, _, _ in pairs),
                 "measured": sum(q["stable"] and c["stable"] for _, q, c in pairs),
                 "cosine": None if unit_voice is None or specimen_voice is None else voice.cosine(unit_voice[0], specimen_voice[0])}
        score["ratio"] = None if score["cosine"] is None else compare.ratio(unit_voice, specimen_voice, score["seconds"])
        scores.append(score)
        record.update(score=score, words=[{k: v for k, v in p.items() if k != "figure"} for p in found])
        log["speakers"][unit] = record
        if wanted:
            ready.append((unit, folder, found, used, record))

    errors.at("Saving the reports")
    if recogniser is not None:
        log["other_script"] = recogniser.other_script
        write_transcript(out / "transcript.txt", lines, heard_specimen, {k: v.name for k, v in sources.items()}, left_out)
    log["verdict"] = docx_reports.verdict_text(scores, limits)
    log["settings"] = {"same_voice": diarize.SAME_VOICE, **formants.SETTINGS, "match_from": a.match, "no_match_below": a.no_match}
    audio.write_hashes(out / "hashes.txt", [
        ("RECORDINGS AS RECEIVED", [("Question recording", sources["question"]), ("Specimen recording", sources["specimen"])]),
        ("JOINED AUDIO OF EACH SPEAKER", [(unit, (out / unit if several else out) / "working" / r["track"]["name"])
                                          for unit, r in log["speakers"].items()])])
    made = 0
    score_seconds = {s["speaker"]: s["seconds"] for s in scores}
    for unit, folder, found, used, record in ready:
        if not used:
            print(f"{unit}: no word was recognised in both recordings, so no reports were made. "
                  f"Words can be added by hand in {folder / 'clue_words.csv'}.")
            for name in (DURATION, TALLY, HISTORY, LPC):              # do not leave an older run's report behind
                (folder / name).unlink(missing_ok=True)
            continue
        name = unit if several else a.speaker
        case = {"ml_case": a.ml_case, "cr_no": a.cr_no, "police_station": a.police_station, "speaker": a.speaker,
                "question_file": sources["question"].name + (f" ({unit})" if several else ""),
                "specimen_file": sources["specimen"].name, "question_speaker": unit,
                "question_exhibit": a.question_exhibit, "specimen_exhibit": a.specimen_exhibit,
                "question_label": f"{a.question_exhibit}_seg_{sources['question'].stem}_ques ({name})",
                "specimen_label": f"{a.specimen_exhibit}_Specimen ({sources['specimen'].stem})"}
        original = lambda side, ex: {**log["files"][side], "name": f"{ex} original: {log['files'][side]['name']}"}
        hashes = [original("question", a.question_exhibit), original("specimen", a.specimen_exhibit),
                  {**record["track"], "name": ("Separated voice: " if several else "Working copy: ") + record["track"]["name"]}]
        docx_reports.duration_sheet(folder / DURATION, case, found, hashes)
        docx_reports.word_tally(folder / TALLY, case, found, record["tally"],
                                [score_seconds[unit], sum(e - b for b, e in known)], hashes)
        docx_reports.formant_history(folder / HISTORY, case, used, hashes)
        docx_reports.lpc_results(folder / LPC, case, used, hashes, scores, limits, a.average)
        record["reports"] = {n: audio.file_hashes(folder / n) for n in (DURATION, TALLY, HISTORY, LPC)}
        made += 1
        unsure = sum(bool(p["check"]) for p in used)
        counts = record["tally"]
        print(f"{unit}: {sum(c['words'] for c in counts.values())} different words are in both recordings: "
              + ", ".join(f"{c['words']} {level}" for level, c in counts.items()))
        print(f"{unit}: {len(used)} clue words. Reports are in {folder}"
              + (f"\n  {unsure} marked * are not certain. Listen to them first." if unsure else ""))
    clock.lap("Reports, pictures and voice comparison")
    log["seconds_taken"] = {k: round(v, 1) for k, v in clock.laps.items()}
    (out / "analysis_record.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    for s in scores:
        print(f"  {s['speaker']}: likelihood ratio {likelihood.text(s['ratio'])} ({likelihood.result(s['ratio'], limits)}), "
              f"voice similarity {docx_reports.percent(s['cosine'])}, LPC match {docx_reports.percent(docx_reports.lpc_share(s))}")
    print("\n" + log["verdict"] + "\nThis is a measurement, not proof of identity.\n")
    if not made:
        sys.exit(1)
    print(clock.table({side: len(x) / rate for side, (x, rate) in tracks.items()}) + "\n")
    print("Listen to the words in clue_words.csv before using the reports.")
    if not a.words:
        print("transcript.txt has everything that was said, and heard_words.csv the time of every word.")


if __name__ == "__main__":
    main()
