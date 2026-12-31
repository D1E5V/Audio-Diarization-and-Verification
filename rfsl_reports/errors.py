"""Turns every error into: which step failed, what is wrong, and what to do. The technical details go to a log file.

In a program:

    try:
        errors.at("Opening the recording")
        ...
    except Exception as error:
        problem = errors.explain(error)
        show(problem.text())                      # or problem.code, problem.step, problem.what, problem.todo
        errors.save(problem, folder / "errors.log")
"""
import datetime
import errno
import platform
import subprocess
import sys
import traceback
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "errors.log"
KINDS = {                                   # code: (what it is about, what to do)
    "E01": ("File not found", "Check the folder and the name of the file. Put the path between quotation marks if it has spaces."),
    "E02": ("Not a recording that can be opened", "Play the file in a media player. If it does not play there, copy it again from the "
            "original. If it plays, save a copy as WAV and use that."),
    "E03": ("Sampling rate not accepted", "Recordings from 8,000 to 96,000 Hz can be used. Ask for the original recording, or convert a copy."),
    "E04": ("Recording too short", "Use a recording with at least half a second of sound, and at least 2 seconds of speech to compare voices."),
    "E05": ("No speech found", "Listen to the recording. If a person speaks in it, the voice is too faint or the noise too loud for the software."),
    "E06": ("A part of the program is missing or damaged", "Install the program again, with all the files in the models folder and FFmpeg."),
    "E07": ("Not enough memory", "Close other programs and try again. An hour of audio needs a computer with 16 GB of memory."),
    "E08": ("The disk is full", "Free some space on this disk, or save the results on another one."),
    "E09": ("A file or folder cannot be read or saved", "Close the file if it is open in Word, Excel or a player, and check that you may write in this folder."),
    "E10": ("Something in the settings or the word list is not right", "Correct it as the message says, and start again."),
    "E99": ("Unexpected error", "Try once more. If it comes back, send the file errors.log to the developers."),
}
_step = "Starting"


class Problem(ValueError):
    """An error that has been understood."""

    def __init__(self, code, what, step=None):
        super().__init__(what)
        self.code, self.what, self.step = code, what, step or _step
        self.kind, self.todo = KINDS[code]

    def text(self):
        return (f"ERROR {self.code}: {self.kind}\n  Step:          {self.step}\n  What is wrong: {self.what}\n"
                f"  What to do:    {self.todo}")


def at(step):
    """Says which step begins now, so that an error can name it."""
    global _step
    _step = step


def explain(error):
    """The Problem behind any exception."""
    if isinstance(error, Problem):
        return error
    said, name = str(error).strip(), getattr(error, "filename", None)
    low, about = said.lower(), f": {name}" if name else ""
    number, on_windows = getattr(error, "errno", None), getattr(error, "winerror", None)
    if isinstance(error, MemoryError) or any(x in low for x in ("bad_alloc", "bad allocation", "allocate memory", "unable to allocate")):
        found = "E07", "The computer ran out of memory."
    elif number == errno.ENOSPC or on_windows == 112 or "no space left" in low:
        found = "E08", f"There is no space left to save the results{about}"
    elif isinstance(error, subprocess.CalledProcessError):
        why = (error.stderr.decode("utf-8", "replace") if isinstance(error.stderr, bytes) else error.stderr or "").strip()
        if "no space left" in why.lower():
            found = "E08", "There is no space left on the disk for the working copy."
        else:
            found = "E02", "FFmpeg could not open the file" + (f": {why.splitlines()[-1][:200]}" if why else ".")
    elif isinstance(error, FileNotFoundError):
        missing = Path(str(name)).stem.lower() if name else ""
        if missing in ("ffmpeg", "ffprobe") or on_windows == 2 and not name:      # Windows does not name a program that is missing
            found = "E06", "FFmpeg was not found on this computer."
        else:
            found = "E01", f"Not found{about}"
    elif isinstance(error, (PermissionError, IsADirectoryError, NotADirectoryError)):
        found = "E09", f"Windows does not allow reading or saving{about}" if on_windows else f"Reading or saving is not allowed{about}"
    elif type(error).__module__.startswith("onnxruntime") or any(x in low for x in ("onnxruntime", "load model", "protobuf")) or isinstance(error, ImportError):
        found = "E06", f"A model or package could not be used: {(said.splitlines() or ['no details'])[0][:200]}"
    else:
        found = "E99", f"{type(error).__name__}: {(said.splitlines() or ['no details'])[0][:200]}"
    problem = Problem(*found)
    problem.__cause__ = error
    return problem


def save(problem, path=LOG, version=""):
    """Adds the error with all technical details to a log file. An old log is kept. Returns the path, or None if it cannot be saved."""
    lines = ["=" * 80, f"{datetime.datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}   version {version or 'not given'}   "
             f"Python {platform.python_version()}, {platform.platform()}", "Command: " + " ".join(sys.argv), problem.text(), "",
             "".join(traceback.format_exception(problem)).rstrip()]
    cause = problem.__cause__
    if isinstance(cause, subprocess.CalledProcessError) and cause.stderr:
        lines.append("FFmpeg said: " + (cause.stderr.decode("utf-8", "replace") if isinstance(cause.stderr, bytes) else cause.stderr).strip())
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n\n")
        return Path(path)
    except OSError:
        return None


def guard(work, version=""):
    """Runs a program. An error is shown in plain words, saved in errors.log, and ends the program with exit code 1."""
    at("Starting")
    try:
        work()
    except KeyboardInterrupt:
        sys.exit("\nStopped by the user.")
    except Exception as error:
        problem = explain(error)
        log = save(problem, version=version)
        sys.exit("\n" + problem.text() + (f"\n  Details:       {log}" if log else ""))
