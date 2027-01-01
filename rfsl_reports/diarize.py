"""Finds how many people speak and who speaks when, with nothing to set by hand. Made for long, noisy recordings.

1. pyannote's segmentation model marks speech, speaker changes and overlapping speech.
2. Silero's speech detector removes noises (engines, dogs, doors) that were taken for speech.
3. A crowd or a far television sounds even, a person near the microphone rises and falls. Small decision trees
   and the voice prints (both in near_voice.json) tell the two apart, and background speech is left out.
4. Four voice models (the project's ECAPA and three more) group the pieces by voice.
5. A group is divided again if the segmentation model keeps hearing two people in it.
6. second_pass.py goes through the speech again in small steps, and gives every sentence to the speaker whose voice fits best.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import percentile_filter, uniform_filter1d
from scipy.signal import butter, sosfilt, welch
from scipy.spatial.distance import squareform

from . import second_pass

VERSION = "5.9"
SR = 16000
WINDOW, STEP = 10.0, 5.0        # seconds; only the middle of each window is used
TIGHT = 0.38                    # pieces are first grouped while they are, on average, at least this similar
SAME_VOICE = 0.65               # then groups are joined while they are at least this similar, where 1 is as alike as pieces of one voice
NARROW = -38.0                  # dB above 4 kHz against below; 8 kHz sound is under -45, other sound over -30
PHONE_ALIKE = 0.22              # in 8 kHz sound (phone, some CCTV) different people sound this much more alike
SAME_BRIEF = 0.65               # the same for two groups under 25 s: with little speech, likeness is less certain
SMALL_GROUP = (25.0, 0.08, 0.55)    # a group under 25 s and under 8% of the speech is joined from 0.55
TOLD_APART = 0.15               # the limit rises by up to this much when the segmentation model heard two voices within a window
FEW_WINDOWS = 3                 # that takes more than a window or two
PART_WINDOWS = 9                # a group is only divided if two voices were heard in at least this many windows
PART_AGREE = 0.7                # and if this share of the pairs of pieces agrees
LIKE_ANOTHER = 0.30             # somebody heard for under 2 s who is this similar to another person is not a new person
NEAR_VOICE = 0.15               # a leftover piece goes to the nearest voice if it is at least this similar
PIECE = 2.5                     # seconds; longest piece that is judged on its own
SPEECH = 0.35                   # a stretch must reach this speech probability somewhere
FAINT_NOISE = (1e-3, 3e-3)      # added for the speech detector, which misses speech in sound that is too clean (MP3, phone)
LEVEL = (-33.0, -13.0)          # dB; loud speech is brought into this range first
CROWD = 0.45                    # the quiet moments of the minute are this speech-like: people talk in the background
SURELY_NOT = -5.0               # a stretch that the trees put below this is background, without asking the voice models
DROP = -2.0                     # a piece below this is background
VOICE_LIKE = (0.15, 0.50)       # average and highest speech probability a group under 20 s needs; coughs and insects have less
PERSON = 1.0                    # a voice must be this clear, on average, to be a person
SCRAP = 3.0                     # seconds; under this the speech probability must also be high somewhere
CLASSES = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
FPS = 100
NEAR = json.loads((Path(__file__).parent / "near_voice.json").read_text(encoding="utf-8"))
NEAR["voice"] = np.array(NEAR["voice"])


def _session(path, threads=0):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Diarizer:

    def __init__(self, segmentation, speech, embed, embed_step=None):
        """`embed` turns 16 kHz sound into a voice print (voice.VoiceModel.together). `embed_step` is a faster one for the
        many small steps of the second pass (voice.VoiceModel.quick)."""
        self.session, self.speech = _session(segmentation), _session(speech, 1)
        self.input = self.session.get_inputs()[0].name
        self.embed, self.embed_step = embed, embed_step or embed

    def classes(self, y16):
        """Which of the (up to three) voices of a 10 s window speak in each 10 ms, and how certain that is.

        Also returns the same for each whole window, because neighbouring windows overlap.
        """
        size, step = int(WINDOW * SR), int(STEP * SR)
        side, per = (size - step) // 2, int(STEP * FPS)
        n = -(-len(y16) // step)
        kind, certain = np.zeros(n * per, np.int8), np.zeros(n * per, np.float32)
        windows = np.zeros((n, int(WINDOW * FPS)), np.int8)
        padded = np.pad(y16, (side, size)).astype(np.float32)
        middle = (side / SR + (np.arange(per) + 0.5) / FPS) / WINDOW
        whole = (np.arange(windows.shape[1]) + 0.5) / windows.shape[1]
        for i in range(n):
            score = self.session.run(None, {self.input: padded[i * step:i * step + size][None, None]})[0][0]
            windows[i] = score.argmax(1)[(whole * len(score)).astype(int)]
            score = np.exp(score - score.max(1, keepdims=True))
            at = (middle * len(score)).astype(int)
            kind[i * per:(i + 1) * per] = score.argmax(1)[at]
            certain[i * per:(i + 1) * per] = (1 / score.sum(1))[at]
        frames = len(y16) * FPS // SR
        return kind[:frames], certain[:frames], windows

    def speech_probability(self, y16, frames):
        state = {"h": np.zeros((2, 1, 64), np.float32), "c": np.zeros((2, 1, 64), np.float32)}
        found = np.zeros(max(len(y16) // 512, 1), np.float32)
        y16 = y16.astype(np.float32)
        for i in range(len(y16) // 512):
            p, state["h"], state["c"] = self.speech.run(None, {"x": y16[i * 512:(i + 1) * 512][None], **state})
            found[i] = p[0, 0]
        at = np.arange(frames, dtype=np.int64) * SR // FPS // 512       # on Windows plain whole numbers overflow after 22 minutes
        return found[np.minimum(at, len(found) - 1)]

    def measure(self, y16):
        """Everything that is needed for each 10 ms of the recording."""
        kind, certain, windows = self.classes(y16)
        db = loudness(y16, len(kind))
        heard = (kind > 0) & (certain > 0.9)
        loud = np.percentile(db[heard], 98) if heard.any() else LEVEL[0]
        gain = 10 ** ((np.clip(loud, *LEVEL) - loud) / 20)
        noise = np.random.default_rng(0).standard_normal(len(y16)).astype(np.float32)
        with ThreadPoolExecutor(2) as pool:
            speech, noisy = pool.map(lambda k: self.speech_probability(np.clip(y16 * gain, -1, 1) + k * noise, len(kind)), FAINT_NOISE)
        rise = above_background(db)
        quiet = (rise < 4).astype(float)
        share = np.maximum(uniform_filter1d(quiet, 6001), 0.02)
        crowd, voices = (uniform_filter1d(quiet * x, 6001) / share for x in (speech.astype(float), (kind > 0).astype(float)))
        return {"kind": kind, "certain": certain, "windows": windows, "db": db, "rise": rise, "speech": speech, "noisy": noisy,
                "crowd": crowd, "voices": voices, "background": (crowd + voices) / 2}

    def regions(self, sound):
        """One-voice stretches (start, end, run, voice) and overlapping stretches (start, end, voices).

        Stretches with the same `run` are one person going on after a short pause. A `voice` is (window, number): the
        segmentation model numbers the voices of each 10 s window by itself.
        """
        kind, speech, crowd = sound["kind"], sound["speech"], sound["background"] > CROWD
        per = int(STEP * FPS)
        edges = np.unique(np.concatenate([[0], np.flatnonzero(np.diff(kind)) + 1, np.arange(per, len(kind), per), [len(kind)]]))
        one, overlap, run, last = [], [], -1, None
        for a, b in zip(edges, edges[1:]):
            voices = CLASSES[kind[a]] if len(kind) else ()
            if not voices or b - a < 10 or speech[max(0, a - 10):b + 10].max() < SPEECH:
                continue
            here = [(int(a // per), v) for v in voices]
            if len(voices) > 1:
                if crowd[a:b].mean() > 0.5:                     # one person over a crowd looks like two voices
                    run += 1
                    one.append((a / FPS, b / FPS, run, None))
                else:
                    overlap.append((a / FPS, b / FPS, here))
                last = None
                continue
            now = here[0]
            if last is None or last[0] != now or a - last[1] > FPS:
                run += 1
            last = (now, b)
            one.append((a / FPS, b / FPS, run, now))
        return one, overlap

    def pieces(self, y16):
        """The one-voice stretches in short pieces, each with a voice print, and the overlapping stretches."""
        y16 = sixteen_bit(y16)
        sound = self.measure(y16)
        one, overlap = self.regions(sound)
        narrow = narrow_band(y16)
        runs, out = {}, []
        for s, e, run, _ in one:
            n = max(1, round((e - s) / PIECE))
            for k in range(n):
                part = (s + (e - s) * k / n, s + (e - s) * (k + 1) / n)
                near = clear(*part, sound)
                if near < SURELY_NOT:
                    out.append({"parts": [part], "seconds": part[1] - part[0], "clear": near, "voice": None, "speech": (0.0, 0.0), "local": []})
                else:
                    runs.setdefault(run, []).append((*part, near))
        for cut in runs.values():
            groups = [[]]                                       # short bits of one run are judged together
            for c in cut:
                if groups[-1] and sum(e - s for s, e, _ in groups[-1]) + c[1] - c[0] > PIECE * 1.3:
                    groups.append([])
                groups[-1].append(c)
            for g in groups:
                parts = [(s, e) for s, e, _ in g]
                seconds = sum(int(e * SR) - int(s * SR) for s, e in parts) / SR
                heard = np.concatenate([sound["speech"][round(s * FPS):round(e * FPS) + 1] for s, e in parts])
                out.append({"parts": parts, "seconds": seconds, "speech": (float(heard.mean()), float(heard.max())),
                            "clear": float(np.average([c[2] for c in g], weights=[c[1] - c[0] for c in g])),
                            "voice": None,
                            "local": places(parts, sound["windows"]) if seconds >= 0.4 else []})
        judged = [p for p in out if p["seconds"] >= 0.4 and p["clear"] >= SURELY_NOT]
        with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
            prints = pool.map(lambda p: self.embed(np.concatenate([y16[int(s * SR):int(e * SR)] for s, e in p["parts"]])), judged)
            for p, v in zip(judged, prints):
                p["clear"] = float(NEAR["voice"] @ v + NEAR["trees_count"] * p["clear"] + NEAR["start"])
                p["voice"], p["narrow"] = v if p["clear"] >= DROP else None, narrow
        return sorted(out, key=lambda p: p["parts"][0]), overlap

    def analyse(self, y16):
        """Speakers {"SPEAKER_00": [(start, end), ...]} in the order they first speak, plus what was left out:
        overlapping speech, and speech too short or unclear to say whose it is. `overlap_of` has the overlapping
        stretches by speaker."""
        pieces, overlap = self.pieces(y16)
        labels, seconds = assign(pieces), len(y16) / SR
        again = second_pass.SecondPass(pieces, labels, overlap, seconds)
        if labels.size and labels.max() >= 0:
            again.listen(sixteen_bit(y16), self.embed_step)
        who = again.run()
        found = {k: second_pass.turns(who, k) for k in range(int(who.max()) + 1) if (who == k).any()}
        unclear = second_pass.turns(who, UNCLEAR)
        unsure = [(s, e, None) for s, e in unclear]
        for p, k in zip(pieces, labels):
            if k == BACKGROUND and p["clear"] > 0.5:
                unclear += p["parts"]
        labels = second_pass.relabel(pieces, labels, who)
        order = sorted(found, key=lambda k: min(found[k]))
        names = {k: f"SPEAKER_{i:02d}" for i, k in enumerate(order)}
        speakers = _widen([_join(found[k]) for k in order], [o[:2] for o in overlap + unsure], seconds)
        return {"speakers": {names[k]: t for k, t in zip(order, speakers)},
                "overlap": _join([o[:2] for o in overlap]), "unclear": _join(unclear),
                "overlap_of": {names[k]: _join(t) for k, t in who_overlaps(pieces, labels, overlap).items()}}

    def turns(self, y16):
        return self.analyse(y16)["speakers"]


def sixteen_bit(y):
    """Rounds the sound as a 16-bit WAV would.

    An MP3 opened directly is perfectly silent above its cut-off, and then the speech detector misses half of the speech.
    The tiny rounding noise prevents that, so an MP3 gives the same speakers as the same sound saved as WAV or FLAC.
    """
    return (np.clip(np.round(y * 32768.0), -32768, 32767) / 32768).astype(np.float32)


def narrow_band(y16):
    """Whether the sound was once 8 kHz, as from a phone or some CCTV: there is almost nothing above 4 kHz."""
    at, power = welch(y16, SR, nperseg=512)
    return bool(power[(at > 4500) & (at < 7000)].mean() < 10 ** (NARROW / 10) * (power[(at > 300) & (at < 3300)].mean() + 1e-20))


def loudness(y16, frames):
    """Loudness in dB of each 10 ms between 250 and 3500 Hz."""
    band = sosfilt(butter(4, [250, 3500], "band", output="sos", fs=SR), y16).astype(np.float32)
    n = SR // FPS
    power = (band[:frames * n].reshape(-1, n) ** 2).mean(1)
    return 10 * np.log10(uniform_filter1d(power.astype(float), 3) + 1e-10)


def above_background(db):
    """How many dB each moment is above the quietest sixth of the 30 s before or after it, whichever is louder.

    In a long conversation without pauses this comes out too low, so it is only used as proof for a voice, never against it.
    """
    smooth = uniform_filter1d(db, 20)
    low = percentile_filter(smooth[::20], 15, size=151, mode="nearest")
    if len(low) > 75:
        low = np.maximum(np.append(low[75:], np.full(75, low[-1])), np.append(np.full(75, low[0]), low[:-75]))
    return smooth - np.repeat(low, 20)[:len(db)]


def clear(start, end, sound):
    """How clearly a stretch is one person near the microphone rather than background talk: above 0 is more likely a person.

    It does not depend on how loud the recording is. The trees were fitted on the tuning recordings (see README).
    """
    db, rise, speech = sound["db"], sound["rise"], sound["speech"]
    b = min(max(round(end * FPS), round(start * FPS) + 4), len(db))
    a = max(min(round(start * FPS), b - 4), 0)
    middle = (a + b) // 2
    around = db[max(0, min(a, middle - FPS)):max(b, middle + FPS)]             # at least 2 s
    low, high = np.percentile(around, [10, 95])
    change = np.abs(np.diff(db[a:b:3]))
    x = [high - low, around.std(), change.mean() if len(change) else 0.0, sound["certain"][a:b].mean(), speech[a:b].mean(), speech[a:b].min(),
         speech[a:b].max(), sound["noisy"][a:b].mean(), rise[a:b].mean(), rise[a:b].max(),
         sound["crowd"][a:b].mean(), sound["voices"][a:b].mean(), sound["background"][a:b].mean()]
    total = NEAR["base"]
    for tree in NEAR["trees"]:
        i = 0
        while True:
            which, limit, left, right, value, leaf = tree[i]
            if leaf:
                break
            i = left if x[which] <= limit else right
        total += value
    return float(total)


def places(parts, windows):
    """The voice (window, number) that a piece has in each 10 s window that holds most of it."""
    step, size = int(STEP * FPS), windows.shape[1]
    side = (size - step) // 2
    spans = [(round(s * FPS), round(e * FPS)) for s, e in parts]
    length, out = sum(b - a for a, b in spans), []
    for w in range(max(0, spans[0][0] // step - 1), min(len(windows), spans[-1][1] // step + 3)):
        begin = w * step - side
        count = np.zeros(len(CLASSES), int)
        for a, b in spans:
            if b > begin and a < begin + size:
                count += np.bincount(windows[w][max(a - begin, 0):min(b - begin, size)], minlength=len(CLASSES))
        voice = int(count[1:4].argmax())
        if count[1 + voice] >= 0.6 * length:
            out.append((w, voice))
    return out


UNCLEAR, BACKGROUND = -1, -2


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _centres(voices, weight, labels):
    return _unit(np.array([(voices[labels == k] * weight[labels == k, None]).sum(0) for k in range(labels.max() + 1)]))


def group(voices, weight, local=None, narrow=False):
    """Which pieces are the same voice.

    Noise and distance make all pieces less alike, also those of one person. So groups are compared by how alike they are
    relative to how alike the pieces inside each group are, and one limit works for clear and for noisy recordings.
    `local` has the (window, voice) of each piece, one for each window that holds it. Two people with similar voices who
    answer each other are told apart by the segmentation model within a window, and that counts against joining their groups.
    `narrow` is for 8 kHz sound, in which all voices are more alike.
    """
    n = len(voices)
    if n < 2:
        return np.zeros(n, int)
    alike = voices @ voices.T
    far = np.maximum(1 - (alike + alike.T) / 2, 0)
    np.fill_diagonal(far, 0)
    labels = np.unique(fcluster(linkage(squareform(far, checks=False), "average"), 1 - TIGHT, "distance"), return_inverse=True)[1]
    if narrow:
        alike = (alike - PHONE_ALIKE) / (1 - PHONE_ALIKE)
    member = np.eye(labels.max() + 1)[labels]
    pair = np.outer(weight, weight)
    np.fill_diagonal(pair, 0)
    total, count = member.T @ (alike * pair) @ member, member.T @ pair @ member       # sums over pairs of pieces, by group
    seconds = member.T @ weight
    usual = max(np.trace(total) / np.trace(count), 0.3) if np.trace(count) > 0 else 0.5
    apart = np.zeros_like(total)                                 # windows with two voices minus windows with one, by group
    known = np.zeros_like(total)
    by_window = {}
    for i, heard in enumerate(local or ()):
        if weight[i] >= 0.8:
            for window, voice in heard or ():
                by_window.setdefault(window, []).append((labels[i], voice))
    for heard in by_window.values():
        votes = {}
        for i, (a, v) in enumerate(heard):
            for b, u in heard[:i]:
                if a != b:
                    votes.setdefault((min(a, b), max(a, b)), []).append(1 if u != v else -1)
        for (a, b), vote in votes.items():
            apart[[a, b], [b, a]] += np.mean(vote)
            known[[a, b], [b, a]] += 1
    few = 3 * PIECE ** 2                                         # a group with few pairs is taken to be as even as usual
    alive = list(range(len(seconds)))

    def join(limit):
        """Joins the most alike groups until none reaches its limit."""
        while len(alive) > 1:
            t, c, size = total[np.ix_(alive, alive)], count[np.ix_(alive, alive)], seconds[alive]
            inside = np.maximum((np.diag(t) + few * usual) / (np.diag(c) + few), 0.15)
            near = t / np.maximum(c, 1e-9) / np.sqrt(np.outer(inside, inside)) - limit(size)
            near -= TOLD_APART * np.maximum(apart[np.ix_(alive, alive)], 0) / (known[np.ix_(alive, alive)] + FEW_WINDOWS)
            np.fill_diagonal(near, -9)
            i, j = np.unravel_index(near.argmax(), near.shape)
            if near[i, j] < 0:
                return
            a, b = alive[i], alive[j]
            labels[labels == b] = a
            for m in (total, count, apart, known):
                m[a] += m[b]
                m[:, a] += m[:, b]
            seconds[a] += seconds[b]
            alive.remove(b)

    def for_small(size):
        small = (size < SMALL_GROUP[0]) & (size < SMALL_GROUP[1] * size.sum())
        return np.where(small[:, None] ^ small[None], SMALL_GROUP[2], usual_limit(size))     # small with large

    def usual_limit(size):
        few_seconds = size < SMALL_GROUP[0]
        return np.where(few_seconds[:, None] & few_seconds[None], SAME_BRIEF, SAME_VOICE)

    join(usual_limit)
    join(for_small)
    labels = np.unique(labels, return_inverse=True)[1]
    return part(voices, weight, local, labels) if local else labels


def _heard_apart(local, members, weight):
    """Pairs of pieces from one window: those the segmentation model gave to two voices, and those it gave to one."""
    by_window, votes = {}, {}
    for i in members:
        if weight[i] >= 0.6:
            for window, voice in local[i] or ():
                by_window.setdefault(window, []).append((i, voice))
    for heard in by_window.values():
        for x, (i, v) in enumerate(heard):
            for j, u in heard[:x]:
                votes[i, j] = votes.get((i, j), 0) + (1 if u != v else -1)
    return [k for k, v in votes.items() if v > 0], [k for k, v in votes.items() if v < 0]


def _sides(voices, weight, members, two):
    """Which of two people each piece of a group is, looking in the direction in which the pairs heard apart differ."""
    apart = np.array([voices[i] - voices[j] for i, j in two])
    way = np.linalg.svd(apart, full_matrices=False)[2][0]
    for _ in range(4):
        at = voices[members] @ way
        low, high = np.percentile(at, [15, 85])
        for _ in range(15):
            side = at > (low + high) / 2
            if side.all() or not side.any():
                return None
            low, high = np.average(at[~side], weights=weight[members][~side]), np.average(at[side], weights=weight[members][side])
        a, b = (_unit((voices[members][k] * weight[members][k, None]).sum(0)) for k in (~side, side))
        way = _unit(b - a)
    return a, b


def part(voices, weight, local, labels):
    """Parts a group that holds two people with similar voices.

    Within a window the segmentation model tells even similar voices apart. If the voice prints divide a group the same
    way as the model does, also in windows that were not used to find the division, there are two people in it.
    """
    todo, following = list(range(labels.max() + 1)), labels.max() + 1
    while todo:
        k = todo.pop()
        members = np.flatnonzero(labels == k)
        two, one = _heard_apart(local, members, weight)
        if len({local[i][0][0] for i, _ in two}) < PART_WINDOWS:
            continue
        agree, count = np.zeros(2), np.zeros(2)
        for fold in (0, 1):
            sides = _sides(voices, weight, members, [t for t in two if local[t[0]][0][0] // 6 % 2 == fold] or two)
            if sides is None:
                continue
            for kind, pairs in enumerate((two, one)):
                for i, j in pairs:
                    if local[i][0][0] // 6 % 2 != fold:
                        across = (voices[i] @ (sides[1] - sides[0]) > 0) != (voices[j] @ (sides[1] - sides[0]) > 0)
                        agree[kind] += across == (kind == 0)
                        count[kind] += 1
        if count[0] < PART_WINDOWS or (agree / np.maximum(count, 1)).min() < PART_AGREE:
            continue
        sides = _sides(voices, weight, members, two)
        if sides is None:
            continue
        second = voices[members] @ (sides[1] - sides[0]) > 0
        if min(weight[members][second].sum(), weight[members][~second].sum()) < 5:
            continue
        labels = labels.copy()
        labels[members[second]] = following
        todo += [k, following]
        following += 1
    return labels


def assign(pieces):
    """The speaker number of each piece, or UNCLEAR or BACKGROUND."""
    out = np.full(len(pieces), UNCLEAR)
    judged = [i for i, p in enumerate(pieces) if p["voice"] is not None]
    if not judged:
        return out
    voices = np.array([pieces[i]["voice"] for i in judged])
    seconds = np.array([pieces[i]["seconds"] for i in judged])
    weight = np.minimum(seconds, PIECE)
    labels = group(voices, weight, [pieces[i].get("local") for i in judged], any(p.get("narrow") for p in pieces))
    size = np.bincount(labels, seconds)
    near_by = np.bincount(labels, weight * [pieces[i]["clear"] for i in judged]) / np.bincount(labels, weight)
    speech = np.array([pieces[i]["speech"] for i in judged])
    highest = np.array([speech[labels == k, 1].max() for k in range(len(size))])
    average = np.bincount(labels, weight * speech[:, 0]) / np.bincount(labels, weight)
    background = near_by < PERSON
    background |= (size < 20) & ((average < VOICE_LIKE[0]) | (highest < VOICE_LIKE[1]))
    background |= (size < SCRAP) & (highest < 0.8)
    # Somebody who says one short sentence in an hour counts. In a long conversation a tiny group is a stray piece.
    least = np.clip(0.03 * size[~background].sum(), 1.2, 6.0)
    person = ~background & (size >= least)
    centres = _centres(voices, weight, labels)
    for k in np.flatnonzero(person & (size < 2)):               # a scrap that is a little like somebody is not a new person
        others = person & (size > size[k])
        if others.any() and (centres[others] @ centres[k]).max() > LIKE_ANOTHER:
            person[k] = False
    if not person.any() and (~background).any():
        person[np.where(background, -1, size).argmax()] = True
    result = np.full(len(judged), UNCLEAR)
    if person.any():
        keep = np.flatnonzero(person)
        near = voices @ centres[keep].T
        for i in range(len(judged)):
            if person[labels[i]]:
                result[i] = int(np.searchsorted(keep, labels[i]))
            elif not background[labels[i]] and near[i].max() >= NEAR_VOICE:
                result[i] = int(near[i].argmax())
    result[(result == UNCLEAR) & background[labels]] = BACKGROUND
    out[judged] = result
    # Pieces too short for a voice print follow a neighbour in time.
    middle = np.array([(pieces[i]["parts"][0][0] + pieces[i]["parts"][-1][1]) / 2 for i in judged])
    for i, p in enumerate(pieces):
        if p["clear"] < DROP:
            out[i] = BACKGROUND
        elif p["voice"] is None:
            far = np.abs(middle - p["parts"][0][0])
            if far.min() < 2:
                out[i] = result[far.argmin()]
    return out


def _join(turns, gap=0.05):
    out = []
    for s, e in sorted(turns):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def _widen(speakers, overlap, end, edge=0.15, pause=1.0):
    """Give each turn a little room so that no word is clipped, and keep a speaker's own short pauses.

    A turn never grows into another voice or into overlapping speech.
    """
    marks = sorted([(s, e, k) for k, turns in enumerate(speakers) for s, e in turns] + [(s, e, -1) for s, e in overlap])
    out = [[] for _ in speakers]
    for i, (s, e, k) in enumerate(marks):
        if k < 0:
            continue
        before = marks[i - 1][1] if i else 0.0
        after, who = (marks[i + 1][0], marks[i + 1][2]) if i + 1 < len(marks) else (end, None)
        s2 = max(s - edge, min(s, (before + s) / 2 if i else 0.0))
        if who == k and after - e <= pause:
            e2 = after
        else:
            e2 = min(e + edge, max(e, (after + e) / 2 if who is not None else end))
        out[k].append((s2, e2))
    return [_join(t) for t in out]


def who_overlaps(pieces, labels, overlap):
    """{speaker number: overlapping stretches}. A voice is known if the same voice also speaks alone in that window;
    otherwise the speakers just before and after the stretch are taken."""
    share = {}
    alone = []
    for p, k in zip(pieces, labels):
        if k < 0:
            continue
        alone += [(s, e, k) for s, e in p["parts"]]
        for place in p.get("local") or ():
            by = share.setdefault(place, {})
            by[k] = by.get(k, 0) + p["seconds"]
    alone.sort()
    out = {}
    for s, e, voices in overlap:
        who = {max(share[v], key=share[v].get) for v in voices if v in share}
        if len(who) < len(voices):
            before = [k for a, b, k in alone if abs(b - s) < 0.5]
            after = [k for a, b, k in alone if abs(a - e) < 0.5]
            for k in before[-1:] + after[:1]:
                if len(who) < len(voices):
                    who.add(k)
        for k in who:
            out.setdefault(k, []).append((s, e))
    return out


def in_recording(t, turns, gap=0.2):
    """Where a time in a separated track is in the original recording."""
    for s, e in turns:
        if t <= e - s + gap / 2:
            return min(s + t, e)
        t -= e - s + gap
    return turns[-1][1]


def extract(y, sr, turns, gap=0.2):
    """Join one speaker's turns with a short silence, so words never run together."""
    parts = []
    for s, e in turns:
        parts += [y[int(s * sr):int(e * sr)], np.zeros(int(gap * sr))]
    if gap == 0:
        parts = parts[::2]
    return np.concatenate(parts) if parts else np.zeros(0)
