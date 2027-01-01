"""Goes through the recording again in small steps, to give every sentence to the right speaker.

The first pass (diarize.py) finds the speakers, but when people answer each other quickly it can miss a change of speaker.
1. Every speaker gets a voice profile from the moments that are surely theirs.
2. A short window moves over all speech. Every half second it is compared with every profile.
3. The most likely order of speakers is found for the whole recording together (Viterbi), so a short noise can't change the speaker.
4. The profiles are made again from the better result, and the steps repeat until nothing changes.
5. A profile that holds two different voices is divided, and a voice that fits nobody becomes a new speaker. It must be clear
   speech near the microphone, sound like one person, and be heard at two or more places, so that noise does not become a person.
   A different voice for which this is not sure is marked "unclear, please listen".
   Two profiles of the same voice are joined.
6. Where two speakers fit almost equally well, the part is "unclear, please listen" and is given to nobody.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

SR, FPS = 16000, 50
WINDOWS, STEP = (1.0, 1.5), 0.5     # seconds
CHANGE = 1.0                        # how much better another speaker must fit, summed over 20 ms steps, before the speaker changes
SURE = 0.9                          # a profile is made from windows in which one speaker has at least this share
ROUNDS, CHANGES = 3, 5              # the steps are repeated this often; at most this many speakers are added or joined
DIFFERENT, SAME = 0.58, 0.85        # likeness of two sets of windows, relative to inside each: two people are under, one person over
DIFFERENT_NARROW, SAME_NARROW = 0.78, 0.92          # the same in 8 kHz sound (phone, some CCTV), where all voices are more alike
LEAST = 6                           # windows that a new speaker needs, so about 3 s of speech ...
PLACES = 2                          # ... at this many places in the recording ...
LASTING = 1.5                       # ... with this many windows at each on average, because crowd voices are heard for a moment ...
CLEAR = 3.0                         # ... and clearly near the microphone (see diarize.clear: crowds were under 3, people over 4)
DOUBTFUL = 2                        # windows of a different voice that is not surely a person, to be marked "unclear"
CROWD = (0.5, 8, 1.5)               # where somebody speaks clearly: a voice under half as clear, heard at 8 or more places for
                                    # under 1.5 s at a time, is a crowd and not a speaker
STRANGE = 0.5                       # a window this much less like a profile than usual may be somebody else
UNSURE = 0.05                       # the best speaker must fit this much better than the next one
BESIDE = FPS                        # steps of 20 ms: within 1 s
UNCLEAR, BACKGROUND, NOTHING = -1, -2, -3


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _frames(t):
    return int(round(t * FPS))


def _stretches(on):
    """(start, end) of each stretch where `on` is true, in frames."""
    return np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(on, np.int8), [0]]))).reshape(-1, 2)


def best_order(fit, change=CHANGE):
    """The most likely speaker of each moment, when `fit` has how well each speaker fits and every change of speaker costs `change`."""
    n, k = fit.shape
    back, everyone, score = np.zeros((n, k), np.int16), np.arange(k), fit[0].copy()
    for t in range(1, n):
        best = score.argmax()
        moved = score[best] - change
        back[t] = np.where(score >= moved, everyone, best)
        score = np.maximum(score, moved) + fit[t]
    out = np.empty(n, int)
    out[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        out[t - 1] = back[t, out[t]]
    return out


class SecondPass:

    def __init__(self, pieces, labels, overlap, seconds):
        """`pieces` and `labels` are those of the first pass (diarize.assign)."""
        n = _frames(seconds) + 1
        self.mark, self.clear = np.full(n, NOTHING), np.full(n, -9.0)
        for p, k in zip(pieces, labels):
            for s, e in p["parts"]:
                self.mark[_frames(s):_frames(e)] = k
                self.clear[_frames(s):_frames(e)] = p["clear"]
        for s, e, *_ in overlap:
            self.mark[_frames(s):_frames(e)] = NOTHING
        # What the first pass could not give to anybody is only judged again next to speech of a speaker; alone it stays unclear.
        known = np.concatenate([np.zeros(BESIDE), self.mark >= 0, np.zeros(BESIDE)])
        beside = np.convolve(known, np.ones(2 * BESIDE + 1), "valid") > 0.5
        self.speech = (self.mark >= 0) | ((self.mark == UNCLEAR) & beside)
        self.narrow = any(p.get("narrow") for p in pieces)
        self.different, self.same = (DIFFERENT_NARROW, SAME_NARROW) if self.narrow else (DIFFERENT, SAME)
        middle = np.arange(STEP / 2, seconds, STEP)
        self.at = middle[self._share(self.speech[:, None], middle)[:, 0] > 0]
        self.fit = None
        self.changes = []                       # what was added, divided or joined, for the technical details

    def listen(self, y16, embed):
        """A voice print for every step. `embed` turns sound into a voice print."""
        def one(t):
            return _unit(np.concatenate([embed(y16[max(0, int((t - w / 2) * SR)):int((t + w / 2) * SR)]) for w in WINDOWS]))
        with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
            self.use(np.array(list(pool.map(one, self.at)), np.float32))

    def use(self, prints):
        self.prints = prints
        self.near = self.clear[np.minimum((self.at * FPS).astype(int), len(self.clear) - 1)] if len(self.at) else np.zeros(0)

    def _share(self, on, at, half=STEP):
        """The share of each window (half a second to each side) that is on, for each column of `on`."""
        total = np.concatenate([np.zeros((1, on.shape[1])), np.cumsum(on, 0, dtype=float)])
        a, b = (np.clip(((at + x) * FPS).astype(int), 0, len(on)) for x in (-half, half))
        return (total[b] - total[a]) / np.maximum(b - a, 1)[:, None]

    def _surely(self, who, k):
        """The windows that surely belong to each speaker, and the share of every speaker in every window."""
        share = self._share(who[:, None] == np.arange(k), self.at)
        return [np.flatnonzero(share[:, i] >= SURE) for i in range(k)], share

    def refine(self, who):
        """Gives every moment of speech to the speaker whose profile fits best."""
        k = int(who.max()) + 1
        if k < 2 or len(self.at) < 2:
            return who
        prints, moments = _unit(self.prints - self.prints.mean(0)), np.flatnonzero(self.speech)
        clear = np.ones(len(prints), bool)
        for _ in range(ROUNDS):
            sure, share = self._surely(who, k)
            sure = [s[clear[s]] for s in sure]
            best = np.where(share.max(1) > 0, share.argmax(1), -1)
            own = [s if len(s) >= 3 else np.flatnonzero(best == i) for i, s in enumerate(sure)]
            profiles = _unit(np.array([prints[i].mean(0) if len(i) else np.zeros(prints.shape[1]) for i in own]))
            likeness = prints @ profiles.T
            clear = np.diff(np.sort(likeness, 1)[:, -2:])[:, 0] >= 2 * UNSURE      # a doubtful moment must not shape a profile
            fit = np.stack([np.interp((moments + 0.5) / FPS, self.at, x) for x in likeness.T], 1)
            new = who.copy()
            new[moments] = best_order(fit)
            self.fit = np.full((len(who), k), np.nan)
            self.fit[moments] = fit
            if (new == who).all():
                break
            who = new
        return who

    def _alike(self, a, b):
        """How alike two sets of windows are, relative to inside each set. Only windows 2 s or more apart are compared,
        because neighbours share sound. None if that can't be said."""
        def mean(i, j):
            far = np.abs(self.at[i][:, None] - self.at[j][None]) >= 2
            return float((self.prints[i] @ self.prints[j].T)[far].mean()) if far.any() else None
        across, inside = mean(a, b), [max(x, 0.1) for x in (mean(a, a), mean(b, b)) if x is not None]
        return None if across is None or not inside else across / float(np.exp(np.mean(np.log(inside))))

    def _halves(self, windows):
        """Divides windows into the two groups that are the most different, or None."""
        x, best = self.prints[windows], None
        for way in np.linalg.svd(x - x.mean(0), full_matrices=False)[2][:4]:
            side = (x - x.mean(0)) @ way > 0
            for _ in range(30):
                if side.all() or not side.any():
                    break
                a, b = (x @ _unit(x[s].mean(0)) for s in (side, ~side))
                if ((a > b) == side).all():
                    break
                side = a > b
            if side.all() or not side.any():
                continue
            total = sum((x[s] @ _unit(x[s].mean(0))).sum() for s in (side, ~side))
            if best is None or total > best[0]:
                best = total, side
        if best is None:
            return None
        a, b = windows[best[1]], windows[~best[1]]
        return (a, b) if len(a) >= len(b) else (b, a)

    def _is_person(self, windows):
        places = 1 + (np.diff(self.at[windows]) > 2).sum()
        return len(windows) >= max(LEAST, LASTING * places) and places >= PLACES and self.near[windows].mean() >= CLEAR

    def _somebody_else(self, sure):
        """(speaker who had them or None for anybody, windows, what) for the speech of a person who is not on the list yet.
        Different voices that are not surely a person are kept in `self.doubtful`."""
        self.doubtful = []
        for k, windows in enumerate(sure):
            if len(windows) < 2 * LEAST:
                continue
            halves = self._halves(windows)
            alike = self._alike(*halves) if halves and len(halves[1]) >= LEAST else None
            if alike is not None and alike < self.different:
                if self._is_person(halves[1]):
                    return k, halves[1], f"divided ({alike:.2f})"
                self.doubtful.append(halves[1])
        # Somebody who says little: windows that fit no profile, whoever they were given to, but are like each other.
        like = [self.prints @ _unit(self.prints[s].mean(0)) for s in sure if len(s) >= 3]
        if not like:
            return None
        usual = np.array([np.median(x[s]) for x, s in zip(like, (s for s in sure if len(s) >= 3))])
        speech = self._share(self.speech[:, None], self.at)[:, 0] >= SURE
        strange = np.flatnonzero(speech & (np.array(like) < STRANGE * usual[:, None]).all(0))
        if len(strange) < DOUBTFUL:
            return None
        groups = fcluster(linkage(self.prints[strange], "average", "cosine"), 0.7, "distance")
        for g in np.unique(groups):
            new = strange[groups == g]
            others = [np.setdiff1d(s, new) for s in sure]
            alike = [x for x in (self._alike(o, new) for o in others if len(o)) if x is not None]
            if len(new) >= DOUBTFUL and alike and max(alike) < self.different:
                if self._is_person(new):
                    return None, new, f"new voice ({max(alike):.2f})"
                self.doubtful.append(new)
        return None

    def run(self):
        """The speaker of every 20 ms, or UNCLEAR, BACKGROUND or NOTHING."""
        who, doubtful = self.refine(self.mark.copy()), []
        for _ in range(CHANGES):
            k = int(who.max()) + 1
            if k < 1 or not len(self.at):
                break
            sure, _ = self._surely(who, k)
            found = self._somebody_else(sure)
            doubtful = self.doubtful
            if found:
                speaker, windows, what = found
                who = who.copy()
                who[self._moments(windows) & (who >= UNCLEAR if speaker is None else who == speaker)] = k
            else:
                pairs = [(self._alike(sure[a], sure[b]) or 0, a, b) for a in range(k) for b in range(a) if min(len(sure[a]), len(sure[b])) >= 2 * LEAST]
                if not pairs or max(pairs)[0] < self.same:
                    break
                alike, a, b = max(pairs)
                what = f"joined ({alike:.2f})"
                who = who.copy()
                who[who == a] = b
                who[who > a] -= 1
            self.changes.append(what)
            who = self.refine(who)
        who = self._unsure(self._without_crowds(who))
        for windows in doubtful:
            who[self._moments(windows) & (who >= 0)] = UNCLEAR
        return who

    def _without_crowds(self, who):
        """Voices of a crowd that the first pass took for a speaker become unclear: faint words of a moment, at many places."""
        k, out = int(who.max()) + 1, who.copy()
        if k < 1 or not len(self.at):
            return who
        near = [self.clear[who == i].mean() if (who == i).any() else -9.0 for i in range(k)]
        if max(near) < CLEAR:
            return who
        for i in range(k):
            spoken = _stretches(who == i) / FPS
            if not len(spoken):
                continue
            places = 1 + (spoken[1:, 0] - spoken[:-1, 1] > 2).sum()
            if near[i] < CROWD[0] * max(near) and near[i] < CLEAR and places >= CROWD[1] and (spoken[:, 1] - spoken[:, 0]).mean() < CROWD[2]:
                out[who == i] = UNCLEAR
                self.changes.append(f"crowd ({near[i]:.1f})")
        return out

    def _moments(self, windows):
        """The 20 ms steps in the middle of these windows."""
        here = np.zeros(len(self.speech), bool)
        for t in self.at[windows]:
            here[int(max(0, t - STEP / 2) * FPS):int((t + STEP / 2) * FPS)] = True
        return here

    def _unsure(self, who):
        """Marks the turns for which the two best speakers fit almost equally well."""
        if who.max() < 1 or self.fit is None or self.fit.shape[1] != who.max() + 1:
            return who
        out, edges = who.copy(), np.concatenate([[0], np.flatnonzero(np.diff(who)) + 1, [len(who)]])
        for a, b in zip(edges, edges[1:]):
            if who[a] >= 0:
                fit = self.fit[a:b]
                other = np.delete(fit, who[a], 1).max(1)
                if (fit[:, who[a]] - other).mean() < UNSURE:
                    out[a:b] = UNCLEAR
        return out


def turns(who, k):
    """The stretches of one speaker, or of UNCLEAR, in seconds."""
    return [(a / FPS, b / FPS) for a, b in _stretches(who == k)]


def relabel(pieces, labels, who):
    """The speaker of each piece of the first pass after the second pass: whoever has most of it."""
    out = np.array(labels).copy()
    for i, p in enumerate(pieces):
        here = np.concatenate([who[_frames(s):_frames(e)] for s, e in p["parts"]])
        here = here[here >= UNCLEAR]
        if len(here):
            out[i] = np.bincount(here + 1).argmax() - 1
    return out
