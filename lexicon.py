"""Corrects misheard spellings with a word list, only when the sound supports the listed word (दल्ली -> दिल्ली)."""
import gzip
from pathlib import Path

import numpy as np

from . import asr

LIST = Path(__file__).resolve().parent / "words.tsv.gz"
UNLISTED = 3.0          # how much sound evidence (nats) a word outside the list must have over a listed one
PER_ZIPF = 1.0          # a word ten times more common gets this much advantage
MAX_DISTANCE = 0.36


class Lexicon:
    def __init__(self, path=LIST):
        self.spelling, self.zipf = [], []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                word, zipf = line.rstrip("\n").split("\t")
                self.spelling.append(word)
                self.zipf.append(float(zipf))
        self.zipf = np.array(self.zipf)
        self.keys = [asr.normalise(w) for w in self.spelling]
        self.known = {}
        for k, z in zip(self.keys, self.zipf):
            self.known[k] = max(z, self.known.get(k, 0.0))
        letters = sorted({c for k in self.keys for c in k})
        self.code = {c: i + 1 for i, c in enumerate(letters)}
        self.size = np.array([len(k) for k in self.keys])
        width = int(self.size.max())
        self.matrix = np.zeros((len(self.keys), width), np.int16)
        for row, k in zip(self.matrix, self.keys):
            row[:len(k)] = [self.code[c] for c in k]
        self.letters = [""] + letters
        drop = np.array([0.0] + [asr.drop_cost(c) for c in letters])
        self.drop = drop[self.matrix]
        self.swaps = {}

    def _swap(self, c):
        if c not in self.swaps:
            self.swaps[c] = np.array([9.0] + [asr.swap_cost(c, x) for x in self.letters[1:]])
        return self.swaps[c]

    def close_to(self, key, limit=25):
        """The listed words whose spelling is closest."""
        near = np.where(np.abs(self.size - len(key)) <= max(2, len(key) // 3))[0]
        width = int(self.size[near].max()) if len(near) else 0
        if not width:
            return []
        codes, drop = self.matrix[near, :width], self.drop[near, :width]
        row = np.concatenate([np.zeros((len(near), 1)), np.cumsum(drop, axis=1)], axis=1)
        for c in key:
            swap, out = self._swap(c)[codes], asr.drop_cost(c)
            new = np.empty_like(row)
            new[:, 0] = row[:, 0] + out
            best = np.minimum(row[:, :-1] + swap, row[:, 1:] + out)
            for j in range(width):
                new[:, j + 1] = np.minimum(best[:, j], new[:, j] + drop[:, j])
            row = new
        size = self.size[near]
        distance = row[np.arange(len(near)), size] / np.maximum(size, len(key))
        order = np.argsort(distance - 0.02 * self.zipf[near])[:limit]
        return [int(near[i]) for i in order if distance[i] <= MAX_DISTANCE]

    def correct(self, heard, recogniser, unlisted=UNLISTED, per_zipf=PER_ZIPF):
        """Replace unlisted words by a listed one that the sound supports. Keeps what was heard in `heard`."""
        if heard.scores is None:
            return heard
        step = asr.HOP
        for i, w in enumerate(heard):
            key = asr.normalise(w["text"])
            if w.get("source") == "english" or not key or key.isdigit() or key in self.known:
                continue
            first = int(np.searchsorted(heard.times, w["first"] - step / 2))
            last = int(np.searchsorted(heard.times, w["last"] + step / 2))
            before = int(np.searchsorted(heard.times, heard[i - 1]["last"] + step / 2)) if i else 0
            after = int(np.searchsorted(heard.times, heard[i + 1]["first"] - step / 2)) if i + 1 < len(heard) else len(heard.times)
            a, b = max(before, first - 15), min(after, last + 15)
            own = recogniser.fit(heard, w["text"], a, b)
            best = (own - unlisted, None)
            for n in self.close_to(key):
                score = recogniser.fit(heard, self.spelling[n], a, b) + per_zipf * (self.zipf[n] - 4)
                if score > best[0]:
                    best = (score, n)
            if best[1] is not None:
                w["heard"], w["text"] = w["text"], self.spelling[best[1]]
            else:
                w["unlisted"] = True
        return heard
