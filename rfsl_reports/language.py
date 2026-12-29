"""Which words normally follow each other in Hindi and Marathi. Helps to write down what was said when the sound is not clear.

The recogniser gives a score for every letter at every moment. `decode` looks for the words that fit both these scores
and the language. The word counts come from Hindi and Marathi Wikipedia. A word that is not in the list is still
possible (a name, for example), if the sound supports it.
"""
import math
from pathlib import Path

import numpy as np

LANGUAGE = 0.5              # weight of the language against the sound
WORD = 2.0                  # advantage of each new word; without it words are run together
NEW_WORD, NEW_LETTERS = -2.0, 0.3       # cost of a word outside the list, and weight of its unusual spelling
BEAM, WIDTH = 24, 12.0      # how many possibilities are kept, and how much worse than the best they may be
LEAST = -7.0                # letters with a lower score than this are not tried
BITS = 18                   # a word's number fits in this many bits
NEVER = -1e9


def add_logs(a, b):
    if a < b:
        a, b = b, a
    return a if b < a - 20 else a + math.log1p(math.exp(b - a))


class Language:
    """Word counts (one to three words in a row) in sorted number arrays."""

    def __init__(self, path):
        z = np.load(path)
        words = z["words"].tobytes().decode("utf-8").split("\n")
        self.number = {w: i for i, w in enumerate(words)}
        self.starts = {w[:i] for w in words for i in range(1, len(w) + 1)}
        self.one, self.back1 = z["one"].tolist(), z["back1"].tolist()
        self.keys2, self.two, self.back2, self.keys3, self.three = (z[k] for k in ("keys2", "two", "back2", "keys3", "three"))
        self.unknown, self.start = self.number["<unk>"], self.number["<s>"]
        self.cache, self.spellings = {}, {}
        self._learn_letters(words)

    def _learn_letters(self, words, order=5):
        """How words are usually spelled, from the word list."""
        self.order, self.pairs, self.total, self.kinds = order, {}, {}, {}
        for w in words:
            if w[:1] == "<":
                continue
            x = "^" * (order - 1) + w + "$"
            for i in range(order - 1, len(x)):
                for k in range(order):
                    before = x[i - k:i]
                    pair = (before, x[i])
                    if pair in self.pairs:
                        self.pairs[pair] += 1
                    else:
                        self.pairs[pair] = 1
                        self.kinds[before] = self.kinds.get(before, 0) + 1
                    self.total[before] = self.total.get(before, 0) + 1

    def spelling(self, word):
        """Natural log of how likely an unlisted word is spelled like this."""
        if word not in self.spellings:
            x, score = "^" * (self.order - 1) + word + "$", 0.0
            for i in range(self.order - 1, len(x)):
                p = 1 / 70
                for k in range(self.order):
                    before = x[i - k:i]
                    total = self.total.get(before, 0)
                    if not total:
                        break
                    kinds = self.kinds[before]
                    p = (self.pairs.get((before, x[i]), 0) + kinds * p) / (total + kinds)
                score += math.log(p)
            self.spellings[word] = score
        return self.spellings[word]

    @staticmethod
    def _find(keys, key):
        i = int(keys.searchsorted(np.uint64(key)))
        return i if i < len(keys) and int(keys[i]) == key else -1

    def score(self, a, b, word):
        """Natural log of how likely `word` is after the words a and b (all are word numbers, a may be -1)."""
        key = (a, b, word)
        if key not in self.cache:
            value, back = None, 0.0
            if a >= 0:
                i = self._find(self.keys3, (((a << BITS) | b) << BITS) | word)
                if i >= 0:
                    value = float(self.three[i])
                else:
                    j = self._find(self.keys2, (a << BITS) | b)
                    back = float(self.back2[j]) if j >= 0 else 0.0
            if value is None:
                i = self._find(self.keys2, (b << BITS) | word)
                value = back + (float(self.two[i]) if i >= 0 else self.back1[b] + self.one[word])
            self.cache[key] = value * math.log(10)
        return self.cache[key]


def decode(scores, letters, language, normalise):
    """The most likely words, as [(text, first frame, last frame)], and their score.

    `scores` is frames x letters (logs), `letters` the text of each column ("" is no letter).
    """
    logs = scores.astype(np.float32)
    logs = logs - logs.max(1, keepdims=True)
    logs -= np.log(np.exp(logs).sum(1, keepdims=True))
    blank, space = letters.index(""), letters.index(" ")
    if not hasattr(language, "plain"):
        language.plain = {}
    plain = language.plain

    def simple(text):
        if text not in plain:
            plain[text] = normalise(text)
        return plain[text]

    def new_word(text):
        return NEW_WORD + NEW_LETTERS * language.spelling(simple(text))

    def finish(a, b, text, score, words, first, last):
        word, words = simple(text), words + ((text, first, last),)
        if not word:
            return a, b, score, words
        n = language.number.get(word, language.unknown)
        score += LANGUAGE * language.score(a, b, n) + WORD + (new_word(text) if n == language.unknown else 0.0)
        return b, n, score, words

    # (two words before, letters of this word, last letter) ->
    #     (score ending in no letter, in a letter, language score, words, first and last frame of this word)
    paths = {(-1, language.start, "", -1): (0.0, NEVER, 0.0, (), 0, 0)}
    for t, row in enumerate(logs):
        silent = float(row[blank])
        if silent > -0.002:                                    # nothing is said here
            paths = {k: (add_logs(p[0], p[1]) + silent, NEVER, *p[2:]) for k, p in paths.items()}
            continue
        tried = [(int(c), float(row[c])) for c in np.flatnonzero(row > LEAST) if c != blank]
        new = {}

        def put(key, no_letter, letter, *rest):
            old = new.get(key)
            if old is not None:
                rest = old[2:] if max(old[0], old[1]) + old[2] >= max(no_letter, letter) + rest[0] else rest
                no_letter, letter = add_logs(old[0], no_letter), add_logs(old[1], letter)
            new[key] = (no_letter, letter, *rest)

        for (a, b, text, last), (no_letter, letter, score, words, begin, end) in paths.items():
            both = add_logs(no_letter, letter)
            put((a, b, text, last), both + silent, NEVER, score, words, begin, end)
            for c, x in tried:
                before = both
                if c == last:
                    put((a, b, text, last), NEVER, letter + x, score, words, begin, t if text else end)
                    before = no_letter
                    if before <= NEVER / 2:
                        continue
                if c != space:
                    put((a, b, text + letters[c], c), NEVER, before + x, score, words, begin if text else t, t)
                elif text:
                    a2, b2, score2, words2 = finish(a, b, text, score, words, begin, end)
                    put((a2, b2, "", c), NEVER, before + x, score2, words2, t, t)
                else:
                    put((a, b, "", c), NEVER, before + x, score, words, t, t)
        value = lambda k, p: add_logs(p[0], p[1]) + p[2] + (0.0 if not k[2] or simple(k[2]) in language.starts else new_word(k[2]))
        ranked = sorted(((value(k, p), k) for k, p in new.items()), reverse=True)[:BEAM]
        paths = {k: new[k] for v, k in ranked if v > ranked[0][0] - WIDTH}
    best = (NEVER * 9, ())
    for (a, b, text, _), (no_letter, letter, score, words, begin, end) in paths.items():
        if text:
            _, _, score, words = finish(a, b, text, score, words, begin, end)
        best = max(best, (add_logs(no_letter, letter) + score, words))
    return list(best[1]), best[0]


def load(folder):
    """The Hindi and Marathi word counts, or an empty list if the files are not there."""
    return [Language(p) for p in (Path(folder) / "words-hi.npz", Path(folder) / "words-mr.npz") if p.exists()]
