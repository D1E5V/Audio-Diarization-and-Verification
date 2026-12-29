"""How much the voices support that the two recordings are of the same person: a likelihood ratio.

A plain cosine similarity goes up and down with the kind of sound: two phone recordings of different people look alike,
and a phone and a clean recording of one person do not. So the three voice prints are first corrected for what the kind of
sound changes in a voice print, and each recording is also compared with the voices of about 300 other people. The result is
turned into a likelihood ratio: how many times more often a value like this was found for the same person than for two
different people of the same sex. All settings are in models/voices.npz.
"""
import numpy as np

MATCH, NO_MATCH = 100.0, 0.1   # a match from this likelihood ratio, no match below this one; between them the examiner decides
MOST, LEAST = 1000.0, 0.01     # stronger values are not claimed: the test had too few people to prove them
CLOSEST = 60                   # so many of the most similar other voices are used
SAME = 0.62                    # another person is almost never this similar, so such a voice is probably the person compared
SHORTEST, LONGEST = 2.0, 35.0  # seconds of speech in the question side of the test


class Likelihood:
    def __init__(self, path):
        with np.load(path) as f:
            self.weights, self.low = f["weights"], float(f["low"])
            self.correct = [(f[f"mean{m}"], f[f"turn{m}"]) for m in range(3)]
            self.others = [f[f"others{m}"].astype(np.float32) for m in range(3)]
            self.first = f["first"]                            # where each other person begins; they have several voice prints

    def _prepare(self, prints):
        """The corrected voice prints, and how alike each voice print of the other people is."""
        out = [(p - mean) @ turn for p, (mean, turn) in zip(prints, self.correct)]
        out = [p / np.linalg.norm(p) for p in out]
        return out, np.array([o @ p for p, o in zip(out, self.others)])

    def ratio(self, question, specimen, seconds):
        """`question` and `specimen` are voice prints from voice.VoiceModel.prints, `seconds` the speech in the question."""
        a, to_a = self._prepare(question)
        b, to_b = self._prepare(specimen)
        # Our test recordings have the voices of some of these other people. Nobody may be compared with themselves.
        most = np.maximum.reduceat(np.maximum(to_a.mean(0), to_b.mean(0)), self.first)
        keep = np.repeat(most <= SAME, np.diff(np.append(self.first, to_a.shape[1])))
        near_a, near_b = (np.mean([np.sort(x[keep])[-CLOSEST:].mean() for x in to]) for to in (to_a, to_b))
        alike = np.mean([p @ q for p, q in zip(a, b)])
        # a sound that is like nobody else's must not make the support stronger than the test can show, so `low` is the least
        values = [alike, max(near_a, self.low), max(near_b, self.low), np.log(np.clip(seconds, SHORTEST, LONGEST)), 1.0]
        value = np.clip(np.exp(np.dot(self.weights, values)), LEAST, MOST)
        return float(f"{value:.2g}")                            # as it is shown, so the result always fits the number


def result(ratio, limits=(MATCH, NO_MATCH)):
    """Match, Not certain or No match."""
    if ratio is None:
        return "-"
    return "Match" if ratio >= limits[0] else "No match" if ratio < limits[1] else "Not certain"


def text(ratio):
    if ratio is None:
        return "-"
    if ratio >= MOST:
        return f"{MOST:,.0f} or more"
    if ratio <= LEAST:
        return f"{LEAST:g} or less"
    return f"{ratio:,.0f}" if ratio >= 10 else f"{ratio:g}"


def support(ratio):
    """The verbal scale of the ENFSI guideline for evaluative reporting (2015)."""
    if ratio is None:
        return "-"
    size = max(ratio, 1 / ratio)
    if size < 2:
        return "No support either way"
    words = "Weak" if size < 10 else "Moderate" if size < 100 else "Moderately strong"
    return f"{words} support for {'the same person' if ratio > 1 else 'different people'}"
