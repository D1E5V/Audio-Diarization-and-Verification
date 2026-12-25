"""Finds how many people speak and who speaks when, with nothing to set by hand.

pyannote's segmentation model marks speech, speaker changes and overlapping speech.
The project's ECAPA model then groups the pieces by voice.
"""
import numpy as np

SR = 16000
WINDOW, STEP = 10.0, 5.0        # seconds; only the middle of each window is used
SAME_VOICE = 0.25               # two groups are joined while their pieces are, on average, at least this similar
LEAST_SPEECH = 2.0              # seconds; a smaller group is put with the nearest voice
FEW = (10.0, 0.12, 0.25)        # a voice with under 10 s and under 12% of the speech joins one this similar to it
PIECE = 2.5                     # longest piece that is judged on its own
CLASSES = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))


class Diarizer:
    def __init__(self, segmentation, voice_model):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(segmentation), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.voice = voice_model

    def regions(self, y16):
        """Stretches with exactly one voice, cut wherever the voice may change, and stretches where voices overlap."""
        size, step = int(WINDOW * SR), int(STEP * SR)
        side = (size - step) // 2
        padded = np.pad(y16, (side, size))
        out, overlap, end = [], [], len(y16) / SR
        for a in range(0, len(y16), step):
            x = padded[a:a + size].astype(np.float32)
            best = self.session.run(None, {self.input: x[None, None]})[0][0].argmax(1)
            times = (a - side) / SR + (np.arange(len(best) + 1)) * WINDOW / len(best)
            low, high = a / SR, min((a + step) / SR, end)
            edges = [0, *(np.flatnonzero(np.diff(best)) + 1), len(best)]
            for i, j in zip(edges, edges[1:]):
                s, e = float(max(times[i], low)), float(min(times[j], high))
                if len(CLASSES[best[i]]) == 1 and e - s >= 0.1:
                    out.append((s, e))
                elif len(CLASSES[best[i]]) == 2 and e > s:
                    overlap.append((s, e))
        return out, overlap

    def pieces(self, y16):
        """The one-voice stretches in short pieces with a voice print each, and the overlapping stretches."""
        out = []
        regions, overlap = self.regions(y16)
        for a, b in regions:
            n = max(1, round((b - a) / PIECE))
            for k in range(n):
                s, e = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                if b - a < 0.3:
                    out.append((s, e, None))
                    continue
                mid = (s + e) / 2                               # judge at least 1.5 s where the region allows it
                p, q = max(a, min(s, mid - 0.75)), min(b, max(e, mid + 0.75))
                out.append((s, e, self.voice.embed(y16[int(p * SR):int(q * SR)])))
        return out, overlap

    def turns(self, y16):
        """{"SPEAKER_00": [(start, end), ...], ...}, numbered in the order they first speak. Overlap is left out."""
        pieces, overlap = self.pieces(y16)
        judged = [p for p in pieces if p[2] is not None]
        if not judged:
            return {"SPEAKER_00": _join([p[:2] for p in pieces])} if pieces else {}
        labels = group(np.array([p[2] for p in judged]), np.array([p[1] - p[0] for p in judged]))
        middle = np.array([(p[0] + p[1]) / 2 for p in judged])
        found = {}
        for s, e, voice in pieces:                              # very short pieces follow their neighbour
            label = labels[int(np.abs(middle - (s + e) / 2).argmin())]
            if voice is None and np.abs(middle - (s + e) / 2).min() > 2:
                continue
            found.setdefault(int(label), []).append((s, e))
        ordered = sorted((_join(t) for t in found.values()), key=lambda t: t[0])
        return {f"SPEAKER_{i:02d}": t for i, t in enumerate(_widen(ordered, overlap, len(y16) / SR))}


def _unit(x):
    return x / np.linalg.norm(x)


def group(voices, seconds):
    """Average-linkage grouping, then every piece moves to the voice it is closest to."""
    weight = np.minimum(seconds, PIECE)
    labels = np.arange(len(voices))
    total = weight.copy()
    link = (voices @ voices.T) * np.outer(weight, weight)        # sums, so that joining two groups is an addition
    alive = list(range(len(voices)))
    while len(alive) > 1:
        mean = link[np.ix_(alive, alive)] / np.outer(total[alive], total[alive])
        np.fill_diagonal(mean, -9)
        i, j = np.unravel_index(mean.argmax(), mean.shape)
        if mean[i, j] < SAME_VOICE:
            break
        a, b = alive[i], alive[j]
        link[a] += link[b]
        link[:, a] += link[:, b]
        total[a] += total[b]
        labels[labels == b] = a
        alive.remove(b)
    labels = np.unique(labels, return_inverse=True)[1]
    for _ in range(10):
        size = np.bincount(labels, weight)
        if size.max() < LEAST_SPEECH:                            # hardly any speech: treat as one voice
            return np.zeros(len(voices), int)
        centre = np.array([_unit((voices[labels == k] * weight[labels == k, None]).sum(0)) for k in range(len(size))])
        near = voices @ centre.T
        near[:, size < LEAST_SPEECH] = -9
        new = np.unique(near.argmax(1), return_inverse=True)[1]
        if len(new) == len(labels) and (new == labels).all():
            break
        labels = new
    while labels.max() > 0:                                      # long recordings: put leftover bits with their speaker
        size = np.bincount(labels, weight)
        centre = np.array([_unit((voices[labels == k] * weight[labels == k, None]).sum(0)) for k in range(len(size))])
        near = centre @ centre.T
        np.fill_diagonal(near, -9)
        near[(size >= FEW[0]) | (size >= FEW[1] * size.sum())] = -9
        a, b = np.unravel_index(near.argmax(), near.shape)
        if near[a, b] < FEW[2]:
            break
        labels = np.unique(np.where(labels == a, b, labels), return_inverse=True)[1]
    return labels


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
