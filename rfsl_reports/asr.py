"""Word recognition and timing for Hindi, Marathi and English (wav2vec2-style CTC model)."""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile

from . import language
from .audio import SR_WORDS, resample
from .roman import romanise

HOP = 320 / 16000          # seconds per CTC frame
FRAME_CENTRE = 200 / 16000
BLANK = 0
LONGEST_START, LONGEST_END = 0.2, 0.35      # seconds a word may reach before its first and after its last letter
OTHER_SCRIPT = 0.03        # how much the model may prefer another script before it is asked again
ENGLISH_FIT = -2.5         # average letter score below which the English model's words are not used
SPLIT_FROM = 6.0           # seconds; a piece at least this long can be read again in two halves
TOO_DOUBTFUL = 0.4         # if more than this share of its words is doubtful
MOST_DOUBTFUL = 3          # of the clue words, so many may be marked for listening; clearly heard words fill the other places
UNSURE = 0.90              # words recognised with less confidence than this are marked for listening


class Heard(list):
    """The words of one track, plus the model's letter scores, so that other spellings can be tested on the sound."""
    scores = times = None


class Recogniser:
    def __init__(self, model_dir, threads=0):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(f"{model_dir}/model.int8.onnx", opts,
                                            providers=["CPUExecutionProvider"])
        self.hindi = soundfile.read(Path(__file__).with_name("hindi_start.wav"))[0]
        self.other_script = []          # per part: how far the model still wanted another script (0 is good)
        self.tokens = {}
        with open(f"{model_dir}/tokens.txt", encoding="utf-8") as f:
            for line in f.read().split("\n"):
                if line:
                    text, idx = line.rsplit(" ", 1)
                    self.tokens[int(idx)] = text or " "
        # Only Devanagari and Latin output is allowed, so Hindi is never written in another script.
        self.blocked = np.array([not self._allowed(i, self.tokens.get(i, "")) for i in range(max(self.tokens) + 1)])
        self.kept = np.where(~self.blocked)[0]
        self.letters = {self.tokens.get(int(k), ""): i for i, k in enumerate(self.kept)}

    @staticmethod
    def _allowed(i, text):
        if i == BLANK:
            return True
        if i <= 3:
            return False
        return all(c in " '-" or "\u0900" <= c <= "\u097f" or c in "\u200c\u200d" or (c.isascii() and c.isalnum())
                   for c in text)

    def _scores(self, y16):
        """Letter scores, written in Devanagari or English letters.

        The model picks a script by itself, and now and then writes Hindi in Urdu letters. Then a little silence, or a
        few seconds of Hindi, is put in front so that it chooses again. That part is cut off the result.
        """
        best = None
        for speech, silence in ((False, 0), (False, 0.2), (True, 0.3), (True, 1.0)):
            front = np.zeros(int(silence * 16000))
            if speech:
                front = np.concatenate([self.hindi / self.hindi.std() * y16.std(), front])
            x = np.concatenate([front, y16])
            x = (x - x.mean()) / (x.std() + 1e-7)
            logits = self.session.run(None, {"x": x[None].astype(np.float32)})[0][0].astype(np.float64)[round(len(front) / 320):]
            top = logits.max(1)
            logits[:, self.blocked[:logits.shape[1]]] = -1e9
            other_script = float((top - logits.max(1)).mean())
            if best is None or other_script < best[0]:
                best = (other_script, logits)
            if other_script < OTHER_SCRIPT:
                break
        self.other_script.append(round(best[0], 3))
        return best[1]

    def log_probs(self, y16):
        logits = self._scores(y16)
        logits -= logits.max(1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(1, keepdims=True))

    def _raw_words(self, y16, offset, keep=None):
        if len(y16) < 1600:
            return []
        lp = self.log_probs(y16)
        if keep is not None:
            part = lp[:, self.kept].astype(np.float32)
            keep.append((part - part.max(1, keepdims=True), offset + np.arange(len(lp)) * HOP + FRAME_CENTRE))
        best, words, cur, prev = lp.argmax(1), [], None, BLANK
        for i, k in enumerate(best):
            if k != prev and k != BLANK:
                text = self.tokens[int(k)]
                if text == " ":
                    cur = None
                else:
                    if cur is None:
                        cur = {"text": "", "first": i, "conf": []}
                        words.append(cur)
                    cur["text"] += text
                    cur["conf"].append(float(np.exp(lp[i, k])))
            if k != BLANK and cur is not None and self.tokens[int(k)] != " ":
                cur["last"] = i
            prev = k
        return [{"text": w["text"], "first": offset + w["first"] * HOP + FRAME_CENTRE,
                 "last": offset + w["last"] * HOP + FRAME_CENTRE,
                 "confidence": float(np.mean(w["conf"]))} for w in words]

    def text(self, y, sr):
        return " ".join(w["text"] for w in self._raw_words(resample(y, sr, 16000), 0.0))

    def words(self, y22, languages=(), english=None, speech=None, progress=None):
        """Transcribe a 22,050 Hz track. Returns words with start/end in seconds.

        `english` is a second recogniser for the parts spoken in English; `languages` are the Hindi and Marathi word counts.
        `speech` is a list of (start, end) in seconds: only these parts are read, which saves the hours that a long
        recording with little talk would take, and keeps words from being "heard" in noise.
        `progress` is called with the share that is done.
        """
        y16 = resample(y22, SR_WORDS, 16000)
        words, keep, heard = [], [], Heard()
        stretches = [(0, len(y16))] if speech is None else [(int(a * 16000), int(b * 16000)) for a, b in with_room(speech, len(y16) / 16000)]
        total, done = max(sum(b - a for a, b in stretches), 1), 0
        for first, last in stretches:
            words = []
            for a, b in _chunks(y16[first:last], 16000):
                a, b = a + first, b + first
                part, _, scores = self._read(y16[a:b], a / 16000, languages)
                if english is not None and mostly_english(part) and scores:
                    joined = tuple(np.concatenate(x) for x in zip(*scores))
                    part = self._english(english, y16[a:b], joined) or part
                keep += scores
                words += part
                done += b - a
                if progress:
                    progress(done / total)
            # Word edges are found from the loudness of this stretch only, because the noise changes in a long recording.
            at = first / 16000
            near = [{**w, "first": w["first"] - at, "last": w["last"] - at} for w in words]
            for w in _place_boundaries(near, y22[int(at * SR_WORDS):int(last / 16000 * SR_WORDS)]):
                heard.append({**w, **{k: round(w[k] + at, 3) if k in ("start", "end") else w[k] + at for k in ("first", "last", "start", "end")}})
        if keep:
            heard.scores = np.concatenate([k[0] for k in keep])
            heard.times = np.concatenate([k[1] for k in keep])
        return heard

    def _read(self, y16, offset, languages, again=True):
        """The words of one piece, how well they fit (sound and language together), and the letter scores.

        Now and then the recogniser loses its way and drops letters or a whole sentence. So a piece with many doubtful
        words is also read in two halves, and the reading that fits best is kept.
        """
        keep = []
        words, fit = self._raw_words(y16, offset, keep), 0.0
        if not words or not languages or mostly_english(words):
            return words, fit, keep
        words, fit = self._likely(languages, words, keep[-1])
        if again and len(y16) >= SPLIT_FROM * 16000 and np.mean([bool(doubt(w)) for w in words]) > TOO_DOUBTFUL:
            middle, around = len(y16) // 2, int(1.8 * 16000)
            env = np.convolve(y16[middle - around:middle + around] ** 2, np.ones(3200) / 3200, "same")
            cut = middle - around + int(env.argmin())
            a = self._read(y16[:cut], offset, languages, False)
            b = self._read(y16[cut:], offset + cut / 16000, languages, False)
            if a[0] and b[0] and a[1] and b[1] and a[1] + b[1] > fit:
                return a[0] + b[0], a[1] + b[1], a[2] + b[2]
        return words, fit, keep

    def _likely(self, languages, raw, scores):
        """The words that fit both the sound and the language, timed, and their score. `raw` are the words by sound alone."""
        part = Heard()
        part.scores, part.times = scores
        letters = ["" if k == BLANK else self.tokens[int(k)] for k in self.kept]
        (texts, score), counts = max(((language.decode(part.scores, letters, c, normalise), c) for c in languages), key=lambda f: f[0][1])
        out = []
        for text, a, b in texts:
            if not normalise(text):
                continue
            first, last = float(part.times[a]), float(part.times[b])
            near = [w for w in raw if w["first"] < last + 0.03 and w["last"] > first - 0.03]
            word = {"text": text, "first": first, "last": last}
            by_sound = "".join(w["text"] for w in near)
            if spoken(by_sound) == spoken(text):
                word["confidence"] = min(w["confidence"] for w in near)
            else:                                              # the language changed what the sound alone gave
                word["confidence"] = min([UNSURE - 0.01] + [w["confidence"] for w in near])
                word["heard"] = by_sound or text
            if normalise(text) not in counts.number:
                word["unlisted"] = True
            out.append(word)
        # Where the sound is unclear the language can prefer to say nothing. What was heard there is kept, to be checked.
        for w in raw:
            covered = sum(max(0.0, min(w["last"], o["last"]) - max(w["first"], o["first"]) + 0.02) for o in out)
            if covered <= 0 and len(normalise(w["text"])) > 1:
                out.append({**w, "kept": True, "confidence": min(w["confidence"], UNSURE - 0.01), "unlisted": normalise(w["text"]) not in counts.number})
        return sorted(out, key=lambda w: w["first"]), score

    def _english(self, english, y16, scores):
        """The English recogniser's words, timed with this model. None if they do not fit the sound."""
        part = Heard()
        part.scores, part.times = scores
        written = [w for w in (re.sub("[^a-z0-9']", "", w.replace("\u2019", "'")).strip("'") for w in english.text(y16).lower().split()) if w]
        texts = [normalise(w) for w in written]
        placed = self.align(part, texts, 0, len(part.times)) if texts else None
        if not placed or np.mean([p[2] for p in placed]) < ENGLISH_FIT:
            return None
        return [{"text": t, "first": float(part.times[a]), "last": float(part.times[b]),
                 "confidence": float(np.exp(fit)), "source": "english"} for t, (a, b, fit) in zip(written, placed)]

    def align(self, heard, texts, a, b):
        """Fits a known list of words to the sound between two frames. Returns first/last frame and fit of each word."""
        letters, owner = [], []
        for n, w in enumerate(texts):
            known = [self.letters[c] for c in w if c in self.letters]
            if not known:
                return None
            if letters and " " in self.letters:
                letters.append(self.letters[" "])
                owner.append(-1)
            letters += known
            owner += [n] * len(known)
        blank = int(np.where(self.kept == BLANK)[0][0])
        states = [blank] + [x for c in letters for x in (c, blank)]
        if b - a < len(letters):
            return None
        emit = heard.scores[a:b, states].astype(np.float64)
        skip = np.array([i % 2 == 1 and i >= 3 and states[i] != states[i - 2] for i in range(len(states))])
        value = np.full(len(states), -1e9)
        value[:2] = emit[0, :2]
        moves = np.zeros((len(emit), len(states)), np.int8)
        for t in range(1, len(emit)):
            options = np.stack([value, np.concatenate([[-1e9], value[:-1]]),
                                np.where(skip, np.concatenate([[-1e9, -1e9], value[:-2]]), -1e9)])
            moves[t] = options.argmax(0)
            value = options.max(0) + emit[t]
        s = len(states) - (1 if value[-1] >= value[-2] else 2)
        found = [[None, None, 0.0, 0] for _ in texts]
        for t in range(len(emit) - 1, -1, -1):
            if s % 2 == 1 and owner[(s - 1) // 2] >= 0:
                f = found[owner[(s - 1) // 2]]
                f[0], f[1] = a + t, a + t if f[1] is None else f[1]
                f[2] += emit[t, s]
                f[3] += 1
            s -= int(moves[t, s])
        return [(f[0], f[1], f[2] / max(f[3], 1)) for f in found]

    def fit(self, heard, text, a, b):
        """How well `text` explains all the sound between two frames (0 is a perfect fit)."""
        letters = [self.letters[c] for c in text if c in self.letters]
        if not letters or b - a < len(letters):
            return -1e9
        blank = int(np.where(self.kept == BLANK)[0][0])
        states = [blank] + [x for c in letters for x in (c, blank)]
        emit = heard.scores[a:b, states].astype(np.float64)
        if " " in self.letters:                                # a word gap may fall at either end
            gap = heard.scores[a:b, self.letters[" "]]
            emit[:, 0], emit[:, -1] = np.maximum(emit[:, 0], gap), np.maximum(emit[:, -1], gap)
        skip = np.array([i % 2 == 1 and i >= 3 and states[i] != states[i - 2] for i in range(len(states))])
        value = np.full(len(states), -1e9)
        value[:2] = emit[0, :2]
        for t in range(1, len(emit)):
            step = np.concatenate([[-1e9], value[:-1]])
            jump = np.where(skip, np.concatenate([[-1e9, -1e9], value[:-2]]), -1e9)
            value = np.maximum(np.maximum(value, step), jump) + emit[t]
        return float(max(value[-1], value[-2]))

    def spot(self, heard, text, near=None):
        """Where `text` fits the sound best, and how well: 0 is a perfect fit, -4 per letter is a poor one."""
        letters = [self.letters[c] for c in text if c in self.letters and c != " "]
        if heard.scores is None or not letters:
            return -99.0, 0.0, 0.0
        size = 2 * len(letters) - 1                            # letter, blank, letter, blank ... letter
        blank = int(np.where(self.kept == BLANK)[0][0])
        a, b = (0, len(heard.times)) if near is None else np.searchsorted(heard.times, near)
        if b - a < len(letters):
            return -99.0, 0.0, 0.0
        emit = heard.scores[a:b, [letters[i // 2] if i % 2 == 0 else blank for i in range(size)]]
        skip = np.array([i >= 2 and i % 2 == 0 and letters[i // 2] != letters[i // 2 - 1] for i in range(size)])
        value, begin, rows = np.full(size, -1e9), np.zeros(size, int), np.arange(size)
        best = (-1e9, 0, 0)
        for t in range(len(emit)):
            step = np.concatenate([[-1e9], value[:-1]])
            jump = np.where(skip, np.concatenate([[-1e9, -1e9], value])[:size], -1e9)
            options = np.stack([value, step, jump])
            pick = options.argmax(0)
            begin = np.stack([begin, np.concatenate([[0], begin[:-1]]), np.concatenate([[0, 0], begin])[:size]])[pick, rows]
            value = options.max(0)
            if value[0] < 0:
                value[0], begin[0] = 0.0, t
            value = value + emit[t]
            if value[-1] > best[0]:
                best = (value[-1], begin[-1], t)
        return float(best[0] / len(letters)), float(heard.times[a + best[1]]), float(heard.times[a + best[2]])


class EnglishRecogniser:
    """Whisper large-v3 turbo, used only where the main model hears English."""

    def __init__(self, folder, threads=4):
        import sherpa_onnx
        self.model = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=f"{folder}/turbo-encoder.int8.onnx", decoder=f"{folder}/turbo-decoder.int8.onnx",
            tokens=f"{folder}/turbo-tokens.txt", language="en", task="transcribe", num_threads=threads)

    def text(self, y16):
        s = self.model.create_stream()
        s.set_option("max_tokens_per_second", "10")
        s.set_option("max_context_tokens", "440")
        s.accept_waveform(16000, np.asarray(y16, np.float32))
        self.model.decode_stream(s)
        return s.result.text


def english_recogniser(folder):
    """The English model if it has been downloaded; without it the main model does the English too."""
    if not Path(folder, "turbo-encoder.int8.onnx").exists():
        print("  The English model is not in " + str(folder) + ", so English words will be less accurate (see README).")
        return None
    try:
        return EnglishRecogniser(folder)
    except ImportError:
        print("  sherpa-onnx is not installed, so English words will be less accurate. Run: python -m pip install -r requirements.txt")
        return None


def mostly_english(words):
    latin = sum(len(w["text"]) for w in words if re.search("[a-z]", w["text"].lower()))
    return latin > 0.7 * max(sum(len(w["text"]) for w in words), 1)


def with_room(speech, end, room=0.3, pause=1.5):
    """The speech stretches with a little room; those with a short pause between them stay together."""
    out = []
    for a, b in sorted(speech):
        a, b = max(0.0, a - room), min(end, b + room)
        if out and a - out[-1][1] <= pause:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def _chunks(y, sr, low=12, high=20):
    """Cut long audio at its quietest points so that no word is split."""
    out, a = [], 0
    while len(y) - a > high * sr:
        env = np.convolve(y[a + low * sr:a + high * sr] ** 2, np.ones(sr // 5) / (sr // 5), "same")
        b = a + low * sr + int(env.argmin())
        out.append((a, b))
        a = b
    return out + [(a, len(y))]


def _place_boundaries(words, y):
    """The CTC model marks where letters are heard, not where a word starts and ends.

    Between two words the boundary goes to the quietest point; if there is a pause,
    each word is trimmed back to where its own sound stops.
    """
    if not words:
        return []
    hop = SR_WORDS // 200                                   # 5 ms energy envelope
    win = hop * 3
    padded = np.pad(y, (win // 2, win))
    env = np.array([np.sqrt(np.mean(padded[i:i + win] ** 2)) for i in range(0, len(y), hop)])
    db = 20 * np.log10(env + 1e-7)
    floor = np.percentile(db, 5)
    quiet = min(floor + 0.25 * (np.percentile(db, 95) - floor), np.percentile(db, 95) - 20)
    quiet = max(quiet, floor + 3)
    idx = lambda t: int(np.clip(t * SR_WORDS / hop, 0, len(db) - 1))
    sec = lambda i: i * hop / SR_WORDS

    def edge(frm, limit, step):
        """Walk from inside a word to its edge: 3 quiet frames in a row, or the limit."""
        i = frm
        while i != limit:
            ahead = [i + step * k for k in range(1, 4) if 0 <= i + step * k < len(db)]
            if not ahead or all(db[j] < quiet for j in ahead):
                break
            i += step
        return i

    end = len(y) / SR_WORDS
    cuts = []
    for w, nxt in zip(words, words[1:]):
        a, b = idx(w["last"]), idx(nxt["first"])
        # The last letter is still sounding just after its peak, so leave it 30 ms if there is room.
        a2 = min(a + 6, b)
        cuts.append(a2 + int(np.argmin(db[a2:b + 1])))
    lows = [idx(max(0, words[0]["first"] - 0.4))] + cuts
    highs = cuts + [idx(min(end, words[-1]["last"] + 0.6))]
    out = []
    for w, lo, hi in zip(words, lows, highs):
        # A hesitation the model leaves out ("hai ... umm") must not be counted as part of the word.
        lo, hi = max(lo, min(idx(w["first"]), idx(w["first"] - LONGEST_START))), min(hi, max(idx(w["last"]), idx(w["last"] + LONGEST_END)))
        s, e = edge(idx(w["first"]), lo, -1), edge(idx(w["last"]), hi, 1)
        out.append({**w, "start": round(sec(s), 3), "end": round(min(sec(e if e == hi else e + 1), end), 3)})
    return out


@lru_cache(maxsize=None)
def normalise(word):
    """Spelling variants that sound the same are treated as the same word."""
    w = unicodedata.normalize("NFD", word.lower())
    w = w.replace("\u093c", "").replace("\u0901", "\u0902")   # nukta; chandrabindu -> anusvara
    return re.sub(r"[^\w\u0900-\u097f]", "", unicodedata.normalize("NFC", w))


@lru_cache(maxsize=None)
def spoken(word):
    """How a word sounds, in English letters: long and short i and u, and a nasal vowel, are written in many ways."""
    w = normalise(word).replace("\u0902", "").replace("\u0940", "\u093f").replace("\u0942", "\u0941")
    return romanise(w)


KEEP = ("text", "heard", "unlisted", "confidence", "start", "end")      # what a clue word remembers
LISTED = 1.5               # advantage of a spelling from the word list when two spellings are paired
PRIORITIES = ("High", "Medium", "Low")


@lru_cache(maxsize=None)
def syllables(word):
    """Spoken syllables: महत्वपूर्ण = 4, बहुत = ब-हुत = 2, कर = 1; English is counted by its vowel sounds.

    Devanagari writes a silent "a" after many consonants. It is not spoken at the end of a
    word (कर = kar), nor between two spoken vowels (सबसे = sab-se).
    """
    w = normalise(word)
    if not re.search("[\u0900-\u097f]", w):
        n = len(re.findall("[aeiouy]+", w))
        if n > 1 and w.endswith("e") and not w.endswith(("le", "ee")):
            n -= 1
        return max(n, 1)
    parts = re.findall("((?:[\u0915-\u0939]\u094d)*)([\u0904-\u0914]|[\u0915-\u0939]([\u093e-\u094c]?)(?!\u094d))", w)
    conjunct = [bool(p[0]) for p in parts]
    written = [bool(p[2]) or p[1] <= "\u0914" for p in parts]           # vowel is written, so it is spoken
    spoken = [True] * len(parts)
    if len(parts) > 1 and not written[-1]:
        spoken[-1] = False
    for i in range(len(parts) - 2, 0, -1):
        if not written[i] and not conjunct[i] and not conjunct[i + 1] and spoken[i + 1]:
            spoken[i] = False
    return max(sum(spoken), 1)


def priority(word):
    """Long words carry more of the voice: 3 or more syllables is High, 2 is Medium, 1 is Low."""
    return PRIORITIES[3 - min(syllables(word), 3)]


def by_priority(pairs):
    """High first, then Medium, then Low. Inside each group the words that need no check come first, then longer, then clearer ones."""
    clear = lambda p: min(p[s].get("confidence") or 0 for s in ("question", "specimen"))
    return sorted(pairs, key=lambda p: (PRIORITIES.index(p["priority"]), bool(p.get("check")), -syllables(p.get("script") or p["word"]), -clear(p)))


# Letters the recogniser often mixes up. Pairs in SAME are nearly the same sound; letters in one NEAR group are close.
SAME = {frozenset(p) for p in ("िी", "ुू", "ेै", "ोौ", "शष", "सश", "नण", "नं", "मं", "रड", "तट", "दड", "थठ", "धढ", "कख", "गघ",
                               "चछ", "जझ", "टठ", "डढ", "तथ", "दध", "पफ", "बभ", "बव", "इई", "उऊ", "एऐ", "ओऔ")}
NEAR = ("कखगघ", "चछजझ", "टठडढतथदध", "पफबभव", "शषसछ", "नणमंञङ", "यज", "रलडळ", "िी", "ुू", "ेैय", "ोौव", "ाो", "ृर",
        "aeiouy", "bp", "td", "kgcq", "szc", "fv", "vw", "mn", "lr")
MATRAS = "ािीुूृेैोौॅॉ"


def drop_cost(c):
    """Price of a letter that is missing on one side."""
    return 0.4 if c in "ांं्यहh" else 0.5 if c in MATRAS or c in "aeiouy" else 1.0


@lru_cache(maxsize=None)
def swap_cost(x, y):
    if x == y:
        return 0.0
    if frozenset((x, y)) in SAME:
        return 0.3
    return 0.6 if any(x in g and y in g for g in NEAR) else 1.0


def spelling_distance(a, b):
    """0 = same spelling, 1 = nothing in common. Letters that sound alike cost less."""
    drop, swap = drop_cost, swap_cost
    d = np.zeros((len(a) + 1, len(b) + 1))
    d[1:, 0] = np.cumsum([drop(c) for c in a])
    d[0, 1:] = np.cumsum([drop(c) for c in b])
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            d[i + 1, j + 1] = min(d[i, j] + swap(x, y), d[i, j + 1] + drop(x), d[i + 1, j] + drop(y))
    # A different last vowel usually means a different word (दूसरे / दूसरी), so it costs extra.
    a, b = a.rstrip("ं"), b.rstrip("ं")
    x, y = a[-1:], b[-1:]
    if a[:-1] == b[:-1] and x != y and x in MATRAS and y in MATRAS and frozenset((x, y)) not in SAME:
        return 1.0
    ending = 0.15 if x != y and frozenset((x, y)) not in SAME and (x in MATRAS or y in MATRAS) else 0.0
    return float(d[-1, -1] / max(len(a), len(b), 1) + ending)


@lru_cache(maxsize=None)
def consonants(word):
    return re.sub("[\u0904-\u0914\u093e-\u094d\u0902aeiou]", "", word)


def _with_joined(words):
    """The words, plus neighbours joined together, because the recogniser sometimes splits one word in two."""
    singles = [dict(w, joined=False) for w in words]
    pairs = [{"text": a["text"] + b["text"], "start": a["start"], "end": b["end"], "joined": True,
              "confidence": min(a["confidence"], b["confidence"])}
             for a, b in zip(words, words[1:]) if b["start"] - a["end"] < 0.06]
    return singles + pairs


def similar_words(question, specimen, recogniser, taken, min_duration):
    """Pairs whose spelling differs a little but where each spelling also fits the sound of the other recording.

    Only the letters are tested, never how alike the two voices sound.
    """
    def pool(words):
        out, often = [], {}
        for w in sorted(_with_joined(words), key=lambda w: -w["confidence"]):
            key = normalise(w["text"])
            n = syllables(key)
            if w["end"] - w["start"] >= min_duration and key not in taken and len(key) >= 3 and (n >= 3 or not w["joined"]):
                often[key] = often.get(key, 0) + 1
                if often[key] <= 3:                              # the three clearest times a word is said are enough
                    out.append((key, w, n))
        return out

    cache, distances = {}, {}

    def fit(heard, text, there):
        """How well a spelling fits a recording, looking a few seconds either side of the word `there`."""
        k = (id(heard), text, there["start"])
        if k not in cache:
            cache[k] = recogniser.spot(heard, text, (there["start"] - 6, there["end"] + 6))
        return cache[k]

    def forms(w):
        """The corrected spelling and the one first heard: a correction can go wrong in one recording only."""
        return [w["text"]] + ([w["heard"]] if w.get("heard") else [])

    inside = lambda spot, w: min(spot[2], w["end"]) - max(spot[1], w["start"]) > 0.3 * (spot[2] - spot[1]) - 0.02

    def agree(tq, ts, q, s):
        """None, or how far apart two spellings are when each also fits the sound of the other recording."""
        kq, ks = normalise(tq), normalise(ts)
        if len(kq) < 3 or len(ks) < 3 or abs(len(kq) - len(ks)) > 0.6 * max(len(kq), len(ks)):
            return None
        if (kq, ks) not in distances:
            distances[kq, ks] = spelling_distance(kq, ks)
        distance = distances[kq, ks]
        short = min(syllables(kq), syllables(ks)) < 2
        joined = q["joined"] or s["joined"]
        same_frame = consonants(kq) == consonants(ks)             # ठाइंड / ठंड: only the vowels differ
        if distance > (0.2 if joined else (0.3 if same_frame else 0.2) if short else 0.4):
            return None
        in_s, in_q = fit(specimen, tq, s), fit(question, ts, q)
        if not (inside(in_s, s) and inside(in_q, q)):
            return None
        low, high = sorted((in_s[0], in_q[0]))
        if (distance <= 0.15 or same_frame) and not joined:
            fits = low > (-3.0 if short else -4.0) and high > -2.0          # nearly the same spelling needs less proof
        else:
            fits = low > (-1.5 if short else -2.5) and high > -1.0
        return distance - 0.1 * (in_s[0] + in_q[0]) if fits else None

    def best_name(q, s):
        """The spelling that fits both recordings best; one from the word list is preferred."""
        listed = {w["text"] for w in (q, s) if not w.get("unlisted") and not w["joined"]}
        return max(dict.fromkeys(forms(q) + forms(s)),
                   key=lambda t: fit(question, t, q)[0] + fit(specimen, t, s)[0] + (LISTED if t in listed else 0))

    options = []
    for _, q, _ in pool(question):
        for _, s, _ in pool(specimen):
            if q["joined"] and s["joined"] or not (q.get("unlisted") or s.get("unlisted")):
                continue                                       # two listed words are two words: parivar / parivaron
            found = [d for tq in forms(q) for ts in forms(s) if (d := agree(tq, ts, q, s)) is not None]
            if found:
                options.append((min(found), q, s, best_name(q, s)))
    pairs, used = [], []
    clash = lambda side, w: any(o[side]["start"] < w["end"] - 0.02 and w["start"] < o[side]["end"] - 0.02 for o in used)
    names = set()
    for _, q, s, name in sorted(options, key=lambda o: o[0]):
        keys = {normalise(q["text"]), normalise(s["text"])}
        if names & keys or clash("question", q) or clash("specimen", s):
            continue
        names |= keys
        q, s = ({k: w[k] for k in KEEP if k in w} for w in (q, s))
        used.append({"question": q, "specimen": s})
        pair = {"word": name, "question": q, "specimen": s}
        if normalise(q["text"]) != normalise(s["text"]):
            tq, ts = romanise(q["text"]), romanise(s["text"])
            pair["check"] = f"question: {tq}, specimen: {ts}" if tq != ts else "sounded a little different in the two recordings"
        pairs.append(pair)
    return pairs


def common_words(question, specimen, limit=12, min_duration=0.12, recogniser=None):
    """All words spoken in both tracks, with how often, chosen without looking at how similar the voices sound.

    Spellings that sound the same (कि / की) count as one word. A word said several times is represented by the time
    it was heard most clearly, with the same spelling on both sides if there is one. `said` has every time it was said.
    The first `limit` words in priority order are marked for use. With a recogniser, a word that is not in the word
    list is also paired with one spelled a little differently, and marked in `check` for a person to confirm.
    """
    def group(words):
        found = {}
        for w in words:
            if normalise(w["text"]):
                found.setdefault(spoken(w["text"]), []).append(w)
        return found

    long_enough = lambda words: [w for w in words if w["end"] - w["start"] >= min_duration]
    clearest = lambda words: max(words, key=lambda w: w["confidence"])
    slim = lambda w: {k: w[k] for k in KEEP if k in w}
    q, s = group(question), group(specimen)
    pairs = []
    for k in q:
        a, b = long_enough(q[k]), long_enough(s.get(k, []))
        if not a or not b:
            continue
        both = {normalise(w["text"]) for w in a} & {normalise(w["text"]) for w in b}
        options = [[clearest([w for w in side if normalise(w["text"]) == t]) for side in (a, b)] for t in sorted(both)]
        x, y = max(options, key=lambda o: min(w["confidence"] for w in o)) if options else (clearest(a), clearest(b))
        pairs.append({"word": x["text"], "question": slim(x), "specimen": slim(y)})
    if recogniser is not None:
        taken = {normalise(w["text"]) for k in q if k in s for w in q[k] + s[k]}
        pairs += similar_words(question, specimen, recogniser, taken, min_duration)
    for p in pairs:
        p["said"] = {side: every_time(p[side]["text"], words, p[side]) for side, words in (("question", q), ("specimen", s))}
        p["priority"] = priority(p["word"])
        p["script"], p["word"] = p["word"], romanise(p["word"])
        p["check"] = p.get("check") or "; ".join(
            f"{side}: {why}" for side in ("question", "specimen") if (why := doubt(p[side])))
    pairs, seen, doubtful = by_priority(pairs), set(), 0
    for p in pairs:                                              # two words can still look the same in English letters
        p["use"] = len(seen) < limit and p["word"] not in seen and (not p["check"] or doubtful < MOST_DOUBTFUL)
        if p["use"]:
            seen.add(p["word"])
            doubtful += bool(p["check"])
    return pairs


def every_time(text, words, known):
    """All the times a word was said. `words` are lists by how they sound; `known` is used if the word is not in them."""
    return [{"start": w["start"], "end": w["end"], "check": w.get("check", doubt(w))} for w in words.get(spoken(text), [])] or [
        {"start": known["start"], "end": known["end"], "check": "added by hand or joined"}]


def tally(pairs):
    """{priority: {words, sure, question, specimen}}: shared words, those that need no check, and how often they were said."""
    out = {level: {"words": 0, "sure": 0, "question": 0, "specimen": 0} for level in PRIORITIES}
    for p in pairs:
        row = out[p["priority"]]
        row["words"] += 1
        row["sure"] += not p["check"]
        for side in ("question", "specimen"):
            row[side] += len(p["said"][side])
    return out


def doubt(w):
    """Why a person should listen to this word, or nothing."""
    if w.get("heard") and romanise(w["heard"]) != romanise(w["text"]):
        return f"sounded like {romanise(w['heard'])}"
    if w.get("heard") or w["confidence"] < UNSURE:
        return "not heard clearly"
    return "not in the word list" if w.get("unlisted") else ""
