"""Hindi and Marathi words in English letters, the way people type them (प्रदूषण = pradushan)."""
import re
import unicodedata

CONSONANT = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
                     "k kh g gh n ch chh j jh n t th d dh n t th d dh n p ph b bh m y r l v sh sh s h l".split()))
DOTTED = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f", "य": "y"}
SIGN = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
        "ॅ": "e", "ॉ": "o"}
VOWEL = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o",
         "औ": "au", "ऍ": "e", "ऑ": "o", "ॲ": "a"}
USUAL = {"में": "mein", "मैं": "main", "हूँ": "hoon", "हूं": "hoon", "नहीं": "nahin", "आणि": "ani", "तुम": "tum", "हम": "hum"}
VIRAMA, NUKTA = "\u094d", "\u093c"


def _parts(word):
    """[consonants, vowel or None (unwritten "a"), nasal, visarga] for each written syllable."""
    out, cluster, i = [], [], 0
    while i < len(word):
        c = word[i]
        if c in CONSONANT:
            dotted = word[i + 1:i + 2] == NUKTA
            i += 1 + dotted
            cluster.append(DOTTED.get(c, CONSONANT[c]) if dotted else CONSONANT[c])
            nxt = word[i:i + 1]
            if nxt == VIRAMA:
                i += 1
                if i < len(word):
                    continue
                out.append([cluster, "", "", ""])
            elif nxt and nxt in SIGN:
                if nxt == "ॉ" and cluster[-1] == "ph":
                    cluster[-1] = "f"
                out.append([cluster, SIGN[nxt], "", ""])
                i += 1
            else:
                out.append([cluster, None, "", ""])
            cluster = []
            continue
        if c in VOWEL:
            out.append([[], VOWEL[c], "", ""])
        elif c in "ंँ" and out:
            out[-1][2] = "n"
        elif c == "ः" and out:
            out[-1][3] = "h"
        elif "०" <= c <= "९":
            out.append([[str(ord(c) - ord("०"))], "", "", ""])
        i += 1
    return out


def _drop_silent(parts):
    """Take out the written "a" that nobody says: कर = kar, सबसे = sabse."""
    n = len(parts)
    spoken = [p[1] != "" for p in parts]
    ends_ra_ya = n > 1 and len(parts[-1][0]) > 1 and parts[-1][0][-1] in ("r", "y", "v")      # महाराष्ट्र, राज्य
    if n > 1 and parts[-1][1] is None and not parts[-1][2] and not ends_ra_ya:
        spoken[-1] = False
    for i in range(n - 2, 0, -1):
        if (parts[i][1] is None and not parts[i][2] and len(parts[i][0]) == 1 and len(parts[i + 1][0]) == 1
                and spoken[i + 1] and spoken[i - 1]):
            spoken[i] = False
    return spoken


def _word(word):
    if word in USUAL:
        return USUAL[word]
    parts = _parts(word)
    spoken = _drop_silent(parts)
    out = ""
    for i, (cluster, vowel, nasal, h) in enumerate(parts):
        text = "".join(cluster).replace("jn", "gy").replace("chchh", "chh")
        if spoken[i]:
            v = "a" if vowel is None else vowel
            if v == "a" and vowel == "a" and sum(spoken) == 1 and len(parts) > 1:
                v = "aa"                                  # काम = kaam, so that it differs from कम = kam
            text += v
        if nasal:
            after = parts[i + 1][0][:1] if i + 1 < len(parts) else []
            text += "m" if after and after[0][0] in "pbm" else "n"
        out += text + h
    return out


def romanise(text):
    """Any text; words already in English letters stay as they are."""
    text = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", re.sub("[\u0900-\u097f]+", lambda m: _word(m.group()), text))
