"""The three RFSL Nanded Word reports (spec section 4 and its template pages 7-9)."""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from . import likelihood

FONT, INDIC_FONT = "Cambria", "Nirmala UI"
CENTRE = WD_ALIGN_PARAGRAPH.CENTER


def _document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(1.9)
    sec.top_margin = sec.bottom_margin = Cm(1.8)
    style = doc.styles["Normal"]
    style.font.name, style.font.size = FONT, Pt(11)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:hAnsi", "w:eastAsia"):
        fonts.set(qn(a), FONT)
    fonts.set(qn("w:cs"), INDIC_FONT)
    style.paragraph_format.space_after = Pt(0)
    return doc


def _run(par, text, bold=False, underline=False, size=None):
    r = par.add_run(text)
    r.bold, r.underline = bold, underline
    if size:
        r.font.size = Pt(size)
    if any("\u0900" <= c <= "\u097f" for c in text):       # Hindi/Marathi needs the complex-script flags
        rpr = r._r.get_or_add_rPr()
        rpr.append(OxmlElement("w:cs"))
        lang = OxmlElement("w:lang")
        lang.set(qn("w:bidi"), "hi-IN")
        rpr.append(lang)
    return r


def _header(doc, title=None):
    for text, bold, underline in (("Regional Forensic Science Laboratories, Nanded-431601", True, False),
                                  ("Tape Authentication & Speaker Identification Division", False, False),
                                  (title, True, True)):
        if text:
            p = doc.add_paragraph()
            p.alignment = CENTRE
            p.paragraph_format.space_after = Pt(9)
            _run(p, text, bold, underline)


def _fields(doc, rows, gap=6):
    """Case fields in two borderless columns."""
    t = doc.add_table(rows=len(rows), cols=2)
    t.autofit = False
    for row, pair in zip(t.rows, rows):
        for cell, item, width in zip(row.cells, pair, (Cm(10.2), Cm(7))):
            cell.width = width
            if item:
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(gap)
                _run(p, item[0] + " ", True)
                _run(p, item[1] or "")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _cell(cell, text, bold=False, size=None):
    text = str(text)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = CENTRE
    _run(p, text, bold, size=size)


def _table(doc, rows, widths, height):
    t = doc.add_table(rows=rows, cols=len(widths), style="Table Grid")
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for col, w in zip(t.columns, widths):
        col.width = Cm(w)
    for row in t.rows:
        row.height = Cm(height)
        no_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(no_split)
        for cell, w in zip(row.cells, widths):
            cell.width = Cm(w)
    return t


def _repeat_header(table, rows):
    for r in table.rows[:rows]:
        h = OxmlElement("w:tblHeader")
        r._tr.get_or_add_trPr().append(h)


def _heading(doc, text, page_break=False):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(16), Pt(5)
    _run(p, text, True)


def _note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    _run(p, text, size=9)


def _simple_table(doc, header, rows, widths, size=10, height=0.7, mark=None):
    t = _table(doc, len(rows) + 1, widths, height)
    for cell, text in zip(t.rows[0].cells, header):
        _cell(cell, text, True, size)
    _repeat_header(t, 1)
    for i, row in enumerate(rows):
        for cell, text in zip(t.rows[i + 1].cells, row):
            _cell(cell, text, i == mark, size)
    for row in t.rows[:-1] if len(rows) <= 15 else t.rows[:1]:           # keep a short table on one page
        for cell in row.cells:
            cell.paragraphs[0].paragraph_format.keep_with_next = True
    return t


def hash_table(doc, hashes):
    """Digital fingerprints: if one byte of a file changes, its hash value changes."""
    _heading(doc, "HASH VALUES")
    t = _simple_table(doc, ("File", "Type", "Hash value"),
                      [(h["name"], kind, h[key]) for h in hashes for kind, key in (("SHA-256", "sha256"), ("MD5", "md5"))],
                      (4.6, 1.7, 11.1), 8, 0.6)
    for i in range(len(hashes)):
        a, b = t.cell(2 * i + 1, 0), t.cell(2 * i + 2, 0)
        b.paragraphs[0].clear()
        merged = a.merge(b)
        for extra in merged.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
    for cell in t.rows[-1].cells:
        cell.paragraphs[0].paragraph_format.keep_with_next = True
    _note(doc, "A hash value is the fingerprint of a file: if the file is changed in any way, the value changes.")


def priority_table(doc, words):
    _heading(doc, "CLUE WORDS BY PRIORITY")
    rule = {"High": "3 or more syllables", "Medium": "2 syllables", "Low": "1 syllable"}
    used = lambda level: ", ".join(_label(w) for w in words if w["priority"] == level and w["use"]) or "-"
    spare = lambda level: ", ".join(w["word"] for w in words if w["priority"] == level and not w["use"] and not w.get("check")) or "-"
    _simple_table(doc, ("Priority", "Word size", "Words used", "Found but not used"),
                  [(level, rule[level], used(level), spare(level)) for level in rule], (2.4, 4.0, 6.2, 4.8))
    left = sum(bool(w.get("check")) and not w["use"] for w in words)
    if left:
        _note(doc, f"{left} more words were found that a person must first check by listening. They are at the end of WORD TALLY.docx.")


def percent(v):
    """A score as a percentage. A cosine similarity below 0 means nothing in common, so it is shown as 0%."""
    return "-" if v is None else f"{max(v, 0):.1%}"


def lpc_share(score):
    return score["matched"] / score["measured"] if score.get("measured") else None


def verdict_text(scores, limits):
    """Is the specimen speaker one of the people in the question recording? Based on the likelihood ratio."""
    ranked = sorted((s for s in scores if s["ratio"] is not None), key=lambda s: -s["ratio"] - max(s["cosine"], 0) / 1e6)
    of = lambda s: likelihood.result(s["ratio"], limits)
    if not ranked:
        return "Not decided: there was too little speech to compare the voices."
    # A clear answer goes first. Without one, somebody who could still be the person goes before those who are not.
    top = next((s for s in ranked if of(s) == "Match"), None) or next((s for s in ranked if of(s) == "Not certain"), ranked[0])
    answer = of(top)
    people = f"{len(scores)} speakers were found" if len(scores) > 1 else "One speaker was found"
    value = f"likelihood ratio {likelihood.text(top['ratio'])}, voice similarity {percent(top['cosine'])}"
    if lpc_share(top) is not None:
        value += f", LPC match {percent(lpc_share(top))}"
    if answer == "No match":
        return (f"No match. {people} in the question recording, and for none of them the likelihood ratio reached "
                f"{limits[1]:g}. The closest was {top['speaker']} ({value}).")
    if answer == "Match":
        text = (f"Match: {top['speaker']}. {people} in the question recording, and {top['speaker']} is the closest to the specimen "
                f"voice ({value}). A match needs {limits[0]:g} or more.")
    else:
        text = (f"Not certain: {top['speaker']}. {people} in the question recording. The closest to the specimen voice was "
                f"{top['speaker']} ({value}), which is between {limits[1]:g} (no match below this) and {limits[0]:g} (match from here). "
                "This can be the same person or a similar voice, so the examiner must decide.")
    others = [f"{s['speaker']} (likelihood ratio {likelihood.text(s['ratio'])}, {of(s).lower()})" for s in ranked
              if s is not top and of(s) != "No match" and s["ratio"] > 1]
    if others:
        text += (f" Also possible: {', '.join(others)}. Listen to check whether this is the same person found twice, "
                 "or a similar voice.")
    return text


def score_tables(doc, scores, current, limits, combined):
    """Which speaker matches, the comparison of the voices per speaker, then LPC and cosine similarity together."""
    mark = next((i for i, s in enumerate(scores) if s["speaker"] == current), None) if len(scores) > 1 else None
    _heading(doc, "IS THE SPECIMEN SPEAKER IN THE QUESTION RECORDING?", page_break=True)
    p = doc.add_paragraph()
    first, rest = verdict_text(scores, limits).split(".", 1)
    _run(p, first + ".", True)
    _run(p, rest)
    _note(doc, "This is what the software measured, not proof of identity. An examiner must confirm it.")
    _heading(doc, "COMPARISON OF THE VOICES")
    _simple_table(doc, ("Question speaker", "Speech used", "Voice similarity (cosine)", "LPC match", "Likelihood ratio", "Meaning", "Result"),
                  [(s["speaker"], f"{s['seconds']:.1f} s", percent(s["cosine"]), percent(lpc_share(s)), likelihood.text(s["ratio"]),
                    likelihood.support(s["ratio"]), likelihood.result(s["ratio"], limits))
                   for s in scores], (3.0, 1.9, 2.5, 2.0, 2.4, 3.4, 2.2), mark=mark)
    _note(doc, f"Likelihood ratio: how many times more often such a voice comparison was found for the same person than for two "
               f"different people of the same sex, in tests with about 300 people. Match: {limits[0]:g} or more. No match: below "
               f"{limits[1]:g}. Between them the examiner must decide. "
               "It is not the chance that it is the same person: that also depends on the other evidence in the case.")
    _heading(doc, "LPC AND COSINE SIMILARITY TOGETHER")
    header = ["Question speaker", "Clue words", "LPC formants matched", "LPC match", "Cosine similarity"]
    rows = []
    for s in scores:
        share = lpc_share(s)
        row = [s["speaker"], str(s["words"]), f"{s['matched']} of {s['measured']}" if s["measured"] else "-",
               percent(share), percent(s["cosine"])]
        if combined:
            both = share is not None and s["cosine"] is not None
            row.append(percent((share + max(s["cosine"], 0)) / 2) if both else "-")
        rows.append(row)
    if combined:
        header.append("Average")
    _simple_table(doc, header, rows, (3.6, 2.2, 3.6, 2.4, 3.0, 2.6) if combined else (4.2, 2.6, 4.2, 3.0, 3.4), mark=mark)
    _note(doc, "LPC match is the share of formants that agree, out of those that could be measured steadily in both recordings. "
               "The cosine similarity compares the whole voice; 100% would be the very same recording. Neither percentage is "
               "the chance that it is the same person, or proof of identity. "
               "The result above does not use them: it uses the likelihood ratio."
               + (" The average is a plain average of the two, given for reference only." if combined else "")
               + (" The speaker in bold is the one this report is about." if mark is not None else ""))


def _label(w):
    return w["word"] + (" *" if w.get("check") else "")


def _check_note(doc, words):
    unsure = [w for w in words if w.get("check")]
    if unsure:
        _note(doc, "* The software is not certain of this word. A person must listen and confirm that it is the same word "
                   "in both recordings. " + "; ".join(f"{w['word']} ({w['check']})" for w in unsure) + ".")


def clock(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 60000:02d}:{ms % 60000 // 1000:02d}.{ms % 1000:03d}"


def duration_sheet(path, case, found, hashes):
    words = [w for w in found if w["use"]]
    doc = _document()
    _header(doc, "CLUE WORDS DURATION")
    _fields(doc, [[("ML CASE NO:", case["ml_case"]), ("C.R. No.:", case["cr_no"])],
                  [("Speaker:", case["speaker"]), ("Police Stn.:", case["police_station"])]], gap=2)
    n = max(12, len(words))
    t = _table(doc, n + 2, (1.1, 3.3, 2.2, 2.2, 2.2, 2.2, 2.2, 2.2), 0.76)
    _cell(t.cell(0, 0).merge(t.cell(1, 0)), "S.N.", True, 10)
    _cell(t.cell(0, 1).merge(t.cell(1, 1)), "Words", True, 10)
    _cell(t.cell(0, 2).merge(t.cell(0, 4)), case["question_label"], True, 10)
    _cell(t.cell(0, 5).merge(t.cell(0, 7)), case["specimen_label"], True, 10)
    for i, text in enumerate(("Start Point", "End Point", "Duration") * 2):
        _cell(t.cell(1, i + 2), text, True, 10)
    _repeat_header(t, 2)
    for i in range(n):
        cells = t.rows[i + 2].cells
        _cell(cells[0], str(i + 1), size=10)
        if i < len(words):
            w = words[i]
            _cell(cells[1], _label(w), size=11)
            for col, side in ((2, "question"), (5, "specimen")):
                a, b = w[side]["start"], w[side]["end"]
                for k, text in enumerate((clock(a), clock(b), f"{b - a:.3f} s")):
                    _cell(cells[col + k], text, size=10)
    _check_note(doc, words)
    priority_table(doc, found)
    hash_table(doc, hashes)
    doc.save(path)


RULE = {"High": "3 or more syllables", "Medium": "2 syllables", "Low": "1 syllable"}
SHOWN = 4                   # so many times of a word are written in the table; the CSV file has all of them


def word_tally(path, case, words, counts, seconds, hashes):
    """Which words are in both recordings, how often each was said in each, High priority first."""
    doc = _document()
    _header(doc, "WORD TALLY")
    _fields(doc, [[("ML CASE NO:", case["ml_case"]), ("C.R. No.:", case["cr_no"])],
                  [("Speaker:", case["speaker"]), ("Police Stn.:", case["police_station"])],
                  [("Question:", case["question_file"]), ("Control:", case["specimen_file"])]], gap=8)
    _heading(doc, "WORDS SAID IN BOTH RECORDINGS")
    total = lambda k: sum(c[k] for c in counts.values())
    rows = [(level, RULE[level], c["words"], c["sure"], c["question"], c["specimen"]) for level, c in counts.items()]
    _simple_table(doc, ("Priority", "Word size", "Different words", "Heard clearly in both", "Times said in question", "Times said in control"),
                  rows + [("Total", "", total("words"), total("sure"), total("question"), total("specimen"))], (2.2, 3.8, 2.7, 3.1, 2.8, 2.8))
    _note(doc, f"Speech compared: {seconds[0]:.0f} s in the question recording, {seconds[1]:.0f} s in the control recording. More speech "
               "gives more words in common. Words in common do not show that the speaker is the same person.")
    clear, doubtful = ([w for w in words if bool(w.get("check")) == unsure] for unsure in (False, True))
    _heading(doc, "WORDS HEARD CLEARLY" if doubtful else "EACH WORD")
    when = lambda said: ", ".join(clock(x["start"])[:-4] for x in said[:SHOWN]) + (f" and {len(said) - SHOWN} more" if len(said) > SHOWN else "")
    each = lambda some, first: _simple_table(
        doc, ("S.N.", "Word", "Priority", "Question: times", "Control: times", "When in question", "When in control"),
        [(i, w["word"], w["priority"], len(w["said"]["question"]), len(w["said"]["specimen"]),
          when(w["said"]["question"]), when(w["said"]["specimen"])) for i, w in enumerate(some, first)] or [("-",) * 7],
        (1.1, 3.2, 1.9, 1.9, 1.9, 3.7, 3.7), size=9)
    each(clear, 1)
    if doubtful:
        _heading(doc, f"WORDS TO CHECK BY LISTENING (*): {len(doubtful)} OF {len(words)}")
        _note(doc, "The software is not certain of these words. A person must listen and confirm that it is the same word in both "
                   "recordings before it is used. The reason for each word is in clue_words.csv.")
        each(doubtful, len(clear) + 1)
    hash_table(doc, hashes)
    doc.save(path)


def formant_history(path, case, words, hashes):
    doc = _document()
    _header(doc)
    _fields(doc, [[("ML CASE NO:", case["ml_case"]), ("C.R. No.:", case["cr_no"])],
                  [("Type of Analysis:", "Formant History"), ("Police Stn.:", case["police_station"])],
                  [("Speaker:", case["speaker"]), None]], gap=8)
    for label, key in (("Question:", "question_file"), ("Control:", "specimen_file")):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(8)
        _run(p, label + " ", True)
        _run(p, case[key])
    t = _table(doc, len(words) + 2, (5.4, 1.8, 1.8, 1.8, 1.8), 0.85)
    _cell(t.cell(0, 0).merge(t.cell(1, 0)), "Clue Words", True)
    _cell(t.cell(0, 1).merge(t.cell(0, 4)), "Formants Frequency", True)
    for k in range(4):
        _cell(t.cell(1, k + 1), f"F{k + 1}", True)
    _repeat_header(t, 2)
    for i, w in enumerate(words):
        cells = t.rows[i + 2].cells
        _cell(cells[0], _label(w))
        for k, h in enumerate(w["lpc"]["history"]):
            _cell(cells[k + 1], "\u221a" if h["tick"] else "-")
    _check_note(doc, words)
    hash_table(doc, hashes)
    doc.save(path)


def lpc_results(path, case, words, hashes, scores, limits, combined=False):
    doc = _document()
    _header(doc)
    _fields(doc, [[("ML CASE NO:", case["ml_case"]), ("C.R. No.:", case["cr_no"])],
                  [("Type of Analysis:", "LPC Result"), ("Police Stn.:", case["police_station"])],
                  [("Speaker:", case["speaker"]), None],
                  [("Question:", case["question_file"]), ("Control:", case["specimen_file"])]], gap=6)
    for i, w in enumerate(words):
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.page_break_before = i % 2 == 1   # one word under the case header, then two a page
        _run(p, "Word: ")
        _run(p, _label(w), True)
        t = _table(doc, 6, (4.2, 4.2, 4.2, 4.2), 0.5)
        _cell(t.cell(0, 0).merge(t.cell(0, 1)), f"Question - {case['question_exhibit']}")
        _cell(t.cell(0, 2).merge(t.cell(0, 3)), f"Control - {case['specimen_exhibit']}")
        for k, text in enumerate(("Formants (Hz)", "Bandwidth (Hz)") * 2):
            _cell(t.cell(1, k), text)
        show = lambda v: "-" if v is None else str(v)
        for k in range(4):
            q, c = w["lpc"]["question"][k], w["lpc"]["control"][k]
            for col, text in enumerate((f"F{k + 1}: {show(q['hz'])}", f"B{k + 1}: {show(q['bandwidth_hz'])}",
                                        f"F{k + 1}: {show(c['hz'])}", f"B{k + 1}: {show(c['bandwidth_hz'])}")):
                _cell(t.cell(k + 2, col), text)
        for row in t.rows:
            for cell in row.cells:
                cell.paragraphs[0].paragraph_format.keep_with_next = True
        p = doc.add_paragraph()
        p.alignment = CENTRE
        p.paragraph_format.space_before = Pt(6)
        p.add_run().add_picture(w["figure"], width=Cm(16.8))
    _check_note(doc, words)
    score_tables(doc, scores, case["question_speaker"], limits, combined)
    hash_table(doc, hashes)
    doc.save(path)
