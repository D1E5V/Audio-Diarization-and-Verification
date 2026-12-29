# Version 5.7: percentages, fewer * and a tested limit for the √

Copy the files over 5.6 (or 5.4, 5.5). No new Python packages and no new model files compared with 5.6. Speakers, words and the likelihood ratio are the same as in 5.6.

What changed:

- **Percentages.** The result now shows the voice similarity (cosine) and the LPC match in percent next to the likelihood ratio. The likelihood ratio stays a plain number: it is not a percentage. Only the likelihood ratio decides.
- **Fewer `*`.** At most 3 of the 12 clue words can be marked (`asr.MOST_DOUBTFUL`); clearly heard words fill the other places. `WORD TALLY.docx` lists the doubtful words once, at the end, under WORDS TO CHECK BY LISTENING. No doubtful word is shown as certain. The price: a doubtful long word can lose its place to a clear short one, so a report can have fewer High words (test case 18: 7 instead of 12). `run_tests.py` expects this now.
- **The limit for the √ is now 12% for F1 and 8% for F2, F3 and F4, not 12% for all.** `formants.SETTINGS["match_tolerance"]` is now a list of four numbers, for F1 to F4, and `analysis_record.json` has the list too. If the app reads this setting, please change it.
- **Limits can be changed without new code:** `--formant-limit 12` or `--formant-limit 12 12 6 6` (percent), `--match 100`, `--no-match 0.1`. These are our best values until the laboratory gives its own.

Why these limits:

- Limit for the √ (version 5.7): 2,636 pairs of the same word in different sentences (Hindi, Marathi, English), 23 readers, with camera, CCTV and phone sound, other persons always of the same sex. With the limit chosen on half of the readers and tested on the other half, 8% was the best single limit both times: the LPC match was 57% for the same person and 44% for another person, against 72% and 62% with the earlier 12%. F1 keeps 12%, because a low F1 (about 300 Hz) can be measured 8% wrong when only the pitch of the voice differs. With 12% for F1 and 8% for F2 to F4, over all pairs, the LPC match was 61% for the same person and 49% for another person, as far apart as with 8% for all. Who the reader is was found by grouping voices, not given with the recordings. The difference between the same and another person is small with any limit, so the √ and the LPC match support a comparison but cannot decide it.
- Likelihood ratio: 100 and 0.1 stay. In 464 checks of whole recordings without the suspect, the highest value was 42. With a limit of 50 there would be 63 instead of 60 matches of 75, but almost no safety margin. In tests with 5 to 16 s of speech, 0.1 wrongly excludes the right person in 1.1 to 1.5% of the comparisons, and 0.2 in 1.4 to 2.4%.

Below is the text of 5.6, 5.5 and 5.4, for the app.

# Version 5.6: verification with a likelihood ratio

Copy the files over 5.5 (or 5.4). No new Python packages.

New files, which must be packed into the app:

- `rfsl_reports/likelihood.py`
- `models/voices.npz` (6 MB)

What changed:

- **The answer (Match, Not certain, No match) now comes from a likelihood ratio**, as step 12 of the specification asks for, not from the cosine similarity. Match: 100 or more. No match: below 0.1. Between them the examiner decides. Please remove the 0.45 and 0.60 limits from the app.
- Why: the cosine similarity depends on the kind of sound. In our tests two different people reached over 70% when both recordings were from a phone, and the right person only 50% when one was.
- Three voice models are used together, corrected for the kind of sound, and compared with about 300 other people.
- `--match` and `--no-match` are now likelihood ratios.
- Reports: the table in `LPC RESULTS_.docx` has the likelihood ratio and its meaning in words. The cosine similarity is still there.

For the app:

    from rfsl_reports import voice, likelihood
    model   = voice.VoiceModel("models/ecapa.onnx", ["models/voice2.onnx", "models/voice3.onnx", "models/voice4.onnx"])
    compare = likelihood.Likelihood("models/voices.npz")
    # sound: 16 kHz, mono, numbers from -1 to 1, only the speech of one person (diarize.extract with gap=0), 2 s or more
    ratio  = compare.ratio(model.prints(question), model.prints(specimen), len(question) / 16000)
    answer = likelihood.result(ratio)     # "Match", "Not certain" or "No match"
    likelihood.text(ratio), likelihood.support(ratio)     # to show on the screen

Show `likelihood.text(ratio)`, not a ring or a percentage: a likelihood ratio is not a percentage.

Measured results:

- Likelihood ratio (version 5.6), always on people who were not used to make the settings, and only against people of the same sex. 92 readers (Hindi, Marathi, English, Urdu, Punjabi, Odia, Telugu) with clean, camera, loud, crowd, CCTV and phone sound, and 223 English speakers recorded in real rooms (VOiCES), with another reading as the specimen:

  | Speech in the question | Right person: Match | Not certain | No match | Wrong person: Match | Not certain |
  |---|---|---|---|---|---|
  | 2 s | 47% | 49% | 3.6% | 0.02% | 36% |
  | 5 s | 63% | 36% | 1.5% | 0.01% | 25% |
  | 16 s, real rooms | 68% | 31% | 1.8% | under 0.01% | 13% |
  | 35 s | 66% | 34% | 0.2% | none | 12% |

  With a whole kind of sound (phone, crowd or far microphone) left out of the settings, a wrong person reached 100 in at most 0.2% of the comparisons. The specimens in this test were only 16 to 40 s long.
- Is the specimen speaker in the recording: 28 whole recordings of 30 to 45 minutes with 25 suspects whose voices were not used for the settings, from finding the speakers to the answer. Suspect in the recording (75 checks): 60 Match, 13 Not certain, 2 No match, never a match with the wrong speaker. Suspect not in it (464 checks, same sex as somebody in it): no Match, 199 Not certain, 265 No match. With the old limits of 60% and 45% it was 58, 11 and 6, and 3 wrong matches, 88 and 373. So the new answer is safer, but it says "Not certain" more often. These settings were made without the Odia and Telugu readers; the ones in the package also use them.

Below is the text of 5.5 and 5.4, for the app. The limits of 60% and 45% in it no longer apply.

# Version 5.5: better words, and the word tally

Copy the files over 5.4. No new Python packages. The speakers are found exactly as in 5.4.

New files, which must be packed into the app:

- `rfsl_reports/language.py`
- `models/language/words-hi.npz` (18 MB) and `models/language/words-mr.npz` (6 MB)

`rfsl_reports/lexicon.py` and `rfsl_reports/words.tsv.gz` are no longer used and can be deleted.

What changed:

- **Reports start again.** In 5.4 `make_reports.py` stopped with a TypeError at the start. Please do not use the 5.4 reports part.
- **Words.** For Hindi and Marathi, the letters heard are now combined with counts of which words normally follow each other. A piece with many doubtful words is read a second time in two halves.
- **Word tally.** New report `WORD TALLY.docx` and table `word_tally.csv`: every word said in both recordings, how often in each, and when, by priority (High 3 or more syllables, Medium 2, Low 1). For a screen in the app, use the `tally` part of `analysis_record.json`, or `asr.common_words(...)` and `asr.tally(...)`.
- **Correction.** Our earlier accuracy for Hindi (89%) and Marathi (77%) was too good: the old word list had been made with words of the test sentences in it. The new counts come from Wikipedia only.

Measured results:

- Words, on 306 sentences that were not used to choose settings. Wrong words of 100 (left out, added or different; spellings that sound the same count as right):

  | | Hindi | Marathi | English |
  |---|---|---|---|
  | All | 21 | 24 | 15 |
  | Clean | 13 | 13 | 4 |
  | Camera | 10 | 17 | 8 |
  | Camera, loud noise | 21 | 27 | 16 |
  | CCTV | 20 | 24 | 6 |
  | Phone | 19 | 25 | 28 |
  | Loud crowd | 43 | 36 | 28 |

  Without the language counts it was 28 for Hindi and 31 for Marathi. Of the words without `*`, 95% (Hindi), 90% (Marathi) and 96% (English) were right; of the words with `*`, 54%, 49% and 66%. The sentences are read aloud with added noise. Free talk in real recordings can be harder. The accuracy given with versions 3 to 5.4 (Hindi 89%, Marathi 77%) was too good, because the word list of those versions contained the words of the test sentences.
- Whole cases (version 5.5), four made-up cases of two 30-minute recordings, evidence with two speakers and the suspect. Wrong words of 100 in the evidence: Hindi 8, English 8, loud Hindi 15, Marathi 23; in the specimen: 11, 13, 7 and 33.
- Word tally on the same cases: of the 806 words that were really said on both sides, 665 were listed (Hindi 107 of 110, loud Hindi 95 of 108, English 252 of 296, Marathi 211 of 292). Of the 531 listed without `*`, 510 were right. Both counts were exact for 534 of the 665, and at most one off for 632. So the counts must be checked by listening before they are used.

Below is the text of 5.4, for the app.

# Version 5.4: speakers in long recordings, and joined audio per speaker

Copy the files over 5.1 or any older version. No new Python packages. Compared with 5.1, two files are new: `models/voice3.onnx` (26 MB) and `models/voice4.onnx` (71 MB). `rfsl_reports/near_voice.json` changed and must match `diarize.py`. Pack all of them into the app, or it will not start. Compared with 4.4, `near_voice.json` is also new. Compared with 3.3, `models/speech.onnx` and `models/voice2.onnx` are also new.

**Please use this `diarize.py` in the app.** The last build still used the original pyannote pipeline, which finds 4 speakers in test case 02 instead of 2.

## The two functions for the app

Both are in `separate_speakers.py`. Nothing needs a GPU or the internet.

    from separate_speakers import find_speakers, join_speaker
    from rfsl_reports import joined

    # 1. Diarization: run once per recording, keep the result
    found = find_speakers("recording.mp3")
    found["speakers"]      # {"SPEAKER_00": [(start, end), ...], ...} in seconds
    found["overlap"]       # two people at once
    found["overlap_of"]    # {"SPEAKER_00": [(start, end), ...]}, whose overlapping speech it is
    found["unclear"]       # too faint to give to anybody: the examiner should listen

    # 2. The "join this speaker's audio" button
    source = joined.Source("recording.mp3")
    parts  = join_speaker(source, found, "SPEAKER_00", "SPEAKER_00.wav", keep_overlap=False, pause=0.3)
    source.close()
    # parts: (start, end) in the recording and (start, end) in the joined file, for a table on the screen

Joining takes seconds, so the button can work for any speaker without finding the speakers again. The joined file keeps the sample rate and channels of the recording, and the sound is not changed. For the screen, a tick box "Keep parts where others also speak" (off at first) can set `keep_overlap`.

- If `found["speakers"]` is empty, the recording has no clear speech. Show that instead of a result.
- Errors: `separate_speakers.TooShort` (under half a second of audio); `ValueError` or `subprocess.CalledProcessError` if the file has no sound that can be opened.
- Load any audio or video file that FFmpeg can open.
- If the app saves results, save `diarize.VERSION` too and find the speakers again when it changes.

## What changed in the speakers

- New in 5.4: four voice models instead of two. This keeps similar voices apart better.
- New in 5.4: the voice models also help to decide whether a voice is a person near the microphone or part of a crowd. Version 5.1 counted many voices of real crowds as people, because the crowds in our older test recordings were artificial.
- New in 5.4: phone and CCTV sound (8 kHz) makes all voices more alike, and this is now corrected.
- New in 5.1: hears more of the speech, above all in phone recordings.
- New in 5.1: small decision trees (`near_voice.json`) decide whether a sound is a person near the microphone or background. They were trained on our test recordings.
- New in 5.1: a group is divided when the segmentation model keeps hearing two people in it, so similar voices are mixed less.
- New in 4.4: on Windows, recordings over 22 minutes gave wrong results, because a whole number got too big for 32 bits. Do not use 4.2 or 4.3.
- Since 4.3: MP3 files opened directly lost speech. The sound is now rounded to 16 bits first (`diarize.sixteen_bit`, done inside `Diarizer`).
- Engines, dogs, coughs and background crowds are mostly no longer counted as people.
- Voices are compared relative to the noise in the recording, so one person is not split into several.
- Two people with similar voices who answer each other are kept apart better.
- Long speech is measured in 20 s parts. Before, an hour of talk could use up all the memory.

## Test the app

1. Short kit: case 02 must be 2 speakers, 03 must be 3, 06 must be 2.
2. Long dataset: W01, W05, W07, W10 and V01 must give 3, 4, 3, 1 and 3 speakers.
3. Recordings P01 to P14 (normal mix) and Q01 to Q14 (hardest) are the newest final test, with new voices and new crowd recordings. The software was not adjusted on them.

   | | 5.1 | 5.4 | 5.4, files saved as MP3 |
   |---|---|---|---|
   | Normal mix (14): speaker count right | 10 | 13 | 12 |
   | Hardest (14): speaker count right | 4 | 10 | 9 |
   | Sentences given to the right person, of 912 | 812 | 857 | 854 |

   Known limits: with a loud real crowd, a crowd voice near the microphone can still be counted as a person (P06, Q02, Q07, Q09, Q11). In Q04 the count is right, but about one minute of crowd talk is in the joined audio of the four people, who speak for only 17 seconds together. The examiner should listen to the joined audio.

`RESULTS.xlsx` has our result for every recording, including the wrong ones. The app should give the same.

5.4 needs about 1.2 to 1.7 times as long as 5.1 (a 35-minute recording with a crowd: 73 seconds instead of 63 on our 4-core test machine).
