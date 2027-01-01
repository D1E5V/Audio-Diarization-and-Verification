# Version 5.9: the right sentence for the right speaker

Copy the files over 5.8 (or 5.4 to 5.7). No new Python packages and no new model files compared with 5.8. There is one new file: `rfsl_reports/second_pass.py`.

## 1. What was wrong

The laboratory found the right number of speakers but sentences with the wrong person. We could repeat it: when people answer each other quickly, the first pass misses the change of speaker, and a short sentence goes to the person before or after.

## 2. What is new

After the speakers are found, the program goes through the speech a second time:

1. It makes a voice profile of each speaker from the moments that are surely theirs.
2. It compares a short window (1 and 1.5 s) with every profile, every 0.5 s.
3. It finds the most likely order of speakers for the whole recording together (Viterbi), so a short noise cannot change the speaker.
4. It makes the profiles again from the better result and repeats the steps.
5. A clearly different voice that fits nobody becomes a new speaker, and the steps are done again. It must be clear speech near the microphone, about 3 s or more, at two or more places. So noise and crowds do not become a speaker.
6. What is not sure is marked "unclear, please listen".

## 3. What the app must do

**If the app calls `find_speakers` or `Diarizer.analyse` from our code**, the second pass is already inside. Nothing more is needed for it, but give the faster voice print as the last argument where the app makes the `Diarizer` itself:

    finder = diarize.Diarizer(segmentation, speech, model.together, model.quick)      # model.quick is new

**If the app uses its own code to give sentences to speakers** (for example from the times of the words), please use the times in `found["speakers"]` instead. Otherwise the mistakes stay.

**Show the "unclear" parts.** This was asked for by Vidushi:

- They are in `found["unclear"]`, in `speakers.json` under `"unclear"` (start and end in seconds), and in `timeline.csv` as `unclear, please listen`. The names are the same as in 5.8.
- Show them in the timeline in a colour of their own, such as grey, with the start and end time and the text "unclear, please listen".
- Let the examiner click a part to play it.
- Do not count them as a speaker, and do not put them in the joined audio of a speaker.
- List them in the diarization report too. `make_reports.py` writes them in the transcript under NOT WRITTEN DOWN.

**How to check the app:** run `2speakers_Marathi_44100Hz_10min.mp3`. It must find 2 speakers, and the times must match `timeline.csv` from `separate_speakers.py`. If they do not, the app is not using the new code. Results saved by 5.8 are not used again, because the version is saved with them.

## 4. Measured results

Final test: 12 new recordings of 30 minutes with quick talk, with voices that were not used to make the program (Gujarati, Kannada, English), phone, CCTV and loud crowd sound among them.

| | 5.8 | 5.9 |
|---|---|---|
| Number of speakers right | 10 of 12 | 11 of 12 |
| Sentences with the right person (1,091) | 971 | 1,022 |
| Sentences with the wrong person | 82 | 24 |
| Sentences with nobody, or only partly | 38 | 45 |

- While this test was running, one rule was corrected because of an older recording (P03, faint sounds that were given to a speaker). The table is for the corrected version, and the count and the sentences were the same with both.
- Older recordings with slower talk (P01 to P14, Q01 to Q14): number of speakers right in 23 of 28 (5.8: 22), sentences with the right person 860 of 912 (5.8: 856), with the wrong person 13 (5.8: 23).
- For a test, one speaker was hidden from the program in 41 cases. It found this speaker again every time.
- Most of the sentences that are still wrong are short, or two people speak at once.
- These are made-up recordings. Real ones can give different results, so an examiner must listen before relying on a sentence.
- Time: a 10-minute recording with 6 minutes of quick talk took 1.6 minutes on our test machine with 4 cores.

Below is the text of 5.8 to 5.4, for the app.

# Version 5.8: sampling rate, hash values and clear errors

Copy the files over 5.7 (or 5.4 to 5.6). No new Python packages and no new model files compared with 5.7.

## 1. The error on the laboratory's computer

> Stopped during decode. Decoded audio exceeds the integer PCM range. Export stopped.

This message is not from our code, and we have not seen the app's code or the file, so this is **our best explanation, not confirmed**: the sound was more than 1.0 (100%) after decoding, and the app stops instead of turning it down. The sampling rate alone does not cause this. Two normal things do:

- **Stereo mixed to mono in float.** FFmpeg's `-ac 1` can make it up to 1.41 times louder when input and output are both float (an MP3 or AAC decoded to `f32le`). In our test, a stereo MP3 with a peak of 0.78 came out as 1.10, and one with 0.97 as 1.37.
- **Loud MP3 or AAC.** The decoder can go a little over 1.0 even without mixing.

What the app must do:

- Mix by the plain average of the channels, not with `-ac 1`.
- If the highest peak is above 1.0, turn the whole recording down (`y * 0.999 / peak`). Never stop, and do not cut the peaks off.

The easiest way is to use our two functions, which do both:

    from rfsl_reports import audio, joined
    y, rate = audio.load("any file")          # mono float, always 22,050 Hz, never over 1.0
    source  = joined.Source("any file")       # for the joined audio: all channels, 22,050 Hz

Our own code used `-ac 1` until 5.7. It did not stop, but the loudest parts of a loud stereo MP3 were cut off. This is fixed.

**How to test the app:** a loud stereo MP3 at 44.1 kHz, such as one from a Sony recorder, must go through to the end.

## 2. Recordings from 8 to 96 kHz, converted to 22,050 Hz

- A recording outside 8,000 to 96,000 Hz is not processed. The user gets error E03, with the rate of the file.
- **The user can choose another rate** for the saved audio, from 8,000 to 96,000 Hz: `joined.Source(path, rate)`, or `--rate` in `separate_speakers.py`. In the app, use a field with 22,050 as the first value. `audio.RATES` has the lowest and the highest.
- The chosen rate must only change the saved audio. Finding the speakers, the words and the measurements must stay as they are, so that the result does not depend on it. `make_reports.py` always uses 22,050 and 11,025 Hz, as steps 9 and 10 of the specification ask for.
- A rate above that of the recording gives a bigger file, but no new sound. A rate below 16,000 Hz takes away sound that an examiner may need (such as s and sh).
- `audio.load` makes a 22,050 Hz working copy of every recording, also of those below that rate. The joined audio is saved at 22,050 Hz, 16 bit. The original file is never changed, and its hash value is that of the original.
- The models still get 16,000 Hz, made from this copy inside our code (`audio.resample(y, rate, 16000)`). They were trained on that rate, so please do not give them 22,050 Hz.
- A recording made at 8,000 Hz does not get better by this: nothing above 4,000 Hz was recorded.

## 3. Hash values in .txt files

All have the SHA-256, the MD5 and the size.

| File | What is in it |
|---|---|
| `SPEAKER_00_hash.txt` | the joined audio of this speaker, `SPEAKER_00.wav` |
| `SPEAKER_00_parts/hashes.txt` | each single part of this speaker, `part_001.wav` and so on, with its time in the recording |
| `hashes.txt` | the recording as received, and the joined audio of all speakers |

The single parts are new files. For the app:

    from separate_speakers import join_speaker, save_parts
    parts = join_speaker(source, found, "SPEAKER_00", folder / "SPEAKER_00.wav")
    save_parts(source, parts, folder / "SPEAKER_00_parts", "SPEAKER_00")        # the files and their hashes.txt
    audio.write_hashes(folder / "SPEAKER_00_hash.txt", [("JOINED AUDIO OF SPEAKER_00", [("SPEAKER_00", folder / "SPEAKER_00.wav")])])

If the app writes the audio itself, it must make the hash value after the last change to the file. If it saves the audio again in another way or at another rate, the hash value is different.

`make_reports.py` also saves a `hashes.txt`, with both recordings and the joined audio of each speaker.

## 4. Errors that say what is wrong

Every error now shows a code, the step that failed, what is wrong and what to do. The technical details go to `errors.log`, in the program folder. The new file is `rfsl_reports/errors.py`.

    ERROR E02: Not a recording that can be opened
      Step:          Opening the recording
      What is wrong: FFmpeg could not open the file: a.wav: Invalid data found when processing input
      What to do:    Play the file in a media player. If it does not play there, copy it again ...

| Code | Meaning |
|---|---|
| E01 | File not found |
| E02 | Not a recording that can be opened |
| E03 | Sampling rate not accepted |
| E04 | Recording too short |
| E05 | No speech found |
| E06 | A part of the program is missing or damaged |
| E07 | Not enough memory |
| E08 | The disk is full |
| E09 | A file or folder cannot be read or saved (often because it is open in Word) |
| E10 | Something in the settings or the word list is not right |
| E99 | Unexpected error |

For the app, put this around every button that starts work:

    from rfsl_reports import errors
    try:
        errors.at("Opening the recording")          # say which step begins, before each step
        ...
        errors.at("Saving the joined audio")
        ...
    except Exception as error:
        problem = errors.explain(error)             # works for our errors and for all others
        errors.save(problem, folder / "errors.log", version="the version of the app")
        messagebox.showerror(f"{problem.code}: {problem.kind}", problem.text())

- `find_speakers` already names its own steps.
- `explain` also understands errors from the app's own code. An error it does not know becomes E99, with its technical name, so nothing is hidden.
- An empty `except:` that hides an error must not be used: the examiner would not know that a result is incomplete.
- `errors.log` has names of files and folders of the case. It stays on the computer; nothing is sent.
- `separate_speakers.TooShort` still works. For a file that cannot be opened, catch `errors.Problem` now (it is also a `ValueError`), not `subprocess.CalledProcessError`.

## Measured results

- Speakers, compared with 5.4 to 5.7, on the 28 recordings of the final test: normal mix, count right in 13 of 14 (as before) and 499 of 523 sentences with the right person (as before). Hardest, count right in 9 of 14 (before 10) and 357 of 389 sentences (before 358). The one that changed is Q04, with one speaker too many. These files have 16,000 Hz, so they are now converted to 22,050 Hz and back for the models. That takes away only a little above 7,000 Hz, but Q04 was a close call. Please update the expected answer for Q04 if you test the app with it: 5 speakers.
- The five quick recordings: exactly as before, 5 of 5 and 162 of 163 sentences.
- Six of these recordings saved as loud stereo MP3 (44,100 Hz, 192 kb/s, as from the Sony recorder): count right in 5 of 6, 162 of 168 sentences. None stopped.
- Sound of 8,000, 11,025, 16,000, 22,050, 32,000, 44,100, 48,000, 88,200 and 96,000 Hz: the working copy has the same sound, level and times. One hour of stereo at 96,000 Hz opens in about 9 seconds and needs about 0.7 GB of memory.
- Short kit: the same answers as 5.7 in all 18 cases.

Below is the text of 5.7 to 5.4, for the app.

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

Joining takes seconds, so the button can work for any speaker without finding the speakers again. Since 5.8 the joined file is 22,050 Hz (or the rate the user chose), 16 bit, with the channels of the recording. For the screen, a tick box "Keep parts where others also speak" (off at first) can set `keep_overlap`.

- If `found["speakers"]` is empty, the recording has no clear speech. Show that instead of a result.
- Errors: see version 5.8 above.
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
