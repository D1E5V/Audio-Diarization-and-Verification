# RFSL Nanded report generator

Creates the three Word reports in section 4 of the workflow specification, and a tally of the shared words, from one question recording and one specimen recording:

- `Final clueword duration sheet.docx`: start, end and duration of each clue word, timed at 22,050 Hz
- `WORD TALLY.docx`: every word said in both recordings, with its priority, how often it was said in each, and when
- `FORMANT HISTORY PATTERN.docx`: ticks for F1 to F4 per clue word
- `LPC RESULTS_.docx`: F1 to F4 and bandwidths per clue word at 11,025 Hz, with the 3-panel figure

The LPC report also ends with a cosine similarity table and a table that shows LPC and cosine similarity together. The duration sheet also lists the clue words by priority. All of them show the hash values of the files.

## Setup (Python 3.11, FFmpeg installed, 8 GB of memory or more, no GPU needed)

    pip install -r requirements.txt
    curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12.tar.bz2
    curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-turbo.tar.bz2
    mkdir -p models/asr-1b models/english
    tar xjf sherpa-onnx-omnilingual-asr-*-1B-*.tar.bz2 -C models/asr-1b --strip-components 1
    tar xjf sherpa-onnx-whisper-turbo.tar.bz2 -C models/english --strip-components 1

`models/ecapa.onnx` is the project's own ECAPA-TDNN voice model, `models/segmentation.onnx` is the pyannote segmentation 3.0 model, `models/speech.onnx` is the Silero speech detector and `models/voice2.onnx`, `voice3.onnx` and `voice4.onnx` are the WeSpeaker ResNet34, ERes2Net and ERes2NetV2 voice models. `models/language` has the Hindi and Marathi word counts, and `models/voices.npz` the settings and the other people's voice prints for the likelihood ratio. None needs PyTorch. After setup everything runs offline.

## Use

    python make_reports.py --question question.wav --specimen specimen.wav \
        --ml-case "..." --cr-no "..." --police-station "..." --speaker "..." --out case1

**Speakers.** The software finds by itself how many people speak in the question recording. With one speaker the three reports go straight into `case1`. With more, overlapping speech is left out and each speaker gets a folder, such as `case1/SPEAKER_00`, with their own three reports. Clue-word times then refer to the separated track in that speaker's `working` folder. The specimen recording must contain only the known speaker; a note appears if it seems to have more.

**Sampling rate.** Recordings from 8,000 to 96,000 Hz can be used. Each one is converted to a working copy of 22,050 Hz, and the joined audio of each speaker is saved at that rate. `separate_speakers.py --rate 44100` saves it at another rate, from 8,000 to 96,000 Hz; the speakers found stay the same. A recording that is too loud is turned down as a whole, not cut off. The original file is never changed.

**Hash values.** `hashes.txt` has the SHA-256 and MD5 of the recordings as received and of the joined audio of each speaker. `separate_speakers.py` also saves every single part as its own file, with the hash values in `SPEAKER_00_parts/hashes.txt`, and `SPEAKER_00_hash.txt` next to each joined audio.

**Errors.** Every error shows a code, the step that failed, what is wrong and what to do. The technical details are added to `errors.log` in this folder. It has names of files of the case, so look at it before you send it to anybody.

**Long recordings.** Recordings of an hour and more are fine, also when only a few sentences are spoken. In recordings over 2 minutes only the parts with speech are written down. Audio and video files in any format that FFmpeg reads are accepted. The end of `transcript.txt` lists the places that were not written down, because two people speak at once or the speech is faint: listen to those.

**Is the specimen speaker in the recording?** The answer is printed at the end and is in every `LPC RESULTS_.docx`: which speaker matches, or that none does.

**Words.** Everything is written in English letters, whatever the language (प्रदूषण = pradushan). `transcript.txt` shows who said what and when.

**Then check the words.** Open `clue_words.csv`, listen to each word, and correct the words, times (in seconds) or priority. Set `use` to `yes` or `no` to choose words. Save it as CSV, then run the same command again with `--words case1` added. The reports are rebuilt from the checked list.

A `*` marks a word the software is not certain of: it was not heard clearly, the language model changed it, it is not in the word list, or it was spelled differently in the two recordings. The `check` column says which. Listen to it first. If it is right, empty its `check` cell and the mark goes away; if not, correct it or set `use` to `no`. If a word is missing, `heard_words.csv` shows what the software heard in each recording, with times, so it can be added to `clue_words.csv` by hand.

Other options: `--max-words 12`, `--match 100`, `--no-match 0.1` (likelihood ratios), `--average` (adds a plain average of LPC match and cosine similarity).

`analysis_record.json` holds the file hashes, settings, transcripts, all measurements and the reason for every `-`.

## Only the speakers: who speaks when, and one audio file per speaker

    python separate_speakers.py recording.mp3

This needs neither a specimen nor the speech-to-text models. The results are in `speakers/recording`:

- `SPEAKER_00.wav`: everything this speaker says, joined in time order, with 0.3 s of silence between the parts. The sound itself is not changed. `SPEAKER_00_parts.csv` says where each part is in the recording.
- `timeline.csv`: who speaks when, with overlapping speech and the parts marked "unclear, please listen": speech that is too faint, or that fits no speaker clearly. These are given to nobody and are not counted as a speaker.
- `speakers.json` and `speakers.rttm`: the same for other software.

Parts where two people speak at once are left out of the joined audio. Add `--keep-overlap` to keep them, `--speaker SPEAKER_00` for one speaker only, or `--pause 0` for no silence. The speakers are found once; running the command again with other options uses the saved result.

`python run_speaker_tests.py` runs recordings of the long dataset and compares the speakers with the correct answers.

## How values are chosen

- **Speech to text**: Omnilingual ASR 1B for Hindi, Marathi and mixed speech. Parts it hears as English are written by Whisper large-v3 turbo. For Hindi and Marathi, the letters heard are combined with counts of which words normally follow each other, made from Wikipedia (`models/language`). A word outside the list is still possible if the sound supports it. A piece with many doubtful words is read a second time in two halves, and the better reading is kept.
- **Speakers**: the segmentation model finds speech and speaker changes. The Silero detector removes noises that sound like speech. Background talk (a crowd, a far television) is recognised by small decision trees, mostly from its even loudness, and left out. The ECAPA and ResNet34 models together group the pieces by voice, compared with how alike the pieces of one voice are in this recording, so noise does not split a person in two. Two similar voices that the segmentation model hears side by side are kept apart. Then `second_pass.py` goes through the speech again: a voice profile is made for each speaker, windows of 1 and 1.5 s are compared with every profile every 0.5 s, and the most likely order of speakers is found for the whole recording (Viterbi). A profile with two different voices is divided, and a clear voice that fits nobody becomes a new speaker. What fits two speakers almost equally, or is a different voice that is not surely a person near the microphone, is marked as unclear.
- **Match**: decided on the likelihood ratio: how many times more often such a comparison was found for the same person than for two different people of the same sex. 100 or more is Match, below 0.1 is No match, and between them the examiner must decide (`rfsl_reports/likelihood.py`). The voice prints of three models (ECAPA, ResNet34, ERes2Net) are first corrected for what the kind of sound (phone, camera, crowd, room) changes in them, and both recordings are also compared with the voices of about 300 other people. If one of these people is almost surely the person compared (as in our own test recordings), that voice is left out. Values above 1,000 or below 0.01 are not claimed, because the test had too few people to prove them. The words follow the ENFSI scale (weak, moderate, moderately strong support). The ratio is not the chance that it is the same person: that also depends on the other evidence.
- **Clue words**: words recognised in both tracks. Spellings that sound the same (कि and की, यहाँ and यहा) are one word. A word that is not in the word list may be paired with a slightly different spelling if each spelling also fits the sound of the other recording; this pair is marked `*`. Different forms (parivar, parivaron) are different words. Where a word is repeated, the time it was heard most clearly is used. Acoustic similarity is never used to choose.
- **Word tally**: the number of times each shared word was said in the question recording (by that speaker) and in the specimen, High priority first, then Medium, then Low. `word_tally.csv` has every time it was said, in the time of the original recording; a `*` after a time means that this one should be checked. The words that need a check are listed together at the end of the report. After `clue_words.csv` is checked and the reports are rebuilt, the words are counted again. Longer recordings share more words, so the tally says what can be compared, not who is speaking.
- **Word times**: a word may reach at most 0.2 s before its first letter and 0.35 s after its last one, so that a hesitation such as "umm" is not measured as part of it.
- **Priority**: spoken syllables. High is 3 or more (महत्वपूर्ण), Medium is 2 (बहुत), Low is 1 (है, कि). High words fill the 12 places first, then Medium, then Low. Within a level, words that need no check come first, and at most 3 of the 12 may be marked `*`. There can only be High words if both speakers say the same long words, so the specimen should be a reading of the same sentences.
- **Cosine similarity**: the ECAPA model compares the whole of the speaker's speech with the specimen. It is shown as a percentage because the specification asks for it, but the result does not use it any more: in our tests the same person could score 50% when one recording was from a phone, and different people over 70% when both were. From a long recording at most 10 minutes of speech are compared, taken evenly.
- **LPC match**: formants that earn a √, out of those measured steadily in both recordings, as a percentage. It is shown next to the likelihood ratio, but the result does not use it.
- **LPC**: order 12, pre-emphasis 0.97, 25 ms Hamming window, 10 ms step. The value is the median over 50 ms either side of the vowel marked by the white line, and the same vowel is used in both recordings.
- **√** means the formant is steady in both recordings and differs by no more than 12% (F1) or 8% (F2, F3, F4). The specification gives no tolerance; these separated the same person from other people best in our test (see below). If the laboratory has its own figure, add `--formant-limit 12` (percent) to the command, or four numbers for F1 F2 F3 F4.
- **-** in the LPC report means the formant could not be measured, for example above a phone line's cut-off.

## What was tested

- Synthetic vowels with known formants: average error 2 to 9 Hz for F1 to F4. Bandwidths are less exact, especially for high-pitched voices.
- 400 pairs of the same English word, with the earlier limit of 12%: 2.7 of 4 ticks on average for the same speaker, 1.5 of 4 for different speakers. Ticks alone therefore do not identify a speaker.
- Limit for the √ (version 5.7): 2,636 pairs of the same word in different sentences (Hindi, Marathi, English), 23 readers, with camera, CCTV and phone sound, other persons always of the same sex. With the limit chosen on half of the readers and tested on the other half, 8% was the best single limit both times: the LPC match was 57% for the same person and 44% for another person, against 72% and 62% with the earlier 12%. F1 keeps 12%, because a low F1 (about 300 Hz) can be measured 8% wrong when only the pitch of the voice differs. With 12% for F1 and 8% for F2 to F4, over all pairs, the LPC match was 61% for the same person and 49% for another person, as far apart as with 8% for all. Who the reader is was found by grouping voices, not given with the recordings. The difference between the same and another person is small with any limit, so the √ and the LPC match support a comparison but cannot decide it.
- 40 same-speaker and 80 different-speaker comparisons (10 clean English words each): cosine similarity was 0.79 to 0.92 for the same speaker and 0.03 to 0.33 for different speakers; LPC match, with the earlier limit of 12%, was 67% to 97% and 29% to 76% (middle 90% of results). These short clean clips are easier than case recordings. An earlier check on noisy, phone-quality copies put most same-speaker pairs below 0.45.
- Whole cases (version 5.5), four made-up cases of two 30-minute recordings, evidence with two speakers and the suspect. Wrong words of 100 in the evidence: Hindi 8, English 8, loud Hindi 15, Marathi 23; in the specimen: 11, 13, 7 and 33.
- Word tally on the same cases: of the 806 words that were really said on both sides, 665 were listed (Hindi 107 of 110, loud Hindi 95 of 108, English 252 of 296, Marathi 211 of 292). Of the 531 listed without `*`, 510 were right. Both counts were exact for 534 of the 665, and at most one off for 632. So the counts must be checked by listening before they are used.
- Clue-word times: in a hard test (isolated words joined without pauses) typical error was 35 to 50 ms, and some words were off by more than 100 ms. This is why the examiner check matters.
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
- Speakers in long recordings (version 5.4), in a final test on 28 new made-up recordings of 30 to 45 minutes with new voices (Odia and Telugu readers) and new recordings of real crowds, which the software was not adjusted on. Normal mix of situations: the number of speakers was right in 13 of 14 (version 5.1: 10). Hardest situations (very loud noise, phone sound with a loud crowd, few short sentences): 10 of 14 (version 5.1: 4). 857 of 912 sentences were given to the right person (version 5.1: 812). Saved as MP3: 12 of 14, 9 of 14 and 854 sentences. In all five wrong counts, voices of a real crowd were counted as people. The other 174 recordings were used to improve the software: right in 154, which looks a little better than it is. The usual mistakes there are short sentences missed in very loud noise, similar voices joined, and one person listed twice. The voices come from public readings and the noise was added, so real recordings can give different results.
- Right sentence for the right speaker (version 5.9), final test on 12 new recordings of 30 minutes with quick talk and new voices (Gujarati, Kannada, English): 1,022 of 1,091 sentences with the right person and 24 with the wrong one (version 5.8: 971 and 82), number of speakers right in 11 of 12 (5.8: 10). On the 28 recordings above: 860 of 912 sentences, 23 of 28 counts. Most of the remaining mistakes are very short sentences or two people speaking at once.
- Joined audio: in 191 of the 203 joined files from these recordings, another person's voice was in less than 5% of the audio (half of the files: 1% or less). In the worst long ones it was about a quarter to a third, because two people were taken for one or partly mixed up. So listen to a joined file before relying on it.
- Likelihood ratio (version 5.6), always on people who were not used to make the settings, and only against people of the same sex. 92 readers (Hindi, Marathi, English, Urdu, Punjabi, Odia, Telugu) with clean, camera, loud, crowd, CCTV and phone sound, and 223 English speakers recorded in real rooms (VOiCES), with another reading as the specimen:

  | Speech in the question | Right person: Match | Not certain | No match | Wrong person: Match | Not certain |
  |---|---|---|---|---|---|
  | 2 s | 47% | 49% | 3.6% | 0.02% | 36% |
  | 5 s | 63% | 36% | 1.5% | 0.01% | 25% |
  | 16 s, real rooms | 68% | 31% | 1.8% | under 0.01% | 13% |
  | 35 s | 66% | 34% | 0.2% | none | 12% |

  With a whole kind of sound (phone, crowd or far microphone) left out of the settings, a wrong person reached 100 in at most 0.2% of the comparisons. The specimens in this test were only 16 to 40 s long.
- Is the specimen speaker in the recording: 28 whole recordings of 30 to 45 minutes with 25 suspects whose voices were not used for the settings, from finding the speakers to the answer. Suspect in the recording (75 checks): 60 Match, 13 Not certain, 2 No match, never a match with the wrong speaker. Suspect not in it (464 checks, same sex as somebody in it): no Match, 199 Not certain, 265 No match. With the old limits of 60% and 45% it was 58, 11 and 6, and 3 wrong matches, 88 and 373. So the new answer is safer, but it says "Not certain" more often. These settings were made without the Odia and Telugu readers; the ones in the package also use them.
- A 5-minute question recording took about 4.5 minutes on a 4-core computer without a GPU.

Run the unit tests with `pytest tests`.
