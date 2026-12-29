# RFSL Nanded report generator

Creates the three Word reports in section 4 of the workflow specification from one question recording and one specimen recording:

- `Final clueword duration sheet.docx`: start, end and duration of each clue word, timed at 22,050 Hz
- `FORMANT HISTORY PATTERN.docx`: ticks for F1 to F4 per clue word
- `LPC RESULTS_.docx`: F1 to F4 and bandwidths per clue word at 11,025 Hz, with the 3-panel figure

The LPC report also ends with a cosine similarity table and a table that shows LPC and cosine similarity together. The duration sheet also lists the clue words by priority. All three show the hash values of the files.

## Setup (Python 3.11, FFmpeg installed, 8 GB of memory or more, no GPU needed)

    pip install -r requirements.txt
    curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12.tar.bz2
    curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-turbo.tar.bz2
    mkdir -p models/asr-1b models/english
    tar xjf sherpa-onnx-omnilingual-asr-*-1B-*.tar.bz2 -C models/asr-1b --strip-components 1
    tar xjf sherpa-onnx-whisper-turbo.tar.bz2 -C models/english --strip-components 1

`models/ecapa.onnx` is the project's own ECAPA-TDNN voice model, `models/segmentation.onnx` is the pyannote segmentation 3.0 model, `models/speech.onnx` is the Silero speech detector and `models/voice2.onnx`, `voice3.onnx` and `voice4.onnx` are the WeSpeaker ResNet34, ERes2Net and ERes2NetV2 voice models. None needs PyTorch. After setup everything runs offline.

## Use

    python make_reports.py --question question.wav --specimen specimen.wav \
        --ml-case "..." --cr-no "..." --police-station "..." --speaker "..." --out case1

**Speakers.** The software finds by itself how many people speak in the question recording. With one speaker the three reports go straight into `case1`. With more, overlapping speech is left out and each speaker gets a folder, such as `case1/SPEAKER_00`, with their own three reports. Clue-word times then refer to the separated track in that speaker's `working` folder. The specimen recording must contain only the known speaker; a note appears if it seems to have more.

**Long recordings.** Recordings of an hour and more are fine, also when only a few sentences are spoken. In recordings over 2 minutes only the parts with speech are written down. Audio and video files in any format that FFmpeg reads are accepted. The end of `transcript.txt` lists the places that were not written down, because two people speak at once or the speech is faint: listen to those.

**Is the specimen speaker in the recording?** The answer is printed at the end and is in every `LPC RESULTS_.docx`: which speaker matches, or that none does.

**Words.** Everything is written in English letters, whatever the language (प्रदूषण = pradushan). `transcript.txt` shows who said what and when.

**Then check the words.** Open `clue_words.csv`, listen to each word, and correct the words, times (in seconds) or priority. Set `use` to `yes` or `no` to choose words. Save it as CSV, then run the same command again with `--words case1` added. The reports are rebuilt from the checked list.

A `*` marks a word the software is not certain of: it was not heard clearly, its spelling was corrected with the word list, it is not in the list, or it was spelled differently in the two recordings. The `check` column says which. Listen to it first. If it is right, empty its `check` cell and the mark goes away; if not, correct it or set `use` to `no`. If a word is missing, `heard_words.csv` shows what the software heard in each recording, with times, so it can be added to `clue_words.csv` by hand.

Other options: `--max-words 12`, `--match 60%`, `--no-match 45%`, `--average` (adds a plain average of LPC match and cosine similarity).

`analysis_record.json` holds the file hashes, settings, transcripts, all measurements and the reason for every `-`.

## Only the speakers: who speaks when, and one audio file per speaker

    python separate_speakers.py recording.mp3

This needs neither a specimen nor the speech-to-text models. The results are in `speakers/recording`:

- `SPEAKER_00.wav`: everything this speaker says, joined in time order, with 0.3 s of silence between the parts. The sound itself is not changed. `SPEAKER_00_parts.csv` says where each part is in the recording.
- `timeline.csv`: who speaks when, with overlapping speech and speech that is too faint to give to anybody. Listen to those.
- `speakers.json` and `speakers.rttm`: the same for other software.

Parts where two people speak at once are left out of the joined audio. Add `--keep-overlap` to keep them, `--speaker SPEAKER_00` for one speaker only, or `--pause 0` for no silence. The speakers are found once; running the command again with other options uses the saved result.

`python run_speaker_tests.py` runs recordings of the long dataset and compares the speakers with the correct answers.

## How values are chosen

- **Speech to text**: Omnilingual ASR 1B for Hindi, Marathi and mixed speech. Parts it hears as English are written by Whisper large-v3 turbo. Spellings that are not in the word list (`rfsl_reports/words.tsv.gz`, 85,000 words) are corrected only if the sound supports the listed word.
- **Speakers**: the segmentation model finds speech and speaker changes. The Silero detector removes noises that sound like speech. Background talk (a crowd, a far television) is recognised by small decision trees, mostly from its even loudness, and left out. The ECAPA and ResNet34 models together group the pieces by voice, compared with how alike the pieces of one voice are in this recording, so noise does not split a person in two. Two similar voices that the segmentation model hears side by side are kept apart.
- **Match**: decided on the speaker with the highest cosine similarity. 60% or more is Match, 45% to 60% is Not certain (the examiner must decide) and below 45% is No match.
- **Clue words**: words recognised in both tracks. Spellings may differ a little if each spelling also fits the sound of the other recording. Where a word is repeated, the occurrence recognised with the highest confidence is used. Acoustic similarity is never used to choose.
- **Word times**: a word may reach at most 0.2 s before its first letter and 0.35 s after its last one, so that a hesitation such as "umm" is not measured as part of it.
- **Priority**: spoken syllables. High is 3 or more (महत्वपूर्ण), Medium is 2 (बहुत), Low is 1 (है, कि). High words fill the 12 places first, then Medium, then Low. Within a level, words that need no check come first. There can only be High words if both speakers say the same long words, so the specimen should be a reading of the same sentences.
- **Cosine similarity**: the ECAPA model compares the whole of the speaker's speech with the specimen. The limits of 60% and 45% are starting values and have not been calibrated on case recordings. Shown as a percentage (0.7963 = 79.6%); it is not the chance that it is the same person. The same person does not reach 100% because the words, the recording and the amount of speech differ. On 16 Hindi and Marathi speakers, against about 30 s of specimen, the average was 75% with 4 s of question speech, 81% with 8 s, 86% with 16 s and 89% with 30 s. With less than 2 s the voices are not compared. With under 5 s of speech, a score from 30% to 45% is Not certain instead of No match, because the same person can score that low. From a long recording at most 10 minutes of speech are compared, taken evenly.
- **LPC match**: formants that earn a √, out of those measured steadily in both recordings.
- **LPC**: order 12, pre-emphasis 0.97, 25 ms Hamming window, 10 ms step. The value is the median over 50 ms either side of the vowel marked by the white line, and the same vowel is used in both recordings.
- **√** means the formant is steady in both recordings and differs by no more than 12%. The specification gives no tolerance, so 12% is a starting value: change `match_tolerance` in `rfsl_reports/formants.py` to the laboratory's figure.
- **-** in the LPC report means the formant could not be measured, for example above a phone line's cut-off.

## What was tested

- Synthetic vowels with known formants: average error 2 to 9 Hz for F1 to F4. Bandwidths are less exact, especially for high-pitched voices.
- 400 pairs of the same English word: 2.7 of 4 ticks on average for the same speaker, 1.5 of 4 for different speakers. Ticks alone therefore do not identify a speaker.
- 40 same-speaker and 80 different-speaker comparisons (10 clean English words each): cosine similarity was 0.79 to 0.92 for the same speaker and 0.03 to 0.33 for different speakers; LPC match was 67% to 97% and 29% to 76% (middle 90% of results). These short clean clips are easier than case recordings. An earlier check on noisy, phone-quality copies put most same-speaker pairs below 0.45.
- Clue words with different spellings: 44 pairs of recordings of the same Hindi sentence gave 394 pairs with the same spelling and 75 more with different spellings, and none of the 75 was a wrong word. Across 660 pairs of recordings of different sentences, 7 wrong pairs appeared (such as चुनना and चुना), all marked `*`.
- Clue-word times: in a hard test (isolated words joined without pauses) typical error was 35 to 50 ms, and some words were off by more than 100 ms. This is why the examiner check matters.
- Words written correctly, on 24 clear public recordings per language: English 98%, Hindi about 89%, Marathi about 77% (before: 82%, 77% and 65%). Noisy recordings, dialects and mixed languages will be lower. No model is 100% correct, so listen to the words.
- The `*` mark catches roughly half to three quarters of the wrong words, so a word without a mark can still be wrong.
- Speakers in long recordings (version 5.4), in a final test on 28 new made-up recordings of 30 to 45 minutes with new voices (Odia and Telugu readers) and new recordings of real crowds, which the software was not adjusted on. Normal mix of situations: the number of speakers was right in 13 of 14 (version 5.1: 10). Hardest situations (very loud noise, phone sound with a loud crowd, few short sentences): 10 of 14 (version 5.1: 4). 857 of 912 sentences were given to the right person (version 5.1: 812). Saved as MP3: 12 of 14, 9 of 14 and 854 sentences. In all five wrong counts, voices of a real crowd were counted as people. The other 174 recordings were used to improve the software: right in 154, which looks a little better than it is. The usual mistakes there are short sentences missed in very loud noise, similar voices joined, and one person listed twice. The voices come from public readings and the noise was added, so real recordings can give different results.
- Joined audio: in 191 of the 203 joined files from these recordings, another person's voice was in less than 5% of the audio (half of the files: 1% or less). In the worst long ones it was about a quarter to a third, because two people were taken for one or partly mixed up. So listen to a joined file before relying on it.
- Is the specimen speaker in the recording, on the same 72 conversations at a threshold of 0.45: of 142 speakers who were there, 128 were matched to the right voice, 14 came out as "no match" and none was matched to the wrong voice. Of 72 people who were not there, none was matched. Phone recordings and noise have not been tested this way. These two results are from version 3.1.
- Limits, on Hindi clips (14 speakers, about 30 s each): clean, the same person scored 81% or more and different people of the same sex 57% or less, with 12 of 84 between 45% and 57%. With phone-like sound the same person scored 49% or more (2 of 14 below 60%) and different people up to 63% (1 of 84 at 60% or more). So a match can still be wrong.
- A 5-minute question recording took about 4.5 minutes on a 4-core computer without a GPU.

Run the unit tests with `pytest tests`.
