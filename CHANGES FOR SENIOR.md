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

The speech-to-text and verification code in this package also changed for long recordings, but that work is on hold and is not finished.

5.4 needs about 1.2 to 1.7 times as long as 5.1 (a 35-minute recording with a crowd: 73 seconds instead of 63 on our 4-core test machine).
