"""The second pass, with made-up voice prints: every voice is a direction, and each window gets the voices it holds."""
import numpy as np
import pytest

from rfsl_reports import diarize, second_pass as sp

VOICES = np.eye(8)


def recording(talk, heard, seconds, clear=5.0, narrow=False, noise=0.25, voices=VOICES):
    """`talk` has (start, end, true voice), `heard` (start, end, label of the first pass)."""
    pieces = [{"parts": [(s, e)], "clear": clear if np.isscalar(clear) else clear[i], "narrow": narrow} for i, (s, e, _) in enumerate(heard)]
    again = sp.SecondPass(pieces, [k for *_, k in heard], [], seconds)
    rng, prints = np.random.default_rng(0), []
    for t in again.at:
        v = sum((max(0, min(e, t + .5) - max(s, t - .5)) * voices[k] for s, e, k in talk), np.zeros(8))
        prints.append(sp._unit(v + rng.normal(0, noise / 8 ** .5, 8)))
    again.use(np.array(prints))
    return again


def whose(who, s, e):
    return np.bincount(who[int(s * sp.FPS):int(e * sp.FPS)] + 3).argmax() - 3


def conversation(people, turns=40, length=3.0):
    return [(i * length, i * length + length - .2, people[i % len(people)]) for i in range(turns)]


def test_missed_changes_are_corrected():
    talk = conversation([0, 1]) + [(120, 124, 0), (124, 125.5, 1), (125.5, 130, 0)]
    heard = talk[:40] + [(120, 130, 0)]                         # the first pass missed the short reply
    who = recording(talk, heard, 131).run()
    assert whose(who, 120, 123.5) == 0 and whose(who, 124.3, 125.2) == 1 and whose(who, 126, 130) == 0


def test_profile_of_two_people_is_divided_and_all_are_found():
    talk = conversation([0, 1, 2], 45)
    again = recording(talk, [(s, e, min(k, 1)) for s, e, k in talk], 140)
    who = again.run()
    assert who.max() == 2 and len(again.changes) == 1
    assert len({whose(who, *talk[i][:2]) for i in range(3)}) == 3


def test_person_with_few_words_is_found():
    talk = conversation([0, 1], 60)
    talk[20], talk[40] = (*talk[20][:2], 3), (*talk[40][:2], 3)
    again = recording(talk, [(s, e, k if k < 2 else 0) for s, e, k in talk], 181)
    who = again.run()
    assert who.max() == 2 and whose(who, *talk[20][:2]) == whose(who, *talk[40][:2]) == 2


def test_noise_does_not_become_a_person():
    talk = conversation([0, 1], 60)
    talk[20], talk[40] = (*talk[20][:2], 3), (*talk[40][:2], 3)
    clear = [5.0 if k < 2 else -1.5 for *_, k in talk]          # not like a person near the microphone
    who = recording(talk, [(s, e, k if k < 2 else 0) for s, e, k in talk], 181, clear).run()
    assert who.max() == 1
    assert whose(who, *talk[20][:2]) == whose(who, *talk[40][:2]) == sp.UNCLEAR             # "unclear, please listen"
    once = conversation([0, 1], 60)
    once[20] = (*once[20][:2], 3)                               # heard at one place only
    assert recording(once, [(s, e, k if k < 2 else 0) for s, e, k in once], 181).run().max() == 1


def test_one_person_listed_twice_is_joined():
    talk = conversation([0, 1, 0, 1], 60)
    heard = [(s, e, k if i < 30 or k else 2) for i, (s, e, k) in enumerate(talk)]
    again = recording(talk, heard, 181)
    who = again.run()
    assert who.max() == 1 and any("joined" in x for x in again.changes)


@pytest.mark.parametrize("narrow", [False, True])
def test_one_person_stays_one(narrow):
    talk = conversation([0], 60)
    who = recording(talk, talk, 181, narrow=narrow).run()
    assert who.max() == 0 and (who == 0).sum() == sum(round(e * 50) - round(s * 50) for s, e, _ in talk)


def test_voice_between_two_speakers_is_unclear():
    voices = VOICES.copy()
    voices[2] = sp._unit(VOICES[0] + VOICES[1])
    talk = conversation([0, 1]) + [(122, 124.5, 2)]
    who = recording(talk, talk[:40] + [(122, 124.5, sp.UNCLEAR)], 126, noise=0.0, voices=voices).run()
    assert whose(who, 122.3, 124.2) == sp.UNCLEAR and who.max() == 1


def test_background_and_overlap_are_given_to_nobody():
    talk = conversation([0, 1])
    pieces = [{"parts": [(s, e)], "clear": 5.0} for s, e, _ in talk]
    labels = [k for *_, k in talk]
    labels[4] = diarize.BACKGROUND
    again = sp.SecondPass(pieces, labels, [(talk[7][0], talk[7][1], [])], 121)
    again.use(np.array([VOICES[int(t // 3) % 2] for t in again.at]))
    who = again.run()
    assert whose(who, *talk[4][:2]) == sp.BACKGROUND and whose(who, *talk[7][:2]) == sp.NOTHING


def test_no_speech():
    again = sp.SecondPass([], np.zeros(0, int), [], 60)
    again.use(np.zeros((0, 8)))
    assert again.run().max() < 0


def test_labels_are_the_same_everywhere():
    assert (sp.UNCLEAR, sp.BACKGROUND) == (diarize.UNCLEAR, diarize.BACKGROUND)


def test_best_order_ignores_a_short_noise():
    fit = np.tile([1.0, 0.0], (100, 1))
    fit[50:52] = [0.0, 0.4]
    assert (sp.best_order(fit) == 0).all()
    fit[50:] = [0.0, 1.0]
    assert (sp.best_order(fit) == np.arange(100) // 50).all()


def test_crowd_is_not_a_speaker():
    talk = conversation([0, 1], 40) + [(125 + 5 * i, 125.6 + 5 * i, 2) for i in range(12)]
    again = recording(talk, talk, 190, [5.0] * 40 + [1.5] * 12)
    who = again.run()
    assert whose(who, *talk[0][:2]) == 0 and whose(who, *talk[1][:2]) == 1
    assert whose(who, 125, 125.6) == sp.UNCLEAR and any("crowd" in x for x in again.changes)
