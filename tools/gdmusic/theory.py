"""Pitch, scale, chord and melody-notation helpers (pure Python, no numpy)."""
from __future__ import annotations

import re

PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}

MODES = {
    'major': [0, 2, 4, 5, 7, 9, 11], 'ionian': [0, 2, 4, 5, 7, 9, 11],
    'minor': [0, 2, 3, 5, 7, 8, 10], 'aeolian': [0, 2, 3, 5, 7, 8, 10],
    'dorian': [0, 2, 3, 5, 7, 9, 10], 'phrygian': [0, 1, 3, 5, 7, 8, 10],
    'lydian': [0, 2, 4, 6, 7, 9, 11], 'mixolydian': [0, 2, 4, 5, 7, 9, 10],
    'locrian': [0, 1, 3, 5, 6, 8, 10], 'harmonic_minor': [0, 2, 3, 5, 7, 8, 11],
}

QUALITIES = {
    '': [0, 4, 7], 'm': [0, 3, 7], 'maj7': [0, 4, 7, 11], 'm7': [0, 3, 7, 10], '7': [0, 4, 7, 10],
    'sus2': [0, 2, 7], 'sus4': [0, 5, 7], '7sus4': [0, 5, 7, 10], 'add9': [0, 4, 7, 14],
    'madd9': [0, 3, 7, 14], 'm9': [0, 3, 7, 10, 14], 'maj9': [0, 4, 7, 11, 14], '6': [0, 4, 7, 9],
    'm6': [0, 3, 7, 9], 'dim': [0, 3, 6], 'maj7#11': [0, 4, 7, 11, 18], '9': [0, 4, 7, 10, 14],
    'add2': [0, 2, 4, 7], 'm7b5': [0, 3, 6, 10], '5': [0, 7, 12], '69': [0, 4, 7, 9, 14],
}


def pitch_class(name):
    """'C', 'F#', 'Bb' -> 0..11"""
    m = re.fullmatch(r'([A-G])([#b]*)', name)
    if not m:
        raise ValueError('bad note name %r' % name)
    return (PC[m.group(1)] + m.group(2).count('#') - m.group(2).count('b')) % 12


def note_to_midi(name):
    """'C4' -> 60, 'Bb3' -> 58"""
    m = re.fullmatch(r'([A-G][#b]*)(-?\d)', name)
    if not m:
        raise ValueError('bad note %r' % name)
    return 12 * (int(m.group(2)) + 1) + pitch_class(m.group(1))


NAMES_SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
NAMES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']


def midi_to_name(m, flats=False):
    return (NAMES_FLAT if flats else NAMES_SHARP)[m % 12] + str(m // 12 - 1)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def tonic_midi(key):
    """Tonic of a key placed in the octave around middle C (54..65)."""
    pc = pitch_class(key)
    return 60 + pc if pc <= 5 else 48 + pc


def parse_chord(sym):
    """'F#m7/C#' -> (root_pc, intervals, bass_pc)"""
    m = re.fullmatch(r'([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?', sym.strip())
    if not m or m.group(2) not in QUALITIES:
        raise ValueError('bad chord %r' % sym)
    root = pitch_class(m.group(1))
    bass = pitch_class(m.group(3)) if m.group(3) else root
    return root, QUALITIES[m.group(2)], bass


def chord_pcs(sym):
    root, iv, bass = parse_chord(sym)
    return sorted({(root + i) % 12 for i in iv} | {bass})


def voice(sym, center=60, n=4, prev=None):
    """Close-position voicing of the chord (without the bass) around `center`, led smoothly from `prev`."""
    root, iv, _bass = parse_chord(sym)
    pcs = []
    for i in iv:
        p = (root + i) % 12
        if p not in pcs:
            pcs.append(p)
    pcs = pcs[:max(n, 3)]
    best = None
    for shift in (-12, 0, 12):
        lo = center - 6 + shift
        notes = sorted(lo + ((p - lo) % 12) for p in pcs)
        mean = sum(notes) / len(notes)
        ref = (sum(prev) / len(prev)) if prev else center
        score = abs(mean - ref)
        if best is None or score < best[0]:
            best = (score, notes)
    return best[1]


def chord_tone_stack(sym, center, count=8):
    """Chord tones stacked upward from just above `center` (for arpeggio patterns)."""
    root, iv, _b = parse_chord(sym)
    pcs = []
    for i in iv:
        p = (root + i) % 12
        if p not in pcs:
            pcs.append(p)
    out, m = [], center
    while len(out) < count:
        cand = sorted(m + ((p - m) % 12) for p in pcs)
        for c in cand:
            if not out or c > out[-1]:
                out.append(c)
        m = out[-1] + 1
    return out[:count]


def bass_note(sym, kind='r', low=36):
    root, _iv, bass = parse_chord(sym)
    pc = bass if kind == 'r' else root
    m = low + ((pc - low) % 12)
    return m


_TOKEN = re.compile(r"^([b#]*)([1-7r])([',]*)$")


def parse_degree(tok):
    """'5,' -> (step_index=-3 [from tonic octave 0], acc=0); 'b7' -> (6, -1); "1'" -> (7, 0). Returns None for rest."""
    m = _TOKEN.match(tok)
    if not m:
        raise ValueError('bad degree token %r' % tok)
    acc = m.group(1).count('#') - m.group(1).count('b')
    if m.group(2) == 'r':
        return None
    octs = m.group(3).count("'") - m.group(3).count(',')
    return int(m.group(2)) - 1 + 7 * octs, acc


def step_to_midi(step, acc, key, mode):
    scale = MODES[mode]
    octv, within = divmod(step, 7)
    return tonic_midi(key) + 12 * octv + scale[within] + acc


def parse_melody(text):
    """Bars separated by '|', notes 'degree:beats' (beats default 1), 'r:2' rests.

    Returns a list of bars; each bar is a list of (beat, dur, (step, acc) | None).
    """
    bars = []
    for bar in text.split('|'):
        pos, notes = 0.0, []
        for tok in bar.split():
            deg, _, d = tok.partition(':')
            dur = float(d) if d else 1.0
            p = parse_degree(deg)
            if p is not None:
                notes.append((pos, dur, p))
            pos += dur
        bars.append((notes, pos))
    return bars
