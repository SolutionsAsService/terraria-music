"""Human-readable summary of a score: key, mode, tempo, form with bar numbers, instruments, motif in note names."""
from __future__ import annotations

from .theory import MODES, midi_to_name, parse_melody, step_to_midi, tonic_midi

FLAT_KEYS = {'F', 'Bb', 'Eb', 'Ab', 'Db', 'Gb', 'C', 'G'}


def notes_text(degs, key, mode):
    """'5, 1 2 3' -> 'A4 D5 E5 F#5' style note names for a string of degree tokens."""
    flats = key in {'F', 'Bb', 'Eb', 'Ab', 'Db'} or (mode in ('minor', 'dorian', 'phrygian', 'aeolian') and key in {'D', 'G', 'C', 'F'})
    out = []
    for notes, _ in parse_melody(degs):
        for (_p, _d, (step, acc)) in notes:
            out.append(midi_to_name(step_to_midi(step, acc, key, mode), flats))
    return ' '.join(out)


def summarize(score, info):
    meta = score.get('meta', {})
    lay = score['layers']
    insts = []
    for ly in lay.values():
        n = ly.get('inst') if ly['role'] != 'perc' else 'brush/shaker/kick'
        if n and n not in insts:
            insts.append(n)
    mel = score.get('phrases', {})
    first = next((k for k in ('A_ante', 'A', 'ante', 'a', 'main', 'theme') if k in mel), None) or (max(mel, key=lambda k: len(mel[k])) if mel else None)
    form = []
    for s in info['sections']:
        form.append('bars %d-%d (%d:%02d) %s%s' % (
            s['start_bar'], s['start_bar'] + s['bars'] - 1, int(s['start_s'] // 60), int(s['start_s'] % 60), s['name'],
            '' if (s['key'], s['mode']) == (score['key'], score['mode']) else ' [%s %s]' % (s['key'], s['mode'])))
    lines = [
        '### %s' % meta.get('title', meta.get('id', 'score')),
        '',
        '%s' % meta.get('description', ''),
        '',
        '- Key and mode: %s %s; tempo %s bpm; %d/4; length %d:%02d (%d bars), loops seamlessly.' % (
            score['key'], score['mode'], score['tempo'], score['meter'], int(info['loop_s'] // 60), int(info['loop_s'] % 60), info['bars']),
        '- Instruments: %s.' % ', '.join(insts),
        '- Motif (degrees %s, in note names): %s.' % (score.get('motif', '-'), notes_text(score['motif'], score['key'], score['mode']) if score.get('motif') else '-'),
        '- Form: ' + '; '.join(form) + '.',
    ]
    if first:
        lines.append('- Main melody opening (%s): %s ...' % (first, ' '.join(notes_text(mel[first], score['key'], score['mode']).split()[:10])))
    return '\n'.join(lines) + '\n'
