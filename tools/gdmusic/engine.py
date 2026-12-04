"""Score -> stereo audio. A score is plain JSON (see README): sections of bars, each with chords, a melody
phrase and layer levels. Rendering is deterministic (everything random is seeded from the score)."""
from __future__ import annotations

import copy
import math
import random

import numpy as np

from . import instruments as ins
from .dsp import circ_convolve, fft_filter, soft_limit
from .reverb import make_ir
from .theory import (MODES, bass_note, chord_pcs, chord_tone_stack, midi_to_name, parse_chord, parse_melody,
                     pitch_class, step_to_midi, tonic_midi, voice)

TAIL_S = 7.0
ROLES = ('lead', 'double', 'pad', 'bass', 'arp', 'comp', 'perc', 'sparkle', 'gliss')
DEFAULT_BASS = {3: 'r - -', 4: 'r - 5 -', 2: 'r 5', 6: 'r - - 5 - -'}
PERC_INST = {'k': ('kick', 0.9), 'b': ('brush', 0.65), 's': ('shaker', 0.5), 't': ('tick', 0.5)}


class ScoreError(ValueError):
    pass


# ------------------------------------------------------------------ expansion

def _expand_progs(text, progs):
    """'@name' tokens expand to the named progression, each on bar boundaries."""
    import re
    return re.sub(r'@(\w+)', lambda m: ' | ' + progs[m.group(1)] + ' | ', text)


def _chords(text, progs, meter):
    """-> list of bars, each a list of (chord, start_beat, length_beats)."""
    bars = []
    for part in _expand_progs(text, progs).split('|'):
        syms = part.split()
        if not syms:
            continue
        ln = meter / len(syms)
        bars.append([(s, i * ln, ln) for i, s in enumerate(syms)])
    return bars


def _melody(sec, score, rng):
    names = sec.get('melody', '')
    names = names.split() if isinstance(names, str) else list(names)
    bars = []
    for nm in names:
        if nm not in score['phrases']:
            raise ScoreError('unknown phrase %r' % nm)
        bars += parse_melody(score['phrases'][nm])
    x = sec.get('xform', {})
    if 'bars' in x:
        a, _, b = str(x['bars']).partition(':')
        bars = bars[int(a or 0):int(b) if b else None]
    out = []
    for notes, _span in bars:
        res = []
        for (pos, dur, (step, acc)) in notes:
            if x.get('invert'):
                step, acc = 2 * x.get('pivot', 4) - step, -acc
            step += x.get('steps', 0) + 7 * x.get('oct', 0)
            res.append([pos, dur, step, acc])
        if x.get('thin'):
            res = [n for n in res if not (n[1] <= 0.5 and rng.random() < x['thin'])]
        if x.get('orn'):
            more = []
            for n in res:
                if n[1] >= 1.0 and rng.random() < x['orn']:
                    g = 0.25
                    more.append([n[0], g, n[2] + rng.choice([1, -1]), n[3]])
                    n = [n[0] + g, n[1] - g, n[2], n[3]]
                more.append(n)
            res = more
        out.append(res)
    return out


# ------------------------------------------------------------------ mixing

class Mix:
    def __init__(self, loop_n, sr):
        self.sr, self.L = sr, loop_n
        size = loop_n + int(TAIL_S * sr)
        self.l = np.zeros(size, np.float32)
        self.r = np.zeros(size, np.float32)
        self.s = np.zeros(size, np.float32)

    def add(self, sig, t, gain, pan=0.0, send=0.3):
        i = int(round(t * self.sr))
        if i < 0:   # a note that starts before the loop begins belongs to the end of it
            i += self.L
        j = min(len(self.l), i + len(sig))
        if j <= i:
            return
        seg = sig[:j - i] * gain
        a = (pan + 1) * math.pi / 4
        self.l[i:j] += seg * math.cos(a)
        self.r[i:j] += seg * math.sin(a)
        self.s[i:j] += seg * send

    def fold(self, buf):
        out = buf[:self.L].copy()
        tail = buf[self.L:]
        k = 0
        while k < len(tail):
            seg = tail[k:k + self.L]
            out[:len(seg)] += seg
            k += self.L
        return out


# ------------------------------------------------------------------ the renderer

def validate(score):
    for k in ('tempo', 'meter', 'key', 'mode', 'layers', 'sections'):
        if k not in score:
            raise ScoreError('score needs %r' % k)
    if score['mode'] not in MODES:
        raise ScoreError('unknown mode %r' % score['mode'])
    for name, ly in score['layers'].items():
        if ly.get('role') not in ROLES:
            raise ScoreError('layer %s: role must be one of %s' % (name, ROLES))
        if ly['role'] != 'perc' and ly.get('inst') not in ins.REGISTRY:
            raise ScoreError('layer %s: unknown instrument %r' % (name, ly.get('inst')))
    for i, sec in enumerate(score['sections']):
        for lname in sec.get('layers', {}):
            if lname not in score['layers']:
                raise ScoreError('section %s: unknown layer %r' % (sec.get('name', i), lname))
        for k in ('chords',):
            if k not in sec:
                raise ScoreError('section %s needs %r' % (sec.get('name', i), k))


def render_score(score, sr=32000, log=None):
    """-> (float32 array shaped (2, n), info dict). The loop length is the sum of the bars."""
    score = copy.deepcopy(score)
    score.setdefault('phrases', {})
    score.setdefault('progs', {})
    score.setdefault('mixes', {})
    validate(score)
    ins.set_sample_rate(sr)
    meter = int(score['meter'])
    seed = str(score.get('seed', score.get('meta', {}).get('id', 'score')))
    human = score.get('human', {})
    t_ms, v_jit = human.get('timing_ms', 7.0), human.get('velocity', 0.07)

    # 1. lay out bars and time
    plan, bar0 = [], 0
    for si, sec in enumerate(score['sections']):
        ch = _chords(sec['chords'], score['progs'], meter)
        plan.append(dict(sec=sec, idx=si, chords=ch, bar0=bar0, nb=len(ch)))
        bar0 += len(ch)
    total_bars = bar0
    spb = np.full(total_bars, 60.0 / score['tempo'])
    for p in plan:
        rit = int(p['sec'].get('rit', 0))
        amt = float(p['sec'].get('rit_amount', 0.07))
        for j in range(rit):
            spb[p['bar0'] + p['nb'] - rit + j] *= 1 + amt * (j + 1) / rit
        if 'tempo_mul' in p['sec']:
            spb[p['bar0']:p['bar0'] + p['nb']] /= p['sec']['tempo_mul']
    bar_t = np.concatenate([[0], np.cumsum(spb * meter)])
    loop_s = float(bar_t[-1])
    loop_n = int(round(loop_s * sr))
    mix = Mix(loop_n, sr)

    def bt(bar, beat):
        return bar_t[bar] + beat * spb[bar]

    info_sections = []
    for p in plan:
        info_sections.append(dict(name=p['sec'].get('name', 'section%d' % p['idx']), start_bar=p['bar0'] + 1,
                                  bars=p['nb'], start_s=round(float(bar_t[p['bar0']]), 2),
                                  end_s=round(float(bar_t[p['bar0'] + p['nb']]), 2),
                                  key=p['sec'].get('key', score['key']), mode=p['sec'].get('mode', score['mode'])))
    prev_voicing = {}
    notes_played = 0
    for p in plan:
        sec, si, nb, b0 = p['sec'], p['idx'], p['nb'], p['bar0']
        key, mode = sec.get('key', score['key']), sec.get('mode', score['mode'])
        mixname = sec.get('mix')
        levels = dict(score['mixes'].get(mixname, {})) if mixname else {}
        levels.update(sec.get('layers', {}))
        dyn = sec.get('dyn', [1.0, 1.0])
        srng = random.Random('%s:%d' % (seed, si))
        mel = _melody(sec, score, srng)
        for lname, level in levels.items():
            if level <= 0:
                continue
            ly = dict(score['layers'][lname])
            ly.update(sec.get('params', {}).get(lname, {}))
            role, inst = ly['role'], ly.get('inst')
            rng = random.Random('%s:%d:%s' % (seed, si, lname))
            pan0, send, gain0 = ly.get('pan', 0.0), ly.get('send', 0.3), ly.get('gain', 1.0)
            oct_ = ly.get('oct', 0)
            spread = ly.get('spread', 0.0)

            def put(inst_, midi, t, dur, vel, bar, jitter_ms=0.0, pan=None, gain_mul=1.0):
                nonlocal notes_played
                frac = (bar - b0) / max(1, nb - 1)
                dm = dyn[0] + (dyn[1] - dyn[0]) * frac
                if jitter_ms:
                    t += rng.gauss(0, jitter_ms / 1000.0)
                    vel *= 1 + rng.uniform(-v_jit, v_jit)
                vel = min(1.0, max(0.05, vel))
                sig = ins.render_note(inst_, midi, dur, min(1.0, vel * (0.6 + 0.4 * min(1.0, level))))
                pn = pan0 + (rng.uniform(-spread, spread) if spread else 0.0) if pan is None else pan
                mix.add(sig, t, gain0 * level * dm * (0.3 + 0.7 * vel) * gain_mul, max(-1, min(1, pn)), send)
                notes_played += 1

            def chord_at(bar_rel, beat):
                cur = p['chords'][bar_rel][0][0]
                for (s, st, ln) in p['chords'][bar_rel]:
                    if beat >= st - 1e-6:
                        cur = s
                return cur

            if role in ('lead', 'double'):
                for bi, bar in enumerate(mel[:nb]):
                    for (pos, dur, step, acc) in bar:
                        if role == 'double':
                            if dur < ly.get('min_dur', 0.75):
                                continue
                            step += ly.get('steps', 0)
                            pos += ly.get('delay', 0.0)
                        m = step_to_midi(step, acc, key, mode) + 12 * oct_
                        lo_hi = ly.get('range', ins.RANGES.get(inst))
                        if lo_hi:
                            while m < lo_hi[0]:
                                m += 12
                            while m > lo_hi[1]:
                                m -= 12
                        d = dur * spb[b0 + bi] * ly.get('legato', 0.96)
                        v = (0.78 + (0.08 if pos == 0 else 0.0)) * (0.8 if role == 'double' else 1.0)
                        bar_i = b0 + bi
                        if pos >= meter:        # delayed echo that spills into the next bar
                            pos -= meter
                            bar_i += 1
                            if bar_i >= total_bars:
                                continue
                        put(inst, m, bt(bar_i, pos), d, v, bar_i, t_ms)
            elif role == 'pad':
                center = ly.get('center', 58) + 12 * oct_
                for bi in range(nb):
                    for (sym, st, ln) in p['chords'][bi]:
                        pv = prev_voicing.get(lname)
                        notes = voice(sym, center, ly.get('n', 4), pv)
                        prev_voicing[lname] = notes
                        dur = ln * spb[b0 + bi] + ly.get('overlap', 0.4)
                        for k, m in enumerate(notes):
                            put(inst, m, bt(b0 + bi, st) + k * ly.get('strum', 0.03), dur, 0.7, b0 + bi,
                                0.0, gain_mul=1.0 / math.sqrt(len(notes)))
            elif role == 'bass':
                pat = ly.get('pattern', DEFAULT_BASS.get(meter, 'r'))
                toks = pat.split()
                sub = ly.get('sub', 1)
                for bi in range(nb):
                    for k, tk in enumerate(toks):
                        if tk == '-':
                            continue
                        beat = k / sub
                        sym = chord_at(bi, beat)
                        m = bass_note(sym, 'r', ly.get('low', 36)) + {'r': 0, '5': 7, 'o': 12, '3': 4, 'b3': 3}[tk]
                        nxt = next((j for j in range(k + 1, len(toks)) if toks[j] != '-'), len(toks))
                        put(inst, m + 12 * oct_, bt(b0 + bi, beat), (nxt - k) / sub * spb[b0 + bi] * 0.9, 0.7,
                            b0 + bi, t_ms * 0.6)
            elif role == 'arp':
                sub = ly.get('sub', 2)
                pat = ly.get('pattern', '0 1 2 1 3 2 1 2').split()
                center = ly.get('center', 55) + 12 * oct_
                skip = ly.get('skip', 0.0)
                for bi in range(nb):
                    for k in range(meter * sub):
                        tk = pat[k % len(pat)]
                        if tk == '-' or rng.random() < skip:
                            continue
                        beat = k / sub
                        stack = chord_tone_stack(chord_at(bi, beat), center, 8)
                        m = stack[int(tk) % len(stack)]
                        accent = 1.0 if k % sub == 0 else 0.72
                        put(inst, m, bt(b0 + bi, beat), 2.0 / sub * spb[b0 + bi], 0.62 * accent, b0 + bi, t_ms * 0.5)
            elif role == 'comp':
                rhythm = [float(x) for x in ly.get('rhythm', '0 2').split()]
                center = ly.get('center', 57) + 12 * oct_
                for bi in range(nb):
                    for beat in rhythm:
                        notes = voice(chord_at(bi, beat), center, ly.get('n', 3))
                        for k, m in enumerate(notes):
                            put(inst, m, bt(b0 + bi, beat) + k * ly.get('strum', 0.012), ly.get('hold', 1.0) * spb[b0 + bi],
                                0.6 - 0.04 * k, b0 + bi, t_ms * 0.7)
            elif role == 'perc':
                sub = ly.get('sub', 2)
                pat = ly.get('pattern', 'b - b -').split()
                for bi in range(nb):
                    for k in range(meter * sub):
                        tk = pat[k % len(pat)]
                        if tk == '-':
                            continue
                        pi_, pv = PERC_INST[tk]
                        beat = k / sub
                        put(pi_, 60 + (k % 3) * 2, bt(b0 + bi, beat), 0.2, pv * (1.0 if k % sub == 0 else 0.75), b0 + bi, t_ms * 0.8)
            elif role == 'sparkle':
                dens = ly.get('density', 1.0)
                center = ly.get('center', 72) + 12 * oct_
                last = None
                for bi in range(nb):
                    cnt = int(dens) + (1 if rng.random() < dens - int(dens) else 0)
                    pcs = set(chord_pcs(chord_at(bi, 0))) | {(tonic_midi(key) + 2) % 12}
                    pool = [m for m in range(center, center + 19) if m % 12 in pcs]
                    for _ in range(cnt):
                        m = rng.choice([x for x in pool if x != last] or pool)
                        last = m
                        beat = rng.choice([0.5 * i for i in range(2 * meter)])
                        put(inst, m, bt(b0 + bi, beat), 1.0, rng.uniform(0.35, 0.7), b0 + bi, 12)
            elif role == 'gliss':
                for g in sec.get('gliss', []):
                    center = ly.get('center', 48) + 12 * oct_
                    scale = [m for m in range(center, center + 48)
                             if (m - tonic_midi(key)) % 12 in MODES[mode]]
                    n = g.get('n', 10)
                    start = g.get('from', 0)
                    notes = scale[start:start + n]
                    if g.get('dir', 'up') == 'down':
                        notes = notes[::-1]
                    bar_i = b0 + g['bar']
                    for k, m in enumerate(notes):
                        put(inst, m, bt(bar_i, g.get('beat', 0.0)) + k * g.get('gap', 0.05), 1.0, 0.45 + 0.2 * k / len(notes),
                            bar_i, 3, pan=-0.5 + k / len(notes))
        if log:
            log('  section %-10s bars %3d-%3d' % (sec.get('name', si), b0 + 1, b0 + nb))

    # 2. fold the tails round the loop, add the room
    dl, dr, sd = mix.fold(mix.l), mix.fold(mix.r), mix.fold(mix.s)
    room = score.get('room', {})
    irl, irr = make_ir(sr, room.get('rt60', 2.4), room.get('damp', 0.5), room.get('predelay', 0.018),
                       seed=zlib_seed(seed))
    wet = room.get("wet", 1.0) * 0.55  # IR spectrum is denser than music, so 1.0 means roughly -3 dB wet/dry energy
    wl = wet * circ_convolve(sd, irl).astype(np.float32)
    wr = wet * circ_convolve(sd, irr).astype(np.float32)
    wet_ratio = float(np.sum(wl ** 2) / (np.sum(dl ** 2) + 1e-9))
    L, R = dl + wl, dr + wr
    out = np.stack([L, R]).astype(np.float64)

    # 3. master: filters, tape wobble (periodic over the loop), loudness, limiter
    m = score.get('master', {})
    for c in range(2):
        out[c] = fft_filter(out[c], sr, m.get('hp', 35), m.get('lp', 9500))
    tape = m.get('tape', 0.35)
    if tape > 0:
        n = out.shape[1]
        i = np.arange(n, dtype=np.float64)
        f1 = max(1, round(0.33 * loop_s))
        f2 = max(1, round(0.91 * loop_s))
        d = 0.0008 * sr * tape * (np.sin(2 * np.pi * f1 * i / n) + 0.4 * np.sin(2 * np.pi * f2 * i / n + 1.3))
        pos = i + d
        for c in range(2):
            ext = np.concatenate([out[c, -64 - int(np.ceil(abs(d).max())):], out[c], out[c, :64 + int(np.ceil(abs(d).max()))]])
            off = 64 + int(np.ceil(abs(d).max()))
            out[c] = np.interp(pos + off, np.arange(len(ext)), ext)
    from .analysis import loudness_lufs
    target = m.get('lufs', -20.0)
    cur = loudness_lufs(out, sr)
    out *= 10 ** ((target - cur) / 20)
    out = soft_limit(out, 0.84, 0.55)
    info = dict(loop_s=round(loop_s, 2), bars=total_bars, sections=info_sections, notes=notes_played,
                wet_ratio=round(wet_ratio, 3), gain_db=round(target - cur, 1))
    return out.astype(np.float32), info


def zlib_seed(s):
    import zlib
    return zlib.crc32(s.encode()) % 997 + 1
