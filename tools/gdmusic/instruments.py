"""Acoustic-feeling numpy instruments (additive / filtered noise, never raw square waves).

Every instrument is ``fn(f, dur, vel, rng) -> float32 mono array`` and is rendered once per
(instrument, pitch, duration bucket, velocity bucket) and cached, so a 4 minute piece costs a few
hundred notes of synthesis, not thousands. Noise comes from a generator seeded by the cache key, so
rendering is deterministic across runs and processes.
"""
from __future__ import annotations

import zlib

import numpy as np

from .dsp import fft_filter
from .theory import hz

SR = 32000
_CACHE = {}


def set_sample_rate(sr):
    global SR
    if sr != SR:
        SR = sr
        _CACHE.clear()


def N(sec):
    return max(1, int(round(sec * SR)))


def _t(n):
    return np.arange(n) / SR


def _partials(f, ratios, amps, taus, n, phase=None, tremolo=None):
    """Sum of decaying sines, vectorised over partials (chunked in time to bound memory)."""
    t = _t(n)
    ratios = np.asarray(ratios, float)
    keep = f * ratios < SR * 0.45
    ratios, amps, taus = ratios[keep], np.asarray(amps, float)[keep], np.asarray(taus, float)[keep]
    out = np.zeros(n)
    step = 1 << 18
    ph = np.zeros(len(ratios)) if phase is None else np.asarray(phase, float)[keep]
    for s in range(0, n, step):
        tt = t[s:s + step][None, :]
        out[s:s + step] = np.sum(amps[:, None] * np.sin(2 * np.pi * f * ratios[:, None] * tt + ph[:, None])
                                 * np.exp(-tt / taus[:, None]), axis=0)
    return out


def _attack(y, sec):
    a = min(len(y), N(sec))
    y[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    return y


def _release(y, dur, rel):
    """Exponential release after `dur` seconds."""
    i = N(dur)
    if i < len(y):
        y[i:] *= np.exp(-np.arange(len(y) - i) / SR / rel)
    return y


def _noise(n, rng):
    return rng.uniform(-1, 1, n)


def _peak(y, p=0.5):
    m = np.max(np.abs(y))
    return y / m * p if m > 0 else y


def _smooth_noise(n, rng, rate_hz=3.0):
    """Slow random drift in [-1, 1] (for natural amplitude / pitch wander)."""
    k = max(2, int(n / SR * rate_hz) + 2)
    pts = rng.uniform(-1, 1, k)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), pts)


# ------------------------------------------------------------------ plucked and struck

def piano(f, dur, vel, rng):
    """Felt piano: inharmonic partials, two-stage decay, soft hammer, release like a half pedal."""
    dur = min(dur, 4.5)
    n = N(dur + 1.0)
    K = int(min(14, SR * 0.45 / f))
    k = np.arange(1, K + 1)
    B = 0.00012 * (1 + (f / 440.0) ** 2)
    ratios = k * np.sqrt(1 + B * k * k)
    a = k ** -1.05 * np.exp(-(k - 1) * (0.62 - 0.38 * vel)) * (0.45 + 0.55 * np.abs(np.sin(np.pi * k / 8.0)))
    tau0 = float(np.clip(3.2 * (261.6 / f) ** 0.5, 0.7, 6.0))
    t = _t(n)
    y = np.zeros(n)
    for kk in range(K):
        tk = tau0 / (1 + 0.8 * kk)
        env = 0.7 * np.exp(-t / tk) + 0.3 * np.exp(-t / (4 * tk))
        y += a[kk] * np.sin(2 * np.pi * f * ratios[kk] * t + 0.3 * kk) * env
    y *= 1 - np.exp(-t / 0.0035)
    thump = fft_filter(_noise(n, rng), SR, 120, 900) * np.exp(-t / 0.018) * 0.15
    y = _release(y + thump, dur, 0.45)
    return _peak(y)


def harp(f, dur, vel, rng):
    n = N(2.6)
    K = np.arange(1, 11)
    amps = K ** -1.3 * (0.6 + 0.4 * vel) ** (K - 1)
    taus = 2.0 / (1 + 0.7 * (K - 1)) * (261.6 / f) ** 0.2
    y = _partials(f, K * (1 + 0.0004 * K * K), amps, taus, n, phase=K * 0.7)
    t = _t(n)
    y += fft_filter(_noise(n, rng), SR, 1500, 5000) * np.exp(-t / 0.004) * 0.05
    y = _attack(y, 0.003)
    return _peak(y)


def kalimba(f, dur, vel, rng):
    n = N(2.2)
    y = _partials(f, [1, 5.4, 9.9], [1, 0.22 * vel + 0.08, 0.05], [1.5, 0.22, 0.07], n)
    t = _t(n)
    y += fft_filter(_noise(n, rng), SR, 300, 2500) * np.exp(-t / 0.012) * 0.10
    y = _attack(y, 0.002)
    return _peak(y)


def _bell(f, ratios, amps, taus, attack=0.002, n_sec=3.0):
    n = N(n_sec)
    return _attack(_partials(f, ratios, amps, taus, n), attack)


def celesta(f, dur, vel, rng):
    return _peak(_bell(f, [1, 2, 3.01, 4.2, 5.98], [1, 0.4, 0.15 * vel, 0.08, 0.04], [1.7, 0.9, 0.5, 0.3, 0.15]))


def musicbox(f, dur, vel, rng):
    return _peak(_bell(f, [1, 3.01, 5.43, 8.9], [1, 0.35, 0.18, 0.08], [1.1, 0.3, 0.1, 0.04], 0.0015, 2.4))


def glock(f, dur, vel, rng):
    return _peak(_bell(f, [1, 2.76, 5.4, 8.93], [1, 0.5, 0.25, 0.1], [2.4, 1.1, 0.5, 0.2], 0.001, 3.2))


def vibes(f, dur, vel, rng):
    n = N(3.0)
    y = _partials(f, [1, 4.0, 10.0], [1, 0.25, 0.05], [2.6, 0.5, 0.1], n)
    y *= 1 + 0.18 * np.sin(2 * np.pi * 4.2 * _t(n))
    return _peak(_attack(y, 0.002))


def glass(f, dur, vel, rng):
    """Bowed-glass / singing-bowl: slow bloom, two slightly detuned voices beating gently."""
    n = N(6.0)
    y = _partials(f, [1, 2.0, 2.99, 4.2], [1, 0.3, 0.12, 0.05], [3.6, 2.2, 1.4, 0.8], n)
    y += _partials(f * 1.0035, [1, 2.0, 2.99], [0.8, 0.25, 0.1], [3.6, 2.2, 1.4], n, phase=[1.1, 2.0, 0.4])
    return _peak(_attack(y, 0.3))


def pizz(f, dur, vel, rng):
    n = N(0.9)
    K = np.arange(1, 9)
    y = _partials(f, K, K ** -1.15 * (0.5 + 0.5 * vel) ** (K - 1), 0.30 / (1 + 0.35 * (K - 1)), n)
    y += fft_filter(_noise(n, rng), SR, 400, 3000) * np.exp(-_t(n) / 0.006) * 0.12
    return _peak(_attack(y, 0.001))


def bass(f, dur, vel, rng):
    """Soft upright-ish pluck."""
    n = N(1.6)
    t = _t(n)
    tau = 0.9 * (110.0 / max(f, 40)) ** 0.2
    y = _partials(f, [1, 2, 3, 4], [1, 0.45, 0.18, 0.07], [tau, tau * 0.6, tau * 0.35, tau * 0.2], n)
    y += fft_filter(_noise(n, rng), SR, 60, 500) * np.exp(-t / 0.02) * 0.1
    y = _attack(y, 0.008)
    return _peak(_release(y, dur + 0.2, 0.25))


# ------------------------------------------------------------------ breath and bow

def flute(f, dur, vel, rng, wooden=False, ocarina=False):
    n = N(dur + 0.35)
    t = _t(n)
    wander = _smooth_noise(n, rng, 2.5)
    vib_depth = 0.005 if not ocarina else 0.002
    vib = 1 + vib_depth * np.sin(2 * np.pi * (5.0 + 0.3 * wander) * t) * np.clip((t - 0.3) * 2.5, 0, 1)
    scoop = 1 - 0.012 * np.exp(-t / 0.05)
    ph = 2 * np.pi * np.cumsum(f * vib * scoop) / SR
    if ocarina:
        y = np.sin(ph) + 0.07 * np.sin(3 * ph) + 0.03 * np.sin(2 * ph)
    elif wooden:
        y = np.sin(ph) + 0.3 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph) + 0.05 * np.sin(4 * ph)
    else:
        y = np.sin(ph) + 0.2 * np.sin(2 * ph) + 0.07 * np.sin(3 * ph) + 0.025 * np.sin(4 * ph)
    breath = fft_filter(_noise(n, rng), SR, f * 0.8, f * 3.8) * (0.14 if wooden else 0.08)
    breath *= (0.4 + 1.4 * np.exp(-t / 0.12))
    if ocarina:
        breath *= 0.4
    att = min(0.09 if not ocarina else 0.04, dur * 0.4 + 0.02)
    env = np.ones(n)
    a = N(att)
    env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 1.5
    env *= 1 + 0.05 * wander
    env *= 1 - 0.1 * np.clip(t / max(dur, 0.2), 0, 1)
    y = (y + breath) * env
    y = _release(y, dur, 0.09)
    return _peak(y)


def wflute(f, dur, vel, rng):
    return flute(f, dur, vel, rng, wooden=True)


def ocarina(f, dur, vel, rng):
    return flute(f, dur, vel, rng, ocarina=True)


def bowed(f, dur, vel, rng):
    """Cello-like bowed pad: two ensemble voices, slow bow, delayed vibrato, dark formant."""
    n = N(dur + 1.4)
    t = _t(n)
    out = np.zeros(n)
    for v, det in enumerate((-0.0025, 0.0028)):
        wander = _smooth_noise(n, rng, 1.2)
        vib = 1 + 0.004 * np.sin(2 * np.pi * (4.6 + 0.3 * v) * t + v) * np.clip((t - 0.6) * 1.5, 0, 1)
        ph = 2 * np.pi * np.cumsum(f * (1 + det) * vib) / SR
        K = int(min(16, SR * 0.45 / f))
        for k in range(1, K + 1):
            a = k ** -1.0 / (1 + (f * k / 1400.0) ** 2)
            out += a * np.sin(k * ph + k * 0.9 * v) * (1 + 0.03 * wander)
    out += fft_filter(_noise(n, rng), SR, f * 1.5, f * 6) * 0.015
    env = np.ones(n)
    a = N(min(0.5, 0.3 * dur + 0.15))
    env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    out *= env
    out = _release(out, dur, 0.55)
    return _peak(out)


def pad(f, dur, vel, rng):
    """Warm, detuned, slowly breathing chord-tone pad."""
    n = N(dur + 1.5)
    t = _t(n)
    y = np.zeros(n)
    for det in (-0.0035, 0.0, 0.004):
        ph0 = rng.uniform(0, 2 * np.pi)
        y += _partials(f * (1 + det), [1, 2, 3, 4], [1, 0.35, 0.14, 0.05], [1e9] * 4, n, phase=[ph0, ph0 * 2, ph0 * 3, ph0 * 4])
    y *= 1 + 0.08 * np.sin(2 * np.pi * 0.23 * t + rng.uniform(0, 6))
    a = N(min(1.0, dur * 0.5 + 0.2))
    env = np.ones(n)
    env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    y *= env
    return _peak(_release(y, dur, 0.9))


# ------------------------------------------------------------------ percussion (pitch ignored unless noted)

def brush(f, dur, vel, rng):
    n = N(0.22)
    t = _t(n)
    y = fft_filter(_noise(n, rng), SR, 2200, 9000) * (1 - np.exp(-t / 0.02)) * np.exp(-t / 0.075)
    return _peak(y, 0.5)


def shaker(f, dur, vel, rng):
    n = N(0.12)
    t = _t(n)
    y = fft_filter(_noise(n, rng), SR, 4500, 11000) * (1 - np.exp(-t / 0.008)) * np.exp(-t / 0.03)
    return _peak(y, 0.5)


def kick(f, dur, vel, rng):
    n = N(0.4)
    t = _t(n)
    fr = 52 + 40 * np.exp(-t / 0.03)
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t / 0.13)
    y += fft_filter(_noise(n, rng), SR, 150, 1200) * np.exp(-t / 0.01) * 0.2
    return _peak(y, 0.6)


def tick(f, dur, vel, rng):
    n = N(0.12)
    t = _t(n)
    y = _partials(f if f > 100 else 880.0, [1, 1.52], [1, 0.5], [0.035, 0.02], n)
    y += fft_filter(_noise(n, rng), SR, 1500, 6000) * np.exp(-t / 0.004) * 0.3
    return _peak(y, 0.5)


def bubble(f, dur, vel, rng):
    n = N(0.25)
    t = _t(n)
    fr = f * (0.85 + 0.9 * np.minimum(t / 0.06, 1.0))
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.sin(np.pi * np.minimum(t / 0.2, 1.0)) ** 2 * np.exp(-t / 0.08)
    return _peak(y, 0.5)


REGISTRY = {
    'piano': piano, 'harp': harp, 'kalimba': kalimba, 'celesta': celesta, 'musicbox': musicbox, 'glock': glock,
    'vibes': vibes, 'glass': glass, 'pizz': pizz, 'bass': bass, 'flute': flute, 'wflute': wflute, 'ocarina': ocarina,
    'bowed': bowed, 'pad': pad, 'brush': brush, 'shaker': shaker, 'kick': kick, 'tick': tick, 'bubble': bubble,
}
# instruments whose sound depends on the written duration (the rest ring out the same whatever you write)
SUSTAINED = {'piano', 'flute', 'wflute', 'ocarina', 'bowed', 'pad', 'bass'}
UNPITCHED = {'brush', 'shaker', 'kick'}
# comfortable written ranges (MIDI): melody notes outside are folded by octaves into them
RANGES = {'flute': (60, 84), 'wflute': (60, 84), 'ocarina': (62, 84), 'piano': (48, 96), 'vibes': (53, 96),
          'pizz': (48, 88), 'celesta': (60, 100), 'glass': (55, 90), 'glock': (67, 100), 'musicbox': (60, 100),
          'kalimba': (52, 90), 'harp': (36, 96), 'bowed': (36, 80)}


def render_note(inst, midi, dur, vel):
    """Cached mono float32 note. `vel` in 0..1 chooses timbre (bucketed to quarters)."""
    if inst not in REGISTRY:
        raise KeyError('unknown instrument %r (have %s)' % (inst, ', '.join(sorted(REGISTRY))))
    d = round(min(dur, 12.0) * 5) / 5 if inst in SUSTAINED else 0.0
    if inst == 'pad':
        d = max(1.0, round(d))
    vb = min(4, max(1, int(round(vel * 4)))) / 4.0
    m = 0 if inst in UNPITCHED else int(midi)
    key = (inst, m, d, vb, SR)
    y = _CACHE.get(key)
    if y is None:
        rng = np.random.RandomState(zlib.crc32(repr(key).encode()) & 0x7fffffff)
        y = REGISTRY[inst](hz(m) if m else 440.0, d if d else 1.0, vb, rng).astype(np.float32)
        _CACHE[key] = y
    return y
