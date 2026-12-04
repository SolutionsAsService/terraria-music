"""Algorithmic stereo room: early reflections plus a three-band decaying noise tail (highs die first)."""
from __future__ import annotations

import numpy as np

from .dsp import fft_filter


def make_ir(sr, rt60=2.4, damp=0.5, predelay=0.018, seed=11):
    """Returns (ir_left, ir_right), each of unit energy. `damp` 0..1: how much faster the highs decay."""
    n = int(sr * (rt60 * 1.15 + predelay + 0.1))
    t = np.arange(n) / sr
    outs = []
    for ch in range(2):
        rng = np.random.RandomState(seed * 7 + ch)
        ir = np.zeros(n)
        for lo, hi, rt in ((70, 500, rt60 * 1.15), (500, 2600, rt60), (2600, 7500, rt60 * (1.0 - 0.75 * damp))):
            band = fft_filter(rng.uniform(-1, 1, n), sr, lo, hi)
            ir += band * np.exp(-6.91 * t / rt) * (0.6 if hi > 2600 else 1.0)
        pre = int(predelay * sr)
        ir = np.concatenate([np.zeros(pre), ir[:n - pre]])
        ramp = int(0.02 * sr)
        ir[pre:pre + ramp] *= np.linspace(0, 1, ramp)
        for k in range(9):
            d = int(sr * rng.uniform(0.007, 0.065))
            ir[d] += (0.9 - 0.08 * k) * rng.choice([-1, 1]) * 4.0
        outs.append(ir / np.sqrt(np.sum(ir ** 2)))
    return outs[0], outs[1]
