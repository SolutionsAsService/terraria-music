"""Small numpy DSP helpers: zero-phase FFT filters, fast FFT lengths, circular convolution, envelopes."""
from __future__ import annotations

import numpy as np


def next_fast(n):
    """Smallest 5-smooth number >= n (fast for pocketfft)."""
    best = None
    a = 1
    while a < 2 * n:
        b = a
        while b < 2 * n:
            c = b
            while c < 2 * n:
                if c >= n and (best is None or c < best):
                    best = c
                c *= 5
            b *= 3
        a *= 2
    return best


def fft_filter(x, sr, lo=None, hi=None, slope=1.0):
    """Gentle zero-phase band filter (frequency domain). Works on 1-D arrays."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    g = np.ones(len(f))
    if lo:
        g *= 1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-3)) ** (2 * slope * 2))
    if hi:
        g *= 1.0 / np.sqrt(1.0 + (f / hi) ** (2 * slope * 2))
    return np.fft.irfft(X * g, n)


def circ_convolve(x, ir):
    """Circular convolution of x (length L) with a short ir, done with a padded FFT and wrapped back."""
    L = len(x)
    nf = next_fast(L + len(ir))
    y = np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)
    out = y[:L].copy()
    tail = y[L:L + len(ir)]
    out[:len(tail)] += tail
    return out


def soft_limit(x, ceiling=0.84, knee=0.55):
    """Transparent tanh limiter above `knee`; output never exceeds `ceiling`."""
    a = np.abs(x)
    over = a > knee
    y = x.copy()
    span = ceiling - knee
    y[over] = np.sign(x[over]) * (knee + span * np.tanh((a[over] - knee) / span))
    return y
