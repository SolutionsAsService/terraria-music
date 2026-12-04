"""Measurements: peak, DC, loudness (BS.1770-style K-weighting, gated), loop-seam check, spectrogram PNG."""
from __future__ import annotations

import math

import numpy as np

from .dsp import next_fast


def _k_response(f, sr):
    """Magnitude of the BS.1770 K-weighting (shelf + RLB high-pass) at frequencies f."""
    def mag(b, a):
        w = 2 * np.pi * f / sr
        z = np.exp(-1j * w)
        return np.abs((b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z))
    G, Q, f0 = 3.99984385397, 0.7071752369554193, 1681.9744509555319
    A = 10 ** (G / 40)
    w0 = 2 * math.pi * f0 / sr
    al = math.sin(w0) / (2 * Q)
    c = math.cos(w0)
    sq = 2 * math.sqrt(A) * al
    b = [A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sq)]
    a = [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sq]
    m1 = mag(b, a)
    Q2, f2 = 0.5003270373238773, 38.13547087602444
    w0 = 2 * math.pi * f2 / sr
    al = math.sin(w0) / (2 * Q2)
    c = math.cos(w0)
    b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
    a = [1 + al, -2 * c, 1 - al]
    return m1 * mag(b, a)


def loudness_lufs(x, sr):
    """Integrated loudness (LUFS) with absolute/relative gating. x: (channels, n) or (n,)."""
    x = np.atleast_2d(x).astype(np.float64)
    n = x.shape[1]
    nf = next_fast(n)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    H = _k_response(f, sr)
    sq = np.zeros(n)
    for ch in x:
        y = np.fft.irfft(np.fft.rfft(ch, nf) * H, nf)[:n]
        sq += y * y
    blk, hop = int(0.4 * sr), int(0.1 * sr)
    if n < blk:
        return -120.0
    cs = np.concatenate([[0], np.cumsum(sq)])
    starts = np.arange(0, n - blk + 1, hop)
    ms = (cs[starts + blk] - cs[starts]) / blk
    l_blk = -0.691 + 10 * np.log10(ms + 1e-12)
    keep = l_blk > -70
    if not keep.any():
        return -120.0
    rel = -0.691 + 10 * np.log10(np.mean(ms[keep]) + 1e-12) - 10
    keep &= l_blk > rel
    return float(-0.691 + 10 * np.log10(np.mean(ms[keep]) + 1e-12)) if keep.any() else -120.0


def measure(x, sr, seam_ms=20):
    """Quality numbers for a (channels, n) float array in [-1, 1]."""
    x = np.atleast_2d(x).astype(np.float64)
    n = x.shape[1]
    w = int(sr * seam_ms / 1000)
    peak = float(np.max(np.abs(x)))
    dc = float(np.max(np.abs(x.mean(axis=1))))
    # loop seam: the step across the wrap, against the largest ordinary step near either end
    jump = np.abs(x[:, 0] - x[:, -1])
    local = np.max(np.abs(np.diff(np.concatenate([x[:, -w:], x[:, :w]], axis=1), axis=1)[:, [i for i in range(2 * w - 1) if i != w - 1]]), axis=1)
    seam_ratio = float(np.max(jump / (local + 1e-9)))
    ra = np.sqrt(np.mean(x[:, -w:] ** 2)) + 1e-9
    rb = np.sqrt(np.mean(x[:, :w] ** 2)) + 1e-9
    mono = x.mean(axis=0)
    sec = int(sr)
    nrms = n // sec
    rms = np.sqrt(np.mean(mono[:nrms * sec].reshape(nrms, sec) ** 2, axis=1) + 1e-12)
    rms_db = 20 * np.log10(rms)
    return {
        'duration_s': round(n / sr, 2),
        'peak_dbfs': round(20 * math.log10(peak + 1e-12), 2),
        'dc': round(dc, 6),
        'lufs': round(loudness_lufs(x, sr), 2),
        'seam_jump': round(float(np.max(jump)), 6),
        'seam_ratio': round(seam_ratio, 3),
        'seam_level_db': [round(20 * math.log10(ra), 1), round(20 * math.log10(rb), 1)],
        'rms_db_min': round(float(rms_db.min()), 1),
        'rms_db_max': round(float(rms_db.max()), 1),
        'quiet_seconds': int(np.sum(rms_db < -45)),
    }


# ------------------------------------------------------------------ spectrogram

def _lut():
    stops = [(0, (12, 8, 38)), (0.25, (58, 30, 110)), (0.5, (160, 60, 120)), (0.75, (240, 150, 90)), (1.0, (252, 240, 190))]
    xs = np.linspace(0, 1, 256)
    out = np.zeros((256, 3), np.uint8)
    for c in range(3):
        out[:, c] = np.interp(xs, [s[0] for s in stops], [s[1][c] for s in stops])
    return out


def spectrogram_png(x, sr, path, title='', sections=None, width=1500, height=360):
    """Mel-ish spectrogram with a per-second loudness strip, time ticks and section markers (PIL only)."""
    from PIL import Image, ImageDraw
    mono = np.atleast_2d(x).mean(axis=0).astype(np.float32)
    n_fft, cols = 2048, width
    hop = max(1, (len(mono) - n_fft) // cols)
    win = np.hanning(n_fft).astype(np.float32)
    nframes = (len(mono) - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    rows = height
    fmax = min(sr / 2, 12000.0)
    mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    edges = np.linspace(mel(40), mel(fmax), rows + 1)
    bin_row = np.clip(np.searchsorted(edges, mel(np.maximum(freqs, 40))) - 1, 0, rows - 1)
    valid = (freqs >= 40) & (freqs <= fmax)
    img = np.zeros((rows, nframes), np.float32)
    for i in range(nframes):
        spec = np.abs(np.fft.rfft(mono[i * hop:i * hop + n_fft] * win)) ** 2
        acc = np.zeros(rows)
        cnt = np.zeros(rows)
        np.add.at(acc, bin_row[valid], spec[valid])
        np.add.at(cnt, bin_row[valid], 1)
        img[:, i] = acc / np.maximum(cnt, 1)
    # rows with no bins (low end of a mel axis) take their neighbour
    db = 10 * np.log10(img + 1e-12)
    for r in range(1, rows):
        if (db[r] == -120).all():
            db[r] = db[r - 1]
    hi = np.percentile(db, 99.8)
    norm = np.clip((db - (hi - 80)) / 80, 0, 1)
    pix = _lut()[(norm[::-1] * 255).astype(np.uint8)]
    strip_h, top, left = 46, 26, 46
    canvas = Image.new('RGB', (nframes + left + 8, rows + strip_h + top + 24), (24, 20, 34))
    canvas.paste(Image.fromarray(pix), (left, top + strip_h))
    d = ImageDraw.Draw(canvas)
    dur = len(mono) / sr
    pxs = nframes / dur
    d.text((left, 6), title, fill=(240, 232, 220))
    # loudness strip
    sec = int(sr)
    nsec = len(mono) // sec
    rms = np.sqrt(np.mean(mono[:nsec * sec].reshape(nsec, sec) ** 2, axis=1) + 1e-12)
    rdb = np.clip(20 * np.log10(rms), -60, 0)
    for s in range(nsec):
        h = int((rdb[s] + 60) / 60 * (strip_h - 4))
        x0 = left + int(s * pxs)
        d.rectangle([x0, top + strip_h - 2 - h, x0 + max(1, int(pxs)), top + strip_h - 2], fill=(150, 200, 170))
    for tsec in range(0, int(dur) + 1, 30):
        x0 = left + int(tsec * pxs)
        d.line([x0, top + strip_h + rows, x0, top + strip_h + rows + 4], fill=(220, 220, 220))
        d.text((x0 + 2, top + strip_h + rows + 8), '%d:%02d' % (tsec // 60, tsec % 60), fill=(220, 220, 220))
    for fr in (250, 500, 1000, 2000, 4000, 8000):
        if fr < fmax:
            y0 = top + strip_h + rows - int((mel(fr) - mel(40)) / (mel(fmax) - mel(40)) * rows)
            d.line([left - 4, y0, left, y0], fill=(220, 220, 220))
            d.text((2, y0 - 5), '%gk' % (fr / 1000) if fr >= 1000 else str(fr), fill=(220, 220, 220))
    for s in sections or []:
        x0 = left + int(s['start_s'] * pxs)
        d.line([x0, top, x0, top + strip_h + rows], fill=(255, 255, 255, 90), width=1)
        d.text((x0 + 3, top + 2), s['name'], fill=(255, 235, 190))
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    canvas.save(path, optimize=True)
    return path
