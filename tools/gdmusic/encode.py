"""File output: 16-bit WAV (stdlib), OGG Vorbis and MP3 through ffmpeg when it is installed."""
from __future__ import annotations

import os
import shutil
import subprocess
import wave

import numpy as np


def write_wav(path, x, sr):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    x = np.atleast_2d(x)
    data = np.round(np.clip(x, -1, 1).T * 32767).astype('<i2').tobytes()
    with wave.open(path, 'wb') as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data)


def have_ffmpeg():
    return shutil.which('ffmpeg') is not None


def encode(wav_path, out_path, fmt, quality=None):
    """fmt 'ogg' (libvorbis, quality -1..10, default 1.5) or 'mp3' (libmp3lame, kbps, default 80)."""
    if fmt == 'ogg':
        args = ['-c:a', 'libvorbis', '-q:a', str(quality if quality is not None else 1.5)]
    elif fmt == 'mp3':
        args = ['-c:a', 'libmp3lame', '-b:a', '%dk' % int(quality or 80)]
    else:
        raise ValueError(fmt)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav_path, '-map_metadata', '-1', '-bitexact'] + args + [out_path],
                   check=True)
    return out_path


def decode_f32(path, sr):
    """Decode any audio file to a (channels, n) float32 array via ffmpeg (for checking encoded files)."""
    p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', path, '-f', 'f32le', '-ar', str(sr), '-ac', '2', '-'],
                       check=True, capture_output=True)
    return np.frombuffer(p.stdout, np.float32).reshape(-1, 2).T
