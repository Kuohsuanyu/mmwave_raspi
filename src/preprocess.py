"""
preprocess.py — Radar Signal Processing Pipeline
=================================================
Converts raw unwrapped phase signal to Hilbert envelope feature.

Pipeline:
  phase (N,) → bandpass [0.8-2.5 Hz] → Hilbert envelope → z-score → (1, WIN)
"""

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.signal import hilbert as scipy_hilbert

FS      = 20.0          # radar frame rate (Hz)
HR_BAND = (0.8, 2.5)    # heart rate band (Hz)
WIN     = 600           # window length (30 s @ 20 Hz)
STRIDE  = 35            # stride (1.75 s)


def _bandpass(signal, low=HR_BAND[0], high=HR_BAND[1], fs=FS, order=4):
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, signal).astype(np.float32)


def _znorm(x):
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


def extract_hilb(phase_seg):
    """
    Extract Hilbert envelope feature from a phase segment.

    Parameters
    ----------
    phase_seg : ndarray (WIN,) — unwrapped phase values

    Returns
    -------
    feature : ndarray (1, WIN) float32
    """
    bp  = _bandpass(phase_seg)
    env = np.abs(scipy_hilbert(bp)).astype(np.float32)
    return _znorm(env)[np.newaxis, :]   # (1, WIN)


def slide_windows(phase, win=WIN, stride=STRIDE):
    """
    Slide windows over a phase signal and extract Hilbert features.

    Returns
    -------
    windows : ndarray (N_windows, 1, WIN) float32
    indices : list of (start, end) frame indices
    """
    windows, indices = [], []
    for start in range(0, len(phase) - win + 1, stride):
        seg = phase[start: start + win]
        windows.append(extract_hilb(seg))
        indices.append((start, start + win))
    if not windows:
        return np.empty((0, 1, win), dtype=np.float32), []
    return np.stack(windows, axis=0), indices
