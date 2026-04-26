"""
radar_reader.py — Raw .bin → Unwrapped Phase
=============================================
Implements the radar front-end processing:
  1. Read int16 I/Q data
  2. Reshape (n_frames, 128 chirps, 4 RX, 250 ADC)
  3. Range FFT per chirp
  4. Peak range bin selection (max energy, skip DC)
  5. Average over chirps × RX antennas
  6. Phase extraction + unwrap

Input : path to data_Raw_0.bin (DCA1000 / AWR1642 format)
Output: phase ndarray (n_frames,) float32
"""

import os
import numpy as np

NUM_CHIRPS      = 128
NUM_RX          = 4
NUM_ADC_SAMPLES = 250
VALS_PER_FRAME  = NUM_CHIRPS * NUM_RX * NUM_ADC_SAMPLES * 2   # int16 values per frame


def read_bin(bin_path, max_frames=None):
    """
    Read radar .bin and return unwrapped phase signal.

    Parameters
    ----------
    bin_path  : str   — path to data_Raw_0.bin
    max_frames: int   — if set, only read first N frames (for truncated files)

    Returns
    -------
    phase : ndarray (n_frames,) float32
    """
    if not os.path.isfile(bin_path):
        raise FileNotFoundError(f"Bin file not found: {bin_path}")

    count = max_frames * VALS_PER_FRAME if max_frames else -1
    raw   = np.fromfile(bin_path, dtype=np.int16, count=count)

    n_frames = len(raw) // VALS_PER_FRAME
    if n_frames < 10:
        raise ValueError(f"Too few frames ({n_frames}) in {bin_path}")

    raw  = raw[:n_frames * VALS_PER_FRAME]
    data = raw.reshape(n_frames, NUM_CHIRPS, NUM_RX, NUM_ADC_SAMPLES, 2)

    # Build complex signal
    c = (data[..., 0].astype(np.float32)
         + 1j * data[..., 1].astype(np.float32))

    # Range FFT along ADC samples axis
    rfft = np.fft.fft(c, axis=-1)   # (n_frames, 128, 4, 250)

    # Peak range bin: max average energy, skip DC (bins 0-1)
    power      = np.abs(rfft).mean(axis=(0, 1, 2))          # (250,)
    peak_range = int(np.argmax(power[2: NUM_ADC_SAMPLES // 2])) + 2

    # Extract target range bin, average over chirps and RX
    sig   = rfft[:, :, :, peak_range].mean(axis=(1, 2))     # (n_frames,) complex

    # Unwrapped phase
    phase = np.unwrap(np.angle(sig)).astype(np.float32)
    return phase, peak_range
