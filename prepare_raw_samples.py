"""
prepare_raw_samples.py — Truncate .bin files to minimal size for RPi demo
=========================================================================
Run ONCE on development machine:
    python prepare_raw_samples.py

Truncates each selected trial to exactly N_FRAMES frames (640 = 1 full window + 2 strides).
Output: data/raw/<name>.bin  (~310 MB each)

Radar frame size: 128 chirps × 4 RX × 250 ADC × 2 (IQ) × 2 bytes = 512,000 bytes/frame
640 frames × 512,000 = ~310 MB per file (vs 586 MB original)
"""

import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
RADAR_ROOT = os.path.join(PROJECT_ROOT, 'Human', 'Radar data')
OUT_DIR = os.path.join(HERE, 'data', 'raw')
os.makedirs(OUT_DIR, exist_ok=True)

# Radar specs
NUM_CHIRPS      = 128
NUM_RX          = 4
NUM_ADC_SAMPLES = 250
VALS_PER_FRAME  = NUM_CHIRPS * NUM_RX * NUM_ADC_SAMPLES * 2  # int16 values

# Keep enough frames for 2 windows (WIN=600, STRIDE=35 → 635 frames)
# Add small buffer → 660 frames
N_FRAMES = 660

# Two trials: different scenario/distance to show variety
TRIALS = [
    {
        'name':   'P1_dist_120cm',
        'bin':    os.path.join(RADAR_ROOT,
                      'Participant 1', '1. Distance Scenario', '120 cm', '1', 'data_Raw_0.bin'),
        'hr_bpm': 76.0,
        'note':   'Distance 120 cm, Participant 1',
    },
    {
        'name':   'P6_orient_front',
        'bin':    os.path.join(RADAR_ROOT,
                      'Participant 6', '2. Orientation Scenario', '80 cm- front', '1', 'data_Raw_0.bin'),
        'hr_bpm': 73.0,
        'note':   'Orientation Front 80 cm, Participant 6',
    },
]


def truncate_bin(src, dst, n_frames, name):
    if not os.path.isfile(src):
        # try alternate orientation folder name
        parent = os.path.dirname(os.path.dirname(src))
        cond = os.path.basename(os.path.dirname(os.path.dirname(src)))
        rep  = os.path.basename(os.path.dirname(src))
        # search for matching subfolder
        for d in os.listdir(parent) if os.path.isdir(parent) else []:
            if 'front' in d.lower():
                alt = os.path.join(parent, d, rep, 'data_Raw_0.bin')
                if os.path.isfile(alt):
                    src = alt
                    break
    if not os.path.isfile(src):
        print(f"  [SKIP] {name}: source not found at {src}")
        return False

    n_vals = n_frames * VALS_PER_FRAME
    raw    = np.fromfile(src, dtype=np.int16, count=n_vals)
    if len(raw) < n_vals:
        actual = len(raw) // VALS_PER_FRAME
        print(f"  [WARN] {name}: only {actual} frames available, using all")
        n_frames = actual
        raw = raw[:actual * VALS_PER_FRAME]

    raw.tofile(dst)
    size_mb = os.path.getsize(dst) / 1024 / 1024
    print(f"  [OK]   {name}: {n_frames} frames → {size_mb:.1f} MB  ({dst})")
    return True


def main():
    print(f"Truncating {len(TRIALS)} .bin files to {N_FRAMES} frames each")
    print(f"Output: {OUT_DIR}\n")

    meta_lines = []
    for t in TRIALS:
        dst = os.path.join(OUT_DIR, f"{t['name']}.bin")
        if os.path.exists(dst):
            size_mb = os.path.getsize(dst) / 1024 / 1024
            print(f"  [skip] {t['name']} ({size_mb:.1f} MB already exists)")
            meta_lines.append(f"{t['name']}.bin|{t['hr_bpm']}|{t['note']}")
            continue
        ok = truncate_bin(t['bin'], dst, N_FRAMES, t['name'])
        if ok:
            meta_lines.append(f"{t['name']}.bin|{t['hr_bpm']}|{t['note']}")

    # write metadata file
    meta_path = os.path.join(OUT_DIR, 'metadata.csv')
    with open(meta_path, 'w') as f:
        f.write("filename,hr_bpm,note\n")
        for line in meta_lines:
            f.write(line + "\n")

    total = sum(os.path.getsize(os.path.join(OUT_DIR, f))
                for f in os.listdir(OUT_DIR) if f.endswith('.bin'))
    print(f"\nTotal raw data size: {total/1024/1024:.1f} MB")
    print("Done.")


if __name__ == '__main__':
    main()
