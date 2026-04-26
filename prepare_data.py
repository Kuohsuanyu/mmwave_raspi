"""
prepare_data.py — Pre-extract phase signals for RPi deployment
==============================================================
Run this ONCE on the development machine:
    python prepare_data.py

Reads raw .bin files, extracts unwrapped phase signal,
saves compact .npz files to deploy_rpi/data/.

Output per file: { 'phase': ndarray(N,), 'hr_bpm': float }
Size: ~5 KB per trial (vs 586 MB raw .bin)
"""

import os, sys, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)

# -- radar specs ---------------------------------------------------------------
FRAME_RATE      = 20
NUM_CHIRPS      = 128
NUM_RX          = 4
NUM_ADC_SAMPLES = 250

# -- paths ---------------------------------------------------------------------
RADAR_ROOT = os.path.join(PROJECT_ROOT, 'Human', 'Radar data')
HR_ROOT    = os.path.join(PROJECT_ROOT, 'Human', 'HR_Ref_Values')
OUT_DIR    = os.path.join(HERE, 'data')
os.makedirs(OUT_DIR, exist_ok=True)

# -- trials to extract (participant, scenario_folder, condition, rep) ----------
TRIALS = [
    # Distance scenario — 4 participants, varied distances
    ('Participant 1', '1. Distance Scenario', '120 cm',  '1'),
    ('Participant 2', '1. Distance Scenario', '80 cm',   '2'),
    ('Participant 3', '1. Distance Scenario', '160 cm',  '1'),
    ('Participant 4', '1. Distance Scenario', '120 cm',  '3'),
    ('Participant 5', '1. Distance Scenario', '80 cm',   '1'),
    # Orientation scenario
    ('Participant 6', '2. Orientation Scenario', '80 cm- front', '1'),
    ('Participant 7', '2. Orientation Scenario', '80 cm- back',  '2'),
    ('Participant 8', '2. Orientation Scenario', '80 cm- left',  '1'),
    # Angle scenario
    ('Participant 9',  '3. Angle Scenario', '0 deg- 80 cm',  '1'),
    ('Participant 10', '3. Angle Scenario', '30 deg- 80 cm', '1'),
]


def _read_radar(bin_path):
    if not os.path.isfile(bin_path):
        return None
    raw = np.fromfile(bin_path, dtype=np.int16)
    vals_per_frame = NUM_CHIRPS * NUM_RX * NUM_ADC_SAMPLES * 2
    n_frames = len(raw) // vals_per_frame
    if n_frames < 10:
        return None
    raw  = raw[:n_frames * vals_per_frame]
    data = raw.reshape(n_frames, NUM_CHIRPS, NUM_RX, NUM_ADC_SAMPLES, 2)
    c    = data[..., 0].astype(np.float32) + 1j * data[..., 1].astype(np.float32)
    rfft = np.fft.fft(c, axis=-1)
    power      = np.abs(rfft).mean(axis=(0, 1, 2))
    peak_range = int(np.argmax(power[2: NUM_ADC_SAMPLES // 2])) + 2
    sig   = rfft[:, :, :, peak_range].mean(axis=(1, 2))
    phase = np.unwrap(np.angle(sig)).astype(np.float32)
    return phase


def _read_hr(participant, scenario_folder, condition, rep):
    """Try several CSV naming conventions used in the dataset."""
    # map scenario folder → HR ref subfolder name variations
    scenario_map = {
        '1. Distance Scenario': ['Distance Scenario', '1. Distance Scenario'],
        '2. Orientation Scenario': ['Orientation Scenario', '2. Orientation Scenario'],
        '3. Angle Scenario': ['Angle Scenario', '3. Angle Scenario'],
    }
    pnum = participant.replace('Participant ', '')
    rep_tags = [f'R{rep}', f'r{rep}', rep]

    bases = scenario_map.get(scenario_folder, [scenario_folder])
    for base in bases:
        for rtag in rep_tags:
            path = os.path.join(HR_ROOT, participant, base, condition, f'{rtag}.CSV')
            if not os.path.isfile(path):
                path = os.path.join(HR_ROOT, participant, base, condition, f'{rtag}.csv')
            if os.path.isfile(path):
                try:
                    with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
                        rows = list(csv.reader(f))
                    # Row 1 has summary; look for average HR column
                    if len(rows) > 1:
                        header = rows[0]
                        for ci, col in enumerate(header):
                            if 'average heart rate' in col.lower() or 'avg' in col.lower():
                                val = rows[1][ci].strip()
                                if val:
                                    return float(val)
                    # fallback: parse time-series rows, average
                    hrs = []
                    for row in rows[3:]:
                        if len(row) >= 3:
                            try:
                                hrs.append(float(row[2]))
                            except ValueError:
                                pass
                    if hrs:
                        return float(np.mean(hrs))
                except Exception:
                    pass
    return float('nan')


def main():
    print(f"Extracting {len(TRIALS)} trials → {OUT_DIR}\n")
    ok, fail = 0, 0

    for participant, scenario, condition, rep in TRIALS:
        bin_path = os.path.join(RADAR_ROOT, participant, scenario, condition, rep, 'data_Raw_0.bin')
        safe_name = (f"{participant.replace('Participant ', 'P')}_"
                     f"{condition.replace(' ', '_').replace('-', '').replace('.', '')}_"
                     f"r{rep}")
        out_path = os.path.join(OUT_DIR, f'{safe_name}.npz')

        # check already done
        if os.path.exists(out_path):
            print(f"  [skip] {safe_name}")
            ok += 1
            continue

        # read radar
        print(f"  Extracting {safe_name} ...", end=' ', flush=True)
        phase = _read_radar(bin_path)
        if phase is None:
            # try alternate condition folder names
            alt_paths = []
            cdir = os.path.join(RADAR_ROOT, participant, scenario)
            if os.path.isdir(cdir):
                for d in os.listdir(cdir):
                    if condition.lower().replace(' ', '') in d.lower().replace(' ', ''):
                        alt_paths.append(os.path.join(cdir, d, rep, 'data_Raw_0.bin'))
            for ap in alt_paths:
                phase = _read_radar(ap)
                if phase is not None:
                    break

        if phase is None:
            print(f"FAIL (bin not found: {bin_path})")
            fail += 1
            continue

        hr_bpm = _read_hr(participant, scenario, condition, rep)
        if np.isnan(hr_bpm):
            print(f"WARNING (HR NaN) — using phase only")

        np.savez_compressed(out_path, phase=phase, hr_bpm=np.float32(hr_bpm))
        size_kb = os.path.getsize(out_path) / 1024
        print(f"OK  ({len(phase)} frames, HR={hr_bpm:.1f} BPM, {size_kb:.1f} KB)")
        ok += 1

    print(f"\nDone: {ok} OK, {fail} failed")
    print(f"Data dir total: {sum(os.path.getsize(os.path.join(OUT_DIR,f)) for f in os.listdir(OUT_DIR))/1024:.1f} KB")


if __name__ == '__main__':
    main()
