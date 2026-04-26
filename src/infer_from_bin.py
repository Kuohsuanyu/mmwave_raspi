"""
infer_from_bin.py — Full Pipeline: Raw .bin → Heart Rate
=========================================================
Demonstrates complete end-to-end inference starting from raw radar data.

Usage:
    python src/infer_from_bin.py                     # all trials in data/raw/
    python src/infer_from_bin.py --benchmark         # latency breakdown by stage
    python src/infer_from_bin.py --file data/raw/P1_dist_120cm.bin --hr 76.0

Timing breakdown reported:
    Stage 1 — Range FFT + peak bin selection
    Stage 2 — Phase unwrap
    Stage 3 — Hilbert envelope + windowing
    Stage 4 — Model inference
    Total pipeline latency
"""

import os, sys, time, argparse, csv
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from model       import build_model
from preprocess  import slide_windows, extract_hilb, WIN, STRIDE, FS
from radar_reader import read_bin, NUM_CHIRPS, NUM_RX, NUM_ADC_SAMPLES, VALS_PER_FRAME

MODEL_PATH = os.path.join(ROOT, 'model', 'best_model.pt')
RAW_DIR    = os.path.join(ROOT, 'data', 'raw')
DEVICE     = torch.device('cpu')


# ── model loading ─────────────────────────────────────────────────────────────

def load_model():
    model = build_model()
    state = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


# ── timed pipeline stages ─────────────────────────────────────────────────────

def run_stage1_range_fft(bin_path):
    """Stage 1: Read .bin → Range FFT → peak bin selection."""
    t0  = time.perf_counter()
    raw = np.fromfile(bin_path, dtype=np.int16)
    n_frames = len(raw) // VALS_PER_FRAME
    raw  = raw[:n_frames * VALS_PER_FRAME]
    data = raw.reshape(n_frames, NUM_CHIRPS, NUM_RX, NUM_ADC_SAMPLES, 2)
    c    = data[..., 0].astype(np.float32) + 1j * data[..., 1].astype(np.float32)
    rfft = np.fft.fft(c, axis=-1)
    power      = np.abs(rfft).mean(axis=(0, 1, 2))
    peak_range = int(np.argmax(power[2: NUM_ADC_SAMPLES // 2])) + 2
    sig        = rfft[:, :, :, peak_range].mean(axis=(1, 2))
    t1 = time.perf_counter()
    return sig, n_frames, peak_range, (t1 - t0) * 1000


def run_stage2_phase(sig):
    """Stage 2: Complex signal → unwrapped phase."""
    t0    = time.perf_counter()
    phase = np.unwrap(np.angle(sig)).astype(np.float32)
    t1    = time.perf_counter()
    return phase, (t1 - t0) * 1000


def run_stage3_hilbert(phase):
    """Stage 3: Phase → Hilbert windows."""
    t0 = time.perf_counter()
    windows, indices = slide_windows(phase)
    t1 = time.perf_counter()
    return windows, indices, (t1 - t0) * 1000


@torch.no_grad()
def run_stage4_infer(model, windows):
    """Stage 4: Windows → HR predictions."""
    x  = torch.from_numpy(windows).to(DEVICE)
    t0 = time.perf_counter()
    out = model(x)
    t1  = time.perf_counter()
    preds = out.squeeze(-1).cpu().numpy()
    return preds, (t1 - t0) * 1000


# ── full pipeline ─────────────────────────────────────────────────────────────

def infer_bin(model, bin_path, hr_gt=None, verbose=True):
    """
    Run full pipeline on one .bin file and report timing.

    Returns
    -------
    dict with hr_pred, mae, n_frames, n_windows, timing breakdown
    """
    name = os.path.basename(bin_path).replace('.bin', '')

    sig, n_frames, peak_bin, t1_ms = run_stage1_range_fft(bin_path)
    phase,                  t2_ms  = run_stage2_phase(sig)
    windows, _,             t3_ms  = run_stage3_hilbert(phase)

    if len(windows) == 0:
        if verbose:
            print(f"  [!] {name}: no complete windows (need {WIN} frames, got {n_frames})")
        return None

    preds,                  t4_ms  = run_stage4_infer(model, windows)
    hr_pred   = float(preds.mean())
    total_ms  = t1_ms + t2_ms + t3_ms + t4_ms
    mae       = abs(hr_pred - hr_gt) if hr_gt is not None else float('nan')

    if verbose:
        print(f"\n  {'Trial':<24}: {name}")
        print(f"  {'Frames':<24}: {n_frames}  ({n_frames/FS:.1f} s @ {FS} Hz)")
        print(f"  {'Peak range bin':<24}: {peak_bin}")
        print(f"  {'Windows':<24}: {len(windows)}  (WIN={WIN}, STRIDE={STRIDE})")
        if hr_gt is not None:
            print(f"  {'HR ground truth':<24}: {hr_gt:.1f} BPM")
        print(f"  {'HR predicted':<24}: {hr_pred:.2f} BPM")
        if hr_gt is not None:
            print(f"  {'MAE':<24}: {mae:.3f} BPM")
        print(f"\n  --- Timing Breakdown ---")
        print(f"  {'Stage 1 (Range FFT)':<28}: {t1_ms:8.1f} ms")
        print(f"  {'Stage 2 (Phase unwrap)':<28}: {t2_ms:8.3f} ms")
        print(f"  {'Stage 3 (Hilbert+window)':<28}: {t3_ms:8.3f} ms")
        print(f"  {'Stage 4 (Model infer)':<28}: {t4_ms:8.3f} ms  ({t4_ms/len(windows):.3f} ms/win)")
        print(f"  {'Total pipeline':<28}: {total_ms:8.1f} ms")

    return dict(name=name, hr_pred=hr_pred, hr_gt=hr_gt, mae=mae,
                n_frames=n_frames, n_windows=len(windows),
                t_fft_ms=t1_ms, t_phase_ms=t2_ms,
                t_hilbert_ms=t3_ms, t_infer_ms=t4_ms, t_total_ms=total_ms)


# ── benchmark ─────────────────────────────────────────────────────────────────

def benchmark_stages(model, n_repeats=100):
    """Benchmark each pipeline stage individually."""
    print("\n" + "=" * 60)
    print("  STAGE-BY-STAGE BENCHMARK")
    print("=" * 60)

    # Use first available .bin
    bins = [f for f in os.listdir(RAW_DIR) if f.endswith('.bin')] if os.path.isdir(RAW_DIR) else []
    if not bins:
        print("  [!] No .bin files in data/raw/ — benchmark on synthetic data")
        _benchmark_model_only(model, n_repeats)
        return

    bin_path = os.path.join(RAW_DIR, sorted(bins)[0])
    print(f"  File: {os.path.basename(bin_path)}")

    # Stage 1
    t1s = []
    for _ in range(min(n_repeats, 5)):   # FFT is slow, fewer repeats
        _, _, _, ms = run_stage1_range_fft(bin_path)
        t1s.append(ms)

    # Stage 2+3 on cached sig
    sig, n_frames, _, _ = run_stage1_range_fft(bin_path)
    t2s, t3s = [], []
    for _ in range(n_repeats):
        phase, ms2 = run_stage2_phase(sig)
        windows, _, ms3 = run_stage3_hilbert(phase)
        t2s.append(ms2)
        t3s.append(ms3)

    # Stage 4
    t4s = []
    for _ in range(n_repeats):
        _, ms4 = run_stage4_infer(model, windows)
        t4s.append(ms4)

    n_win = len(windows)
    dur_s = n_frames / FS

    def fmt(arr, label):
        a = np.array(arr)
        print(f"  {label:<30}: {np.median(a):7.2f} ms  (mean {a.mean():.2f} ± {a.std():.2f})")

    fmt(t1s, "Stage 1: Range FFT")
    fmt(t2s, "Stage 2: Phase unwrap")
    fmt(t3s, f"Stage 3: Hilbert (×{n_win} win)")
    fmt(t4s, f"Stage 4: Model infer (×{n_win} win)")

    total_med = (np.median(t1s) + np.median(t2s) +
                 np.median(t3s) + np.median(t4s))
    print(f"  {'Total (median sum)':<30}: {total_med:7.1f} ms")
    print(f"  {'Recording duration':<30}: {dur_s*1000:7.0f} ms  ({dur_s:.1f} s)")
    print(f"  {'Real-time factor (total)':<30}: {dur_s*1000/total_med:7.0f}×")
    print(f"  {'Model only per window':<30}: {np.median(t4s)/n_win:7.3f} ms/win")
    print("=" * 60)


def _benchmark_model_only(model, n_repeats):
    x = torch.randn(1, 1, WIN)
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.median(times)
    print(f"  Model (1 window): {t:.2f} ms median  ({1000/t:.0f} windows/s)")


# ── evaluate all .bin files ───────────────────────────────────────────────────

def evaluate_all_bins(model):
    if not os.path.isdir(RAW_DIR):
        print("[!] data/raw/ not found. Run prepare_raw_samples.py first.")
        return

    bins = sorted([f for f in os.listdir(RAW_DIR) if f.endswith('.bin')])
    if not bins:
        print("[!] No .bin files found in data/raw/")
        return

    # load metadata
    hr_map = {}
    meta_path = os.path.join(RAW_DIR, 'metadata.csv')
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            for row in csv.DictReader(f):
                hr_map[row['filename']] = float(row['hr_bpm'])

    print("\n" + "=" * 60)
    print("  FULL PIPELINE EVALUATION  (Raw .bin → HR)")
    print("=" * 60)

    results = []
    for fname in bins:
        hr_gt = hr_map.get(fname)
        res = infer_bin(model, os.path.join(RAW_DIR, fname), hr_gt=hr_gt, verbose=True)
        if res:
            results.append(res)
            print()

    if len(results) > 1:
        maes = [r['mae'] for r in results if not np.isnan(r['mae'])]
        print("=" * 60)
        print(f"  Overall MAE : {np.mean(maes):.3f} BPM  (n={len(maes)})")
        print("=" * 60)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='Full pipeline: .bin → HR')
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--file', type=str, default=None)
    p.add_argument('--hr',   type=float, default=None)
    p.add_argument('--repeats', type=int, default=100)
    args = p.parse_args()

    print("\n  SimpleCNNGRU — Full Radar Pipeline Inference")
    print(f"  Device: {DEVICE}  |  PyTorch: {torch.__version__}")

    model = load_model()
    params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {params:,} ({params/1e3:.1f} K)\n")

    if args.benchmark:
        benchmark_stages(model, n_repeats=args.repeats)
    elif args.file:
        infer_bin(model, args.file, hr_gt=args.hr, verbose=True)
        benchmark_stages(model, n_repeats=args.repeats)
    else:
        evaluate_all_bins(model)
        benchmark_stages(model, n_repeats=args.repeats)


if __name__ == '__main__':
    main()
