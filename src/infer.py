"""
infer.py — SimpleCNNGRU Inference & Benchmark
==============================================
Usage:
    python src/infer.py                        # run all test trials
    python src/infer.py --benchmark            # latency benchmark only
    python src/infer.py --trial P1_dist_120cm  # specific trial

Output:
    - Per-trial MAE, predictions vs ground truth
    - Inference latency (ms/window), throughput (windows/s), real-time factor
"""

import os, sys, time, argparse
import numpy as np
import torch

# ── path setup ────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from model import build_model
from preprocess import slide_windows, WIN, STRIDE, FS

MODEL_PATH = os.path.join(ROOT, 'model', 'best_model.pt')
DATA_DIR   = os.path.join(ROOT, 'data')

DEVICE = torch.device('cpu')   # RPi uses CPU


# ── model loading ─────────────────────────────────────────────────────────────

def load_model(path=MODEL_PATH):
    model = build_model()
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Loaded: {os.path.basename(path)}")
    print(f"[Model] Parameters: {params:,} ({params/1e3:.1f} K)")
    return model


# ── inference helpers ─────────────────────────────────────────────────────────

@torch.no_grad()
def predict_windows(model, windows_np):
    """
    Run batch inference on pre-extracted windows.

    Parameters
    ----------
    windows_np : ndarray (N, 1, WIN)

    Returns
    -------
    preds : ndarray (N,) — predicted HR in BPM
    elapsed_ms : float — total inference time (ms)
    """
    x = torch.from_numpy(windows_np).to(DEVICE)
    t0 = time.perf_counter()
    out = model(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return out.squeeze(-1).cpu().numpy(), elapsed_ms


@torch.no_grad()
def predict_phase(model, phase):
    """
    Full pipeline: phase array → window extraction → inference → mean HR.

    Returns
    -------
    hr_pred : float — estimated heart rate (BPM)
    n_windows : int
    elapsed_ms : float — inference-only time (ms)
    """
    windows, _ = slide_windows(phase)
    if len(windows) == 0:
        return float('nan'), 0, 0.0
    preds, elapsed_ms = predict_windows(model, windows)
    return float(preds.mean()), len(windows), elapsed_ms


# ── benchmark ─────────────────────────────────────────────────────────────────

def benchmark(model, n_repeats=200):
    """
    Measure single-window and batch (32-window) inference latency.
    """
    print("\n" + "=" * 55)
    print("  INFERENCE BENCHMARK")
    print("=" * 55)

    # single window
    x1 = torch.randn(1, 1, WIN)
    # warmup
    for _ in range(10):
        with torch.no_grad():
            model(x1)

    times_single = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x1)
        times_single.append((time.perf_counter() - t0) * 1000)

    t_med = np.median(times_single)
    t_mean = np.mean(times_single)
    t_std = np.std(times_single)
    throughput = 1000.0 / t_med   # windows/s

    # real-time factor: window covers WIN/FS seconds
    window_duration_s = WIN / FS
    rt_factor = window_duration_s / (t_med / 1000.0)

    print(f"  Window length    : {WIN} frames = {window_duration_s:.1f} s @ {FS} Hz")
    print(f"  Stride           : {STRIDE} frames = {STRIDE/FS:.2f} s")
    print(f"  Latency (median) : {t_med:.2f} ms")
    print(f"  Latency (mean±σ) : {t_mean:.2f} ± {t_std:.2f} ms")
    print(f"  Throughput       : {throughput:.1f} windows/s")
    print(f"  Real-time factor : {rt_factor:.0f}× (model {t_med:.1f}ms vs {window_duration_s*1000:.0f}ms window)")

    # batch benchmark
    x32 = torch.randn(32, 1, WIN)
    times_batch = []
    for _ in range(50):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x32)
        times_batch.append((time.perf_counter() - t0) * 1000)
    t_batch = np.median(times_batch)
    print(f"\n  Batch=32 latency : {t_batch:.1f} ms  ({t_batch/32:.2f} ms/window)")
    print("=" * 55)

    return {
        'latency_median_ms': round(t_med, 3),
        'latency_mean_ms':   round(t_mean, 3),
        'latency_std_ms':    round(t_std, 3),
        'throughput_wps':    round(throughput, 2),
        'realtime_factor':   round(rt_factor, 1),
        'batch32_ms':        round(t_batch, 2),
    }


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate_all(model):
    """
    Run inference on all trials in data/ and report per-trial errors.
    """
    npz_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.npz')])
    if not npz_files:
        print("[!] No .npz files found in data/")
        return

    print("\n" + "=" * 65)
    print("  EVALUATION  —  SimpleCNNGRU  (8020 split, seed=8041)")
    print("=" * 65)
    print(f"  {'Trial':<28} {'HR_GT':>6} {'HR_Pred':>8} {'MAE':>6} {'Windows':>8} {'Time(ms)':>10}")
    print("-" * 65)

    all_mae, all_preds, all_gt = [], [], []
    total_infer_ms = 0.0

    for fname in npz_files:
        d = np.load(os.path.join(DATA_DIR, fname))
        phase = d['phase']
        hr_gt = float(d['hr_bpm'])

        hr_pred, n_win, elapsed_ms = predict_phase(model, phase)
        mae = abs(hr_pred - hr_gt)
        all_mae.append(mae)
        all_preds.append(hr_pred)
        all_gt.append(hr_gt)
        total_infer_ms += elapsed_ms

        label = fname.replace('.npz', '')
        print(f"  {label:<28} {hr_gt:>6.1f} {hr_pred:>8.2f} {mae:>6.3f} {n_win:>8d} {elapsed_ms:>10.2f}")

    print("-" * 65)
    mae_arr = np.array(all_mae)
    print(f"  {'OVERALL':<28} {'':>6} {'':>8} {mae_arr.mean():>6.3f} {'':>8} {total_infer_ms:>9.1f}ms")
    print(f"  MAE: {mae_arr.mean():.4f} ± {mae_arr.std():.4f} BPM")
    print(f"  RMSE: {np.sqrt(np.mean(np.array(all_mae)**2)):.4f} BPM")

    corr = np.corrcoef(all_gt, all_preds)[0, 1] if len(all_gt) > 1 else float('nan')
    print(f"  Pearson R: {corr:.4f}")
    print("=" * 65)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='SimpleCNNGRU Inference')
    parser.add_argument('--benchmark', action='store_true', help='Run latency benchmark')
    parser.add_argument('--trial', type=str, default=None, help='Specific trial name')
    parser.add_argument('--repeats', type=int, default=200, help='Benchmark repeat count')
    args = parser.parse_args()

    print("\n  SimpleCNNGRU — Heart Rate Estimation Inference")
    print(f"  Device: {DEVICE}  |  PyTorch: {torch.__version__}")

    model = load_model()

    if args.benchmark:
        benchmark(model, n_repeats=args.repeats)
    elif args.trial:
        path = os.path.join(DATA_DIR, f'{args.trial}.npz')
        if not os.path.exists(path):
            print(f"[!] Not found: {path}")
            sys.exit(1)
        d = np.load(path)
        hr_pred, n_win, ms = predict_phase(model, d['phase'])
        print(f"\n  Trial   : {args.trial}")
        print(f"  HR (GT) : {float(d['hr_bpm']):.1f} BPM")
        print(f"  HR pred : {hr_pred:.2f} BPM")
        print(f"  MAE     : {abs(hr_pred - float(d['hr_bpm'])):.3f} BPM")
        print(f"  Windows : {n_win}")
        print(f"  Infer   : {ms:.2f} ms total  ({ms/n_win:.3f} ms/window)")
        benchmark(model, n_repeats=args.repeats)
    else:
        evaluate_all(model)
        benchmark(model, n_repeats=args.repeats)


if __name__ == '__main__':
    main()
