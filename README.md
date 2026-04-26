# SimpleCNNGRU — Raspberry Pi Deployment

Heart rate estimation from radar phase signal.  
Model: SimpleCNNGRU (~185K parameters, CPU inference)

---

## Directory Structure

```
deploy_rpi/
├── model/
│   └── best_model.pt              # trained weights (505 KB)
├── data/
│   ├── *.npz                      # pre-extracted phase signals (~5 KB each, 10 trials)
│   └── raw/
│       ├── P1_dist_120cm.bin      # truncated raw radar (660 frames = 322 MB)
│       ├── P6_orient_front.bin    # truncated raw radar (660 frames = 322 MB)
│       └── metadata.csv           # ground truth HR
├── src/
│   ├── model.py                   # SimpleCNNGRU architecture
│   ├── preprocess.py              # Hilbert envelope extraction
│   ├── radar_reader.py            # .bin → Range FFT → phase
│   ├── infer.py                   # fast path: .npz → HR + benchmark
│   └── infer_from_bin.py          # full path: .bin → HR + stage timing
├── prepare_data.py                # dev machine: .bin → .npz (already done)
├── prepare_raw_samples.py         # dev machine: truncate .bin (already done)
├── requirements.txt
├── setup.sh
└── README.md
```

---

## Setup (Raspberry Pi 4B, 64-bit OS)

```bash
bash setup.sh
```

Manual install:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy
```

---

## Usage

### Path A — Pre-extracted phase (.npz) — Fast evaluation, 10 trials

```bash
python src/infer.py               # all 10 trials + benchmark
python src/infer.py --benchmark   # latency only
python src/infer.py --trial P1_120_cm_r1
```

### Path B — Raw radar data (.bin) — Full end-to-end pipeline, 2 trials

```bash
python src/infer_from_bin.py                              # all .bin in data/raw/
python src/infer_from_bin.py --benchmark                  # stage-by-stage timing
python src/infer_from_bin.py --file data/raw/P1_dist_120cm.bin --hr 76.0
```

### Two-path comparison (dev machine baseline)

| Stage                  | Path A (.npz) | Path B (.bin) |
|------------------------|---------------|---------------|
| Range FFT              | — (pre-done)  | ~2260 ms      |
| Phase unwrap           | — (pre-done)  | ~0.05 ms      |
| Hilbert + windowing    | ~0.8 ms       | ~0.8 ms       |
| Model inference        | ~2.1 ms/win   | ~1.4 ms/win   |
| **Total**              | **~3 ms**     | **~2264 ms**  |

> Range FFT dominates because it processes 660 frames × 128 chirps × 4 RX simultaneously.
> Model inference is <2 ms and is never the bottleneck.

---

## Signal Processing Pipeline

```
Raw radar .bin (AWR1642 + DCA1000)
  │
  ├─ Range FFT (250-pt) per chirp
  ├─ Peak range bin selection (max energy, skip DC)
  ├─ Average over 128 chirps × 4 RX antennas
  ├─ Phase extraction → unwrap
  │                          → phase (N frames, float32)  [saved in .npz]
  │
  └─ [inference pipeline below — runs on RPi]
     ├─ Bandpass filter [0.8–2.5 Hz, Butterworth 4th order]
     ├─ Hilbert envelope
     ├─ Z-score normalization
     ├─ Sliding windows (WIN=600, STRIDE=35)  → (N_win, 1, 600)
     └─ SimpleCNNGRU → HR prediction (BPM)
```

Window: 600 frames = 30 s @ 20 Hz  
Stride: 35 frames = 1.75 s  

---

## Model Architecture

| Layer    | Output Shape  | Params  |
|----------|---------------|---------|
| Input    | (B, 1, 600)   | —       |
| Conv1d + BN (k=7, s=2) | (B, 32, 300) | 224     |
| Conv1d + BN (k=5, s=2) | (B, 64, 150) | 10,240  |
| Conv1d + BN (k=3, s=2) | (B, 128, 75) | 24,576  |
| BiGRU (hidden=64×2)    | (B, 75, 128) | 148,992 |
| AvgPool + MaxPool + cat | (B, 256)    | —       |
| Linear(256→64→1)        | (B, 1)      | 16,513  |
| **Total**               |             | **126.5 K** |

---

## Expected Performance

| Metric   | Value          |
|----------|----------------|
| MAE      | 0.845 BPM      |
| RMSE     | 1.257 BPM      |
| Pearson R| 0.987          |
| MRE      | 1.13 %         |

*Evaluated on 8020 split, seed=8041, WIN=600, STRIDE=35*

---

## Hardware Requirements

| Component | Minimum       | Tested       |
|-----------|---------------|--------------|
| RPi model | RPi 3B+       | RPi 4B 4GB   |
| OS        | 64-bit        | Bookworm     |
| RAM       | 1 GB          | 4 GB         |
| Storage   | 2 GB free     | —            |
