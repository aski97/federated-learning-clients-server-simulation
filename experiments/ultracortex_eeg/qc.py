"""
Per-trial quality control of the raw Ultracortex EEG 2024 recordings
(https://github.com/aski97/Ultracortex-EEG-2024-Dataset, folder raw_data/<subject>/<session>/<class>/*.fif).

The recorder stopped each trial after 3 s of LSL *timestamps*, so the number of samples per file varies
(975-2150) and does not tell the real sampling rate. The mains interference (50 Hz) is used as a clock:
a fixed-rate recording shows it at the same frequency in cycles per sample, so fs_true = 50 / peak.

Columns of the output CSV:
  subject, session, label (0 left, 1 right, 2 rest), file, n_samples,
  mains_peak_cps, mains_prominence   peak of the median channel spectrum in 0.08-0.5 cycles/sample
  clock            'board' (fs_true 100-150 Hz, the OpenBCI Cyton+Daisy rate), 'resampled' (> 150 Hz, samples
                   most likely interpolated by the acquisition software) or 'unknown' (no clear mains peak)
  fs_true, duration_s   sampling rate and real duration (empty if the clock is unknown)
  railed_channels  channels at the amplifier full scale (> 95% of 187500 uV) for > 10% of the trial
  flat_channels    channels with < 0.5 uV standard deviation in 4-40 Hz (no signal)
  rank             rank of the 16-channel trial (< 16: identical or linearly dependent channels)
  usable           board clock, rank >= 12 and at least 12 channels neither railed nor flat

Usage:
    uv run python experiments/ultracortex_eeg/qc.py [--raw-dir ~/tests_tff/Ultracortex-EEG-2024-Dataset/raw_data]
                                                    [--out experiments/ultracortex_eeg/datasets/raw_qc.csv]
"""
import argparse
import csv
import glob
import os

import mne
import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt, welch

MAINS_HZ = 50.0
RAIL_UV = 187500.0           # OpenBCI Cyton full scale with gain 24
MIN_PROMINENCE = 20.0        # peak / median spectrum in the search band
MIN_GOOD_CHANNELS = 12
MIN_RANK = 12


def mains_clock(x: np.ndarray) -> tuple:
    """(peak in cycles/sample, prominence) of the median normalized channel spectrum in 0.08-0.5 c/s."""
    freqs, power = welch(detrend(x, axis=1), fs=1.0, nperseg=min(512, x.shape[1]), axis=1)
    power = np.nanmedian(power / (power.sum(axis=1, keepdims=True) + 1e-30), axis=0)
    band = (freqs > 0.08) & (freqs < 0.5)
    peak = freqs[band][np.argmax(power[band])]
    return float(peak), float(power[band].max() / (np.median(power[band]) + 1e-30))


def trial_qc(path: str) -> dict:
    raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    x = raw.get_data()  # values are in uV (stored by the recorder without unit conversion)
    nominal_fs = raw.info["sfreq"]
    subject, session, label = (int(p) for p in path.split(os.sep)[-4:-1])

    peak, prominence = mains_clock(x)
    fs_true = MAINS_HZ / peak if prominence >= MIN_PROMINENCE else None
    if fs_true is None:
        clock = "unknown"
    elif 100 <= fs_true <= 150:
        clock = "board"
    else:
        clock = "resampled"

    railed = np.where((np.abs(x) > 0.95 * RAIL_UV).mean(axis=1) > 0.1)[0]
    band_passed = sosfiltfilt(butter(4, [4, 40], btype="band", fs=nominal_fs, output="sos"), x, axis=1)
    flat = np.where(band_passed.std(axis=1) < 0.5)[0]
    good_channels = x.shape[0] - len(set(railed) | set(flat))
    rank = int(np.linalg.matrix_rank(x))

    return {
        "subject": subject, "session": session, "label": label, "file": os.path.basename(path),
        "n_samples": x.shape[1], "mains_peak_cps": round(peak, 5), "mains_prominence": round(prominence, 1),
        "clock": clock, "fs_true": round(fs_true, 2) if fs_true else "",
        "duration_s": round(x.shape[1] / fs_true, 3) if fs_true else "",
        "railed_channels": " ".join(str(c + 1) for c in railed), "flat_channels": " ".join(str(c + 1) for c in flat),
        "rank": rank,
        "usable": int(clock == "board" and rank >= MIN_RANK and good_channels >= MIN_GOOD_CHANNELS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=os.path.expanduser("~/tests_tff/Ultracortex-EEG-2024-Dataset/raw_data"))
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets",
                                                      "raw_qc.csv"))
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw_dir, "*", "*", "*", "*.fif")))
    if not files:
        raise SystemExit(f"No .fif files under {args.raw_dir}")
    rows = [trial_qc(f) for f in files]
    rows.sort(key=lambda r: (r["subject"], r["session"], r["label"], r["file"]))
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} trials -> {args.out}")
    print("subject | trials | board clock | resampled | unknown | usable")
    for s in sorted({r["subject"] for r in rows}):
        sub = [r for r in rows if r["subject"] == s]
        count = lambda key, value: sum(r[key] == value for r in sub)
        print(f"   {s}    |  {len(sub):>4}  |    {count('clock', 'board'):>4}     |   {count('clock', 'resampled'):>4}    |"
              f"  {count('clock', 'unknown'):>4}   |  {count('usable', 1):>4}")
    print(f"usable: {sum(r['usable'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
