# Noisy clients

## Why this experiment

The Ultracortex EEG recordings (`experiments/ultracortex_eeg`) cannot be decoded: every pipeline stays at chance.
The quality control of the raw files (`experiments/ultracortex_eeg/qc.py`) shows why: the acquisition has defects
that cannot be repaired afterwards, and the recordings cannot be repeated.

- **Timing**: the recorder stopped each trial after 3 s of timestamps, but the real duration of the files ranges
  from about 2.2 s (samples resampled by the software) to about 9 s (board clock). The mains interference at 50 Hz,
  used as a clock, reveals this.
- **Degenerate trials**: 15% of the trials have all channels identical (rank ≤ 3 out of 16).
- **Bad channels**: in the other trials, channels saturated at the amplifier full scale or flat (no contact).

In a real federation, some clients will record like this: cheap headsets, users without supervision, poor
electrode contact. Instead of discarding the Ultracortex data, this experiment uses its defects as a **case study
on noisy clients**.

## The question

**How much do clients with these acquisition defects harm the federation, and what limits the damage?**

Two mitigations are compared:

1. **Robust aggregation on the server**: FedMedian and FedTrimmedMean (Yin et al. 2018) were designed to ignore
   anomalous client updates.
2. **Quality control on the client**: every client cleans its own data before training, without labels, as a real
   device could do. Degenerate training trials are dropped, and bad channels (flat or saturated) are replaced by
   the mean of the 4 nearest good electrodes. Timing errors cannot be detected from the signal.

## Design

- **Clean data**: raw BNCI2014_001 trials (MOABB, 8–35 Hz, 22 channels, left vs right hand), one subject per client
  (9 clients). These recordings are good, and the BNCI experiment is the reference: FedAvg reaches 0.75.
- **Defects**: injected into all the trials (train and test) of k clients, with the rates measured on the raw
  Ultracortex recordings (`experiments/ultracortex_eeg/datasets/raw_qc.csv`):
  - every trial is rescaled in time by a real-duration / 3 s factor drawn from the Ultracortex files;
  - 15% of the trials become degenerate (all channels copies of one);
  - in the other trials, each channel is saturated with probability 36% or flat with probability 12%.
- **Features and model**: the same as the BNCI experiment. Regularized covariances → tangent space fitted on the
  client's training data → per-client standardization → logistic regression, with the local training of
  `experiments/bnci2014_001/client.py` (SGD, 5 epochs, 32 rounds).
- **Grid**: k ∈ {0, 2, 4, 6} corrupted clients × {FedAvg, FedMedian, FedTrimmedMean (30% trimmed)} × quality
  control on/off × 3 seeds, for 72 runs. The seed chooses which clients are corrupted; with more corrupted clients
  the set grows (the 2 of k = 2 are among the 4 of k = 4).
- **Metric**: the change of the final test accuracy of every subject with respect to the same subject in the run
  without corrupted clients (same algorithm and seed, no quality control). This paired comparison is needed
  because the clean subjects differ between runs: a raw mean would mix the damage with the difficulty of the
  subjects that happen to be clean.

The federation runs in a single process (`InProcessTransport`), which gives the same results as over TCP.

## Results

Final accuracy without corrupted clients: FedAvg 0.750, FedMedian 0.750, FedTrimmedMean 0.759.

Change of accuracy (mean ± std over the 3 seeds) of the **clean** clients and of the **corrupted** clients:

| corrupted | QC | FedAvg clean | FedAvg corrupted | FedMedian clean | FedMedian corrupted | FedTrimmedMean clean | FedTrimmedMean corrupted |
|---|---|---|---|---|---|---|---|
| 2 | off | −0.015±0.005 | −0.296±0.063 | −0.021±0.018 | −0.296±0.117 | −0.026±0.010 | −0.322±0.081 |
| 2 | on | **+0.002±0.010** | −0.262±0.092 | −0.021±0.011 | −0.271±0.133 | −0.025±0.011 | −0.285±0.089 |
| 4 | off | −0.021±0.003 | −0.245±0.040 | −0.038±0.015 | −0.227±0.050 | −0.033±0.015 | −0.229±0.045 |
| 4 | on | **−0.001±0.010** | −0.215±0.054 | −0.038±0.007 | −0.200±0.027 | −0.028±0.016 | −0.221±0.043 |
| 6 | off | −0.022±0.014 | −0.231±0.024 | −0.048±0.012 | −0.208±0.026 | −0.042±0.004 | −0.231±0.018 |
| 6 | on | **−0.014±0.010** | −0.197±0.044 | −0.060±0.013 | −0.215±0.027 | −0.043±0.029 | −0.219±0.029 |

## Conclusions

- **Client-side quality control + FedAvg protects the clean clients almost completely**: they lose 1.5–2.2 points
  without it and 0–1.4 points with it, even when 6 of the 9 clients are corrupted.
- **Robust aggregation does not help; it hurts.** FedMedian and FedTrimmedMean cost the clean clients 2–6 points,
  more than FedAvg, with or without quality control. These defects do not produce anomalous updates (every client
  standardizes its own features). The corrupted clients are uninformative, not adversarial. Median and trimmed mean
  then mostly discard useful information from subjects that are genuinely different from each other.
- **Corrupted clients stay near chance** (accuracy about 0.53–0.57): their test data is corrupted like their
  training data. Quality control recovers about 3 points; the timing distortion cannot be detected or repaired.

For data like Ultracortex's, the remedy belongs on the client (quality control), not in the aggregation.

## Limits

- The defects are synthetic reproductions of those measured on Ultracortex, applied to another dataset and
  headset (22 gel electrodes instead of 16 dry ones).
- A single model (linear on tangent-space features); a deep model could react differently to the defects.
- The three defects are always injected together; which one matters most is still open (ablation in `TODO.md`).

## Run

Requires the EEG extra (`uv sync --extra eeg`). The raw BNCI data are downloaded by MOABB the first time and cached
in `experiments/bnci2014_001/dataset/raw_cache/`.
```
uv run python experiments/noisy_clients/study.py [--corrupted 0 2 4 6] [--seeds 0 1 2] [--workers 4]
uv run python experiments/noisy_clients/study.py --summary   # only the table, from the saved results
```
Every configuration is saved as a standard run in `evaluations/runs/` (not tracked). One line per run, with the
final accuracy of every client, is appended to `evaluations/results.jsonl` (tracked). The table above comes from
`results.jsonl`; `results_before_restructuring.jsonl` holds an earlier run of the same grid, made before the move
to `foedus`.
