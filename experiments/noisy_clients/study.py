"""
Noisy-clients study: how much do clients with Ultracortex-like acquisition defects harm a federation, and do
robust aggregation (FedMedian, FedTrimmedMean) or client-side quality control limit the damage?
Motivation, design, results and conclusions: README.md in this folder.

Usage:
    uv run python experiments/noisy_clients/study.py [--corrupted 0 2 4 6] [--seeds 0 1 2] [--workers 4]
    uv run python experiments/noisy_clients/study.py --summary
Every configuration is saved as a standard run in evaluations/runs/; one line per run is appended to
evaluations/results.jsonl and the table is printed at the end.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)
BNCI_DIR = os.path.join(EXPERIMENTS, "bnci2014_001")  # clients, server and model of the BNCI experiment
QC_CSV = os.path.join(EXPERIMENTS, "ultracortex_eeg", "datasets", "raw_qc.csv")
RAW_CACHE = os.path.join(BNCI_DIR, "dataset", "raw_cache")
EVALUATIONS = os.path.join(HERE, "evaluations")
RESULTS = os.path.join(EVALUATIONS, "results.jsonl")
SUBJECTS = list(range(1, 10))
ROUNDS = 32
ALGORITHM_PARAMS = {"FedAvg": {}, "FedMedian": {}, "FedTrimmedMean": {"trim_fraction": 0.3}}
# a channel whose std is below 1% of a good channel's std carries no signal; the reference is the 75th percentile of
# the channel stds, a good channel as long as at least a quarter of the channels work (the median is not enough)
BAD_CHANNEL_STD_RATIO = 0.01
RANK_TOLERANCE = 1e-3         # singular values below 0.1% of the largest do not count as independent signals


# ---------------------------------------------------------------- data
def load_raw(subject: int) -> tuple:
    """Raw 8-35 Hz epochs (trials, 22, 1001), labels 0 = left / 1 = right, channel names (cached as .npz)."""
    path = os.path.join(RAW_CACHE, f"subject_{subject}.npz")
    if not os.path.exists(path):
        import moabb
        from moabb.datasets import BNCI2014_001
        from moabb.paradigms import LeftRightImagery
        moabb.set_log_level("ERROR")
        epochs, labels, _ = LeftRightImagery(fmin=8, fmax=35).get_data(
            dataset=BNCI2014_001(), subjects=[subject], return_epochs=True)
        os.makedirs(RAW_CACHE, exist_ok=True)
        np.savez_compressed(path, x=epochs.get_data().astype(np.float32), y=(labels == "right_hand").astype(int),
                            channels=np.array(epochs.ch_names))
    data = np.load(path)
    return data["x"], data["y"], list(data["channels"])


def defect_rates(qc_csv: str = QC_CSV) -> dict:
    """Defect rates measured on the raw Ultracortex trials."""
    rows = list(csv.DictReader(open(qc_csv)))
    ok = [r for r in rows if int(r["rank"]) > 3]
    time_factors = np.array([float(r["duration_s"]) / 3.0 for r in rows if r["duration_s"]])
    zero_or_identical = [r for r in rows if int(r["rank"]) <= 3]
    return {
        "degenerate": len(zero_or_identical) / len(rows),
        "degenerate_all_zero": sum(int(r["rank"]) == 0 for r in zero_or_identical) / max(1, len(zero_or_identical)),
        "railed_channel": float(np.mean([len(r["railed_channels"].split()) / 16 for r in ok])),
        "flat_channel": float(np.mean([len(r["flat_channels"].split()) / 16 for r in ok])),
        "time_factors": time_factors,  # empirical distribution of real duration / nominal 3 s
    }


def rescale_time(trial: np.ndarray, factor: float) -> np.ndarray:
    """Squeeze `factor` times the real time into the same number of samples (factor < 1 stretches)."""
    from scipy.signal import resample
    n = trial.shape[1]
    if factor >= 1:  # longer real recording in the window: compressed and repeated to fill it
        squeezed = resample(trial, max(8, int(round(n / factor))), axis=1)
        return np.tile(squeezed, (1, int(np.ceil(n / squeezed.shape[1]))))[:, :n]
    return resample(trial[:, :max(8, int(round(n * factor)))], n, axis=1)  # shorter real recording stretched


def corrupt(x: np.ndarray, rates: dict, rng: np.random.Generator) -> np.ndarray:
    """Ultracortex-like defects on every trial of a client (see the module docstring)."""
    out = np.empty_like(x)
    scale = float(np.median(x.std(axis=2)))
    for i, trial in enumerate(x):
        trial = rescale_time(trial, float(rng.choice(rates["time_factors"])))
        if rng.random() < rates["degenerate"]:  # exactly rank-deficient, as in the raw Ultracortex files
            if rng.random() < rates["degenerate_all_zero"]:
                trial = np.zeros_like(trial)
            else:
                trial = np.repeat(trial[rng.integers(len(trial))][None], len(trial), axis=0)
        else:
            trial = trial.copy()
            for c in range(len(trial)):
                u = rng.random()
                if u < rates["railed_channel"]:  # saturated: constant at full scale
                    trial[c] = 1000 * scale
                elif u < rates["railed_channel"] + rates["flat_channel"]:  # no contact: only amplifier noise
                    trial[c] = rng.normal(0, 1e-3 * scale, trial.shape[1])
        out[i] = trial
    return out


def effective_rank(trial: np.ndarray) -> int:
    """Number of independent signals among the channels, ignoring components at noise level."""
    singular_values = np.linalg.svd(trial - trial.mean(axis=1, keepdims=True), compute_uv=False)
    return int((singular_values > RANK_TOLERANCE * singular_values.max()).sum()) if singular_values.max() > 0 else 0


def quality_control(x: np.ndarray, channels: list, drop: bool) -> tuple:
    """
    Label-free cleaning: bad channels (no signal: flat or saturated) are replaced by the mean of the 4 nearest
    good electrodes; if `drop`, degenerate trials (rank <= 3) are removed.
    :return: cleaned trials, boolean mask of the kept trials
    """
    import mne
    positions = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    pos = np.array([positions[c] for c in channels])
    distances = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    x = x.copy()
    for trial in x:
        std = trial.std(axis=1)
        bad = std < BAD_CHANNEL_STD_RATIO * np.percentile(std, 75)
        if bad.all() or not bad.any():
            continue
        good = np.where(~bad)[0]
        for c in np.where(bad)[0]:
            nearest = good[np.argsort(distances[c, good])[:4]]
            trial[c] = trial[nearest].mean(axis=0)
    keep = np.array([effective_rank(t) > 3 for t in x]) if drop else np.ones(len(x), bool)
    return x[keep], keep


def features(x_train: np.ndarray, x_test: np.ndarray) -> tuple:
    """Tangent-space features fitted on the client's training data, standardized with its statistics."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    def covariances(x):
        cov = Covariances("oas").transform(x.astype(np.float64))
        scale = np.trace(cov, axis1=1, axis2=2)[:, None, None] / cov.shape[1]
        return cov + 1e-3 * (scale + 1e-30) * np.eye(cov.shape[1])

    ts = TangentSpace(metric="riemann")
    f_train = ts.fit_transform(covariances(x_train))
    f_test = ts.transform(covariances(x_test))
    mean, std = f_train.mean(axis=0), f_train.std(axis=0) + 1e-8
    return ((f_train - mean) / std).astype(np.float32), ((f_test - mean) / std).astype(np.float32)


# ---------------------------------------------------------------- one federated run
def run(config: dict) -> dict:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import logging
    logging.disable(logging.WARNING)
    sys.path.insert(0, BNCI_DIR)
    import keras
    from sklearn.model_selection import train_test_split
    from client import Client
    from model import N_CLASSES
    from server import Server
    from foedus import ALGORITHMS
    from foedus.results.store import load_result
    from foedus.transport import InProcessTransport

    rng = np.random.default_rng(config["seed"])
    rates = defect_rates()
    corrupted = set(rng.permutation(SUBJECTS)[:config["n_corrupted"]].tolist())  # nested across n_corrupted

    class StudyClient(Client):
        def __init__(self, subject, data):
            self._data = data
            super().__init__(subject)

        def load_dataset(self):
            return self._data

    clients = []
    for subject in SUBJECTS:
        x, y, channels = load_raw(subject)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, stratify=y, random_state=1)
        if subject in corrupted:
            x_train, x_test = corrupt(x_train, rates, rng), corrupt(x_test, rates, rng)
        if config["quality_control"]:
            x_train, keep = quality_control(x_train, channels, drop=True)
            y_train = y_train[keep]
            x_test, _ = quality_control(x_test, channels, drop=False)  # every test trial is still evaluated
        f_train, f_test = features(x_train, x_test)
        clients.append(StudyClient(subject, (f_train, f_test, keras.utils.to_categorical(y_train, N_CLASSES),
                                             keras.utils.to_categorical(y_test, N_CLASSES))))

    for client in clients:
        client.enable_op_determinism(config["seed"])
    server = Server(len(clients), ROUNDS)
    server.enable_op_determinism(config["seed"])
    server.set_aggregation_algorithm(ALGORITHMS[config["algorithm"]](**ALGORITHM_PARAMS[config["algorithm"]]))
    server.set_run_tag(f"noisy{config['n_corrupted']}_qc{int(config['quality_control'])}_s{config['seed']}")
    server.set_run_metadata(dataset="BNCI2014_001 raw, Ultracortex-like defects", study="noisy_clients",
                            corrupted_subjects=sorted(corrupted), **config)
    server.enable_evaluations_plots(False)
    server.set_evaluations_dir(EVALUATIONS)
    run_path = server.run(InProcessTransport(clients))

    is_corrupted = np.array([s in corrupted for s in SUBJECTS])
    accuracy = load_result(run_path)["nodes_accuracy"]  # (clients in id order, rounds + 1)
    return {**config, "corrupted_subjects": sorted(corrupted), "run": os.path.basename(run_path),
            "clean_accuracy": float(accuracy[~is_corrupted, -1].mean()),
            "corrupted_accuracy": float(accuracy[is_corrupted, -1].mean()) if is_corrupted.any() else None,
            "clean_accuracy_per_round": accuracy[~is_corrupted].mean(axis=0).round(4).tolist(),
            "final_accuracy_per_client": accuracy[:, -1].round(4).tolist()}  # clients in SUBJECTS order


def _worker_init():
    os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"


def summarize(results: list) -> None:
    """
    Change of final accuracy of every subject with respect to the same subject in the run without corrupted clients
    (same algorithm and seed, no quality control): the clean subjects differ between runs, so raw means would mix
    the damage with the difficulty of the subjects that happen to be clean.
    """
    reference = {(r["algorithm"], r["seed"]): np.array(r["final_accuracy_per_client"])
                 for r in results if r["n_corrupted"] == 0 and not r["quality_control"]}
    print("\nFinal accuracy without corrupted clients: " + ", ".join(
        f"{a} {np.mean([v.mean() for (alg, _), v in reference.items() if alg == a]):.3f}"
        for a in ALGORITHM_PARAMS if any(alg == a for alg, _ in reference)))
    print("Change of accuracy of the clean and of the corrupted clients (mean ± std over seeds):")
    print(f"{'corrupted':>9} {'QC':>4} | " + " | ".join(f"{a:^25}" for a in ALGORITHM_PARAMS))
    print(f"{'':>9} {'':>4} | " + " | ".join(f"{'clean':>12} {'corrupted':>12}" for _ in ALGORITHM_PARAMS))
    fmt = lambda v: f"{np.mean(v):+.3f}±{np.std(v):.3f}" if v else f"{'-':^12}"
    for k in sorted({r["n_corrupted"] for r in results} - {0}):
        for qc in (False, True):
            cells = []
            for algorithm in ALGORITHM_PARAMS:
                clean, corrupted = [], []
                for r in results:
                    ref = reference.get((algorithm, r["seed"]))
                    if (r["n_corrupted"], r["quality_control"], r["algorithm"]) != (k, qc, algorithm) or ref is None:
                        continue
                    change = np.array(r["final_accuracy_per_client"]) - ref
                    is_corrupted = np.isin(SUBJECTS, r["corrupted_subjects"])
                    clean.append(float(change[~is_corrupted].mean()))
                    corrupted.append(float(change[is_corrupted].mean()))
                cells.append(f"{fmt(clean)} {fmt(corrupted)}")
            print(f"{k:>9} {'on' if qc else 'off':>4} | " + " | ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corrupted", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHM_PARAMS), choices=list(ALGORITHM_PARAMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary", action="store_true", help="Only print the summary of the saved results")
    args = parser.parse_args()
    if args.summary:
        summarize([json.loads(line) for line in open(RESULTS)])
        return

    for subject in SUBJECTS:  # download/cache the raw data once, before the parallel runs
        load_raw(subject)
    configs = [{"n_corrupted": k, "quality_control": qc, "algorithm": a, "seed": s}
               for k in args.corrupted for qc in (False, True) for a in args.algorithms for s in args.seeds]
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    results = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=_worker_init) as pool:
        for result in pool.map(run, configs):
            results.append(result)
            with open(RESULTS, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"{result['n_corrupted']} corrupted, QC {result['quality_control']}, {result['algorithm']}, "
                  f"seed {result['seed']}: clean {result['clean_accuracy']:.3f}", flush=True)
    summarize(results)


if __name__ == "__main__":
    main()
