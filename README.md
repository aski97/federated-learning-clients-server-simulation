# foedus

*Foedus* is Latin for "pact": it is the root of *federated*. Independent parties agree on common rules to learn
together, while each keeps its own data.

**foedus** is a federated learning framework for TensorFlow/Keras. The same server and client code runs as a fast
simulation in a single process or as a real deployment, where clients are separate processes or machines connected
through a transport (TCP today, other protocols tomorrow).

## Table of contents

* [Overview](#overview)
* [Architecture](#architecture)
    + [Server](#server)
    + [Client](#client)
    + [Transports](#transports)
    + [Supported aggregation algorithms](#supported-aggregation-algorithms)
    + [Profiling](#profiling)
    + [Results](#results)
    + [Limits of the implementation](#limits-of-the-implementation)
* [Requirements](#requirements)
* [Project layout](#project-layout)
* [Experiments](#experiments)
    + [MNIST](#mnist)
    + [BNCI2014_001](#bnci2014_001)
    + [Ultracortex EEG](#ultracortex-eeg)
    + [Noisy clients](#noisy-clients)

## Overview

A central server and several clients learn a model together: every client trains on its own data and only model
updates leave the client. The framework is designed to study federated algorithms (accuracy, convergence,
robustness, communication and resource costs) and to run them on real devices.

## Architecture
![fl_architecture](docs/images/fl_arc.png)

The federated protocol is written once, independently of how messages travel:

1. every round the server sends the global model to all clients;
2. each client evaluates it on its test set, then runs its local update starting from it (e.g. local training);
3. each client sends its update; the server aggregates the updates into the new global model;
4. after the last round the server sends the final model; each client evaluates it and reports all its evaluations.

The code is organized in layers, each knowing only the one below it:

| layer | what it does | code |
|---|---|---|
| logic | rounds, aggregation, results (server); data, model, local training (client) | `FederatedServer`, `FederatedClient` |
| messages | what is exchanged, as plain data classes | `GlobalModel`, `ClientUpdate`, `FinalModel`, `ClientReport` |
| client proxy | the server's view of a client, wherever it is | `ClientProxy` |
| transports | how messages travel: direct calls in the same process, TCP, ... | `foedus.transport` |

See [docs/architecture.md](docs/architecture.md) for the details and for how to add a transport.

### Server
Subclass `foedus.FederatedServer` and implement:
- `get_skeleton_model(self) -> keras.Model`: the model; its initializers set the initial global model.
- `get_classes_name(self) -> list[str]`: class names, used for the confusion matrix.

The constructor takes `number_clients`, `number_rounds` and optionally `save_weights_path` (the final global model is
saved there). Public methods:
- `run(transport) -> str`: runs the federated learning with the clients reached through `transport` and returns the
  folder of the saved run.
- `set_aggregation_algorithm(algorithm)`: aggregation algorithm (default `FedAvg`).
- `enable_op_determinism(seed=1)`: deterministic TF operations and a reproducible initial model.
- `enable_clients_profiling(value)`, `enable_evaluations_plots(value)`.
- `set_evaluations_dir(path)`, `set_run_tag(tag)`, `set_run_metadata(**metadata)`: where and how the run is saved.
- `save_federated_weights(path)`, `load_initial_weights(path)`: save the global model, or start from a saved one.

### Client
Subclass `foedus.FederatedClient` and implement:
- `load_dataset(self) -> tuple`: `x_train, x_test, y_train, y_test`.
- `get_skeleton_model(self) -> keras.Model`: the model (same architecture as the server's).
- `get_optimizer`, `get_loss_function`, `get_metric`, `get_batch_size`, `get_train_epochs`, `get_num_classes`.

The constructor takes the `client_id`. Public methods:
- `fit(GlobalModel) -> ClientUpdate`, `finish(FinalModel) -> ClientReport`: the answers to the server's requests,
  called by the transports.
- `enable_op_determinism(seed=1)`: deterministic training with this client's own random state (data shuffling,
  dropout): results do not depend on the transport or on the other clients in the same process.
- `shuffle_dataset_each_epoch(value)`: shuffle the training data at every epoch (default: enabled).
- `get_run_info(self) -> dict` (optional): extra information about the client saved with the results.

The local update is chosen by the server's aggregation algorithm and sent with the first global model: local
training (FedAvg and most algorithms), the full gradient without training (FedSGD), or a personal head kept on the
client (FedRep).

### Transports
The server reaches the clients through a transport:

```python
from foedus.transport import InProcessTransport, TcpServerTransport, TcpClientTransport

# simulation: the clients are objects in the server's process
server.run(InProcessTransport([Client(i) for i in range(n)]))

# deployment over TCP: the server listens...
server.run(TcpServerTransport(('0.0.0.0', 12345)))
# ...and every client process connects to it
TcpClientTransport((server_host, 12345)).run(Client(client_id))
```

- **In process**: no network, clients run one at a time. Fast and easy to debug: use it for hyper-parameter searches
  and studies with many configurations. With seeded clients (`enable_op_determinism`) the results are identical to
  a TCP run.
- **TCP**: every message is 4 bytes with the payload length followed by the payload, the message serialized with
  pickle. Clients work in parallel and the payload bytes exchanged with each client are recorded in the run.
  Pickle is only safe between trusted peers.

### Supported aggregation algorithms

FedAvg, FedSGD, FedMiddleAvg, FedAvgMomentum, FedAdagrad, FedAdam, FedYogi, FedMedian, FedTrimmedMean and FedRep
(personalized). `foedus.ALGORITHMS` maps their names to the classes.

**➡️ [Formulas, parameters and sources in docs/algorithms.md](docs/algorithms.md)**

### Profiling
With `server.enable_clients_profiling(True)` each client measures its local updates and reports, at the end:

+ `training_n_instructions`: number of instructions executed during the training phases;
+ `training_execution_time`: total execution time of the training phases;
+ `max_ram_used`: maximum RAM used by the client;
+ `train_samples`, `test_samples`: number of training and test samples.

The bytes sent to and received from every client are counted by the transport (`bytes_sent`, `bytes_received` per
client in the run's `config.json`).

### Results
Every run is saved in `<experiment>/evaluations/runs/<timestamp>_<algorithm>_<rounds>r_<clients>c[_tag]/`:
`config.json` (algorithm, clients' training settings, transport, timing, versions, summary), the mean accuracy and
loss per round, the per-client values and the confusion matrix. Runs are not tracked by git; the reference results
to beat are copied into `<experiment>/evaluations/benchmarks/`, which is tracked.

The `foedus-results` command compares, promotes and plots them:
```
uv run foedus-results compare experiments/mnist                  # benchmarks + runs table
uv run foedus-results compare experiments/mnist --run latest     # last run vs the benchmarks
uv run foedus-results promote experiments/mnist latest [--name N] # run -> benchmark
uv run foedus-results plot experiments/mnist [--runs] [--save DIR]
uv run foedus-results show <run_or_benchmark> [--rounds 8 24] [--nodes]
uv run foedus-results combine <first_run> <resumed_run> <output>
```

### Limits of the implementation
+ All clients take part in every round and stay connected until the end: no client sampling, no clients joining or
  leaving during the training. A client that disconnects stops the run.
+ Communication is synchronous: every round lasts as long as the slowest client.
+ No authentication or encryption: anyone can connect to a TCP server, and pickle must only be used between trusted
  peers.

## Requirements
The project is managed with [uv](https://docs.astral.sh/uv/) and requires **Python 3.12**. Dependencies are declared
in `pyproject.toml`: `tensorflow`, `numpy`, `scikit-learn`, `matplotlib`, `psutil`, `h5py`; the optional extra `eeg`
adds `moabb` and `pyriemann` (EEG experiments), `viz` adds `visualkeras` (model diagrams).

1. Install uv (if not already available)
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```
2. Create the virtual environment (`.venv/`) and install `foedus` in editable mode
```
uv sync                # core dependencies only
uv sync --all-extras   # + eeg, viz
```
3. Run the tests
```
uv run pytest
```

> [!NOTE]
> `requirements.txt` is generated from the lock file for pip-only environments:
> `uv export --format requirements-txt --no-hashes --all-extras --no-dev --no-emit-project -o requirements.txt`.
> Install with `pip install -r requirements.txt && pip install -e .`

## Project layout
```
src/foedus/
    server.py  client.py       # FederatedServer, FederatedClient: the federated logic, no communication
    messages.py                # messages exchanged by server and clients
    aggregation.py             # aggregation algorithms
    centralized.py             # CentralizedLearning: centralized baseline with the same data and model
    training.py                # helpers shared by federated and centralized training
    transport/                 # base.py (interfaces), in_process.py, tcp.py, codec.py
    results/                   # run folders (store.py), metrics, plots, log summary, foedus-results CLI
docs/                          # architecture, algorithms, images
experiments/                   # one folder per experiment: server.py, client.py, model.py, data.py,
                               # centralized_learning/, evaluations/{benchmarks,runs}/
tests/
```

## Experiments
Each experiment folder has `server.py` and `client.py`. `server.py --inprocess` runs the clients in the server's
process; without it, the server waits for the clients on TCP (`localhost:12345`): start one `client.py <id>` per
client, by hand or with `start_clients.sh`.

### MNIST
Federated EMNIST (digits only, one client per writer), loaded by `experiments/mnist/data.py` without
tensorflow-federated:
- if the TFF cache `~/.tff/emnist_all.sqlite` exists (downloaded in the past by
  `tff.simulation.datasets.emnist.load_data()`), it is read directly, giving exactly the same per-client split as TFF;
- otherwise `keras.datasets.mnist` is downloaded and split IID among the clients (use `client.py --num-clients N`
  with the same N as the server).

Environment variables: `EMNIST_SQLITE=<path>` to use another sqlite file, `EMNIST_SOURCE=keras` to force the Keras
fallback.

```
cd experiments/mnist
uv run python server.py --inprocess [--clients N] [--rounds R] [--algo FedAvg|FedAdam|FedRep|...] [--tag T]
```
Over TCP (default: 10 clients, 8 rounds):
```
cd experiments/mnist
uv run python server.py --clients 3 --rounds 2 &
for i in 0 1 2; do uv run python client.py $i --epochs 2 & done; wait
```
`./start_clients.sh n_clients` opens one xterm per client. Client ids are 0, 1, 2, ...; federated training starts
when `--clients` clients are connected.

### BNCI2014_001
Motor imagery EEG (left/right hand) of 9 subjects, one client per subject; requires `uv sync --extra eeg`.
Tangent-space features of the EEG covariances and a linear model (see `experiments/bnci2014_001/model.py`).
```
uv run python experiments/bnci2014_001/server.py --inprocess
```
Over TCP: `uv run python experiments/bnci2014_001/server.py`, then `cd experiments/bnci2014_001 && ./start_clients.sh`
(9 clients in background, logs in `client_logs/`).

### Ultracortex EEG
Motor imagery recorded with an OpenBCI Ultracortex headset (6 clients); requires `uv sync --extra eeg`. The
recordings have acquisition defects (irregular timing, saturated channels, degenerate trials):
`experiments/ultracortex_eeg/qc.py` measures them on the raw files of the
[dataset](https://github.com/aski97/Ultracortex-EEG-2024-Dataset).
```
uv run python experiments/ultracortex_eeg/server.py --inprocess
```

### Noisy clients
`experiments/noisy_clients/study.py` measures how clients with acquisition defects harm the federation. The defects
(time scaling, degenerate trials, saturated and flat channels) are injected into the raw BNCI recordings of k
clients, with the rates measured on the raw Ultracortex recordings. It compares FedAvg, FedMedian and FedTrimmedMean,
with and without a label-free client-side quality control, in a single process. Motivation, design, results and
conclusions: [experiments/noisy_clients/README.md](experiments/noisy_clients/README.md).

Run:
```
uv run python experiments/noisy_clients/study.py [--corrupted 0 2 4 6] [--seeds 0 1 2] [--workers 4]
```
Every configuration is saved as a run in `experiments/noisy_clients/evaluations/runs/`; the summary of every run is
appended to `experiments/noisy_clients/evaluations/results.jsonl`.
