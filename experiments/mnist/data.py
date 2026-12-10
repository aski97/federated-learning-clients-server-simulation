"""
Federated EMNIST loader that does not depend on tensorflow-federated.

Strategy:
  1. If the TFF cache ``~/.tff/emnist_all.sqlite`` exists (created in the past by
     ``tff.simulation.datasets.emnist.load_data()``), read the per-writer
     partitions directly from it. This reproduces exactly the same clients and
     samples TFF would return (digits only, client ids sorted as in TFF).
  2. Otherwise fall back to ``keras.datasets.mnist`` split IID among
     ``num_clients`` clients (deterministic, seeded shuffle).

Set the env var ``EMNIST_SQLITE`` to use a different sqlite path, or
``EMNIST_SOURCE=keras`` to force the fallback.
"""
import os
import sqlite3

import numpy as np

DEFAULT_SQLITE = os.path.expanduser(os.path.join("~", ".tff", "emnist_all.sqlite"))
NUM_CLASSES = 10


def _sqlite_path():
    return os.environ.get("EMNIST_SQLITE", DEFAULT_SQLITE)


def _use_sqlite() -> bool:
    return os.environ.get("EMNIST_SOURCE", "").lower() != "keras" and os.path.isfile(_sqlite_path())


def _parse_examples(blobs) -> tuple[np.ndarray, np.ndarray]:
    """Decode serialized tf.train.Example protos with fields 'pixels' (784 floats) and 'label' (int64)."""
    import tensorflow as tf

    x = np.empty((len(blobs), 28, 28), dtype=np.float32)
    y = np.empty(len(blobs), dtype=np.int64)
    for i, blob in enumerate(blobs):
        feats = tf.train.Example.FromString(blob).features.feature
        x[i] = np.asarray(feats["pixels"].float_list.value, dtype=np.float32).reshape(28, 28)
        y[i] = feats["label"].int64_list.value[0]
    return x, y


def _load_client_sqlite(client_index: int, only_digits: bool):
    prefix = "digits_only" if only_digits else "all"
    with sqlite3.connect(f"file:{_sqlite_path()}?mode=ro", uri=True) as conn:
        client_ids = [r[0] for r in conn.execute(
            "SELECT client_id FROM client_metadata WHERE split_name = ? ORDER BY client_id",
            (f"{prefix}_train",))]
        if not 0 <= client_index < len(client_ids):
            raise IndexError(f"Client index {client_index} out of range (0..{len(client_ids) - 1})")
        client_id = client_ids[client_index]

        def split(name):
            rows = conn.execute(
                "SELECT serialized_example_proto FROM examples WHERE split_name = ? AND client_id = ?",
                (f"{prefix}_{name}", client_id)).fetchall()
            return _parse_examples([r[0] for r in rows])

        return (*split("train"), *split("test"))


def _load_client_keras(client_index: int, num_clients: int, seed: int = 42):
    from tensorflow import keras

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    rng = np.random.default_rng(seed)

    def shard(x, y):
        idx = rng.permutation(len(y))
        part = np.array_split(idx, num_clients)[client_index]
        return x[part].astype(np.float32) / 255.0, y[part].astype(np.int64)

    return (*shard(x_train, y_train), *shard(x_test, y_test))


def load_client_data(client_index: int, num_clients: int = 10, only_digits: bool = True):
    """
    Return (x_train, x_test, y_train, y_test) for one client.
    x has shape (n, 28, 28) with values in [0, 1]; y is one-hot encoded with 10 classes.
    """
    from tensorflow import keras

    if _use_sqlite():
        x_tr, y_tr, x_te, y_te = _load_client_sqlite(client_index, only_digits)
    else:
        if not 0 <= client_index < num_clients:
            raise IndexError(f"Client index {client_index} out of range (0..{num_clients - 1})")
        x_tr, y_tr, x_te, y_te = _load_client_keras(client_index, num_clients)

    n_classes = NUM_CLASSES if only_digits else 62
    return (x_tr, x_te,
            keras.utils.to_categorical(y_tr, n_classes),
            keras.utils.to_categorical(y_te, n_classes))


def describe_source() -> str:
    return f"TFF sqlite cache ({_sqlite_path()})" if _use_sqlite() else "keras.datasets.mnist (IID split)"
