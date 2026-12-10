"""
Messages exchanged by server and clients, independent of how they travel (see the transport package).

Each round the server sends a GlobalModel to every client and receives a ClientUpdate; at the end it sends the
FinalModel and receives a ClientReport with the client's evaluations.
"""
from dataclasses import dataclass
from enum import StrEnum

import numpy as np


def client_sort_key(client_id: int | str) -> tuple:
    """Order of the client ids: numeric ids first in numeric order (2 < 10), then anything else as string."""
    try:
        return 0, int(client_id), ""
    except (TypeError, ValueError):
        return 1, 0, str(client_id)


class LocalUpdate(StrEnum):
    """Local update a client performs in each round, requested by the server's aggregation algorithm."""
    TRAIN = 'train'        # train all the weights for the client epochs, send the model
    GRADIENT = 'gradient'  # no training: send the gradient over all local data at the received model
    FEDREP = 'fedrep'      # keep a personal head; train head then base; send only the base


@dataclass
class GlobalModel:
    """Server -> client, every round: evaluate this model, then run the local update starting from it."""
    weights: list
    # first round only: profiling settings and the local update of the aggregation algorithm
    config: dict | None = None


@dataclass
class ClientUpdate:
    """Client -> server, every round: result of the local update."""
    client_id: int | str
    weights: list
    gradients: list | None  # only with LocalUpdate.GRADIENT
    n_training_samples: int


@dataclass
class FinalModel:
    """Server -> client, after the last round: evaluate the final model and report."""
    weights: list


@dataclass
class ClientReport:
    """Client -> server, at the end: evaluations of every model and the local training configuration."""
    client_id: int | str
    evaluation_federated: np.ndarray  # (rounds + 1, 2): [accuracy, loss] of every global model, initial included
    evaluation_training: np.ndarray   # (rounds, 2): [accuracy, loss] of the locally trained model
    cm_federated: np.ndarray          # (rounds + 1, classes, classes): normalized confusion matrices
    cm_training: np.ndarray
    training_execution_time: float    # seconds spent in local updates
    train_config: dict
    info_profiling: dict | None = None  # only when the server enables profiling
