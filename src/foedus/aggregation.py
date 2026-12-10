from abc import ABC, abstractmethod

import numpy as np

from .messages import LocalUpdate


class AggregationAlgorithm(ABC):
    """
    Abstract base class for federated aggregation algorithms.
    Defines the strategy for aggregation.

    NOTE: All algorithms operate layer-wise and return a list[numpy.ndarray]
    compatible with Keras `Model.get_weights()` / `set_weights()`.
    """

    # One bool per array of model.get_weights(): False for non-trainable arrays (e.g. BatchNormalization moving
    # statistics). Set by the server before the first round; None means every array is trainable.
    trainable_arrays: list[bool] | None = None

    @staticmethod
    def _to_layer_list(obj):
        """
        Normalize federated model / client layer containers to a list of numpy arrays.
        Accepts:
         - list/tuple of ndarray-like
         - numpy.ndarray with dtype=object (as used in some places)
        Returns: list[numpy.ndarray]; None entries (layers without a value) are kept as None.
        """
        if obj is None:
            return None

        if isinstance(obj, np.ndarray):
            # common pattern: np.array(list_of_ndarrays, dtype='object')
            try:
                # If it's an object-dtype array containing arrays, extract them
                if obj.dtype == np.object_:
                    return [None if x is None else np.array(x) for x in obj.tolist()]
                # otherwise it's a regular numeric ndarray -> treat as single-layer
                return [obj.copy()]
            except Exception:
                return [np.array(x) for x in obj]
        elif isinstance(obj, (list, tuple)):
            return [None if x is None else np.array(x) for x in obj]
        else:
            # single array-like
            return [np.array(obj)]

    @staticmethod
    def stack_clients_weights(clients_weights: dict) -> list:
        """For every layer, the client values stacked on a first axis of size n_clients (coordinate-wise rules)."""
        if not clients_weights:
            raise ValueError("clients_weights dictionary is empty")
        clients_layers = [AggregationAlgorithm._to_layer_list(values['weights']) for values in clients_weights.values()]
        if len({len(layers) for layers in clients_layers}) != 1:
            raise ValueError("All clients must send the same number of layers")
        try:
            return [np.stack(layer_values, axis=0) for layer_values in zip(*clients_layers)]
        except ValueError as e:
            raise ValueError(f"Clients sent layers of different shapes: ensure all clients have identical model "
                             f"architectures. Error: {e}") from e

    @staticmethod
    def compute_avg(clients_values: dict, subject: str = "weights", weighted: bool = True) -> list:
        """
        Per-layer (weighted) average of clients_values[client][subject], an iterable of arrays (one per layer).
        Weighted averaging uses the 'n_training_samples' of each client. A layer that is None for the clients
        (e.g. the gradient of a non-trainable weight) stays None.
        """
        if not clients_values:
            raise ValueError("No clients provided for aggregation")
        if subject not in next(iter(clients_values.values())):
            raise KeyError(f"Subject '{subject}' not present in client data")

        accum, total = None, 0
        for client_vals in clients_values.values():
            factor = int(client_vals.get("n_training_samples", 0)) if weighted else 1
            layers = AggregationAlgorithm._to_layer_list(client_vals[subject])
            contributions = [None if layer is None else np.asarray(layer, dtype=float) * factor for layer in layers]
            accum = contributions if accum is None else [
                None if a is None else a + c for a, c in zip(accum, contributions)]
            total += factor

        if total == 0:
            raise ValueError("Total number of training samples is zero")
        return [None if a is None else a / total for a in accum]

    @staticmethod
    def compute_avg_weights(clients_weights: dict, weighted: bool = True) -> list:
        return AggregationAlgorithm.compute_avg(clients_weights, "weights", weighted)

    @staticmethod
    def compute_avg_gradients(clients_gradients: dict, weighted: bool = True) -> list:
        return AggregationAlgorithm.compute_avg(clients_gradients, "gradients", weighted)

    def client_config(self) -> dict:
        """
        Client-side settings required by the algorithm, sent to the clients with the first global model.
        'local_update' is a LocalUpdate value; algorithms can add the parameters their local update needs.
        """
        return {'local_update': LocalUpdate.TRAIN}

    @abstractmethod
    def aggregate_weights(self, clients_weights: dict, federated_model) -> list:
        """
        Abstract method to aggregate client weights.

        Args:
            clients_weights (dict): Dictionary of client weights.
            federated_model: Current federated model weights (list or np.ndarray).

        Returns:
            list[numpy.ndarray]: Aggregated weights (layer-wise list).
        """
        pass


class FedAvg(AggregationAlgorithm):
    """
    Federated Averaging (McMahan et al. 2017): the new model is the average of the client models,
    weighted by the number of training samples (or a plain mean if weighted=False).
    """
    def __init__(self, weighted=True):
        self.weighted = weighted

    def aggregate_weights(self, clients_weights: dict, federated_model) -> list:
        if not clients_weights:
            raise ValueError("clients_weights dictionary is empty")
        return self.compute_avg_weights(clients_weights, self.weighted)


class _ServerOptimizer(AggregationAlgorithm):
    """
    FedOpt (Reddi et al. 2021, Algorithm 1): the server treats the averaged client update
        Delta_t = sum_i n_i/n (x_i - x_t)
    as a pseudo-gradient and applies x_{t+1} = x_t + step_t, where the step is computed by a server optimizer.
    Subclasses implement _step (and may keep per-layer optimizer state, created lazily by _init_state).
    Only trainable arrays get the optimizer step: non-trainable ones (e.g. BatchNormalization moving statistics)
    are statistics, not parameters, and take the plain average of the clients, as in FedAvg.
    """

    def __init__(self, weighted: bool = True):
        self.weighted = weighted

    def _init_state(self, layers: list) -> None:
        """Create the per-layer optimizer state on the first round."""

    @abstractmethod
    def _step(self, i: int, delta: np.ndarray) -> np.ndarray:
        """Server step for layer i, given its pseudo-gradient."""

    def aggregate_weights(self, clients_weights: dict, federated_model) -> list:
        if federated_model is None:
            raise ValueError("federated_model must be provided")
        current = self._to_layer_list(federated_model)
        avg = self.compute_avg_weights(clients_weights, self.weighted)
        if len(avg) != len(current):
            raise ValueError("Mismatch in number of layers between clients and federated model")
        trainable = self.trainable_arrays if self.trainable_arrays is not None else [True] * len(current)
        if len(trainable) != len(current):
            raise ValueError(f"trainable_arrays has {len(trainable)} entries, but the model has {len(current)} "
                             f"weight arrays")
        self._init_state(current)
        return [x + self._step(i, a - x) if is_trainable else a
                for i, (x, a, is_trainable) in enumerate(zip(current, avg, trainable))]


class FedMiddleAvg(_ServerOptimizer):
    """
    Moves the global model halfway towards the FedAvg model: x_{t+1} = (x_avg + x_t) / 2,
    i.e. FedOpt with server SGD and server learning rate 0.5.
    """

    def _step(self, i, delta):
        return 0.5 * delta


class FedAvgMomentum(_ServerOptimizer):
    """
    FedAvgM: FedAvg with server momentum (Hsu, Qi, Brown 2019, sec. 4.2; FedOpt with server SGD+momentum in
    Reddi et al. 2021).

        m_t     = beta * m_{t-1} + Delta_t
        x_{t+1} = x_t + learning_rate * m_t

    With beta = 0 and learning_rate = 1 it is exactly FedAvg. Hsu et al. keep the server learning rate at 1.0.
    """

    def __init__(self, beta=0.9, learning_rate=1.0, weighted=True):
        super().__init__(weighted)
        self.beta = beta
        self.learning_rate = learning_rate
        self.momentum = None

    def _init_state(self, layers):
        if self.momentum is None:
            self.momentum = [np.zeros_like(layer, dtype=float) for layer in layers]

    def _step(self, i, delta):
        self.momentum[i] = self.beta * self.momentum[i] + delta
        return self.learning_rate * self.momentum[i]


class _FedAdaptive(_ServerOptimizer):
    """
    Server-side adaptive optimizers of Reddi et al., "Adaptive Federated Optimization" (ICLR 2021), Algorithm 5
    (example-weighted average of the client updates). The same server rule is used by FedAda2 (NeurIPS 2025).

        m_t     = beta1 * m_{t-1} + (1 - beta1) * Delta_t
        v_t     = <rule of the subclass>                     with v_{-1} = tau^2
        x_{t+1} = x_t + learning_rate * m_t / (sqrt(v_t) + tau)

    No bias correction (as in the paper). tau sets the degree of adaptivity: parameters whose updates are much
    smaller than tau take proportionally small steps. The paper reports that tau = 1e-3 works almost as well as
    every other value. Server learning rates in the paper (Table 8) are around 1e-2 for FedAdam/FedYogi and 1e-1
    for FedAdagrad, but must be tuned.
    """

    def __init__(self, beta1: float, beta2: float, tau: float, learning_rate: float, weighted: bool = True):
        super().__init__(weighted)
        self.beta1 = beta1
        self.beta2 = beta2
        self.tau = tau
        self.learning_rate = learning_rate
        self.m = None  # first moments (per-layer)
        self.v = None  # second moments (per-layer)

    @abstractmethod
    def _second_moment(self, v_prev: np.ndarray, delta_sq: np.ndarray) -> np.ndarray:
        """v_t from v_{t-1} and Delta_t^2."""

    def _init_state(self, layers):
        if self.m is None:
            self.m = [np.zeros_like(layer, dtype=float) for layer in layers]
            self.v = [np.full_like(layer, self.tau ** 2, dtype=float) for layer in layers]

    def _step(self, i, delta):
        self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * delta
        self.v[i] = self._second_moment(self.v[i], delta ** 2)
        return self.learning_rate * self.m[i] / (np.sqrt(self.v[i]) + self.tau)


class FedAdam(_FedAdaptive):
    """FedAdam (Reddi et al. 2021): v_t = beta2 * v_{t-1} + (1 - beta2) * Delta_t^2. Paper: beta1=0.9, beta2=0.99."""

    def __init__(self, beta1=0.9, beta2=0.99, tau=1e-3, learning_rate=1e-2, weighted=True):
        super().__init__(beta1, beta2, tau, learning_rate, weighted)

    def _second_moment(self, v_prev, delta_sq):
        return self.beta2 * v_prev + (1 - self.beta2) * delta_sq


class FedYogi(_FedAdaptive):
    """FedYogi (Reddi et al. 2021): v_t = v_{t-1} - (1 - beta2) * Delta_t^2 * sign(v_{t-1} - Delta_t^2)."""

    def __init__(self, beta1=0.9, beta2=0.99, tau=1e-3, learning_rate=1e-2, weighted=True):
        super().__init__(beta1, beta2, tau, learning_rate, weighted)

    def _second_moment(self, v_prev, delta_sq):
        return v_prev - (1 - self.beta2) * delta_sq * np.sign(v_prev - delta_sq)


class FedAdagrad(_FedAdaptive):
    """
    FedAdagrad (Reddi et al. 2021): v_t = v_{t-1} + Delta_t^2.
    The paper uses beta1 = 0 for FedAdagrad ("typical versions of Adagrad do not use momentum").
    """

    def __init__(self, beta1=0.0, tau=1e-3, learning_rate=1e-1, weighted=True):
        super().__init__(beta1, 0.0, tau, learning_rate, weighted)

    def _second_moment(self, v_prev, delta_sq):
        return v_prev + delta_sq


class FedSGD(AggregationAlgorithm):
    """
    FederatedSGD (McMahan et al. 2017, sec. 2): each client computes g_k = grad F_k(w_t), the average gradient of
    its loss over ALL its local data at the received model, without local training; the server applies
        w_{t+1} = w_t - learning_rate * sum_k n_k/n g_k
    Clients send one gradient per model weight array, None for non-trainable arrays (e.g. BatchNormalization
    moving statistics): those are averaged from the client models, like FedAvg does.
    """
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def client_config(self) -> dict:
        return {'local_update': LocalUpdate.GRADIENT}

    def aggregate_weights(self, clients_gradients: dict, federated_model) -> list:
        if federated_model is None:
            raise ValueError("federated_model must be provided")

        current = self._to_layer_list(federated_model)
        avg_gradient = self.compute_avg_gradients(clients_gradients)
        if len(avg_gradient) != len(current):
            raise ValueError("Mismatch in number of layers between gradients and federated model")

        avg_weights = self.compute_avg_weights(clients_gradients) if any(g is None for g in avg_gradient) else None
        return [avg_weights[i] if g is None else x - self.learning_rate * g
                for i, (x, g) in enumerate(zip(current, avg_gradient))]


class FedMedian(AggregationAlgorithm):
    """
    Coordinate-wise median of the client models (Yin et al. 2018), robust to outliers and Byzantine clients.
    Unweighted, as in the paper.
    """

    def aggregate_weights(self, clients_weights: dict, federated_model) -> list:
        return [np.median(values, axis=0) for values in self.stack_clients_weights(clients_weights)]


class FedTrimmedMean(AggregationAlgorithm):
    """
    Coordinate-wise trimmed mean of the client models (Yin et al. 2018): for every parameter the largest and the
    smallest `trim_fraction` of the client values are discarded and the rest is averaged. Unweighted, as in the
    paper. Robust to up to trim_fraction of corrupted clients, less noisy than the median when clients are good.
    """

    def __init__(self, trim_fraction: float = 0.2):
        if not 0 <= trim_fraction < 0.5:
            raise ValueError("trim_fraction must be in [0, 0.5)")
        self.trim_fraction = trim_fraction

    def aggregate_weights(self, clients_weights: dict, federated_model) -> list:
        n_trim = int(self.trim_fraction * len(clients_weights))
        return [np.sort(values, axis=0)[n_trim:len(values) - n_trim].mean(axis=0)
                for values in self.stack_clients_weights(clients_weights)]


class FedRep(AggregationAlgorithm):
    """
    FedRep (Collins et al., "Exploiting Shared Representations for Personalized Federated Learning", ICML 2021,
    Algorithm 1). The model is split into a shared representation (base) and a personal head:
      - each client keeps its own head across rounds (it is never overwritten by the server);
      - per round the client trains the head for `head_epochs` with the base fixed, then the base for
        `base_epochs` with the head fixed, and sends ONLY the base;
      - the server averages the base.
    The paper uses 10 epochs for the head and 1 or 5 for the representation.

    n_head_arrays is the number of WEIGHT ARRAYS, counted from the end of model.get_weights(), that form the head
    (a Dense layer has 2: kernel and bias; BatchNormalization has 4), not the number of Keras layers.
    """

    def __init__(self, n_head_arrays: int = 2, head_epochs: int = 10, base_epochs: int = 5, weighted: bool = True):
        if n_head_arrays < 1:
            raise ValueError("n_head_arrays must be at least 1")
        if head_epochs < 0 or base_epochs < 1:
            raise ValueError("head_epochs must be >= 0 and base_epochs >= 1")
        self.n_head_arrays = n_head_arrays
        self.head_epochs = head_epochs
        self.base_epochs = base_epochs
        self.weighted = weighted

    def client_config(self) -> dict:
        return {'local_update': LocalUpdate.FEDREP, 'head_arrays': self.n_head_arrays,
                'head_epochs': self.head_epochs, 'base_epochs': self.base_epochs}

    def aggregate_weights(self, clients_weights: dict, federated_model) -> list:
        """
        Averages the base sent by the clients. The head part of the returned model is the head of the initial
        global model: clients use it only to initialise their personal head in the first round.
        """
        if not clients_weights:
            raise ValueError("clients_weights dictionary is empty")
        if federated_model is None:
            raise ValueError("federated_model must be provided for FedRep")

        current = self._to_layer_list(federated_model)
        if self.n_head_arrays >= len(current):
            raise ValueError(f"n_head_arrays ({self.n_head_arrays}) must be smaller than the number of weight "
                             f"arrays of the model ({len(current)}): no base to aggregate.")
        split = len(current) - self.n_head_arrays

        clients_base = {}
        for client_id, client_data in clients_weights.items():
            layers = self._to_layer_list(client_data['weights'])
            if len(layers) != split:
                raise ValueError(f"Client {client_id} sent {len(layers)} arrays, expected the base "
                                 f"({split} arrays) of a model with {len(current)}.")
            clients_base[client_id] = {'weights': layers,
                                       'n_training_samples': client_data.get('n_training_samples', 0)}

        return self.compute_avg_weights(clients_base, self.weighted) + current[split:]


# Algorithms by class name, e.g. for command-line selection: ALGORITHMS['FedAdam'](**params)
ALGORITHMS = {cls.__name__: cls for cls in (FedAvg, FedMiddleAvg, FedAvgMomentum, FedAdam, FedYogi, FedAdagrad,
                                            FedSGD, FedMedian, FedTrimmedMean, FedRep)}
