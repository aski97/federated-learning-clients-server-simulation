import inspect
import logging
import os
import time
from abc import ABC, abstractmethod

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .aggregation import AggregationAlgorithm, FedAvg
from .messages import ClientReport, ClientUpdate, FinalModel, GlobalModel, client_sort_key
from .transport.base import ServerTransport
from .results.metrics import MetricsCalculator
from .results.plots import PlotGenerator
from .results.summary import ResultsLogger
from .results.store import RunStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")


class FederatedServer(ABC):
    """
    Server of the federated learning: global model, rounds, aggregation and results. It does not communicate:
    run() reaches the clients through a transport (foedus.transport), e.g. TCP or in the same process.
    Subclasses provide the model and the class names (abstract methods).
    """

    def __init__(self, number_clients: int, number_rounds: int, save_weights_path: str = None):
        self.number_clients = number_clients
        self.number_rounds = number_rounds
        self._save_weights_path = save_weights_path
        self.aggregation_algorithm = FedAvg()
        self.weights = None
        self._seed = None
        self._clients_profiling_enabled = False
        self._evaluation_plots_enabled = True
        # results: <evaluations_dir>/runs/<timestamp>_<algorithm>_<rounds>r_<clients>c[_tag]/
        self._evaluations_dir = None  # default resolved lazily (folder of the Server script)
        self._run_tag = None
        self._run_metadata = {}
        self.last_run_path = None
        self.logger = logging.getLogger(__name__)

    def run(self, transport: ServerTransport) -> str:
        """
        Federated learning with the clients reached through `transport`: every round each client evaluates the
        global model and runs its local update, then the updates are aggregated; at the end every client evaluates
        the final model and the results are saved.
        :return: folder of the saved run
        """
        t_start = time.time()
        # built before the seeded initialization, so that it does not change the random state that follows it
        self.aggregation_algorithm.trainable_arrays = self._trainable_arrays()
        if self.weights is None:
            self.weights = self._initialize_federated_model()
        try:
            clients = transport.connect(self.number_clients)
            t_connected = time.time()
            round_ends = []
            config = {'profiling': self._clients_profiling_enabled, **self.aggregation_algorithm.client_config()}
            for round_index in range(self.number_rounds):
                # the first global model carries the configuration (profiling, local update of the algorithm)
                request = GlobalModel(self.weights, config if round_index == 0 else None)
                updates = transport.call_all(clients, lambda client: client.fit(request))
                self._aggregate(updates)
                round_ends.append(time.time())
                self.logger.info("Round %d/%d completed", round_index + 1, self.number_rounds)
            if self._save_weights_path is not None:
                self.save_federated_weights(self._save_weights_path)
            final_model = FinalModel(self.weights)
            reports = transport.call_all(clients, lambda client: client.finish(final_model))
            traffic = {report.client_id: {'bytes_sent': client.bytes_sent, 'bytes_received': client.bytes_received}
                       for client, report in zip(clients, reports)}
        finally:
            transport.close()

        now = time.time()
        ends = [t_connected] + round_ends
        timing = {'total_s': round(now - t_start, 2),
                  'wait_clients_s': round(t_connected - t_start, 2),
                  'federated_s': round(now - t_connected, 2),
                  'rounds_s': [round(b - a, 2) for a, b in zip(ends, ends[1:])]}
        self.last_run_path = self._save_results(reports, traffic, timing, transport.name)
        return self.last_run_path

    def _initialize_federated_model(self) -> list:
        """
        Initial weights of the global model, set by the "kernel_initializer" of the layers (reproducible with
        enable_op_determinism).
        """
        if self._seed is not None:
            keras.utils.set_random_seed(self._seed)
        weights = self.get_skeleton_model().get_weights()
        self.logger.info("Initialized federated model with %d weight tensors", len(weights))
        return weights

    def _trainable_arrays(self) -> list[bool]:
        """For every array of the model's get_weights(), whether it is trainable (for the aggregation)."""
        return [bool(variable.trainable) for variable in self.get_skeleton_model().weights]

    def _aggregate(self, updates: list[ClientUpdate]) -> None:
        """New global model from the clients' updates (always in client id order: the result is reproducible)."""
        by_client = {}
        for update in sorted(updates, key=lambda u: client_sort_key(u.client_id)):
            if update.client_id in by_client:
                raise ValueError(f"Two clients have the same id: {update.client_id}")
            by_client[update.client_id] = {'weights': update.weights, 'gradients': update.gradients,
                                            'n_training_samples': update.n_training_samples}
        self.weights = list(self.aggregation_algorithm.aggregate_weights(by_client, self.weights))

    def _save_results(self, reports: list[ClientReport], traffic: dict, timing: dict, transport_name: str) -> str:
        """Metrics, run folder (config.json, arrays), log summary and plots."""
        evaluations = {report.client_id: report for report in reports}
        algorithm_name = type(self.aggregation_algorithm).__name__
        class_names = self.get_classes_name()
        processed = MetricsCalculator(algorithm_name, self.number_rounds, class_names).process(evaluations)
        store = RunStore(evaluations_dir=self.evaluations_dir, algorithm=self.aggregation_algorithm,
                         number_clients=self.number_clients, number_rounds=self.number_rounds,
                         tag=self._run_tag, metadata=self._run_metadata)
        path = store.save(processed, evaluations, timing=timing, transport=transport_name, traffic=traffic)

        reporter = ResultsLogger(logger=self.logger)
        reporter.log_summary(processed)
        reporter.log_client_profiling(evaluations, traffic, self._clients_profiling_enabled)
        if self._evaluation_plots_enabled:
            PlotGenerator(algorithm_name, class_names, self.number_rounds, output_dir=store.plots_dir).plot_all(
                processed, evaluations, self._clients_profiling_enabled)
        return path

    def enable_clients_profiling(self, value: bool) -> None:
        """
        It enables the profiling of the clients in order to receive KPIs from clients
        """
        self._clients_profiling_enabled = value

    def enable_evaluations_plots(self, value: bool) -> None:
        """
        If enabled it saves graphs of the evaluation data and KPI as PNG files in the plots folder of the run
        """
        self._evaluation_plots_enabled = value

    @property
    def evaluations_dir(self) -> str:
        """
        Base folder for the results. Default: 'evaluations' next to the file defining the Server subclass
        (e.g. experiments/mnist/evaluations), independently of the current working directory.
        """
        if self._evaluations_dir is None:
            try:
                base = os.path.dirname(os.path.abspath(inspect.getfile(type(self))))
            except (TypeError, OSError):
                base = os.getcwd()
            self._evaluations_dir = os.path.join(base, "evaluations")
        return self._evaluations_dir

    def set_evaluations_dir(self, path: str) -> None:
        """Set the base folder where runs are saved (a 'runs/' subfolder is created inside)."""
        self._evaluations_dir = os.path.abspath(path)

    def set_run_tag(self, tag: str | None) -> None:
        """Optional suffix of the run folder name (e.g. 'lr0.01', 'smoke')."""
        self._run_tag = tag

    def set_run_metadata(self, **metadata) -> None:
        """Extra information stored in the run config.json (dataset, notes, seed, ...)."""
        self._run_metadata.update(metadata)

    def set_aggregation_algorithm(self, aggregation_algorithm: AggregationAlgorithm) -> None:
        """
        It sets the aggregation algorithm to use in the federated learning process.
        """
        self.aggregation_algorithm = aggregation_algorithm

    def save_federated_weights(self, file_path) -> None:
        """
        It saves the federated weights at the specified path.
        :param file_path: path where to save the weights
        """
        directory = os.path.dirname(file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # save as object-array (allow_pickle=True) to preserve a list of arrays
        np.save(file_path, np.array(self.weights, dtype=object), allow_pickle=True)
        self.logger.info("Saved federated weights to %s", file_path)

    def load_initial_weights(self, file_path) -> None:
        """
        It initializes the federated model with the loaded weights at the specified path.
        :param file_path: path of the weights.
        """
        self.weights = list(np.load(file_path, allow_pickle=True))

    def enable_op_determinism(self, seed: int = 1) -> None:
        """Reproducible runs: deterministic TF operations and the same initial global model (random seed)."""
        self._seed = seed
        tf.config.experimental.enable_op_determinism()

    @abstractmethod
    def get_skeleton_model(self) -> keras.Model:
        """
        Get the skeleton of the model
        :return: keras Model
        """
        pass

    @abstractmethod
    def get_classes_name(self) -> list[str]:
        """ Get the list of names of the classes to predict"""
        pass
