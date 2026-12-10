import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import sys

import numpy as np
from tensorflow import keras

from foedus.centralized import CentralizedLearning

# data and model of the experiment folder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data import describe_source, load_client_data  # noqa: E402
from model import CLASSES, build_model  # noqa: E402


class Centralized(CentralizedLearning):

    def load_dataset(self) -> tuple:
        # Union of the data of the same clients used in the federated simulation
        clients = 10
        print(f"Data source: {describe_source()}")
        parts = []
        for i in range(clients):
            print(f"Loading data Client {i}")
            parts.append(load_client_data(i, num_clients=clients))

        x_train, x_test, y_train, y_test = (np.concatenate([p[k] for p in parts], axis=0) for k in range(4))
        print(f"Total Samples: {len(y_train)}, {len(y_test)}")

        return x_train, x_test, y_train, y_test

    def get_skeleton_model(self) -> keras.Model:
        return build_model()

    def get_optimizer(self) -> keras.optimizers.Optimizer:
        return keras.optimizers.Adam(learning_rate=0.002)

    def get_loss_function(self) -> keras.losses.Loss:
        return keras.losses.CategoricalCrossentropy()

    def get_metric(self) -> keras.metrics.Metric:
        return keras.metrics.CategoricalAccuracy()

    def get_batch_size(self) -> int:
        return 32

    def get_train_epochs(self) -> int:
        return 40

    def get_classes_name(self) -> list[str]:
        return CLASSES


if __name__ == "__main__":
    centralized_model = Centralized()
    centralized_model.enable_op_determinism()
    centralized_model.enable_profiling(True)
    centralized_model.enable_evaluations_plots(True)
    centralized_model.run()
