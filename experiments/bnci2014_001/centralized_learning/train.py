import os
import sys

import numpy as np
from tensorflow import keras

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # example folder: data, model
from data import SUBJECTS, load_subject
from model import build_model
from foedus.centralized import CentralizedLearning


class Centralized(CentralizedLearning):

    def load_dataset(self) -> tuple:
        """Union of the clients' splits: the centralized upper bound of the federated setting."""
        parts = [load_subject(subject) for subject in SUBJECTS]
        return tuple(np.concatenate([p[i] for p in parts], axis=0) for i in range(4))

    def get_skeleton_model(self) -> keras.Model:
        return build_model()

    def get_optimizer(self) -> keras.optimizers.Optimizer:
        return keras.optimizers.SGD(learning_rate=0.01)

    def get_loss_function(self) -> keras.losses.Loss:
        return keras.losses.CategoricalCrossentropy()

    def get_metric(self) -> keras.metrics.Metric:
        return keras.metrics.CategoricalAccuracy()

    def get_batch_size(self) -> int:
        return 32

    def get_train_epochs(self) -> int:
        return 20

    def get_classes_name(self) -> list[str]:
        return ['left', 'right']


if __name__ == "__main__":
    centralized_model = Centralized()
    centralized_model.enable_op_determinism()
    centralized_model.enable_profiling(False)
    centralized_model.enable_evaluations_plots(True)

    centralized_model.run()
