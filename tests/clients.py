"""Small FederatedClient/FederatedServer subclasses (random data, tiny models) shared by the tests."""
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
from tensorflow import keras

from foedus import FederatedClient, FederatedServer


class TinyClient(FederatedClient):
    def load_dataset(self):
        rng = np.random.default_rng(self.id)
        x = rng.normal(size=(40, 4)).astype('float32')
        y = keras.utils.to_categorical(rng.integers(0, 3, size=40), 3)
        return x[:30], x[30:], y[:30], y[30:]

    def get_skeleton_model(self):
        return keras.Sequential([keras.Input((4,)), keras.layers.Dense(8, activation='relu'),
                                 keras.layers.BatchNormalization(), keras.layers.Dense(3, activation='softmax')])

    def get_optimizer(self):
        return keras.optimizers.Adam(0.01)

    def get_loss_function(self):
        return keras.losses.CategoricalCrossentropy()

    def get_metric(self):
        return keras.metrics.CategoricalAccuracy()

    def get_batch_size(self):
        return 8

    def get_train_epochs(self):
        return 2

    def get_num_classes(self):
        return 3


class TinyClientNoBN(TinyClient):
    """Without batch-dependent layers the size-weighted mean of mini-batch gradients equals the full-batch one."""
    def get_skeleton_model(self):
        return keras.Sequential([keras.Input((4,)), keras.layers.Dense(8, activation='relu'),
                                 keras.layers.Dense(3, activation='softmax')])


def make_client(algo_config=None, cls=TinyClient):
    c = cls(0)
    c.enable_op_determinism(seed=0)
    c.prepare()
    if algo_config:
        c._apply_algorithm_config(algo_config)
    return c


class TinyServer(FederatedServer):
    """Server for TinyClient: same model, 3 classes."""

    def get_skeleton_model(self):
        return TinyClient(0).get_skeleton_model()

    def get_classes_name(self):
        return ['a', 'b', 'c']
