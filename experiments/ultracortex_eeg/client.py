import argparse
import os

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from foedus import FederatedClient
from foedus.transport import TcpClientTransport
from model import CLASSES, build_model

# minimum rank (out of 16 channels) of a usable trial; the data is average-referenced, so a good trial has 15
MIN_TRIAL_RANK = 5


def regularized_covariances(x: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """
    Ledoit-Wolf covariances plus a ridge relative to their mean eigenvalue: every matrix is positive definite,
    as the tangent space requires, also for rank-deficient trials (average reference, identical or zero channels).
    """
    cov = Covariances(estimator='lwf').transform(x)
    scale = np.trace(cov, axis1=1, axis2=2)[:, None, None] / cov.shape[1]
    return cov + ridge * (scale + 1e-12) * np.eye(cov.shape[1])


class Client(FederatedClient):

    def get_batch_size(self) -> int:
        return 32

    def get_train_epochs(self) -> int:
        return 50

    def get_loss_function(self):
        return keras.losses.CategoricalCrossentropy()

    def get_metric(self):
        return keras.metrics.CategoricalAccuracy()

    def get_num_classes(self) -> int:
        return len(CLASSES)

    def get_skeleton_model(self) -> keras.Model:
        return build_model(self.x_train.shape[1])

    def load_dataset(self) -> tuple:
        folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "dataset_2_0", str(self.id))

        x_train = np.load(f"{folder_path}/x_train.npy")
        x_test = np.load(f"{folder_path}/x_test.npy")
        y_train = np.load(f"{folder_path}/y_train.npy")
        y_test = np.load(f"{folder_path}/y_test.npy")

        # Trials whose channels carry almost no independent signal (failed acquisitions: identical or all-zero
        # channels) are dropped from training only; the test set is kept unchanged.
        keep = np.array([np.linalg.matrix_rank(trial) >= MIN_TRIAL_RANK for trial in x_train])
        x_train, y_train = x_train[keep], y_train[keep]

        # Per-channel standardization with the training statistics
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train.reshape(-1, x_train.shape[-1])).reshape(x_train.shape)
        x_test = scaler.transform(x_test.reshape(-1, x_test.shape[-1])).reshape(x_test.shape)

        # Covariances and Tangent Space
        ts = TangentSpace()
        x_train = ts.fit_transform(regularized_covariances(x_train))
        x_test = ts.transform(regularized_covariances(x_test))

        return x_train, x_test, y_train, y_test

    def get_optimizer(self):
        initial_learning_rate = 0.003
        lr_schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate,
            decay_steps=10000,
            decay_rate=0.9,
            staircase=True
        )
        return keras.optimizers.Adam(learning_rate=lr_schedule)


if __name__ == "__main__":
    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    args = parser.parse_args()

    server_address = ('localhost', 12345)

    client = Client(args.id)
    client.enable_op_determinism()
    TcpClientTransport(server_address).run(client)
