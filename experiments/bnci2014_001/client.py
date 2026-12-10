import argparse

from tensorflow import keras

from foedus import FederatedClient
from foedus.transport import TcpClientTransport
from data import load_subject
from model import N_CLASSES, build_model


OPTIMIZERS = {'sgd': keras.optimizers.SGD, 'adam': keras.optimizers.Adam}


class Client(FederatedClient):

    def __init__(self, client_id: int, epochs: int = 5, optimizer: str = 'sgd', learning_rate: float = 0.01):
        # read by FederatedClient.__init__, so they must be set first
        self.epochs = epochs
        self.optimizer_name = optimizer
        self.learning_rate = learning_rate
        super().__init__(client_id)

    def get_batch_size(self) -> int:
        return 32

    def get_train_epochs(self) -> int:
        return self.epochs

    def get_loss_function(self):
        return keras.losses.CategoricalCrossentropy()

    def get_metric(self):
        return keras.metrics.CategoricalAccuracy()

    def get_num_classes(self) -> int:
        return N_CLASSES

    def get_skeleton_model(self) -> keras.Model:
        return build_model()

    def load_dataset(self) -> tuple:
        return load_subject(self.id)

    def get_optimizer(self):
        return OPTIMIZERS[self.optimizer_name](self.learning_rate)


if __name__ == "__main__":
    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    parser.add_argument('--epochs', type=int, default=5, help='Local epochs per round')
    parser.add_argument('--optimizer', default='sgd', choices=OPTIMIZERS, help='Client optimizer')
    parser.add_argument('--lr', type=float, default=0.01, help='Client learning rate')
    args = parser.parse_args()

    server_address = ('localhost', 12345)

    client = Client(args.id, args.epochs, args.optimizer, args.lr)
    client.enable_op_determinism()
    TcpClientTransport(server_address).run(client)
