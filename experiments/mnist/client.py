import argparse

from tensorflow import keras

from foedus import FederatedClient
from foedus.transport import TcpClientTransport
from data import describe_source, load_client_data
from model import CLASSES, build_model


class Client(FederatedClient):

    def __init__(self, client_id: int, epochs: int = 40, num_clients: int = 10):
        # must be set before FederatedClient.__init__, which reads get_train_epochs()
        self.epochs = epochs
        self.num_clients = num_clients
        super().__init__(client_id)

    def get_num_classes(self) -> int:
        return len(CLASSES)

    def get_batch_size(self) -> int:
        return 32

    def get_train_epochs(self) -> int:
        return self.epochs

    def get_loss_function(self):
        return keras.losses.CategoricalCrossentropy()

    def get_metric(self):
        return keras.metrics.CategoricalAccuracy()

    def get_skeleton_model(self) -> keras.Model:
        return build_model()

    def load_dataset(self) -> tuple:
        # Federated EMNIST (TFF sqlite cache) or MNIST split among clients, without tensorflow-federated
        return load_client_data(self.id, num_clients=self.num_clients)

    def get_run_info(self) -> dict:
        return {'data_source': describe_source()}

    def get_optimizer(self):
        return keras.optimizers.Adam(learning_rate=0.002)


if __name__ == "__main__":
    # get arguments from the console
    parser = argparse.ArgumentParser()
    parser.add_argument('id', type=int, help='Client ID')
    parser.add_argument('--num-clients', type=int, default=10,
                        help='Total number of clients (used only by the keras MNIST fallback split)')
    parser.add_argument('--epochs', type=int, default=40, help='Local training epochs per round')
    args = parser.parse_args()

    server_address = ('localhost', 12345)

    client = Client(args.id, epochs=args.epochs, num_clients=args.num_clients)
    client.enable_op_determinism()
    TcpClientTransport(server_address).run(client)
