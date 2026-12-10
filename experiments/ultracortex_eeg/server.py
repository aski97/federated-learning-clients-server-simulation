import argparse

from foedus import FederatedServer
from foedus.aggregation import FedAvg, FedMiddleAvg, FedAvgMomentum, FedAdam
from foedus.transport import InProcessTransport, TcpServerTransport
from model import CLASSES, build_model


class Server(FederatedServer):

    def get_skeleton_model(self):
        return build_model()

    def get_classes_name(self) -> list[str]:
        return CLASSES


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--inprocess', action='store_true',
                        help='Run the 6 clients in this process instead of waiting for them on TCP')
    args = parser.parse_args()

    server_address = ('localhost', 12345)

    # Server creation and execution
    server = Server(6, 8)
    # server.load_initial_weights("weights/fedAdam_32.npy")
    server.set_aggregation_algorithm(FedAvg())
    # server.set_aggregation_algorithm(FedMiddleAvg())
    # server.set_aggregation_algorithm(FedAvgMomentum(beta=0.9))  # Hsu 2019, server lr 1
    # server.set_aggregation_algorithm(FedAdam())  # Reddi 2021 defaults
    server.enable_op_determinism()
    server.enable_clients_profiling(False)
    server.enable_evaluations_plots(True)
    if args.inprocess:
        from client import Client
        clients = [Client(i) for i in range(server.number_clients)]
        for client in clients:
            client.enable_op_determinism()
        server.run(InProcessTransport(clients))
    else:
        server.run(TcpServerTransport(server_address))
