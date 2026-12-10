import argparse

from foedus import ALGORITHMS, FederatedServer
from foedus.transport import InProcessTransport, TcpServerTransport
from model import CLASSES, build_model


class Server(FederatedServer):

    def get_skeleton_model(self):
        return build_model()

    def get_classes_name(self) -> list[str]:
        return CLASSES


# parameters that depend on this model or dataset; the other defaults follow the reference papers
ALGORITHM_PARAMS = {
    'FedSGD': {'learning_rate': 0.1},
    'FedRep': {'n_head_arrays': 2},  # head = last Dense (kernel + bias)
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--clients', type=int, default=10, help='Number of clients to wait for')
    parser.add_argument('--rounds', type=int, default=8, help='Number of federated rounds')
    parser.add_argument('--tag', default=None, help='Suffix for the run folder in evaluations/runs/')
    parser.add_argument('--algo', default='FedAvg', choices=ALGORITHMS, help='Aggregation algorithm')
    parser.add_argument('--inprocess', action='store_true',
                        help='Run the clients (default settings) in this process instead of waiting for them on TCP')
    args = parser.parse_args()

    server_address = ('localhost', 12345)

    # Server creation and execution
    server = Server(args.clients, args.rounds)
    server.set_aggregation_algorithm(ALGORITHMS[args.algo](**ALGORITHM_PARAMS.get(args.algo, {})))
    server.set_run_tag(args.tag)
    server.set_run_metadata(dataset='EMNIST federated (digits)')
    # server.load_initial_weights("weights/prova.npy")
    server.enable_clients_profiling(False)
    server.enable_evaluations_plots(True)
    server.enable_op_determinism()
    if args.inprocess:
        from client import Client
        clients = [Client(i, num_clients=args.clients) for i in range(args.clients)]
        for client in clients:
            client.enable_op_determinism()
        server.run(InProcessTransport(clients))
    else:
        server.run(TcpServerTransport(server_address))
