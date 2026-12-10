"""
The transport must not change the federated learning: with seeded clients, a run over TCP and a run in a single
process give bit-identical models and evaluations, whatever the order of the clients.
"""
import json
import os
import tempfile
import threading
import time
import unittest

import numpy as np

from foedus.aggregation import FedAvg, FedRep, FedSGD
from foedus.results.store import load_result
from foedus.transport import InProcessTransport, TcpClientTransport, TcpServerTransport
from tests.clients import TinyClient, TinyServer

N_CLIENTS, ROUNDS = 3, 3


def seeded_clients(ids):
    clients = [TinyClient(i) for i in ids]
    for client in clients:
        client.enable_op_determinism(seed=1)
    return clients


class TestTransportEquivalence(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make_server(self, algorithm_factory):
        server = TinyServer(N_CLIENTS, ROUNDS)
        server.enable_op_determinism(seed=1)
        server.enable_evaluations_plots(False)
        server.set_evaluations_dir(self.tmp.name)
        server.set_aggregation_algorithm(algorithm_factory())
        return server

    def run_in_process(self, algorithm_factory, ids):
        server = self.make_server(algorithm_factory)
        path = server.run(InProcessTransport(seeded_clients(ids)))
        return server.weights, path

    def run_tcp(self, algorithm_factory):
        server = self.make_server(algorithm_factory)
        transport = TcpServerTransport(('localhost', 0))
        server_thread = threading.Thread(target=server.run, args=(transport,), daemon=True)
        server_thread.start()
        deadline = time.time() + 30
        while transport.port is None and time.time() < deadline:  # listening: the initial model is built
            time.sleep(0.01)
        # server and clients share this process: they are prepared one at a time, after the server's initial
        # model, because both set the random seed of the process
        clients = seeded_clients(range(N_CLIENTS))
        for client in clients:
            client.prepare()
        client_threads = [threading.Thread(target=TcpClientTransport(('localhost', transport.port)).run,
                                           args=(client,), daemon=True) for client in clients]
        for thread in client_threads:
            thread.start()
        for thread in client_threads + [server_thread]:
            thread.join(timeout=120)
        self.assertIsNotNone(server.last_run_path, "the TCP run did not finish")
        return server.weights, server.last_run_path

    def assert_same_run(self, a, b):
        (weights_a, path_a), (weights_b, path_b) = a, b
        self.assertEqual(len(weights_a), len(weights_b))
        for x, y in zip(weights_a, weights_b):
            np.testing.assert_array_equal(x, y)
        result_a, result_b = load_result(path_a), load_result(path_b)
        for key in ('nodes_accuracy', 'nodes_loss', 'confusion_matrix'):
            np.testing.assert_array_equal(result_a[key], result_b[key])

    def test_tcp_and_in_process_give_identical_runs(self):
        # FedSGD and FedRep also check the client configuration sent with the first model (gradient, personal head)
        for name, factory in [('FedAvg', FedAvg), ('FedSGD', lambda: FedSGD(learning_rate=0.1)),
                              ('FedRep', lambda: FedRep(n_head_arrays=2, head_epochs=1, base_epochs=1))]:
            with self.subTest(algorithm=name):
                tcp = self.run_tcp(factory)
                in_process = self.run_in_process(factory, range(N_CLIENTS))
                self.assert_same_run(tcp, in_process)

                tcp_config = json.load(open(os.path.join(tcp[1], 'config.json')))
                in_process_config = json.load(open(os.path.join(in_process[1], 'config.json')))
                self.assertEqual((tcp_config['transport'], in_process_config['transport']), ('tcp', 'in_process'))
                for client in tcp_config['clients'].values():  # payload bytes counted by the TCP transport
                    self.assertGreater(client['bytes_sent'], 0)
                    self.assertGreater(client['bytes_received'], 0)
                self.assertNotIn('bytes_sent', in_process_config['clients']['0'])

    def test_in_process_result_does_not_depend_on_client_order(self):
        # each client has its own random generator: running them in another order changes nothing
        self.assert_same_run(self.run_in_process(FedAvg, [0, 1, 2]), self.run_in_process(FedAvg, [2, 0, 1]))


if __name__ == '__main__':
    unittest.main()
