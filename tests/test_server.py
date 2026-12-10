"""
Server logic without any network: the clients are fake proxies that record the requests and answer with
predictable updates, so the federated protocol can be checked exactly.
"""
import json
import os
import tempfile
import threading
import time
import unittest

import numpy as np

from foedus import ClientReport, ClientUpdate, FinalModel, GlobalModel
from foedus.aggregation import AggregationAlgorithm, FedAvg, FedAvgMomentum
from foedus.transport import ClientProxy, ClientUnavailable, ServerTransport
from tests.clients import TinyServer


class ScriptedClient(ClientProxy):
    """Answers every global model with the model shifted by `delta`; records the requests it receives."""

    def __init__(self, client_id, n_samples=10, delta=0.0, fail_at_round=None):
        self.client_id, self.n_samples, self.delta, self.fail_at_round = client_id, n_samples, delta, fail_at_round
        self.requests = []
        self.bytes_sent, self.bytes_received = 100 * client_id, 10 * client_id

    def fit(self, request):
        self.requests.append(request)
        if self.fail_at_round == len(self.requests):
            raise ClientUnavailable(f"client {self.client_id} disconnected")
        return ClientUpdate(self.client_id, [w + self.delta for w in request.weights], None, self.n_samples)

    def finish(self, request):
        self.requests.append(request)
        rounds = len(self.requests) - 1
        accuracy = np.linspace(0.1, 0.9, rounds + 1) + self.client_id / 100  # distinct per client and round
        return ClientReport(client_id=self.client_id,
                            evaluation_federated=np.stack([accuracy, 1 - accuracy], axis=1),
                            evaluation_training=np.zeros((rounds, 2)),
                            cm_federated=np.tile(np.eye(3), (rounds + 1, 1, 1)),
                            cm_training=np.tile(np.eye(3), (rounds, 1, 1)),
                            training_execution_time=0.5, train_config={'epochs': 1})


class ScriptedTransport(ServerTransport):
    name = 'scripted'

    def __init__(self, clients):
        self.clients, self.closed = clients, False

    def connect(self, number_clients):
        assert number_clients == len(self.clients)
        return self.clients

    def call_all(self, clients, call):
        return [call(client) for client in clients]

    def close(self):
        self.closed = True


class RecordingAlgorithm(AggregationAlgorithm):
    """FedAvg that records the order in which it receives the clients."""

    def __init__(self):
        self.orders = []

    def aggregate_weights(self, clients_weights, federated_model):
        self.orders.append(list(clients_weights))
        return FedAvg().aggregate_weights(clients_weights, federated_model)


class TestFederatedServer(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make_server(self, n_clients, rounds, algorithm=None):
        server = TinyServer(n_clients, rounds)
        server.enable_op_determinism(seed=0)
        server.enable_evaluations_plots(False)
        server.set_evaluations_dir(self.tmp.name)
        if algorithm is not None:
            server.set_aggregation_algorithm(algorithm)
        return server

    def test_protocol_rounds_configuration_and_final_model(self):
        rounds = 3
        clients = [ScriptedClient(1, n_samples=10, delta=1.0), ScriptedClient(2, n_samples=30, delta=-1.0)]
        server = self.make_server(2, rounds)
        initial = server._initialize_federated_model()
        server.run(ScriptedTransport(clients))

        step = (10 * 1.0 + 30 * -1.0) / 40  # FedAvg: mean of the client updates weighted by their samples
        for client in clients:
            self.assertEqual([type(r) for r in client.requests], [GlobalModel] * rounds + [FinalModel])
            # the configuration (profiling, local update of the algorithm) travels only with the first model
            self.assertEqual(client.requests[0].config, {'profiling': False, **FedAvg().client_config()})
            self.assertTrue(all(r.config is None for r in client.requests[1:rounds]))
            # round r starts from the model aggregated after r rounds
            for r, request in enumerate(client.requests):
                for got, start in zip(request.weights, initial):
                    np.testing.assert_allclose(got, start + r * step, rtol=1e-6)
        for got, final in zip(clients[0].requests[-1].weights, server.weights):
            np.testing.assert_array_equal(got, final)

    def test_aggregation_receives_clients_in_id_order(self):
        # the connection order (here 3, 1, 2) must not change the aggregation: float sums depend on the order
        algorithm = RecordingAlgorithm()
        server = self.make_server(3, 2, algorithm)
        server.run(ScriptedTransport([ScriptedClient(3), ScriptedClient(1), ScriptedClient(2)]))
        self.assertEqual(algorithm.orders, [[1, 2, 3], [1, 2, 3]])

    def test_run_folder_contains_reports_transport_and_traffic(self):
        rounds = 2
        server = self.make_server(2, rounds)
        clients = [ScriptedClient(2), ScriptedClient(1)]
        path = server.run(ScriptedTransport(clients))

        config = json.load(open(os.path.join(path, 'config.json')))
        self.assertEqual(config['transport'], 'scripted')
        self.assertEqual(config['clients']['1']['bytes_sent'], 100)
        self.assertEqual(config['clients']['2']['bytes_received'], 20)
        self.assertEqual(config['clients']['2']['epochs'], 1)
        self.assertEqual(len(config['timing']['rounds_s']), rounds)
        nodes = np.load(os.path.join(path, 'nodes', 'accuracy.npy'))
        expected = np.linspace(0.1, 0.9, rounds + 1)
        np.testing.assert_allclose(nodes, [expected + 0.01, expected + 0.02])  # rows in client id order

    def test_duplicate_client_ids_are_rejected(self):
        transport = ScriptedTransport([ScriptedClient(1), ScriptedClient(1)])
        with self.assertRaises(ValueError):
            self.make_server(2, 1).run(transport)
        self.assertTrue(transport.closed)

    def test_unavailable_client_stops_the_run_and_closes_the_transport(self):
        transport = ScriptedTransport([ScriptedClient(1), ScriptedClient(2, fail_at_round=2)])
        server = self.make_server(2, 3)
        with self.assertRaises(ClientUnavailable):
            server.run(transport)
        self.assertTrue(transport.closed)
        self.assertIsNone(server.last_run_path)  # no partial results saved as a run

    def test_server_optimizer_step_skips_batchnorm_statistics(self):
        # TinyServer's model has BatchNormalization: its moving statistics take the average of the clients,
        # the trainable arrays the momentum step
        rounds = 3
        clients = [ScriptedClient(1, delta=1.0), ScriptedClient(2, delta=1.0)]
        server = self.make_server(2, rounds, FedAvgMomentum(beta=0.9))
        initial = server._initialize_federated_model()
        server.run(ScriptedTransport(clients))
        final = clients[0].requests[-1].weights
        momentum_shift = sum(0.9 ** k * (rounds - k) for k in range(rounds))  # sum of m_t with Delta_t = 1
        trainable = [v.trainable for v in server.get_skeleton_model().weights]
        self.assertIn(False, trainable)
        for w0, w, is_trainable in zip(initial, final, trainable):
            np.testing.assert_allclose(w, w0 + (momentum_shift if is_trainable else rounds), rtol=1e-6)


class ConcurrentTransport(ScriptedTransport):
    """Keeps the default call_all of ServerTransport (concurrent), as the real transports do."""
    call_all = ServerTransport.call_all


class TestDefaultCallAll(unittest.TestCase):
    """ServerTransport.call_all, used by the real transports (concurrent calls)."""

    def test_first_failure_is_raised_without_waiting_for_the_other_clients(self):
        release, slow_started = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def call(client):
            if client == 'lost':
                slow_started.wait(timeout=5)  # as with real clients, the other call is already running
                raise ClientUnavailable("lost")
            slow_started.set()
            release.wait(timeout=20)  # a client still training (or hung)
            return client

        start = time.time()
        with self.assertRaises(ClientUnavailable):
            ConcurrentTransport([]).call_all(['lost', 'slow'], call)
        self.assertLess(time.time() - start, 5)


if __name__ == '__main__':
    unittest.main()
