"""
Server-side aggregation algorithms checked against the update rules of the reference papers
(expected values are computed here independently of the implementation).
"""
import unittest

import numpy as np

from foedus.aggregation import (FedAdagrad, FedAdam, FedAvg, FedAvgMomentum, FedMedian,
                                                FedMiddleAvg, FedRep, FedSGD, FedTrimmedMean, FedYogi)


def clients(updates, global_model, samples):
    """Client payloads whose weights are global_model + update (single-layer models)."""
    return {f"c{i}": {"weights": [global_model + u], "gradients": [u], "n_training_samples": n}
            for i, (u, n) in enumerate(zip(updates, samples))}


class TestAggregationAlgorithms(unittest.TestCase):

    def setUp(self):
        self.x = np.array([2.0, 3.0, 4.0])
        self.updates = [np.array([-1.0, -1.0, -1.0]), np.array([2.0, 2.0, 2.0])]
        self.samples = [10, 20]
        self.clients = clients(self.updates, self.x, self.samples)
        # example-weighted pseudo-gradient (McMahan 2017; Reddi 2021, Alg. 5)
        self.delta = (10 * self.updates[0] + 20 * self.updates[1]) / 30

    def test_fedavg_is_sample_weighted_average(self):
        new = FedAvg().aggregate_weights(self.clients, [self.x])
        self.assertEqual(len(new), 1)  # aggregators return a list of layers
        np.testing.assert_allclose(new[0], self.x + self.delta)

    def test_fedmiddleavg_is_half_server_step(self):
        new = FedMiddleAvg().aggregate_weights(self.clients, [self.x])
        np.testing.assert_allclose(new[0], self.x + 0.5 * self.delta)

    def test_fedavgm_hsu_recursion(self):
        # Hsu et al. 2019: v <- beta v + dw ; w <- w - v   (dw = -Delta), server learning rate 1
        algo = FedAvgMomentum(beta=0.9, learning_rate=1.0)
        w, v = self.x.copy(), np.zeros(3)
        model = [self.x]
        for _ in range(3):
            model = algo.aggregate_weights(clients(self.updates, model[0], self.samples), model)
            v = 0.9 * v + self.delta
            w = w + v
            np.testing.assert_allclose(model[0], w)

    def test_fedavgm_beta_zero_is_fedavg(self):
        new = FedAvgMomentum(beta=0.0).aggregate_weights(self.clients, [self.x])
        np.testing.assert_allclose(new[0], FedAvg().aggregate_weights(self.clients, [self.x])[0])

    def _reddi_reference(self, rule, beta1, beta2, tau, eta, rounds=3):
        """Reddi et al. 2021, Algorithm 5: v_{-1} = tau^2, no bias correction."""
        x, m, v = self.x.copy(), np.zeros(3), np.full(3, tau ** 2)
        out = []
        for _ in range(rounds):
            d = self.delta  # the clients always move by the same updates from the current model
            m = beta1 * m + (1 - beta1) * d
            if rule == "adam":
                v = beta2 * v + (1 - beta2) * d ** 2
            elif rule == "yogi":
                v = v - (1 - beta2) * d ** 2 * np.sign(v - d ** 2)
            else:
                v = v + d ** 2
            x = x + eta * m / (np.sqrt(v) + tau)
            out.append(x.copy())
        return out

    def test_adaptive_optimizers_match_reddi(self):
        cases = [(FedAdam(), ("adam", 0.9, 0.99, 1e-3, 1e-2)),
                 (FedYogi(), ("yogi", 0.9, 0.99, 1e-3, 1e-2)),
                 (FedAdagrad(), ("adagrad", 0.0, 0.0, 1e-3, 1e-1))]
        for algo, reference in cases:
            with self.subTest(type(algo).__name__):
                model = [self.x]
                for expected in self._reddi_reference(*reference):
                    model = algo.aggregate_weights(clients(self.updates, model[0], self.samples), model)
                    np.testing.assert_allclose(model[0], expected)

    def test_adaptive_step_scales_with_update_size(self):
        # tiny updates must produce tiny steps, not steps of size ~learning_rate
        x = [np.zeros(2)]
        step = FedAdam().aggregate_weights(clients([np.array([1e-6, 1e-1])] * 2, x[0], [1, 1]), x)[0]
        self.assertLess(abs(step[0]), 1e-6)
        self.assertGreater(abs(step[1]), 100 * abs(step[0]))

    def test_fedsgd_applies_weighted_gradient(self):
        new = FedSGD(learning_rate=0.01).aggregate_weights(self.clients, [self.x])
        np.testing.assert_allclose(new[0], self.x - 0.01 * self.delta)

    def test_fedsgd_averages_arrays_without_gradient(self):
        # non-trainable arrays (e.g. BatchNorm statistics) have no gradient: they are averaged like FedAvg
        payload = {"a": {"weights": [np.zeros(2), np.full(2, 1.0)], "gradients": [np.ones(2), None],
                         "n_training_samples": 1},
                   "b": {"weights": [np.zeros(2), np.full(2, 3.0)], "gradients": [np.ones(2), None],
                         "n_training_samples": 1}}
        new = FedSGD(learning_rate=0.5).aggregate_weights(payload, [np.zeros(2), np.zeros(2)])
        np.testing.assert_allclose(new[0], [-0.5, -0.5])
        np.testing.assert_allclose(new[1], [2.0, 2.0])

    def test_fedmedian_is_coordinate_wise_median(self):
        updates = [np.array([1.0, -5.0]), np.array([2.0, 0.0]), np.array([100.0, 1.0])]
        new = FedMedian().aggregate_weights(clients(updates, np.zeros(2), [1, 1, 1]), [np.zeros(2)])
        np.testing.assert_allclose(new[0], [2.0, 0.0])

    def test_fedtrimmedmean_discards_extremes_per_coordinate(self):
        updates = [np.array([1.0, -50.0]), np.array([2.0, 0.0]), np.array([3.0, 1.0]), np.array([4.0, 2.0]),
                   np.array([100.0, 3.0])]
        new = FedTrimmedMean(trim_fraction=0.2).aggregate_weights(clients(updates, np.zeros(2), [1] * 5),
                                                                  [np.zeros(2)])
        np.testing.assert_allclose(new[0], [3.0, 1.0])  # mean of the 3 central values of each coordinate

    def test_fedrep_averages_base_sent_by_clients(self):
        global_model = [np.zeros(2), np.zeros(2), np.full(2, 7.0)]  # base: 2 arrays, head: 1 array
        algo = FedRep(n_head_arrays=1)
        payload = {"a": {"weights": [np.ones(2), np.ones(2)], "n_training_samples": 1},
                   "b": {"weights": [np.full(2, 3.0), np.full(2, 3.0)], "n_training_samples": 1}}
        new = algo.aggregate_weights(payload, global_model)
        np.testing.assert_allclose(new[0], [2.0, 2.0])
        np.testing.assert_allclose(new[1], [2.0, 2.0])
        np.testing.assert_allclose(new[2], [7.0, 7.0])  # initial head, only used to initialise clients
        with self.assertRaises(ValueError):  # a client must not send its head
            algo.aggregate_weights({"a": {"weights": global_model, "n_training_samples": 1}}, global_model)

class TestNonTrainableArrays(unittest.TestCase):
    """Non-trainable arrays (BatchNormalization moving statistics) are averaged, not moved by a server optimizer."""

    SERVER_OPTIMIZERS = (FedMiddleAvg, FedAvgMomentum, FedAdam, FedYogi, FedAdagrad)

    @staticmethod
    def run_rounds(algo, rounds=4):
        """
        Model [kernel, moving_variance]; every round the clients halve the moving variance (it converges).
        Returns the model after each round and the plain average of the clients' statistics in that round.
        """
        algo.trainable_arrays = [True, False]
        model = [np.array([1.0, 2.0]), np.array([1.0, 0.5])]
        history = []
        for _ in range(rounds):
            payload = {f"c{i}": {"weights": [model[0] + 0.1, model[1] * factor], "n_training_samples": n}
                       for i, (factor, n) in enumerate([(0.4, 10), (0.6, 10)])}
            clients_average = model[1] * 0.5
            model = algo.aggregate_weights(payload, model)
            history.append((model, clients_average))
        return history

    def test_server_optimizers_average_non_trainable_arrays(self):
        # with a server step a decreasing variance overshoots: FedAvgMomentum(beta=0.9) would reach -0.2 here,
        # and BatchNormalization would compute the square root of a negative number
        for cls in self.SERVER_OPTIMIZERS:
            for model, clients_average in self.run_rounds(cls()):
                np.testing.assert_allclose(model[1], clients_average, err_msg=cls.__name__)

    def test_trainable_arrays_still_get_the_server_step(self):
        (model, _), = self.run_rounds(FedMiddleAvg(), rounds=1)
        np.testing.assert_allclose(model[0], np.array([1.0, 2.0]) + 0.5 * 0.1)

    def test_trainable_arrays_of_wrong_length_are_an_error(self):
        algo = FedAdam()
        algo.trainable_arrays = [True]
        with self.assertRaises(ValueError):
            algo.aggregate_weights({"c": {"weights": [np.ones(2), np.ones(2)], "n_training_samples": 1}},
                                   [np.zeros(2), np.zeros(2)])


if __name__ == '__main__':
    unittest.main()
