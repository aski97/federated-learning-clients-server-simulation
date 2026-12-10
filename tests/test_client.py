"""
Client-side behaviour required by the aggregation algorithms (no network: internal methods are called directly).
"""
import os
import unittest

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import tensorflow as tf
from tensorflow import keras

from foedus.aggregation import FedRep, FedSGD
from tests.clients import TinyClientNoBN, make_client


class TestClientLocalUpdate(unittest.TestCase):

    def test_fedsgd_sends_full_gradient_at_received_model(self):
        c = make_client(FedSGD().client_config(), cls=TinyClientNoBN)
        w_t = c._model.get_weights()
        c._update_weights(w_t)
        # McMahan et al.: g_k = grad F_k(w_t), full-batch gradient on all local data
        with tf.GradientTape() as tape:
            loss = c._loss_fn(c.y_train, c._model(c.x_train, training=True))
        expected = tape.gradient(loss, c._model.trainable_variables)
        c._train_model()
        for got, exp in zip(c.gradients, expected):
            np.testing.assert_allclose(got, exp.numpy(), rtol=1e-4, atol=1e-6)
        for got, exp in zip(c._model.get_weights(), w_t):  # no local training
            np.testing.assert_array_equal(got, exp)

    def test_fedsgd_gradients_aligned_with_model_weights(self):
        c = make_client(FedSGD().client_config())  # with BatchNormalization (non-trainable statistics)
        c._update_weights(c._model.get_weights())
        c._train_model()
        self.assertEqual(len(c.gradients), len(c._model.weights))
        for grad, variable in zip(c.gradients, c._model.weights):
            if variable.trainable:
                self.assertEqual(grad.shape, tuple(variable.shape))
            else:
                self.assertIsNone(grad)

    def test_fedrep_keeps_personal_head_and_sends_only_base(self):
        c = make_client(FedRep(n_head_arrays=2, head_epochs=2, base_epochs=1).client_config())
        server_model = c._model.get_weights()
        c._update_weights(server_model)
        c._train_model()
        split = len(server_model) - 2
        self.assertEqual(len(c.weights), split)  # only the base leaves the client
        trained_head = [w.copy() for w in c._personal_head]
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(trained_head, server_model[split:])))
        # next round: the server sends a new base and its (initial) head -> the client keeps its own head
        new_base = [w + 1.0 for w in server_model[:split]]
        c._update_weights(new_base + server_model[split:])
        loaded = c._model.get_weights()
        for a, b in zip(loaded[:split], new_base):
            np.testing.assert_allclose(a, b)
        for a, b in zip(loaded[split:], trained_head):
            np.testing.assert_array_equal(a, b)

    def test_train_part_leaves_frozen_weights_unchanged(self):
        c = make_client()
        split = len(c._model.weights) - 2
        frozen, trained = c._model.weights[:split], c._model.weights[split:]
        before = [v.numpy().copy() for v in frozen]
        c._train_part(trained, frozen, epochs=3, phase='head')
        for v, b in zip(frozen, before):  # trainable weights AND BatchNorm moving statistics
            np.testing.assert_array_equal(v.numpy(), b)

    def test_training_applies_model_regularization(self):
        # same initialization and data: a strong L2 penalty must end with a smaller kernel
        def kernel_norm_after_training(l2):
            class Regularized(TinyClientNoBN):
                def get_skeleton_model(self):
                    reg = keras.regularizers.L2(l2) if l2 else None
                    return keras.Sequential([keras.Input((4,)), keras.layers.Dense(3, activation='softmax',
                                                                                   kernel_regularizer=reg)])
            c = make_client(cls=Regularized)
            c._train_model()
            return float(np.linalg.norm(c._model.get_weights()[0]))
        self.assertLess(kernel_norm_after_training(1.0), kernel_norm_after_training(0.0))

    def test_evaluation_loss_is_mean_over_samples(self):
        # 10 test samples with batch size 8: batches of 8 and 2 must weigh by their size
        c = make_client(cls=TinyClientNoBN)
        expected = float(c._loss_fn(c.y_test, c._model(c.x_test, training=False)))
        accuracy, loss = c._evaluate_model(c._model)[0]
        self.assertAlmostEqual(loss, expected, places=5)

    def test_optimizer_state_reset_restores_the_freshly_created_optimizer(self):
        # every variable returns to its initial value, which is not always zero (Adagrad accumulators start at
        # 0.1) and includes the learning rate
        class AdagradClient(TinyClientNoBN):
            def get_optimizer(self):
                return keras.optimizers.Adagrad(0.1)
        c = make_client(cls=AdagradClient)
        opt = c._model.optimizer
        initial = [v.numpy().copy() for v in opt.variables]
        c._train_model()
        self.assertFalse(all(np.array_equal(v.numpy(), value) for v, value in zip(opt.variables, initial)))
        c._reset_optimizer_state()
        for v, value in zip(opt.variables, initial):
            np.testing.assert_array_equal(v.numpy(), value, err_msg=v.path)

    def test_fedsgd_gradient_of_embedding_model(self):
        # tape.gradient returns tf.IndexedSlices for an Embedding table: it must be sent as a dense array
        class EmbeddingClient(TinyClientNoBN):
            def load_dataset(self):
                rng = np.random.default_rng(self.id)
                x = rng.integers(0, 20, size=(40, 5))
                y = keras.utils.to_categorical(rng.integers(0, 3, size=40), 3)
                return x[:30], x[30:], y[:30], y[30:]

            def get_skeleton_model(self):
                return keras.Sequential([keras.Input((5,), dtype='int32'), keras.layers.Embedding(20, 3),
                                         keras.layers.Flatten(), keras.layers.Dense(3, activation='softmax')])
        c = make_client(FedSGD().client_config(), cls=EmbeddingClient)
        with tf.GradientTape() as tape:
            loss = c._loss_fn(c.y_train, c._model(c.x_train, training=True))
        expected = [tf.convert_to_tensor(g).numpy() for g in tape.gradient(loss, c._model.trainable_variables)]
        c._train_model()
        for got, exp in zip(c.gradients, expected):
            np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-6)

    def test_fedrep_base_phase_starts_from_a_fresh_optimizer(self):
        # Collins et al. 2021, Algorithm 1: head and base are two separate optimizations; the base phase must not
        # inherit the step counter of the head phase (Adam bias correction, learning-rate schedule)
        c = make_client(FedRep(n_head_arrays=2, head_epochs=3, base_epochs=1).client_config())
        c._update_weights(c._model.get_weights())
        c._train_model()
        steps_per_epoch = -(-len(c.x_train) // c._batch_size)
        self.assertEqual(int(c._model.optimizer.iterations.numpy()), 1 * steps_per_epoch)  # base steps only


if __name__ == '__main__':
    unittest.main()
