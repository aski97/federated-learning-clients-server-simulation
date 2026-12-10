"""Evaluation plots: saved as PNG files, never shown in a window (it would block the end of the run)."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from matplotlib import pyplot as plt

from foedus.results.plots import PlotGenerator


class TestPlotGenerator(unittest.TestCase):

    def test_every_plot_is_saved_without_opening_windows(self):
        rounds = 2
        evaluations = {c: SimpleNamespace(evaluation_federated=np.random.rand(rounds + 1, 2),
                                          training_execution_time=1.0 + c,
                                          info_profiling={'training_n_instructions': 10, 'max_ram_used': 2048})
                       for c in (1, 2)}
        processed = {'accuracy_avg': np.random.rand(rounds + 1), 'loss_avg': np.random.rand(rounds + 1),
                     'cm_mean': np.eye(2)}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(plt, 'show') as show:
            PlotGenerator('FedAvg', ['a', 'b'], rounds, output_dir=tmp).plot_all(processed, evaluations, True)
            saved = sorted(os.listdir(tmp))
        self.assertEqual(saved, sorted(f"{name}.png" for name in (
            'accuracy_per_client', 'loss_per_client', 'accuracy_average', 'loss_average', 'confusion_matrix',
            'profiling_training_n_instructions', 'profiling_training_execution_time', 'profiling_max_ram_used')))
        show.assert_not_called()


if __name__ == '__main__':
    unittest.main()
