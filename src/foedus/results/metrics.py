import logging

import numpy as np

from ..messages import client_sort_key

logger = logging.getLogger(__name__)

class MetricsCalculator:
    """
    Calculates aggregate metrics from raw client evaluation data.
    """
    def __init__(self, aggregation_name: str, num_rounds: int, classes_name: list[str]):
        self.aggregation_name = aggregation_name
        self.num_rounds = num_rounds
        self.classes_name = classes_name
        self.n_classes = len(classes_name)

    def process(self, client_evaluations: dict) -> dict:
        """
        Processes the clients' reports ({client_id: ClientReport}) into aggregate metrics.
        
        Returns:
            A dictionary with 'accuracy_avg', 'loss_avg', 'accuracy_per_node', 'loss_per_node' and 'cm_mean'.
        """
        logger.debug("Calculating average metrics...")
        accuracy_per_node = self._metric_per_node('accuracy', client_evaluations)
        loss_per_node = self._metric_per_node('loss', client_evaluations)
        accuracy_avg = np.mean(accuracy_per_node, axis=0)
        loss_avg = np.mean(loss_per_node, axis=0)
        
        logger.debug("Calculating average confusion matrix...")
        cm_mean = self._calculate_average_confusion_matrix(client_evaluations)
        
        return {
            "accuracy_avg": accuracy_avg,
            "loss_avg": loss_avg,
            "accuracy_per_node": accuracy_per_node,
            "loss_per_node": loss_per_node,
            "cm_mean": cm_mean
        }

    def _metric_per_node(self, metric_type: str, values: dict) -> np.ndarray:
        """
        Returns the metric of the federated model for each client and round: shape (n_clients, n_rounds + 1).
        Clients are ordered by id. Saving is done by RunStore.
        """
        data_per_client = []
        for _, value in sorted(values.items(), key=lambda kv: client_sort_key(kv[0])):
            eval_federated = value.evaluation_federated
            # el[0] is accuracy, el[1] is loss
            data_per_client.append([el[0 if metric_type == "accuracy" else 1] for el in eval_federated])
        return np.array(data_per_client, dtype=float)

    def _calculate_average_confusion_matrix(self, values: dict) -> np.ndarray:
        """
        Calculates the mean confusion matrix across all clients.
        """
        # Get the *last* confusion matrix from each client
        final_cm_per_client = [value.cm_federated[-1] for value in values.values()]
        
        sum_rows = np.zeros((self.n_classes, self.n_classes))
        count_rows = np.zeros(self.n_classes)

        for matrix in final_cm_per_client:
            for i in range(self.n_classes):
                # if the row (true class) has at least one prediction
                if np.any(matrix[i]):
                    sum_rows[i] += matrix[i]
                    count_rows[i] += 1

        average_rows = np.zeros((self.n_classes, self.n_classes))
        for i in range(self.n_classes):
            if count_rows[i] > 0:
                # Average the predictions for that true class
                average_rows[i] = sum_rows[i] / count_rows[i]

        return np.round(average_rows, 2)