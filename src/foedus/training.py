"""Helpers shared by the custom training loops (federated clients and centralized learning)."""
import tensorflow as tf
from tensorflow import keras


def regularization_loss(model: keras.Model):
    """
    Sum of the regularization penalties declared in the model (kernel_regularizer, activity_regularizer, ...).
    Keras adds them to the loss only inside model.fit(), so custom training loops must add them to the objective
    they differentiate. The loops still report the data loss alone, comparable across models.
    """
    return tf.add_n(model.losses) if model.losses else 0.0
