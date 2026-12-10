"""Per-subject BNCI2014_001 data (tangent-space features saved by save_dataset.py), shared by the clients and the
centralized baseline so that both use exactly the same train/test splits."""
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras

from model import N_CLASSES

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
SUBJECTS = range(1, 10)


def load_subject(subject: int) -> tuple:
    """
    Train/test split (75/25, stratified, fixed seed) of one subject, standardized with the statistics of the
    subject's own training set (a federated client can compute them without sharing data; the scale of the
    tangent-space features differs between subjects). Labels are one-hot: 0 = left hand, 1 = right hand.
    :return: x_train, x_test, y_train, y_test
    """
    folder = os.path.join(DATASET_DIR, str(subject))
    if not os.path.isdir(folder):
        sys.exit(f"Error: '{folder}' folder doesn't exist, run save_dataset.py first: uv run python save_dataset.py")

    x = np.load(os.path.join(folder, "data.npy"))
    y = np.where(np.load(os.path.join(folder, "labels.npy")) == 'left_hand', 0, 1)

    # stratify: same class proportions in training and test set
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, stratify=y, random_state=1)

    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-8
    x_train, x_test = (x_train - mean) / std, (x_test - mean) / std

    return (x_train, x_test,
            keras.utils.to_categorical(y_train, N_CLASSES), keras.utils.to_categorical(y_test, N_CLASSES))
