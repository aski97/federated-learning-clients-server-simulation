import numpy as np
from sklearn.model_selection import train_test_split
import os


def save_dataset(x_train, x_test, y_train, y_test, path):
    # Check if the directory exists, if not, create it
    os.makedirs(path, exist_ok=True)

    # Save the rounds values to a NumPy file

    np.save(os.path.join(path, 'x_train.npy'), x_train)
    np.save(os.path.join(path, 'y_train.npy'), y_train)
    np.save(os.path.join(path, 'x_test.npy'), x_test)
    np.save(os.path.join(path, 'y_test.npy'), y_test)

    print(f'Saved dataset in {path}')


path="dataset_4"

x_train_all = []
y_train_all = []
x_test_all = []
y_test_all = []

for i in range(7):
    base_path = f"{path}/{i}"

    x_session_1 = np.load(f"{base_path}/x_train.npy")
    x_session_2 = np.load(f"{base_path}/x_test.npy")
    y_session_1 = np.load(f"{base_path}/y_train.npy")
    y_session_2 = np.load(f"{base_path}/y_test.npy")

    x = np.concatenate((x_session_1, x_session_2), axis=0)
    y = np.concatenate((y_session_1, y_session_2), axis=0)

    # Split dataset in training and test set
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20,
                                                        stratify=y)

    save_dataset(x_train, x_test, y_train, y_test, f"{path}_0/{i}")
