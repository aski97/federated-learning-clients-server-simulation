"""Model of the MNIST experiment, shared by the clients, the server and the centralized baseline."""
from tensorflow import keras

CLASSES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']


def build_model() -> keras.Model:
    """1-D convolutions over the 28 rows of the image (LeNet-like)."""
    return keras.models.Sequential([
        keras.Input(shape=(28, 28)),
        keras.layers.Conv1D(filters=32, kernel_size=5, padding='same', activation='relu'),
        keras.layers.AvgPool1D(pool_size=2, strides=2),
        keras.layers.Conv1D(filters=48, kernel_size=5, padding='valid', activation='relu'),
        keras.layers.AvgPool1D(pool_size=2, strides=2),
        keras.layers.Flatten(),
        keras.layers.Dense(160, activation='relu'),
        keras.layers.Dense(84, activation='relu'),
        keras.layers.Dense(len(CLASSES), activation='softmax')
    ])
