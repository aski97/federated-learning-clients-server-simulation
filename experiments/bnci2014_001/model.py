"""Model shared by the BNCI2014_001 clients and server (they must build the same architecture)."""
from tensorflow import keras

N_FEATURES = 253  # tangent-space vector of a 22x22 covariance matrix: 22 * 23 / 2
N_CLASSES = 2


def build_model() -> keras.Model:
    """
    Multinomial logistic regression on the tangent-space features, the standard classifier for them
    (Barachant et al.). The features are a vectorized symmetric matrix, so neighbouring values have no
    temporal or spatial order for a convolution to exploit; in the 2026-12 model selection a linear model
    beat both the previous Conv1D network and MLPs.
    """
    return keras.Sequential([
        keras.Input(shape=(N_FEATURES,)),
        keras.layers.Dense(N_CLASSES, activation='softmax', kernel_regularizer=keras.regularizers.L2(1e-3)),
    ])
