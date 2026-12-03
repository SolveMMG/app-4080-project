"""Neural networks (multi-layer perceptrons) for both tasks."""

from sklearn.neural_network import MLPClassifier, MLPRegressor

from src.preprocess import RANDOM_STATE

# A small network with strong regularisation, because there are only 519 training rows
SETTINGS = {
    "hidden_layer_sizes": (32, 16),
    "alpha": 1.0,
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
}


def get_neural_classifier():
    return {"MLP": MLPClassifier(**SETTINGS)}


def get_neural_regressor():
    return {"MLP": MLPRegressor(**SETTINGS)}
