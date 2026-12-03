"""Cross-validate, test and plot the models."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from src.classifiers import get_classifiers
from src.neural_net import get_neural_classifier, get_neural_regressor
from src.preprocess import RANDOM_STATE, load_data, make_pipeline, split_data
from src.regressors import get_regressors

FOLDS = 5


def classification_metrics(y_true, y_pred):
    """Precision, recall and F1 are for the "pass" class; macro F1 averages pass and fail."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def regression_metrics(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


TASKS = {
    "classification": {
        "models": lambda: get_classifiers() | get_neural_classifier(),
        "metrics": classification_metrics,
        "folds": StratifiedKFold(FOLDS, shuffle=True, random_state=RANDOM_STATE),
        "scoring": "f1_macro",
        "cv_column": "cv_macro_f1",
        "higher_is_better": True,
    },
    "regression": {
        "models": lambda: get_regressors() | get_neural_regressor(),
        "metrics": regression_metrics,
        "folds": KFold(FOLDS, shuffle=True, random_state=RANDOM_STATE),
        "scoring": "neg_root_mean_squared_error",
        "cv_column": "cv_rmse",
        "higher_is_better": False,
    },
}


def run_experiment(task, include_grades=False):
    """Return a results table (best cross-validation score first) and the test predictions.

    Cross-validation only sees the training rows. The test rows are used once, for the
    final scores, and never to choose a model.
    """
    settings = TASKS[task]
    X_train, X_test, y_train, y_test = split_data(load_data(), task, include_grades)

    rows, predictions = {}, {"actual": y_test}
    for name, model in settings["models"]().items():
        pipeline = make_pipeline(model)
        scores = np.abs(
            cross_val_score(
                pipeline, X_train, y_train, cv=settings["folds"], scoring=settings["scoring"]
            )
        )
        predictions[name] = pipeline.fit(X_train, y_train).predict(X_test)
        rows[name] = {
            settings["cv_column"]: scores.mean(),
            "cv_std": scores.std(),
            **settings["metrics"](y_test, predictions[name]),
        }

    results = pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")
    results = results.sort_values(
        settings["cv_column"], ascending=not settings["higher_is_better"]
    )
    return results, pd.DataFrame(predictions, index=y_test.index)
