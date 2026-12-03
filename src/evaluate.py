"""Cross-validate, test and plot the models."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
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

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#e5e5e5"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0"])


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


def plot_confusion_matrices(predictions, title):
    """One matrix per model, skipping the baseline (it predicts "pass" for everyone)."""
    models = [c for c in predictions.columns if c not in ("actual", "Baseline")]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), layout="constrained")
    for ax, name in zip(axes.flat, models, strict=True):
        matrix = confusion_matrix(predictions["actual"], predictions[name])
        ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=len(predictions))
        for (row, col), count in np.ndenumerate(matrix):
            ax.text(col, row, count, ha="center", va="center", color=INK, fontsize=13)
        ax.set_title(name, fontsize=11)
        ax.set_xticks([0, 1], ["Fail", "Pass"])
        ax.set_yticks([0, 1], ["Fail", "Pass"])
        ax.tick_params(length=0)
        ax.spines[:].set_color(GRID)
    fig.supxlabel("Predicted")
    fig.supylabel("Actual")
    fig.suptitle(title)
    return fig


def plot_leakage(results, task, metric, label):
    """Compare each model's test score with and without the earlier grades."""
    without, with_grades = results[task, False][metric], results[task, True][metric]
    without = without[::-1]  # barh draws from the bottom up
    positions = np.arange(len(without))

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for offset, scores, color, name in (
        (0.2, without, BLUE, "Without G1 and G2"),
        (-0.2, with_grades[without.index], ORANGE, "With G1 and G2"),
    ):
        bars = ax.barh(positions + offset, scores, height=0.36, color=color, label=name)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK, fontsize=9)
    ax.set_yticks(positions, without.index)
    ax.set_xlabel(label)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.margins(x=0.1)
    fig.legend(loc="outside upper left", ncols=2, frameon=False)
    return fig


def plot_predicted_vs_actual(results, predictions):
    """Scatter the best regressor of each experiment against the true grades."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, layout="constrained")
    for ax, include_grades in zip(axes, (False, True), strict=True):
        best = results["regression", include_grades].index[0]
        table = predictions["regression", include_grades]
        ax.plot([0, 20], [0, 20], color="#9c9c9c", linewidth=1)
        ax.scatter(table["actual"], table[best], color=BLUE, alpha=0.6, edgecolor="white")
        ax.set_title(f"{best}, {'with' if include_grades else 'without'} G1 and G2", fontsize=11)
        ax.set_xlabel("Actual G3")
        ax.set(xlim=(-0.5, 20), ylim=(-0.5, 20), xticks=range(0, 21, 5), yticks=range(0, 21, 5))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted G3")
    return fig
