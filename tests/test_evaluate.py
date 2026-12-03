import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.evaluate import TASKS, classification_metrics, regression_metrics
from src.preprocess import make_pipeline, split_data


def test_classification_metrics_on_known_values():
    metrics = classification_metrics([1, 1, 1, 0], [1, 1, 0, 0])
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == pytest.approx(2 / 3)


def test_regression_metrics_on_known_values():
    metrics = regression_metrics([10, 12], [11, 14])
    assert metrics["mae"] == 1.5
    assert metrics["rmse"] == pytest.approx(2.5**0.5)


@pytest.mark.parametrize(
    ("task", "model"),
    [("classification", LogisticRegression(max_iter=1000)), ("regression", LinearRegression())],
)
def test_metrics_run_on_real_data(df, task, model):
    X_train, X_test, y_train, y_test = split_data(df, task)
    predictions = make_pipeline(model).fit(X_train, y_train).predict(X_test)
    assert all(value == value for value in TASKS[task]["metrics"](y_test, predictions).values())
