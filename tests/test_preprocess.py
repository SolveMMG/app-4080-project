import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.preprocess import make_features, make_pipeline, make_target, split_data


def test_data_shape(df):
    assert df.shape == (649, 33)
    assert df.isna().sum().sum() == 0


def test_split_is_80_20_and_stratified(df):
    X_train, X_test, y_train, y_test = split_data(df, "classification")
    assert (len(X_train), len(X_test)) == (519, 130)
    assert X_train.index.intersection(X_test.index).empty
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)


def test_pass_mark_is_ten(df):
    passed = make_target(df, "classification")
    assert (passed == (df["G3"] >= 10)).all()


def test_grades_are_excluded_by_default(df):
    assert not {"G1", "G2", "G3"} & set(make_features(df).columns)


def test_target_is_never_a_feature(df):
    columns = make_features(df, include_grades=True).columns
    assert {"G1", "G2"} <= set(columns)
    assert "G3" not in columns


def test_scaler_is_fitted_on_training_rows_only(df):
    X_train, _, y_train, _ = split_data(df, "regression")
    pipeline = make_pipeline(LinearRegression()).fit(X_train, y_train)
    scaler = pipeline["preprocess"].named_transformers_["numeric"]
    np.testing.assert_allclose(scaler.mean_, X_train.select_dtypes("number").mean())
