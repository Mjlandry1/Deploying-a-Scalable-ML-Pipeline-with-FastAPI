import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from ml.data import process_data
from ml.model import (
    train_model,
    inference,
    compute_model_metrics,
    save_model,
    load_model,
    performance_on_categorical_slice,
)


@pytest.fixture
def sample_data():
    """Provide a small reusable classification dataset."""

    X = np.array([
        [20, 20],
        [25, 30],
        [30, 35],
        [45, 45],
        [50, 50],
        [60, 60],
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    return X, y


def test_train_model(sample_data):
    """Verify that training returns a fitted Random Forest."""

    X, y = sample_data
    model = train_model(X, y)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "estimators_")
    assert len(model.estimators_) == 100


def test_inference(sample_data):
    """Verify that predictions have valid shapes and labels."""

    X, y = sample_data
    model = train_model(X, y)
    predictions = inference(model, X)

    assert predictions.shape == y.shape
    assert set(predictions).issubset({0, 1})


def test_compute_model_metrics():
    """Verify metrics against manually calculated results."""

    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 1, 0])

    precision, recall, f1 = compute_model_metrics(y, preds)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)


def test_model_serialization(sample_data, tmp_path):
    """Verify that saving and loading preserves predictions."""

    X, y = sample_data
    model = train_model(X, y)

    path = tmp_path / "test_model.pkl"

    save_model(model, path)
    loaded_model = load_model(path)

    assert path.exists()

    np.testing.assert_array_equal(
        inference(model, X),
        inference(loaded_model, X),
    )


def test_process_data():
    """Verify preprocessing handles unseen categories."""

    train = pd.DataFrame({
        "age": [25, 35, 45, 55],
        "workclass": ["Private", "Federal", "Private", "Federal"],
        "salary": ["<=50K", ">50K", "<=50K", ">50K"],
    })

    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )

    test = pd.DataFrame({
        "age": [40],
        "workclass": ["Unknown"],
    })

    X_test, _, _, _ = process_data(
        test,
        categorical_features=["workclass"],
        training=False,
        encoder=encoder,
        lb=lb,
    )

    assert X_train.shape == (4, 3)
    assert X_test.shape == (1, 3)
    assert set(y_train) == {0, 1}

    # Unseen categories should produce zero categorical indicators.
    assert np.all(X_test[0, 1:] == 0)


def test_categorical_slice():
    """Verify subgroup evaluation against direct evaluation."""

    data = pd.DataFrame({
        "age": [25, 35, 45, 55],
        "workclass": ["Private", "Private", "Federal", "Federal"],
        "salary": ["<=50K", ">50K", "<=50K", ">50K"],
    })

    X, y, encoder, lb = process_data(
        data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )

    model = train_model(X, y)

    actual = performance_on_categorical_slice(
        data,
        "workclass",
        "Private",
        ["workclass"],
        "salary",
        encoder,
        lb,
        model,
    )

    # The first two records belong to the Private subgroup.
    expected = compute_model_metrics(
        y[:2],
        inference(model, X[:2]),
    )

    assert actual == pytest.approx(expected)
