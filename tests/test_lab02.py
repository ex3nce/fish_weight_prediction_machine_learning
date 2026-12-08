import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.regression import FEATURES, load_data, make_model, metrics, split_data


@pytest.fixture
def example():
    return pd.DataFrame([
        ["Bream", 20, 21, 22, 7, 3],
        ["Perch", 30, 31, 32, 9, 4],
        ["Bream", 40, 41, 42, 12, 5],
    ], columns=FEATURES)


def test_group_split():
    data, _, _ = load_data()
    train, test, groups, folds = split_data(data)
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(range(len(data)))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    for fit, val in folds:
        assert set(groups.iloc[train[fit]]).isdisjoint(groups.iloc[train[val]])


def test_unknown_species_and_prediction_shape(example):
    pipeline = make_model(Ridge(), FEATURES, volume=True).fit(example, [200, 400, 600])
    new = example.assign(Species="Unknown")
    prediction = pipeline.predict(new)
    assert prediction.shape == (len(new),)
    assert np.isfinite(prediction).all()


def test_metrics_manual():
    assert metrics([100, 200], [90, 220]) == pytest.approx(
        {"mae": 15, "mse": 250, "r2": 0.9})


def test_saved_pipeline(example, tmp_path):
    pipeline = make_model(Ridge(), FEATURES, volume=True).fit(example, [200, 400, 600])
    file = tmp_path / "model.joblib"
    joblib.dump(pipeline, file)
    np.testing.assert_allclose(joblib.load(file).predict(example), pipeline.predict(example),
                               rtol=0, atol=1e-8)
