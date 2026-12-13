import pickle

import numpy as np
import pandas as pd
import pytest

from pipeline import build_pipeline, save_pipeline


@pytest.fixture
def fitted_pipeline():
    X = pd.DataFrame({
        "beds": [1.0, 2.0, np.nan, 3.0],
        "room_type": ["Private", "Entire", "Private", np.nan],
    })
    model = build_pipeline(X, {"n_estimators": 3, "random_state": 42})
    model.fit(X, [80, 140, 110, 170])
    return model


def test_transform_and_predict(fitted_pipeline):
    X = pd.DataFrame({"beds": [np.nan, 2.0], "room_type": [np.nan, "Entire"]})
    transformed = fitted_pipeline.named_steps["preprocessor"].transform(X)
    np.testing.assert_allclose(transformed, [[0, 1], [0, 0]])
    predictions = fitted_pipeline.predict(X)
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_save_and_load(fitted_pipeline, tmp_path):
    X = pd.DataFrame({"beds": [1.0, 3.0], "room_type": ["Private", "Entire"]})
    expected = fitted_pipeline.predict(X)
    path = tmp_path / "pipeline.pkl"
    save_pipeline(fitted_pipeline, path)
    with path.open("rb") as file:
        restored = pickle.load(file)
    np.testing.assert_array_equal(restored.predict(X), expected)
