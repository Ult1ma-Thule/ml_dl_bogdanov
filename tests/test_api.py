from unittest.mock import Mock

from fastapi.testclient import TestClient

from api import app, get_model


def test_predict(monkeypatch):
    apartment = {
        "latitude": 51.5,
        "longitude": -0.12,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Camden",
        "property_type": "House",
        "room_type": "Private room",
    }
    model = Mock()
    model.predict.return_value = [125.5]
    monkeypatch.setitem(app.dependency_overrides, get_model, lambda: model)

    with TestClient(app) as client:
        response = client.post("/predict", json=apartment)

    assert response.status_code == 200
    assert response.json() == {"prediction": 125.5}
    model.predict.assert_called_once()
    data = model.predict.call_args.args[0]
    assert data.to_dict("records") == [apartment]
