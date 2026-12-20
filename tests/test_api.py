from unittest.mock import Mock
from fastapi.testclient import TestClient
from api import app


def test_predict(monkeypatch):
    listing = {
        "latitude": 40.71,
        "longitude": -74.01,
        "accommodates": 2,
        "neighbourhood_cleansed": "Center",
        "property_type": "Apartment",
        "room_type": "Entire",
        "bathrooms": 1,
        "bedrooms": 1,
        "beds": 2,
        "minimum_nights": 3,
    }


    pipeline = Mock()
    pipeline.predict.return_value = [180.5] # задаем mock прогноз который вернется из пайплайна
    monkeypatch.setattr(app.state, "pipeline", pipeline, raising=False)

    client = TestClient(app)
    response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json() == {"prediction": 180.5}
    pipeline.predict.assert_called_once()
    features = pipeline.predict.call_args.args[0]
    assert features.to_dict("records") == [listing]
