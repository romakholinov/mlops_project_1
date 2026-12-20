import pickle
import numpy as np
import pandas as pd
from train import build_pipeline, save_pipeline


def test_pipeline_predictions_after_loading(tmp_path):
    X = pd.DataFrame({
        "neighbourhood_cleansed": ["Center", "North", "Center"],
        "property_type": ["Apartment", "Apartment", "Apartment"],
        "room_type": ["Private", "Entire", "Entire"],
        "beds": [1, 2, 6],
    })


    pipeline = build_pipeline(X.columns)
    pipeline.set_params(model__n_estimators=2, model__min_samples_leaf=1, model__n_jobs=1)
    pipeline.fit(X, [100, 150, 250])
    predictions_before = pipeline.predict(X)

    model_path = tmp_path / "model.pkl"
    save_pipeline(pipeline, model_path)

    with model_path.open("rb") as file:
        loaded_pipeline = pickle.load(file)


    predictions_after = loaded_pipeline.predict(X)
    np.testing.assert_allclose(predictions_after, predictions_before, equal_nan=False)
