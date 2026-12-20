import numpy as np
import pandas as pd

from train import build_pipeline


def test_pipeline_transforms_and_predicts():
    X_train = pd.DataFrame({
        "neighbourhood_cleansed": ["Center", "North", "Center"],
        "property_type": ["Apartment", "Apartment", "Apartment"],
        "room_type": ["Private", "Entire", "Entire"],
        "beds": [1, 2, 6],
    })


    X_test = X_train.iloc[:2].copy()
    X_test.loc[0, "neighbourhood_cleansed"] = "South"
    X_test.loc[0, "beds"] = np.nan

    pipeline = build_pipeline(X_train.columns)
    pipeline.set_params(model__n_estimators=2, model__min_samples_leaf=1, model__n_jobs=1)
    pipeline.fit(X_train, [100, 150, 250])

    transformed = pipeline.named_steps["preprocessor"].transform(X_test)
    assert transformed[0, -1] == 2  #Пропуск заменён медианой beds на обучении
    assert np.isfinite(transformed).all()

    predictions = pipeline.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all() # чтобы не было nan или inf
