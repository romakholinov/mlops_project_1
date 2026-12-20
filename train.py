import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def read_data(stream):
    return pd.read_csv(stream).drop_duplicates()


def build_pipeline(columns):
    cat_cols = ["neighbourhood_cleansed", "property_type", "room_type"]
    num_cols = [col for col in columns if col not in cat_cols]
    preprocessor = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("numbers", SimpleImputer(strategy="median"), num_cols),
    ])
    model = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def save_pipeline(pipeline, model_path):
    temporary_path = model_path.with_suffix(".tmp")
    with temporary_path.open("wb") as file:
        pickle.dump(pipeline, file)
    temporary_path.replace(model_path)


def main():
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"],
    )
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with response["Body"] as stream:
        data = read_data(stream)

    train_ids, test_ids = train_test_split(
        data["listing_id"].unique(), test_size=0.2, random_state=42
    )
    train = data[data["listing_id"].isin(train_ids)]
    test = data[data["listing_id"].isin(test_ids)]
    X_train = train.drop(columns=["price", "listing_id", "snapshot_date"])
    X_test = test[X_train.columns]

    pipeline = build_pipeline(X_train.columns)
    pipeline.fit(X_train, train["price"])
    mae = mean_absolute_error(test["price"], pipeline.predict(X_test))
    print(f"Test MAE: {mae:.2f}")

    model_path = Path("/models/model.pkl")
    save_pipeline(pipeline, model_path)
    print(f"Saved: {model_path}")


if __name__ == "__main__":
    main()
