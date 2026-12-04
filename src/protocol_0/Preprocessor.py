import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


VEHICLE_CATEGORICAL = [
    "Brand",
    "Model",
    "Fuel_Type",
    "Transmission"
]

VEHICLE_NUMERICAL = [
    "Engine_CC",
    "Seating_Capacity"
]

ROAD_NUMERICAL = [
    "pithole_count",
    "speedbreakers_count",
    "unpaved_count"
]

TARGET_MAPPING = {
    "Good": -1.0,
    "Better": 0.0,
    "Best": 1.0
}


def create_preprocessors():

    vehicle_preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ))
                ]),
                VEHICLE_CATEGORICAL
            ),
            (
                "numerical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                VEHICLE_NUMERICAL
            )
        ]
    )

    road_preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                ROAD_NUMERICAL
            )
        ]
    )

    return vehicle_preprocessor, road_preprocessor


def preprocess_data(
    csv_path,
    random_state=42
):

    df = pd.read_csv(csv_path)

    required_columns = (
        VEHICLE_CATEGORICAL
        + VEHICLE_NUMERICAL
        + ROAD_NUMERICAL
        + ["suitability_label"]
    )

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df = df.dropna(subset=["suitability_label"])

    df["target"] = df["suitability_label"].map(TARGET_MAPPING)

    if df["target"].isna().any():
        raise ValueError("Unknown suitability labels found.")

    vehicle_features = VEHICLE_CATEGORICAL + VEHICLE_NUMERICAL
    road_features = ROAD_NUMERICAL

    X_vehicle = df[vehicle_features]
    X_road = df[road_features]
    y = df["target"]

    Xv_train, Xv_temp, Xr_train, Xr_temp, y_train, y_temp = (
        train_test_split(
            X_vehicle,
            X_road,
            y,
            test_size=0.20,
            random_state=random_state,
            stratify=y
        )
    )

    Xv_val, Xv_test, Xr_val, Xr_test, y_val, y_test = (
        train_test_split(
            Xv_temp,
            Xr_temp,
            y_temp,
            test_size=0.50,
            random_state=random_state,
            stratify=y_temp
        )
    )

    vehicle_preprocessor, road_preprocessor = create_preprocessors()

    Xv_train = vehicle_preprocessor.fit_transform(Xv_train)
    Xv_val = vehicle_preprocessor.transform(Xv_val)
    Xv_test = vehicle_preprocessor.transform(Xv_test)

    Xr_train = road_preprocessor.fit_transform(Xr_train)
    Xr_val = road_preprocessor.transform(Xr_val)
    Xr_test = road_preprocessor.transform(Xr_test)


    return {
        "Xv_train": np.asarray(Xv_train, dtype=np.float32),
        "Xv_val": np.asarray(Xv_val, dtype=np.float32),
        "Xv_test": np.asarray(Xv_test, dtype=np.float32),

        "Xr_train": np.asarray(Xr_train, dtype=np.float32),
        "Xr_val": np.asarray(Xr_val, dtype=np.float32),
        "Xr_test": np.asarray(Xr_test, dtype=np.float32),

        "y_train": y_train.to_numpy(dtype=np.float32),
        "y_val": y_val.to_numpy(dtype=np.float32),
        "y_test": y_test.to_numpy(dtype=np.float32),

        "vehicle_input_dim": Xv_train.shape[1],
        "road_input_dim": Xr_train.shape[1]
    }


if __name__ == "__main__":

    data = preprocess_data(
        csv_path=r"D:\Projects\Protocol 0\data\car_road_pairs.csv"
    )

    print("Preprocessing completed.")

    print("Vehicle input dimension:", data["vehicle_input_dim"])
    print("Road input dimension:", data["road_input_dim"])

    print("Training samples:", len(data["y_train"]))
    print("Validation samples:", len(data["y_val"]))
    print("Testing samples:", len(data["y_test"]))