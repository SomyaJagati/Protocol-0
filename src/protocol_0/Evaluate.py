import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from .Preprocessor import preprocess_data
from .DataSetDataloader import create_dataloader
from .TwoTowerModel import TwoTowerModel


CSV_PATH = Path("data/car_road_pairs.csv")
CHECKPOINT_PATH = Path("models/best_model.pth")
RESULTS_DIR = Path(r"D:\Projects\Protocol 0\docs\evaluation_results")

BATCH_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LABELS = [-1, 0, 1]
CLASS_NAMES = ["Good", "Better", "Best"]

LABEL_MAPPING = {
    -1: "Good",
    0: "Better",
    1: "Best"
}


def evaluate():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = preprocess_data(CSV_PATH)

    test_loader = create_dataloader(
        data["Xv_test"],
        data["Xr_test"],
        data["y_test"],
        batch_size=BATCH_SIZE
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = TwoTowerModel(
        vehicle_input_dim=checkpoint["vehicle_input_dim"],
        road_input_dim=checkpoint["road_input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        embedding_dim=checkpoint["embedding_dim"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = nn.MSELoss()

    predictions = []
    actuals = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for vehicle, road, target in test_loader:

            vehicle = vehicle.to(DEVICE)
            road = road.to(DEVICE)
            target = target.to(DEVICE)

            output = model(vehicle, road)

            loss = criterion(output, target)

            batch_size = target.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions.extend(output.cpu().numpy())
            actuals.extend(target.cpu().numpy())

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    predicted_classes = np.where(
        predictions < -0.5,
        -1,
        np.where(predictions < 0.5, 0, 1)
    )

    actual_classes = actuals.astype(int)

    mse = total_loss / total_samples
    rmse = np.sqrt(mse)

    accuracy = accuracy_score(
        actual_classes,
        predicted_classes
    )

    precision = precision_score(
        actual_classes,
        predicted_classes,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual_classes,
        predicted_classes,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual_classes,
        predicted_classes,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        actual_classes,
        predicted_classes,
        labels=LABELS
    )

    report = classification_report(
        actual_classes,
        predicted_classes,
        labels=LABELS,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    metrics = {
        "device": str(DEVICE),
        "test_samples": total_samples,
        "mse": float(mse),
        "rmse": float(rmse),
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1)
    }

    with open(RESULTS_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    report_path = RESULTS_DIR / "classification_report.txt"

    with open(report_path, "w") as file:
        file.write(report)

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    matrix_df.index.name = "Actual"

    matrix_df.to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    predictions_df = pd.DataFrame({
        "actual_score": actuals,
        "actual_label": [
            LABEL_MAPPING[label] for label in actual_classes
        ],
        "predicted_score": predictions,
        "predicted_label": [
            LABEL_MAPPING[label] for label in predicted_classes
        ]
    })

    predictions_df.to_csv(
        RESULTS_DIR / "predictions.csv",
        index=False
    )

    print("\n========== MODEL EVALUATION ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print("\nClassification Report")
    print(report)

    print("\nConfusion Matrix")
    print(matrix_df)

    print(f"\nResults saved in: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    evaluate()