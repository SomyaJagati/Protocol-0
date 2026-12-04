import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path

from .Preprocessor import preprocess_data
from .DataSetDataloader import create_dataloader
from .TwoTowerModel import TwoTowerModel


CSV_PATH = r"D:\Projects\Protocol 0\data\car_road_pairs.csv"
CHECKPOINT_DIR = Path(r"D:\Projects\Protocol 0\models")

BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001

HIDDEN_DIM = 128
EMBEDDING_DIM = 64

RANDOM_STATE = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def evaluate(model, dataloader, criterion):

    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for vehicle, road, target in dataloader:

            vehicle = vehicle.to(DEVICE)
            road = road.to(DEVICE)
            target = target.to(DEVICE)

            predictions = model(vehicle, road)

            loss = criterion(predictions, target)

            batch_size = target.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def train():

    torch.manual_seed(RANDOM_STATE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)

    data = preprocess_data(CSV_PATH)

    train_loader = create_dataloader(
        data["Xv_train"],
        data["Xr_train"],
        data["y_train"],
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = create_dataloader(
        data["Xv_val"],
        data["Xr_val"],
        data["y_val"],
        batch_size=BATCH_SIZE
    )

    test_loader = create_dataloader(
        data["Xv_test"],
        data["Xr_test"],
        data["y_test"],
        batch_size=BATCH_SIZE
    )

    model = TwoTowerModel(
        vehicle_input_dim=data["vehicle_input_dim"],
        road_input_dim=data["road_input_dim"],
        hidden_dim=HIDDEN_DIM,
        embedding_dim=EMBEDDING_DIM
    ).to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    print(f"Device: {DEVICE}")
    print(f"Vehicle input dimension: {data['vehicle_input_dim']}")
    print(f"Road input dimension: {data['road_input_dim']}")
    print(f"Training samples: {len(data['y_train'])}")
    print(f"Validation samples: {len(data['y_val'])}")
    print(f"Testing samples: {len(data['y_test'])}")

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0
        total_samples = 0

        for vehicle, road, target in train_loader:

            vehicle = vehicle.to(DEVICE)
            road = road.to(DEVICE)
            target = target.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(vehicle, road)

            loss = criterion(predictions, target)

            loss.backward()

            optimizer.step()

            batch_size = target.size(0)

            train_loss += loss.item() * batch_size
            total_samples += batch_size

        train_loss /= total_samples

        val_loss = evaluate(
            model,
            val_loader,
            criterion
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "vehicle_input_dim": data["vehicle_input_dim"],
                    "road_input_dim": data["road_input_dim"],
                    "hidden_dim": HIDDEN_DIM,
                    "embedding_dim": EMBEDDING_DIM
                },
                CHECKPOINT_DIR / "best_model.pth"
            )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )

    checkpoint = torch.load(
        CHECKPOINT_DIR / "best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss = evaluate(
        model,
        test_loader,
        criterion
    )

    print("\nTraining completed.")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Best model saved at: {CHECKPOINT_DIR / 'best_model.pth'}")


if __name__ == "__main__":
    train()