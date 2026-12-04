import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class VehicleRoadDataset(Dataset):

    def __init__(self, vehicle, road, target):
        self.vehicle = torch.as_tensor(
            np.asarray(vehicle, dtype=np.float32)
        )

        self.road = torch.as_tensor(
            np.asarray(road, dtype=np.float32)
        )

        self.target = torch.as_tensor(
            np.asarray(target, dtype=np.float32)
        )

        if not (len(self.vehicle) == len(self.road) == len(self.target)):
            raise ValueError("Vehicle, road and target lengths must match.")

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        return self.vehicle[idx], self.road[idx], self.target[idx]


def create_dataloader(
    vehicle,
    road,
    target,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    pin_memory=False
):
    dataset = VehicleRoadDataset(vehicle, road, target)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )