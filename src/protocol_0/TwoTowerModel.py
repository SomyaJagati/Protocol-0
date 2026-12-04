import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTowerModel(nn.Module):

    def __init__(
        self,
        vehicle_input_dim,
        road_input_dim,
        hidden_dim=128,
        embedding_dim=64
    ):
        super().__init__()

        self.vehicle_tower = nn.Sequential(
            nn.Linear(vehicle_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

        self.road_tower = nn.Sequential(
            nn.Linear(road_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, vehicle, road):

        vehicle_embedding = self.vehicle_tower(vehicle)
        road_embedding = self.road_tower(road)

        vehicle_embedding = F.normalize(
            vehicle_embedding,
            p=2,
            dim=1
        )

        road_embedding = F.normalize(
            road_embedding,
            p=2,
            dim=1
        )

        similarity = F.cosine_similarity(
            vehicle_embedding,
            road_embedding,
            dim=1
        )

        return similarity