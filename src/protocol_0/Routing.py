from __future__ import annotations

import argparse
import heapq
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from .Preprocessor import (
    ROAD_NUMERICAL,
    TARGET_MAPPING,
    VEHICLE_CATEGORICAL,
    VEHICLE_NUMERICAL,
    create_preprocessors,
)
from .TwoTowerModel import TwoTowerModel


@dataclass(frozen=True)
class RoutingConfig:
    alpha: float = 0.6
    beta: float = 0.4
    lookahead_hops: int = 4
    distance_norm: Literal["max", "minmax"] = "max"
    device: str | None = None

    def __post_init__(self):
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("Cost weights must be non-negative.")

        if self.alpha + self.beta == 0:
            raise ValueError("At least one cost weight must be positive.")

        if self.lookahead_hops < 1:
            raise ValueError("lookahead_hops must be >= 1.")


@dataclass
class StepRecord:
    step: int
    from_node: Any
    to_node: Any
    distance_km: float
    similarity: float
    edge_cost: float
    pithole_count: int
    speedbreakers_count: int
    unpaved_count: int
    local_nodes: int
    local_edges: int
    dijkstra_time_ms: float


@dataclass
class RouteResult:
    source: Any
    destination: Any
    reached_destination: bool
    path: list[Any]
    steps: list[StepRecord] = field(default_factory=list)

    @property
    def total_distance_km(self):
        return sum(s.distance_km for s in self.steps)

    @property
    def total_cost(self):
        return sum(s.edge_cost for s in self.steps)

    @property
    def mean_similarity(self):
        if not self.steps:
            return 0.0
        return float(np.mean([s.similarity for s in self.steps]))

    @property
    def total_pitholes(self):
        return sum(s.pithole_count for s in self.steps)

    @property
    def total_speedbreakers(self):
        return sum(s.speedbreakers_count for s in self.steps)

    @property
    def total_unpaved(self):
        return sum(s.unpaved_count for s in self.steps)


def load_road_graph(graph_path: Path) -> nx.DiGraph:
    graph = nx.read_graphml(graph_path)

    if not graph.is_directed():
        graph = graph.to_directed()

    required = {"distance", *ROAD_NUMERICAL}

    for u, v, attrs in graph.edges(data=True):
        missing = required - set(attrs)

        if missing:
            raise ValueError(
                f"Edge ({u}, {v}) missing attributes: {missing}"
            )

    if not nx.is_strongly_connected(graph):
        raise ValueError("Road network is not strongly connected.")

    return graph


def load_two_tower_predictor(
    checkpoint_path: Path,
    pairs_csv_path: Path,
    device: torch.device,
):
    df = pd.read_csv(pairs_csv_path)
    df = df.dropna(subset=["suitability_label"])

    df["target"] = df["suitability_label"].map(TARGET_MAPPING)

    if df["target"].isna().any():
        raise ValueError("Unknown suitability labels found.")

    vehicle_cols = VEHICLE_CATEGORICAL + VEHICLE_NUMERICAL

    Xv_train, _, Xr_train, _, _, _ = train_test_split(
        df[vehicle_cols],
        df[ROAD_NUMERICAL],
        df["target"],
        test_size=0.20,
        random_state=42,
        stratify=df["target"],
    )

    vehicle_preprocessor, road_preprocessor = create_preprocessors()

    Xv_fit = vehicle_preprocessor.fit_transform(Xv_train)
    Xr_fit = road_preprocessor.fit_transform(Xr_train)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if Xv_fit.shape[1] != checkpoint["vehicle_input_dim"]:
        raise ValueError("Vehicle preprocessing dimension mismatch.")

    if Xr_fit.shape[1] != checkpoint["road_input_dim"]:
        raise ValueError("Road preprocessing dimension mismatch.")

    model = TwoTowerModel(
        vehicle_input_dim=checkpoint["vehicle_input_dim"],
        road_input_dim=checkpoint["road_input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        embedding_dim=checkpoint["embedding_dim"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vehicle_preprocessor, road_preprocessor


def normalize_edge_distances(graph, mode="max"):
    distances = {
        (u, v): float(data["distance"])
        for u, v, data in graph.edges(data=True)
    }

    values = list(distances.values())

    if not values:
        raise ValueError("Road network contains no edges.")

    d_min = min(values)
    d_max = max(values)

    if mode == "max":
        scale = d_max if d_max > 0 else 1.0

        normalized = {
            edge: distance / scale
            for edge, distance in distances.items()
        }

    else:
        span = d_max - d_min

        if span == 0:
            normalized = {edge: 0.0 for edge in distances}
        else:
            normalized = {
                edge: (distance - d_min) / span
                for edge, distance in distances.items()
            }

    return normalized


def extract_local_subgraph(
    graph: nx.DiGraph,
    source: Any,
    lookahead_hops: int,
    destination: Any,
):
    hop_dist = {source: 0}
    queue = deque([source])

    while queue:
        current = queue.popleft()

        if hop_dist[current] >= lookahead_hops:
            continue

        for neighbor in graph.successors(current):
            if neighbor not in hop_dist:
                hop_dist[neighbor] = hop_dist[current] + 1
                queue.append(neighbor)

    nodes = set(hop_dist)

    local_graph = graph.subgraph(nodes).copy()

    if destination in graph:
        for node in list(local_graph.nodes):
            if node != destination and nx.has_path(graph, node, destination):
                continue

    return local_graph, hop_dist


def dijkstra_shortest_path(graph, edge_costs, source):
    distances = {source: 0.0}
    parents = {}

    heap = [(0.0, 0, source)]
    counter = 0

    while heap:
        current_cost, _, current = heapq.heappop(heap)

        if current_cost > distances.get(current, float("inf")):
            continue

        for neighbor in graph.successors(current):
            cost = edge_costs[(current, neighbor)]

            if cost < 0:
                raise ValueError("Dijkstra received a negative edge cost.")

            new_cost = current_cost + cost

            if new_cost < distances.get(neighbor, float("inf")):
                distances[neighbor] = new_cost
                parents[neighbor] = current

                counter += 1

                heapq.heappush(
                    heap,
                    (new_cost, counter, neighbor),
                )

    return distances, parents


def reconstruct_path(parents, source, destination):
    path = [destination]
    current = destination

    while current != source:
        current = parents[current]
        path.append(current)

    return path[::-1]


class DynamicRouter:

    def __init__(
        self,
        graph,
        model,
        vehicle_preprocessor,
        road_preprocessor,
        config=None,
        device=None,
    ):
        self.graph = graph
        self.model = model
        self.vehicle_preprocessor = vehicle_preprocessor
        self.road_preprocessor = road_preprocessor
        self.config = config or RoutingConfig()

        self.device = device or torch.device(
            self.config.device
            if self.config.device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model.to(self.device)
        self.model.eval()

        self.norm_distances = normalize_edge_distances(
            graph,
            self.config.distance_norm,
        )

        self.edge_list = list(graph.edges())
        self.edge_index = {
            edge: index
            for index, edge in enumerate(self.edge_list)
        }

        road_df = pd.DataFrame([
            {
                col: graph.edges[u, v][col]
                for col in ROAD_NUMERICAL
            }
            for u, v in self.edge_list
        ])

        road_features = self.road_preprocessor.transform(road_df)

        road_tensor = torch.tensor(
            np.asarray(road_features, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            embeddings = self.model.road_tower(road_tensor)

            self.road_embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1,
            )

    @classmethod
    def from_project_paths(
        cls,
        graph_path,
        checkpoint_path,
        pairs_csv_path,
        config=None,
    ):
        config = config or RoutingConfig()

        device = torch.device(
            config.device
            if config.device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        graph = load_road_graph(graph_path)

        model, vehicle_preprocessor, road_preprocessor = (
            load_two_tower_predictor(
                checkpoint_path,
                pairs_csv_path,
                device,
            )
        )

        return cls(
            graph,
            model,
            vehicle_preprocessor,
            road_preprocessor,
            config,
            device,
        )

    def resolve_node(self, node):
        if node in self.graph:
            return node

        if str(node) in self.graph:
            return str(node)

        try:
            int_node = int(node)

            if int_node in self.graph:
                return int_node
        except (TypeError, ValueError):
            pass

        raise KeyError(f"Node {node} does not exist.")

    def encode_vehicle(self, vehicle_features):
        vehicle_df = pd.DataFrame([
            {
                col: vehicle_features[col]
                for col in VEHICLE_CATEGORICAL + VEHICLE_NUMERICAL
            }
        ])

        features = self.vehicle_preprocessor.transform(vehicle_df)

        tensor = torch.tensor(
            np.asarray(features, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            embedding = self.model.vehicle_tower(tensor)

            return F.normalize(embedding, p=2, dim=1)

    def score_edges(self, local_graph, vehicle_embedding):
        edges = list(local_graph.edges())

        indices = torch.tensor(
            [self.edge_index[edge] for edge in edges],
            dtype=torch.long,
            device=self.device,
        )

        with torch.no_grad():
            road_embeddings = self.road_embeddings.index_select(
                0,
                indices,
            )

            similarities = torch.sum(
                road_embeddings * vehicle_embedding,
                dim=1,
            ).clamp(-1.0, 1.0).cpu().tolist()

        similarity_map = {}
        cost_map = {}

        alpha = self.config.alpha
        beta = self.config.beta

        for edge, similarity in zip(edges, similarities):
            u, v = edge

            distance = self.norm_distances[edge]

            cost = (
                alpha * distance
                + beta * ((1.0 - float(similarity)) / 2.0)
            )

            similarity_map[edge] = float(similarity)
            cost_map[edge] = float(cost)

        return similarity_map, cost_map

    def route(
        self,
        source,
        destination,
        vehicle_features,
        max_steps=None,
    ):
        source = self.resolve_node(source)
        destination = self.resolve_node(destination)

        if not nx.has_path(self.graph, source, destination):
            raise ValueError("No path exists between source and destination.")

        max_steps = max_steps or self.graph.number_of_nodes() * 2

        current = source
        path = [current]
        steps = []

        visited = {current}

        for step in range(max_steps):
            if current == destination:
                break

            vehicle_embedding = self.encode_vehicle(vehicle_features)

            local_graph, hop_dist = extract_local_subgraph(
                self.graph,
                current,
                self.config.lookahead_hops,
                destination,
            )

            similarities, edge_costs = self.score_edges(
                local_graph,
                vehicle_embedding,
            )

            start_time = time.perf_counter()

            distances, parents = dijkstra_shortest_path(
                local_graph,
                edge_costs,
                current,
            )

            dijkstra_time = (
                time.perf_counter() - start_time
            ) * 1000

            next_node = None

            if destination in distances:
                local_path = reconstruct_path(
                    parents,
                    current,
                    destination,
                )

                if len(local_path) > 1:
                    next_node = local_path[1]

            else:
                candidates = [
                    node
                    for node in distances
                    if node != current
                    and node in self.graph
                    and nx.has_path(self.graph, node, destination)
                ]

                unvisited = [
                    node
                    for node in candidates
                    if node not in visited
                ]

                if unvisited:
                    candidates = unvisited

                if candidates:
                    best_node = min(
                        candidates,
                        key=lambda node: (
                            distances[node]
                            + self.config.alpha
                            * (
                                nx.shortest_path_length(
                                    self.graph,
                                    node,
                                    destination,
                                    weight="distance",
                                )
                                / max(
                                    data["distance"]
                                    for _, _, data in self.graph.edges(data=True)
                                )
                            )
                        ),
                    )

                    local_path = reconstruct_path(
                        parents,
                        current,
                        best_node,
                    )

                    if len(local_path) > 1:
                        next_node = local_path[1]

            if next_node is None:
                break

            edge = (current, next_node)
            attrs = self.graph.edges[edge]

            similarity = similarities[edge]
            edge_cost = edge_costs[edge]

            steps.append(
                StepRecord(
                    step=step,
                    from_node=current,
                    to_node=next_node,
                    distance_km=float(attrs["distance"]),
                    similarity=similarity,
                    edge_cost=edge_cost,
                    pithole_count=int(attrs["pithole_count"]),
                    speedbreakers_count=int(attrs["speedbreakers_count"]),
                    unpaved_count=int(attrs["unpaved_count"]),
                    local_nodes=local_graph.number_of_nodes(),
                    local_edges=local_graph.number_of_edges(),
                    dijkstra_time_ms=dijkstra_time,
                )
            )

            current = next_node
            path.append(current)
            visited.add(current)

        return RouteResult(
            source=source,
            destination=destination,
            reached_destination=(current == destination),
            path=path,
            steps=steps,
        )


def main():
    project_root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--graph",
        type=Path,
        default=project_root / "data" / "road_network.graphml",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=project_root / "models" / "best_model.pth",
    )

    parser.add_argument(
        "--pairs",
        type=Path,
        default=project_root / "data" / "car_road_pairs.csv",
    )

    parser.add_argument("--source", default="0")
    parser.add_argument("--destination", default="624")

    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=0.4)

    parser.add_argument("--lookahead", type=int, default=4)

    parser.add_argument("--brand", default="Kia")
    parser.add_argument("--model", default="EV6")
    parser.add_argument("--fuel-type", default="Diesel")
    parser.add_argument("--transmission", default="Manual")
    parser.add_argument("--engine-cc", type=float, default=2500)
    parser.add_argument("--seating-capacity", type=float, default=7)

    args = parser.parse_args()

    vehicle = {
        "Brand": args.brand,
        "Model": args.model,
        "Fuel_Type": args.fuel_type,
        "Transmission": args.transmission,
        "Engine_CC": args.engine_cc,
        "Seating_Capacity": args.seating_capacity,
    }

    config = RoutingConfig(
        alpha=args.alpha,
        beta=args.beta,
        lookahead_hops=args.lookahead,
    )

    router = DynamicRouter.from_project_paths(
        graph_path=args.graph,
        checkpoint_path=args.checkpoint,
        pairs_csv_path=args.pairs,
        config=config,
    )

    result = router.route(
        args.source,
        args.destination,
        vehicle,
    )

    print("\nROUTING RESULT")
    print("-" * 50)

    print("Vehicle:", vehicle["Brand"], vehicle["Model"])
    print("Reached destination:", result.reached_destination)
    print("Path:", " -> ".join(map(str, result.path)))
    print("Total distance:", round(result.total_distance_km, 3), "km")
    print("Total cost:", round(result.total_cost, 4))
    print("Mean similarity:", round(result.mean_similarity, 4))

    print("\nROAD HAZARDS")
    print("Potholes:", result.total_pitholes)
    print("Speed breakers:", result.total_speedbreakers)
    print("Unpaved detections:", result.total_unpaved)

    print("\nSTEP DETAILS")

    for s in result.steps:
        print(
            f"{s.from_node} -> {s.to_node} | "
            f"Distance: {s.distance_km:.3f} km | "
            f"Similarity: {s.similarity:.4f} | "
            f"Cost: {s.edge_cost:.4f}"
        )


if __name__ == "__main__":
    main()