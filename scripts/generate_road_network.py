# """Generate a directed road network graph with distances and IndianRoads hazard features.

# Designed for the Dynamic Autonomous Vehicle Route Selection pipeline:
# - Directed graph (nx.DiGraph) with spatial intersection coordinates (x, y)
# - Orthogonal city-grid streets plus diagonal arterial shortcuts to form cycles
#   and alternative paths for bounded local lookahead, Bellman-Ford reweighting,
#   negative-cycle detection, and Dijkstra routing
# - Each directed edge carries physical segment `distance` (in km) and the road
#   features from `data/road_features.csv`:
#   `pithole_count`, `speedbreakers_count`, `unpaved_count`, and `image_name`.
# """

# from __future__ import annotations

# import argparse
# import json
# import math
# from pathlib import Path

# import networkx as nx
# import numpy as np
# import pandas as pd

# ROAD_FEATURE_COLS: tuple[str, ...] = (
#     "pithole_count",
#     "speedbreakers_count",
#     "unpaved_count",
# )


# def load_road_features(road_csv: Path) -> pd.DataFrame:
#     """Load and validate road segment features from CSV."""
#     df = pd.read_csv(road_csv)
#     required = ["image_name", *ROAD_FEATURE_COLS]
#     missing = [col for col in required if col not in df.columns]
#     if missing:
#         raise ValueError(f"Missing columns in {road_csv}: {missing}")
#     return df[required].reset_index(drop=True)


# def _node_id(row: int, col: int, cols: int) -> int:
#     return row * cols + col


# def _sample_road_attributes(
#     road_df: pd.DataFrame,
#     num_edges: int,
#     rng: np.random.Generator,
#     clean_road_ratio: float,
# ) -> list[dict[str, object]]:
#     """Sample road hazard rows (plus optional zero-hazard segments) for edges."""
#     n_clean = int(round(num_edges * clean_road_ratio))
#     n_hazard = num_edges - n_clean

#     replace = n_hazard > len(road_df)
#     chosen_idx = rng.choice(len(road_df), size=n_hazard, replace=replace)
#     sampled: list[dict[str, object]] = []

#     for idx in chosen_idx:
#         row = road_df.iloc[int(idx)]
#         sampled.append(
#             {
#                 "image_name": str(row["image_name"]),
#                 "pithole_count": int(row["pithole_count"]),
#                 "speedbreakers_count": int(row["speedbreakers_count"]),
#                 "unpaved_count": int(row["unpaved_count"]),
#             }
#         )

#     for _ in range(n_clean):
#         sampled.append(
#             {
#                 "image_name": "synthetic_clean",
#                 "pithole_count": 0,
#                 "speedbreakers_count": 0,
#                 "unpaved_count": 0,
#             }
#         )

#     rng.shuffle(sampled)
#     return sampled


# def build_road_network(
#     road_df: pd.DataFrame,
#     rows: int = 25,
#     cols: int = 25,
#     block_length_km: float = 0.4,
#     diagonal_prob: float = 0.15,
#     oneway_prob: float = 0.08,
#     clean_road_ratio: float = 0.0,
#     seed: int = 42,
# ) -> nx.DiGraph:
#     """Construct a strongly connected directed road network with distances and hazards."""
#     if rows < 2 or cols < 2:
#         raise ValueError("Grid dimensions must be at least 2x2.")
#     if not 0.0 <= clean_road_ratio <= 1.0:
#         raise ValueError("clean_road_ratio must be between 0.0 and 1.0.")

#     rng = np.random.default_rng(seed)
#     graph = nx.DiGraph(
#         name="IndianRoads_RoadNetwork",
#         distance_unit="km",
#         grid_rows=rows,
#         grid_cols=cols,
#         seed=seed,
#     )

#     # Create intersection nodes with slightly jittered 2D coordinates (in km).
#     jitter_std = block_length_km * 0.12
#     for r in range(rows):
#         for c in range(cols):
#             nid = _node_id(r, c, cols)
#             x = round(float(c * block_length_km + rng.normal(0.0, jitter_std)), 4)
#             y = round(float(r * block_length_km + rng.normal(0.0, jitter_std)), 4)
#             graph.add_node(nid, row=r, col=c, x=x, y=y)

#     # Collect directed edge pairs (u, v): orthogonal grid + diagonal shortcuts.
#     directed_pairs: list[tuple[int, int]] = []

#     def add_street(u: int, v: int, allow_oneway: bool) -> None:
#         if allow_oneway and rng.random() < oneway_prob:
#             if rng.random() < 0.5:
#                 directed_pairs.append((u, v))
#             else:
#                 directed_pairs.append((v, u))
#         else:
#             directed_pairs.append((u, v))
#             directed_pairs.append((v, u))

#     for r in range(rows):
#         for c in range(cols):
#             u = _node_id(r, c, cols)
#             if c + 1 < cols:
#                 add_street(u, _node_id(r, c + 1, cols), allow_oneway=True)
#             if r + 1 < rows:
#                 add_street(u, _node_id(r + 1, c, cols), allow_oneway=True)
#             # Optional diagonal connectors to create richer cycles and alternate paths.
#             if r + 1 < rows and c + 1 < cols and rng.random() < diagonal_prob:
#                 add_street(u, _node_id(r + 1, c + 1, cols), allow_oneway=False)
#             if r + 1 < rows and c - 1 >= 0 and rng.random() < diagonal_prob:
#                 add_street(u, _node_id(r + 1, c - 1, cols), allow_oneway=False)

#     # Temporarily add edges to verify strong connectivity, repairing if one-ways broke it.
#     temp_graph = nx.DiGraph()
#     temp_graph.add_nodes_from(graph.nodes)
#     temp_graph.add_edges_from(directed_pairs)

#     if not nx.is_strongly_connected(temp_graph):
#         edge_set = set(directed_pairs)
#         for u, v in list(directed_pairs):
#             if (v, u) not in edge_set:
#                 directed_pairs.append((v, u))
#                 edge_set.add((v, u))
#                 temp_graph.add_edge(v, u)
#                 if nx.is_strongly_connected(temp_graph):
#                     break

#     road_attrs = _sample_road_attributes(
#         road_df=road_df,
#         num_edges=len(directed_pairs),
#         rng=rng,
#         clean_road_ratio=clean_road_ratio,
#     )

#     for (u, v), attrs in zip(directed_pairs, road_attrs):
#         ux, uy = graph.nodes[u]["x"], graph.nodes[u]["y"]
#         vx, vy = graph.nodes[v]["x"], graph.nodes[v]["y"]
#         euclid_km = math.hypot(vx - ux, vy - uy)
#         curvature_factor = float(rng.uniform(1.0, 1.15))
#         distance_km = round(max(0.05, euclid_km * curvature_factor), 4)

#         graph.add_edge(
#             u,
#             v,
#             distance=distance_km,
#             pithole_count=attrs["pithole_count"],
#             speedbreakers_count=attrs["speedbreakers_count"],
#             unpaved_count=attrs["unpaved_count"],
#             image_name=attrs["image_name"],
#         )

#     if not nx.is_strongly_connected(graph):
#         raise RuntimeError("Generated road network is not strongly connected.")

#     return graph


# def save_road_network(graph: nx.DiGraph, graphml_path: Path, json_path: Path) -> None:
#     """Save the road network graph in GraphML and node-link JSON formats."""
#     graphml_path.parent.mkdir(parents=True, exist_ok=True)
#     nx.write_graphml(graph, graphml_path)

#     data = nx.node_link_data(graph, edges="edges")
#     with json_path.open("w", encoding="utf-8") as fh:
#         json.dump(data, fh, indent=2)


# def parse_args() -> argparse.Namespace:
#     """Parse command-line arguments."""
#     project_root = Path(__file__).resolve().parent.parent
#     parser = argparse.ArgumentParser(
#         description="Generate a directed road network graph with distances and road_features.csv attributes."
#     )
#     parser.add_argument(
#         "--road-csv",
#         type=Path,
#         default=project_root / "data" / "road_features.csv",
#         help="Input CSV containing road image hazard features.",
#     )
#     parser.add_argument(
#         "--output-graphml",
#         type=Path,
#         default=project_root / "data" / "road_network.graphml",
#         help="Output GraphML file path.",
#     )
#     parser.add_argument(
#         "--output-json",
#         type=Path,
#         default=project_root / "data" / "road_network.json",
#         help="Output node-link JSON file path.",
#     )
#     parser.add_argument("--rows", type=int, default=25, help="Number of grid rows.")
#     parser.add_argument("--cols", type=int, default=25, help="Number of grid columns.")
#     parser.add_argument(
#         "--block-length-km",
#         type=float,
#         default=0.4,
#         help="Nominal intersection spacing in kilometers.",
#     )
#     parser.add_argument(
#         "--diagonal-prob",
#         type=float,
#         default=0.15,
#         help="Probability of adding diagonal arterial shortcuts.",
#     )
#     parser.add_argument(
#         "--oneway-prob",
#         type=float,
#         default=0.08,
#         help="Probability of a street segment being one-way.",
#     )
#     parser.add_argument(
#         "--clean-road-ratio",
#         type=float,
#         default=0.0,
#         help="Optional fraction of synthetic zero-hazard edges (0.0 uses only road_features.csv).",
#     )
#     parser.add_argument("--seed", type=int, default=42, help="Random seed.")
#     return parser.parse_args()


# def main() -> None:
#     """Build and save the road network graph and print summary statistics."""
#     args = parse_args()
#     road_df = load_road_features(args.road_csv)
#     graph = build_road_network(
#         road_df=road_df,
#         rows=args.rows,
#         cols=args.cols,
#         block_length_km=args.block_length_km,
#         diagonal_prob=args.diagonal_prob,
#         oneway_prob=args.oneway_prob,
#         clean_road_ratio=args.clean_road_ratio,
#         seed=args.seed,
#     )
#     save_road_network(graph, args.output_graphml, args.output_json)

#     distances = [d["distance"] for _, _, d in graph.edges(data=True)]
#     potholes = [d["pithole_count"] for _, _, d in graph.edges(data=True)]
#     breakers = [d["speedbreakers_count"] for _, _, d in graph.edges(data=True)]
#     unpaved = [d["unpaved_count"] for _, _, d in graph.edges(data=True)]

#     print(f"Saved GraphML: {args.output_graphml}")
#     print(f"Saved JSON:    {args.output_json}")
#     print(
#         f"Nodes: {graph.number_of_nodes()} | Directed edges: {graph.number_of_edges()} "
#         f"| Strongly connected: {nx.is_strongly_connected(graph)}"
#     )
#     print(
#         f"Distance (km): min={min(distances):.4f}, mean={np.mean(distances):.4f}, max={max(distances):.4f}"
#     )
#     print(
#         f"Total hazards across edges -> pitholes={sum(potholes)}, "
#         f"speedbreakers={sum(breakers)}, unpaved={sum(unpaved)}"
#     )


# if __name__ == "__main__":
#     main()
