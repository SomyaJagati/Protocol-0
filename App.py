import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from protocol_0.Routing import DynamicRouter, RoutingConfig, load_road_graph

ROOT = Path(__file__).resolve().parent


GRAPH_PATH = ROOT / "data" / "road_network.graphml"
CHECKPOINT_PATH = ROOT / "models" / "best_model.pth"
DATASET_PATH = ROOT / "data" / "car_road_pairs.csv"


st.set_page_config(
    page_title="Vehicle Route Selection System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }
    div[data-testid="stMetric"] {
        background-color: #1c2333;
        padding: 16px;
        border-radius: 10px;
    }
    .block-container {
        padding-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)


@st.cache_resource
def load_router(alpha, beta, lookahead):
    config = RoutingConfig(
        alpha=alpha,
        beta=beta,
        lookahead_hops=lookahead,
    )

    return DynamicRouter.from_project_paths(
        graph_path=GRAPH_PATH,
        checkpoint_path=CHECKPOINT_PATH,
        pairs_csv_path=DATASET_PATH,
        config=config,
    )


@st.cache_resource
def load_graph():
    return load_road_graph(GRAPH_PATH)


def create_network_plot(graph, path):
    has_coords = all(
        "x" in data and "y" in data for _, data in graph.nodes(data=True)
    )
    if has_coords:
        positions = {
            n: (float(data["x"]), float(data["y"]))
            for n, data in graph.nodes(data=True)
        }
    else:
        positions = nx.spring_layout(
            graph,
            seed=42,
            k=0.15,
            iterations=50,
        )

    edge_x = []
    edge_y = []

    for u, v in graph.edges():
        x0, y0 = positions[u]
        x1, y1 = positions[v]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    route_x = []
    route_y = []

    for u, v in zip(path[:-1], path[1:]):
        x0, y0 = positions[u]
        x1, y1 = positions[v]

        route_x.extend([x0, x1, None])
        route_y.extend([y0, y1, None])

    node_x = [positions[n][0] for n in graph.nodes()]
    node_y = [positions[n][1] for n in graph.nodes()]

    path_set = set(path)
    start_node = path[0] if path else None
    end_node = path[-1] if path else None
    node_colors = []

    for node in graph.nodes():
        if node == start_node:
            node_colors.append("green")
        elif node == end_node:
            node_colors.append("red")
        elif node in path_set:
            node_colors.append("orange")
        else:
            node_colors.append("#64748b")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=0.6, color="#475569"),
            hoverinfo="none",
            name="Road Network",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=route_x,
            y=route_y,
            mode="lines",
            line=dict(width=3, color="#facc15"),
            hoverinfo="none",
            name="Selected Route",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker=dict(
                size=6,
                color=node_colors,
                line=dict(width=0.5, color="white"),
            ),
            text=[str(n) for n in graph.nodes()],
            hovertemplate="Node: %{text}<extra></extra>",
            name="Nodes",
        )
    )

    fig.update_layout(
        title="Road Network and Selected Route",
        template="plotly_dark",
        height=650,
        showlegend=True,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
    )

    return fig


st.title("Vehicle Route Selection System")

st.markdown(
    """
    **Two-Tower Neural Network | Vehicle-Road Suitability | Dynamic Routing**

    A vehicle-context-aware route selection prototype combining
    deep learning and graph-based optimization.
    """
)

st.divider()


df = load_dataset()
graph = load_graph()


st.sidebar.header("Vehicle Configuration")

brand = st.sidebar.selectbox(
    "Brand",
    sorted(df["Brand"].dropna().unique()),
)

brand_models = sorted(
    df.loc[df["Brand"] == brand, "Model"].dropna().unique()
)

model_name = st.sidebar.selectbox(
    "Model",
    brand_models,
)

fuel_type = st.sidebar.selectbox(
    "Fuel Type",
    sorted(df["Fuel_Type"].dropna().unique()),
)

transmission = st.sidebar.selectbox(
    "Transmission",
    sorted(df["Transmission"].dropna().unique()),
)

engine_min = float(df["Engine_CC"].min())
engine_max = float(df["Engine_CC"].max())

engine_cc = st.sidebar.number_input(
    "Engine CC",
    min_value=engine_min,
    max_value=engine_max,
    value=float(
        df.loc[
            (df["Brand"] == brand) &
            (df["Model"] == model_name),
            "Engine_CC",
        ].median()
    ),
)

seat_min = int(df["Seating_Capacity"].min())
seat_max = int(df["Seating_Capacity"].max())

seating_capacity = st.sidebar.number_input(
    "Seating Capacity",
    min_value=seat_min,
    max_value=seat_max,
    step=1,
    value=int(
        df.loc[
            (df["Brand"] == brand) &
            (df["Model"] == model_name),
            "Seating_Capacity",
        ].median()
    ),
)


st.sidebar.divider()
st.sidebar.header("Routing Configuration")

alpha = st.sidebar.slider(
    "Distance Weight (α)",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
    step=0.05,
)

beta = st.sidebar.slider(
    "Suitability Weight (β)",
    min_value=0.0,
    max_value=1.0,
    value=0.4,
    step=0.05,
)

lookahead = st.sidebar.slider(
    "Lookahead Hops",
    min_value=1,
    max_value=10,
    value=4,
)

if alpha + beta == 0:
    st.sidebar.error("At least one weight must be positive.")
    st.stop()


st.sidebar.divider()
st.sidebar.header("Route Configuration")

nodes = sorted(
    graph.nodes(),
    key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)),
)

source = st.sidebar.selectbox(
    "Source Node",
    nodes,
    index=nodes.index("0") if "0" in nodes else 0,
)

destination = st.sidebar.selectbox(
    "Destination Node",
    nodes,
    index=nodes.index("624") if "624" in nodes else len(nodes) - 1,
)


st.sidebar.divider()

run_routing = st.sidebar.button(
    "Generate Optimal Route",
    type="primary",
    width="stretch",
)


vehicle = {
    "Brand": brand,
    "Model": model_name,
    "Fuel_Type": fuel_type,
    "Transmission": transmission,
    "Engine_CC": engine_cc,
    "Seating_Capacity": seating_capacity,
}


st.subheader("Vehicle Details")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Brand", brand)
col2.metric("Model", model_name)
col3.metric("Fuel Type", fuel_type)
col4.metric("Engine Capacity", f"{engine_cc:.0f} CC")


if run_routing:

    if source == destination:
        st.warning("Source and destination cannot be the same.")
        st.stop()

    if not nx.has_path(graph, source, destination):
        st.error("No path exists between the selected nodes.")
        st.stop()

    try:
        with st.spinner("Loading model and calculating route..."):

            router = load_router(
                alpha,
                beta,
                lookahead,
            )

            result = router.route(
                source,
                destination,
                vehicle,
            )

        st.session_state["route_result"] = result
        st.session_state["route_vehicle"] = vehicle
        st.session_state["route_config"] = {
            "alpha": alpha,
            "beta": beta,
            "lookahead": lookahead,
        }

    except Exception as e:
        st.error(f"Routing failed: {e}")
        st.stop()


if "route_result" in st.session_state:

    result = st.session_state["route_result"]

    st.divider()
    st.subheader("Routing Results")

    if result.reached_destination:
        st.success("Destination reached successfully!")
    else:
        st.warning("The algorithm could not reach the destination.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Distance",
        f"{result.total_distance_km:.3f} km",
    )

    c2.metric(
        "Total Cost",
        f"{result.total_cost:.4f}",
    )

    c3.metric(
        "Mean Similarity",
        f"{result.mean_similarity:.4f}",
    )

    c4.metric(
        "Route Steps",
        len(result.steps),
    )

    st.divider()
    st.subheader("Road Hazard Analysis")

    h1, h2, h3 = st.columns(3)

    h1.metric("Potholes", result.total_pitholes)
    h2.metric("Speed Breakers", result.total_speedbreakers)
    h3.metric("Unpaved Detections", result.total_unpaved)

    st.divider()
    st.subheader("Selected Route")

    st.code(
        " → ".join(map(str, result.path)),
        language="text",
    )

    st.plotly_chart(
        create_network_plot(graph, result.path),
        width="stretch",
    )

    st.divider()
    st.subheader("Step-by-Step Route Analysis")

    step_data = [
        {
            "Step": s.step + 1,
            "From": s.from_node,
            "To": s.to_node,
            "Distance (km)": round(s.distance_km, 3),
            "Similarity": round(s.similarity, 4),
            "Cost": round(s.edge_cost, 4),
            "Potholes": s.pithole_count,
            "Speed Breakers": s.speedbreakers_count,
            "Unpaved": s.unpaved_count,
            "Local Nodes": s.local_nodes,
            "Local Edges": s.local_edges,
            "Dijkstra Time (ms)": round(s.dijkstra_time_ms, 4),
        }
        for s in result.steps
    ]

    step_df = pd.DataFrame(step_data)

    st.dataframe(
        step_df,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download Route Details CSV",
        data=step_df.to_csv(index=False),
        file_name="route_details.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Routing Configuration")

    config = st.session_state["route_config"]

    a, b, c = st.columns(3)

    a.metric("Distance Weight", config["alpha"])
    b.metric("Suitability Weight", config["beta"])
    c.metric("Lookahead Hops", config["lookahead"])

else:

    st.info(
        "Configure your vehicle and route parameters from the sidebar, "
        "then click Generate Optimal Route."
    )

    st.subheader("System Architecture")

    st.markdown(
        """
        ```text
        Vehicle Features
              |
              v
        Vehicle Preprocessor
              |
              v
        Vehicle Tower
              |
              v
        Vehicle Embedding
              |
              |
              v
        Cosine Similarity <---- Road Embeddings
              |                       ^
              v                       |
        Combined Edge Cost       Road Tower
              |                       ^
              v                       |
           Dijkstra              Road Features
              |
              v
        Dynamic Route Selection
              |
              v
        Final Route
        ```
        """
    )