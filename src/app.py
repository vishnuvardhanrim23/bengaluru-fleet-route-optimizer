import networkx as nx
import pandas as pd
import pydeck as pdk
import streamlit as st

from baseline_greedy import run_greedy_dispatch
from order_generator import compute_road_matrices, generate_orders, get_fleet_spec
from ortools_solver import solve_cvrptw_ortools
from road_network import DEPOT_LAT, DEPOT_LON, load_or_build_graph
from traffic_ml import predict_scenario_time_matrix, train_or_load_traffic_model

st.set_page_config(
    page_title="Bengaluru Hyperlocal Fleet & Route Optimizer",
    page_icon="🛵",
    layout="wide",
)

RIDER_COLORS = [
    [16, 185, 129],
    [59, 130, 246],
    [245, 158, 11],
    [236, 72, 153],
    [139, 92, 246],
    [20, 184, 166],
]


@st.cache_resource(show_spinner="Loading Koramangala/HSR road graph & LightGBM traffic model...")
def init_geospatial_engine():
    G = load_or_build_graph()
    model = train_or_load_traffic_model(G)
    return G, model


def build_street_polylines(G: nx.MultiDiGraph, routes: dict, stop_nodes: list[int], fleet_df: pd.DataFrame) -> pd.DataFrame:
    path_rows = []
    for idx, (_, rider) in enumerate(fleet_df.iterrows()):
        rider_id = rider["rider_id"]
        seq = routes.get(rider_id, [])
        if len(seq) <= 2:
            continue

        coords = []
        for a, b in zip(seq[:-1], seq[1:]):
            u = stop_nodes[a]
            v = stop_nodes[b]
            if u == v:
                continue
            node_path = nx.shortest_path(G, u, v, weight="pred_travel_time")
            seg_coords = [[float(G.nodes[n]["x"]), float(G.nodes[n]["y"])] for n in node_path]
            if coords:
                coords.extend(seg_coords[1:])
            else:
                coords.extend(seg_coords)

        if coords:
            stops_count = sum(1 for s in seq if s != 0)
            path_rows.append({
                "rider_id": rider_id,
                "vehicle_type": rider["vehicle_type"],
                "stops": stops_count,
                "path": coords,
                "color": RIDER_COLORS[idx % len(RIDER_COLORS)],
            })
    return pd.DataFrame(path_rows)


G, traffic_model = init_geospatial_engine()

st.title("🛵 Bengaluru Hyperlocal Fleet & Dark-Store Route Optimizer")
st.caption("Capacitated Vehicle Routing with Time Windows (Google OR-Tools CVRPTW) + LightGBM Traffic Speed ML | Koramangala & HSR Layout")

with st.sidebar:
    st.header("🎛️ Scenario & Dispatch Controls")
    hour = st.slider("Time of Day (24h)", min_value=7, max_value=23, value=20, format="%d:00")
    weather = st.radio("Weather Condition", ["Clear Sky", "Bengaluru Monsoon Rain"], index=1)
    is_rain = 1 if weather == "Bengaluru Monsoon Rain" else 0

    st.divider()
    num_orders = st.slider("Incoming Order Burst", min_value=15, max_value=35, value=25, step=5)
    seed = st.number_input("Demand Cluster Seed", min_value=1, max_value=999, value=42, step=1)

    st.divider()
    map_engine = st.radio(
        "Map Route Visualizer",
        ["OR-Tools CVRPTW + LightGBM", "Naive Greedy (Unbatched)"],
        index=0,
    )

depot_node, orders_df = generate_orders(G, num_orders=num_orders, seed=int(seed))
fleet_df = get_fleet_spec()
stop_nodes = [depot_node] + orders_df["node_id"].tolist()

dist_mat, _ = compute_road_matrices(G, stop_nodes)
scenario_time_mat = predict_scenario_time_matrix(G, traffic_model, stop_nodes, hour=hour, is_rain=is_rain)

greedy_res = run_greedy_dispatch(orders_df, fleet_df, dist_mat, scenario_time_mat)
ortools_res = solve_cvrptw_ortools(orders_df, fleet_df, dist_mat, scenario_time_mat, solve_seconds=2)

sla_delta = round(ortools_res["sla_compliance_pct"] - greedy_res["sla_compliance_pct"], 1)
km_saved = round(greedy_res["total_fleet_km"] - ortools_res["total_fleet_km"], 2)
km_saved_pct = round((km_saved / max(0.1, greedy_res["total_fleet_km"])) * 100, 1)
cost_saved_pct = round(((greedy_res["cost_per_order_inr"] - ortools_res["cost_per_order_inr"]) / max(0.1, greedy_res["cost_per_order_inr"])) * 100, 1)

k1, k2, k3, k4 = st.columns(4)
k1.metric("OR-Tools SLA Compliance", f"{ortools_res['sla_compliance_pct']}%", f"+{sla_delta}% vs. Greedy ({greedy_res['sla_compliance_pct']}%)")
k2.metric("Avg Delivery Time", f"{ortools_res['avg_delivery_min']} min", f"{round(ortools_res['avg_delivery_min'] - greedy_res['avg_delivery_min'], 1)} min vs. Greedy", delta_color="inverse")
k3.metric("Total Fleet Distance", f"{ortools_res['total_fleet_km']} km", f"-{km_saved_pct}% ({km_saved} km saved)", delta_color="inverse")
k4.metric("Delivery Cost / Order", f"₹{ortools_res['cost_per_order_inr']}", f"-{cost_saved_pct}% vs. ₹{greedy_res['cost_per_order_inr']}", delta_color="inverse")

st.divider()

st.subheader(f"🗺️ Live Street-Level Dispatch Map — {map_engine} ({hour}:00 | {weather})")

active_res = ortools_res if map_engine == "OR-Tools CVRPTW + LightGBM" else greedy_res
paths_df = build_street_polylines(G, active_res["routes"], stop_nodes, fleet_df)

depot_df = pd.DataFrame([{"name": "Dark Store Depot (Koramangala 4th Block)", "lon": DEPOT_LON, "lat": DEPOT_LAT}])

orders_map_df = orders_df.copy()
orders_map_df["tooltip_label"] = (
    orders_map_df["order_id"] + " | " + orders_map_df["neighborhood"] + " | "
    + orders_map_df["weight_kg"].astype(str) + " kg | SLA: " + orders_map_df["sla_minutes"].astype(str) + " min"
)

layers = [
    pdk.Layer("PathLayer", data=paths_df, get_path="path", get_color="color", width_scale=12, width_min_pixels=3, pickable=True),
    pdk.Layer("ScatterplotLayer", data=orders_map_df, get_position="[customer_lon, customer_lat]", get_fill_color=[249, 115, 22, 220], get_radius=65, pickable=True),
    pdk.Layer("ScatterplotLayer", data=depot_df, get_position="[lon, lat]", get_fill_color=[239, 68, 68, 255], get_line_color=[255, 255, 255, 255], line_width_min_pixels=2, stroked=True, get_radius=130, pickable=True),
]

view_state = pdk.ViewState(latitude=12.9310, longitude=77.6265, zoom=13.2, pitch=35)

st.pydeck_chart(
    pdk.Deck(layers=layers, initial_view_state=view_state, tooltip={"text": "{tooltip_label}{name}{rider_id} ({vehicle_type}) — {stops} stops"}),
    use_container_width=True,
    height=500,
)

st.subheader("📊 Head-to-Head Dispatch Benchmark")
bench_df = pd.DataFrame([
    {"Engine": greedy_res["method"], "SLA Compliance (%)": greedy_res["sla_compliance_pct"], "SLA Breaches": greedy_res["sla_breaches"], "Avg ETA (min)": greedy_res["avg_delivery_min"], "Fleet Distance (km)": greedy_res["total_fleet_km"], "Cost / Order (₹)": greedy_res["cost_per_order_inr"]},
    {"Engine": ortools_res["method"], "SLA Compliance (%)": ortools_res["sla_compliance_pct"], "SLA Breaches": ortools_res["sla_breaches"], "Avg ETA (min)": ortools_res["avg_delivery_min"], "Fleet Distance (km)": ortools_res["total_fleet_km"], "Cost / Order (₹)": ortools_res["cost_per_order_inr"]},
])
st.dataframe(bench_df, use_container_width=True, hide_index=True)

st.subheader("🛵 OR-Tools Optimized Multi-Order Rider Batches")
st.dataframe(pd.DataFrame(ortools_res["route_details"]), use_container_width=True, hide_index=True)