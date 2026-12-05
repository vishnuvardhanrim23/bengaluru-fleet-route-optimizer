import json
import os
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from road_network import DEPOT_LAT, DEPOT_LON, load_or_build_graph

# Realistic Bengaluru hyperlocal demand clusters around Koramangala / HSR / Ejipura / Bellandur border
DEMAND_CLUSTERS = [
    {"name": "Koramangala 4th & 5th Block", "lat": 12.9345, "lon": 77.6210, "weight": 0.30},
    {"name": "Koramangala 1st Block / Jakkasandra", "lat": 12.9279, "lon": 77.6322, "weight": 0.25},
    {"name": "HSR Layout Sector 1 & 2", "lat": 12.9141, "lon": 77.6385, "weight": 0.20},
    {"name": "Ejipura & Inner Ring Road", "lat": 12.9438, "lon": 77.6295, "weight": 0.15},
    {"name": "SG Palya / Tavarekere", "lat": 12.9312, "lon": 77.6085, "weight": 0.10},
]


def get_fleet_spec() -> pd.DataFrame:
    """Defines a 6-rider Bengaluru quick-commerce micro-fleet."""
    riders = [
        {"rider_id": "RDR-01", "vehicle_type": "EV_Bike", "capacity_kg": 15.0, "max_range_km": 45.0, "cost_per_km_inr": 2.2},
        {"rider_id": "RDR-02", "vehicle_type": "EV_Bike", "capacity_kg": 15.0, "max_range_km": 45.0, "cost_per_km_inr": 2.2},
        {"rider_id": "RDR-03", "vehicle_type": "EV_Bike", "capacity_kg": 15.0, "max_range_km": 45.0, "cost_per_km_inr": 2.2},
        {"rider_id": "RDR-04", "vehicle_type": "E_Scooter", "capacity_kg": 10.0, "max_range_km": 30.0, "cost_per_km_inr": 1.6},
        {"rider_id": "RDR-05", "vehicle_type": "E_Scooter", "capacity_kg": 10.0, "max_range_km": 30.0, "cost_per_km_inr": 1.6},
        {"rider_id": "RDR-06", "vehicle_type": "Petrol_Scooter", "capacity_kg": 14.0, "max_range_km": 60.0, "cost_per_km_inr": 4.5},
    ]
    return pd.DataFrame(riders)


def generate_orders(G: nx.MultiDiGraph, num_orders: int = 25, seed: int = 42) -> tuple[int, pd.DataFrame]:
    """Spawns realistic customer orders clustered around Bengaluru neighborhoods and snaps them to road nodes."""
    rng = np.random.default_rng(seed)
    depot_node = int(ox.distance.nearest_nodes(G, X=DEPOT_LON, Y=DEPOT_LAT))

    cluster_probs = [c["weight"] for c in DEMAND_CLUSTERS]
    chosen_indices = rng.choice(len(DEMAND_CLUSTERS), size=num_orders, p=cluster_probs)

    raw_lats, raw_lons, cluster_names = [], [], []
    for idx in chosen_indices:
        cluster = DEMAND_CLUSTERS[idx]
        # Gaussian jitter (~450m standard deviation) around neighborhood center
        lat = cluster["lat"] + rng.normal(0, 0.0040)
        lon = cluster["lon"] + rng.normal(0, 0.0040)
        raw_lats.append(lat)
        raw_lons.append(lon)
        cluster_names.append(cluster["name"])

    snapped_nodes = ox.distance.nearest_nodes(G, X=raw_lons, Y=raw_lats)

    orders = []
    for i in range(num_orders):
        node_id = int(snapped_nodes[i])
        node_data = G.nodes[node_id]
        weight_kg = round(float(rng.uniform(1.0, 4.5)), 2)
        prep_time_min = int(rng.integers(2, 5))
        sla_minutes = int(rng.choice([15, 20, 25], p=[0.35, 0.45, 0.20]))

        orders.append({
            "order_id": f"ORD-{1001 + i}",
            "neighborhood": cluster_names[i],
            "customer_lat": round(float(node_data["y"]), 6),
            "customer_lon": round(float(node_data["x"]), 6),
            "node_id": node_id,
            "weight_kg": weight_kg,
            "prep_time_min": prep_time_min,
            "sla_minutes": sla_minutes,
        })

    return depot_node, pd.DataFrame(orders)


def compute_road_matrices(G: nx.MultiDiGraph, stop_nodes: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes N x N real-road shortest-path distance (meters) and travel-time (seconds)
    matrices across the depot and all order nodes using Dijkstra's algorithm.
    """
    n = len(stop_nodes)
    dist_matrix = np.zeros((n, n), dtype=np.float64)
    time_matrix = np.zeros((n, n), dtype=np.float64)

    for i, orig in enumerate(stop_nodes):
        # Single-source Dijkstra computes shortest paths to all targets simultaneously
        lengths = nx.single_source_dijkstra_path_length(G, orig, weight="length")
        times = nx.single_source_dijkstra_path_length(G, orig, weight="travel_time")

        for j, dest in enumerate(stop_nodes):
            if orig == dest:
                dist_matrix[i, j] = 0.0
                time_matrix[i, j] = 0.0
            else:
                if dest not in lengths or dest not in times:
                    raise ValueError(f"Unreachable node pair: {orig} -> {dest}")
                dist_matrix[i, j] = round(float(lengths[dest]), 1)
                time_matrix[i, j] = round(float(times[dest]), 1)

    return dist_matrix, time_matrix


if __name__ == "__main__":
    G = load_or_build_graph()
    depot_node, orders_df = generate_orders(G, num_orders=25, seed=42)
    fleet_df = get_fleet_spec()

    # Stop 0 = Dark Store Depot; Stops 1..N = Customer Orders
    all_stop_nodes = [depot_node] + orders_df["node_id"].tolist()
    dist_mat, time_mat = compute_road_matrices(G, all_stop_nodes)

    # Save baseline artifacts for Week 2 ML & OR-Tools solver
    os.makedirs("data", exist_ok=True)
    orders_df.to_csv(os.path.join("data", "sample_orders.csv"), index=False)
    fleet_df.to_csv(os.path.join("data", "fleet_spec.csv"), index=False)
    np.save(os.path.join("data", "baseline_dist_matrix.npy"), dist_mat)
    np.save(os.path.join("data", "baseline_time_matrix.npy"), time_mat)
    with open(os.path.join("data", "depot_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"depot_node": depot_node, "lat": DEPOT_LAT, "lon": DEPOT_LON}, f, indent=2)

    print("=" * 80)
    print(f"WEEK 1 VERIFICATION PASSED | Depot Node: {depot_node} | Orders: {len(orders_df)} | Riders: {len(fleet_df)}")
    print(f"Matrix Shape: {dist_mat.shape} | 100% Strongly Connected Reachability Verified!")
    print(f"Avg One-Way Distance from Dark Store: {dist_mat[0, 1:].mean():.0f} m | Avg Free-Flow ETA: {time_mat[0, 1:].mean() / 60:.1f} min")
    print("=" * 80)
    print("\nSample Generated Orders:")
    print(orders_df[["order_id", "neighborhood", "weight_kg", "sla_minutes", "node_id"]].head(8).to_string(index=False))