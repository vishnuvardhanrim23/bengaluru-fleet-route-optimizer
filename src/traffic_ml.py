import os
import pickle
import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join("data", "traffic_lgbm.pkl")
TIER_MAP = {"arterial": 2, "collector": 1, "residential": 0}


def _generate_training_telemetry(G: nx.MultiDiGraph, n_samples: int = 12000, seed: int = 42) -> pd.DataFrame:
    """
    Synthesizes realistic Bengaluru hyperlocal GPS segment telemetry across hours and weather regimes.
    Arterial roads (80 Ft Rd, Inner Ring Rd, Silk Board borders) suffer heavy peak-hour & rain slowdowns,
    while residential cross-streets retain steadier two-wheeler filtering speeds.
    """
    rng = np.random.default_rng(seed)
    edges = list(G.edges(keys=True, data=True))
    sampled_idx = rng.integers(0, len(edges), size=n_samples)

    rows = []
    for idx in sampled_idx:
        u, v, _, data = edges[idx]
        length_m = float(data.get("length", 100.0))
        free_speed_kph = float(data.get("speed_kph", 30.0))
        tier_str = data.get("road_tier", "residential")
        tier_code = TIER_MAP.get(tier_str, 0)
        junction_degree = G.out_degree(v)

        hour = int(rng.integers(7, 24))
        is_rain = int(rng.choice([0, 1], p=[0.75, 0.25]))

        # Peak rush hours in Bengaluru: Morning (9-11 AM) and Evening (6-9 PM)
        is_evening_peak = 1 if 18 <= hour <= 21 else 0
        is_morning_peak = 1 if 9 <= hour <= 11 else 0

        # Congestion multiplier on travel time
        multiplier = 1.0
        if is_evening_peak:
            multiplier += 0.65 if tier_code == 2 else (0.40 if tier_code == 1 else 0.18)
        elif is_morning_peak:
            multiplier += 0.45 if tier_code == 2 else (0.28 if tier_code == 1 else 0.12)

        if is_rain:
            # Rain causes waterlogging & slower EV speeds especially on arterials
            multiplier += 0.45 if tier_code == 2 else 0.30

        # Junction signal delay penalty
        signal_delay_sec = max(0.0, (junction_degree - 2) * (4.5 if is_evening_peak else 1.5))

        base_time_sec = (length_m / 1000.0) / max(8.0, free_speed_kph) * 3600.0
        noise = rng.normal(1.0, 0.06)
        observed_time_sec = max(2.0, (base_time_sec * multiplier + signal_delay_sec) * noise)

        rows.append({
            "length_m": length_m,
            "free_speed_kph": free_speed_kph,
            "tier_code": tier_code,
            "junction_degree": junction_degree,
            "hour": hour,
            "is_rain": is_rain,
            "observed_time_sec": observed_time_sec,
        })

    return pd.DataFrame(rows)


def train_or_load_traffic_model(G: nx.MultiDiGraph, force_retrain: bool = False) -> lgb.LGBMRegressor:
    """Trains or loads a LightGBM edge traversal time regressor."""
    if os.path.exists(MODEL_PATH) and not force_retrain:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

    print("[ML TRAIN] Generating Bengaluru telemetry & training LightGBM edge speed model...")
    df = _generate_training_telemetry(G)
    feature_cols = ["length_m", "free_speed_kph", "tier_code", "junction_degree", "hour", "is_rain"]
    X = df[feature_cols]
    y = df["observed_time_sec"]

    model = lgb.LGBMRegressor(
        n_estimators=180,
        learning_rate=0.07,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    model.fit(X, y)

    os.makedirs("data", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"[ML SAVED] Trained LightGBM model saved to {MODEL_PATH}")
    return model


def predict_scenario_time_matrix(
    G: nx.MultiDiGraph,
    model: lgb.LGBMRegressor,
    stop_nodes: list[int],
    hour: int = 20,
    is_rain: int = 1,
) -> np.ndarray:
    """
    Predicts traversal time (seconds) for every edge in G under the given (hour, is_rain) scenario,
    then computes the N x N shortest-travel-time matrix across the depot and all order nodes.
    """
    edge_records = []
    edge_keys = []
    for u, v, k, data in G.edges(keys=True, data=True):
        edge_keys.append((u, v, k))
        edge_records.append({
            "length_m": float(data.get("length", 100.0)),
            "free_speed_kph": float(data.get("speed_kph", 30.0)),
            "tier_code": TIER_MAP.get(data.get("road_tier", "residential"), 0),
            "junction_degree": G.out_degree(v),
            "hour": hour,
            "is_rain": is_rain,
        })

    X_edges = pd.DataFrame(edge_records)
    pred_times = np.maximum(1.5, model.predict(X_edges))

    for (u, v, k), p_time in zip(edge_keys, pred_times):
        G[u][v][k]["pred_travel_time"] = float(p_time)

    n = len(stop_nodes)
    time_matrix = np.zeros((n, n), dtype=np.float64)
    for i, orig in enumerate(stop_nodes):
        times = nx.single_source_dijkstra_path_length(G, orig, weight="pred_travel_time")
        for j, dest in enumerate(stop_nodes):
            time_matrix[i, j] = 0.0 if orig == dest else round(float(times[dest]), 1)

    return time_matrix


if __name__ == "__main__":
    from road_network import load_or_build_graph

    G = load_or_build_graph()
    orders_df = pd.read_csv(os.path.join("data", "sample_orders.csv"))
    import json
    with open(os.path.join("data", "depot_meta.json"), "r", encoding="utf-8") as f:
        depot_node = json.load(f)["depot_node"]

    stop_nodes = [depot_node] + orders_df["node_id"].tolist()
    model = train_or_load_traffic_model(G, force_retrain=True)

    clear_mat = predict_scenario_time_matrix(G, model, stop_nodes, hour=14, is_rain=0)
    rain_mat = predict_scenario_time_matrix(G, model, stop_nodes, hour=20, is_rain=1)

    print("=" * 78)
    print(f"Afternoon Clear Avg One-Way ETA : {clear_mat[0, 1:].mean() / 60:.2f} min")
    print(f"8 PM Monsoon Rush Avg One-Way ETA: {rain_mat[0, 1:].mean() / 60:.2f} min")
    print("=" * 78)