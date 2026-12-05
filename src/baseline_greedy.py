import numpy as np
import pandas as pd


def run_greedy_dispatch(
    orders_df: pd.DataFrame,
    fleet_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
    service_time_sec: int = 90,
) -> dict:
    """
    Simulates naive unbatched quick-commerce dispatch:
    - Each rider takes 1 order at a time (no multi-order batching).
    - Always assigns the next urgent order to whichever rider becomes free earliest.
    - Rider must return to the dark store before taking another order.
    """
    num_riders = len(fleet_df)
    rider_available_sec = np.zeros(num_riders, dtype=np.float64)
    rider_total_dist_m = np.zeros(num_riders, dtype=np.float64)
    rider_orders_count = np.zeros(num_riders, dtype=int)

    # Sort orders by tightest SLA deadline first (EDF heuristic)
    sorted_orders = orders_df.reset_index().sort_values("sla_minutes")

    sla_breaches = 0
    total_delivery_time_min = 0.0
    max_lateness_min = 0.0
    routes = {r["rider_id"]: [0] for _, r in fleet_df.iterrows()}

    for _, order in sorted_orders.iterrows():
        stop_idx = int(order["index"]) + 1  # Index 0 is depot
        prep_sec = float(order["prep_time_min"]) * 60.0
        sla_sec = float(order["sla_minutes"]) * 60.0

        # Pick rider who becomes free earliest at the dark store
        r_idx = int(np.argmin(rider_available_sec))
        depart_sec = max(rider_available_sec[r_idx], prep_sec)

        outbound_time = time_matrix[0, stop_idx]
        return_time = time_matrix[stop_idx, 0]
        arrival_sec = depart_sec + outbound_time + service_time_sec

        if arrival_sec > sla_sec:
            sla_breaches += 1
            max_lateness_min = max(max_lateness_min, (arrival_sec - sla_sec) / 60.0)

        total_delivery_time_min += arrival_sec / 60.0
        rider_available_sec[r_idx] = arrival_sec + return_time
        rider_total_dist_m[r_idx] += dist_matrix[0, stop_idx] + dist_matrix[stop_idx, 0]
        rider_orders_count[r_idx] += 1

        rider_id = fleet_df.iloc[r_idx]["rider_id"]
        routes[rider_id].extend([stop_idx, 0])

    total_km = float(rider_total_dist_m.sum() / 1000.0)
    total_cost_inr = float(np.sum((rider_total_dist_m / 1000.0) * fleet_df["cost_per_km_inr"].values))
    num_orders = len(orders_df)

    return {
        "method": "Naive Greedy (Unbatched)",
        "orders_served": num_orders,
        "sla_breaches": sla_breaches,
        "sla_compliance_pct": round(((num_orders - sla_breaches) / num_orders) * 100, 1),
        "avg_delivery_min": round(total_delivery_time_min / num_orders, 2),
        "max_lateness_min": round(max_lateness_min, 2),
        "total_fleet_km": round(total_km, 2),
        "total_cost_inr": round(total_cost_inr, 2),
        "cost_per_order_inr": round(total_cost_inr / num_orders, 2),
        "routes": routes,
    }