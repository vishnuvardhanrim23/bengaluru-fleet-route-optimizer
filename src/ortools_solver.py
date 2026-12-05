import json
import os
import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from baseline_greedy import run_greedy_dispatch
from road_network import load_or_build_graph
from traffic_ml import predict_scenario_time_matrix, train_or_load_traffic_model


def solve_cvrptw_ortools(
    orders_df: pd.DataFrame,
    fleet_df: pd.DataFrame,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
    service_time_sec: int = 90,
    solve_seconds: int = 2,
) -> dict:
    """
    Solves the Capacitated Vehicle Routing Problem with Time Windows (CVRPTW) using Google OR-Tools:
    - Batches compatible orders onto multi-stop rider routes respecting vehicle payload (kg) & range (km).
    - Minimizes total travel time + heavy soft penalties for any SLA deadline breach.
    """
    num_locations = len(time_matrix)  # 0 = Depot, 1..N = Orders
    num_vehicles = len(fleet_df)
    depot_idx = 0

    manager = pywrapcp.RoutingIndexManager(num_locations, num_vehicles, depot_idx)
    routing = pywrapcp.RoutingModel(manager)

    # 1. Travel Time + Customer Handover Service Time Callback
    def time_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        travel = int(round(time_matrix[from_node, to_node]))
        service = service_time_sec if from_node != depot_idx else 0
        return travel + service

    time_cb_idx = routing.RegisterTransitCallback(time_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(time_cb_idx)

    # 2. Time Window Dimension (Enforces order prep release time & soft-constrained SLA deadlines)
    horizon_sec = 7200  # 2-hour max horizon
    routing.AddDimension(
        time_cb_idx,
        horizon_sec,  # Allow waiting at depot until order prep finishes
        horizon_sec,  # Max cumulative route time
        False,        # Do not force start cumul to zero (allows prep wait)
        "Time",
    )
    time_dimension = routing.GetDimensionOrDie("Time")

    for idx, row in orders_df.iterrows():
        node = idx + 1
        routing_idx = manager.NodeToIndex(node)
        earliest_sec = int(row["prep_time_min"] * 60)
        sla_due_sec = int(row["sla_minutes"] * 60)

        # Hard lower bound (cannot deliver before kitchen/picker finishes packing)
        time_dimension.CumulVar(routing_idx).SetMin(earliest_sec)
        # Soft upper bound: strongly penalize every second past SLA deadline (50 cost units/sec)
        time_dimension.SetCumulVarSoftUpperBound(routing_idx, sla_due_sec, 50)

    # 3. Vehicle Payload Capacity Dimension (grams as integers for OR-Tools)
    demands_grams = [0] + [int(round(w * 1000)) for w in orders_df["weight_kg"].tolist()]
    vehicle_caps_grams = [int(round(c * 1000)) for c in fleet_df["capacity_kg"].tolist()]

    def demand_callback(from_index: int) -> int:
        return demands_grams[manager.IndexToNode(from_index)]

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,                   # Zero slack
        vehicle_caps_grams,  # Heterogeneous EV Bike (15kg) vs E-Scooter (10kg) limits
        True,                # Start cumul at zero
        "Capacity",
    )

    # 4. Vehicle Battery / Fuel Range Dimension (meters)
    def dist_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(round(dist_matrix[from_node, to_node]))

    dist_cb_idx = routing.RegisterTransitCallback(dist_callback)
    vehicle_ranges_m = [int(round(r * 1000)) for r in fleet_df["max_range_km"].tolist()]
    routing.AddDimensionWithVehicleCapacity(
        dist_cb_idx,
        0,
        vehicle_ranges_m,
        True,
        "Distance",
    )

    # 5. Search Parameters: Savings First-Solution Heuristic + Guided Local Search Metaheuristic
    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.FromSeconds(solve_seconds)

    solution = routing.SolveWithParameters(search_params)
    if not solution:
        raise RuntimeError("OR-Tools could not find a feasible solution.")

    # Extract KPIs & Routes
    sla_breaches = 0
    total_delivery_time_min = 0.0
    max_lateness_min = 0.0
    total_dist_m = 0.0
    total_cost_inr = 0.0
    routes = {}
    route_details = []

    for v_idx in range(num_vehicles):
        rider = fleet_df.iloc[v_idx]
        rider_id = rider["rider_id"]
        index = routing.Start(v_idx)
        seq = []
        v_dist_m = 0.0
        v_load_kg = 0.0

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            seq.append(node)
            if node != depot_idx:
                order_row = orders_df.iloc[node - 1]
                arrival_sec = solution.Value(time_dimension.CumulVar(index))
                sla_sec = float(order_row["sla_minutes"]) * 60.0
                if arrival_sec > sla_sec:
                    sla_breaches += 1
                    max_lateness_min = max(max_lateness_min, (arrival_sec - sla_sec) / 60.0)
                total_delivery_time_min += arrival_sec / 60.0
                v_load_kg += float(order_row["weight_kg"])

            next_index = solution.Value(routing.NextVar(index))
            next_node = manager.IndexToNode(next_index)
            v_dist_m += dist_matrix[node, next_node]
            index = next_index

        seq.append(depot_idx)
        routes[rider_id] = seq
        total_dist_m += v_dist_m
        total_cost_inr += (v_dist_m / 1000.0) * float(rider["cost_per_km_inr"])

        stops_served = [f"ORD-{1000 + n}" for n in seq if n != depot_idx]
        if stops_served:
            route_details.append({
                "rider_id": rider_id,
                "vehicle": rider["vehicle_type"],
                "batch_size": len(stops_served),
                "load_kg": round(v_load_kg, 2),
                "distance_km": round(v_dist_m / 1000.0, 2),
                "sequence": " -> ".join(["STORE"] + stops_served + ["STORE"]),
            })

    num_orders = len(orders_df)
    return {
        "method": "OR-Tools CVRPTW + LightGBM",
        "orders_served": num_orders,
        "sla_breaches": sla_breaches,
        "sla_compliance_pct": round(((num_orders - sla_breaches) / num_orders) * 100, 1),
        "avg_delivery_min": round(total_delivery_time_min / num_orders, 2),
        "max_lateness_min": round(max_lateness_min, 2),
        "total_fleet_km": round(total_dist_m / 1000.0, 2),
        "total_cost_inr": round(total_cost_inr, 2),
        "cost_per_order_inr": round(total_cost_inr / num_orders, 2),
        "routes": routes,
        "route_details": route_details,
    }


if __name__ == "__main__":
    G = load_or_build_graph()
    orders_df = pd.read_csv(os.path.join("data", "sample_orders.csv"))
    fleet_df = pd.read_csv(os.path.join("data", "fleet_spec.csv"))
    dist_mat = np.load(os.path.join("data", "baseline_dist_matrix.npy"))
    with open(os.path.join("data", "depot_meta.json"), "r", encoding="utf-8") as f:
        depot_node = json.load(f)["depot_node"]

    stop_nodes = [depot_node] + orders_df["node_id"].tolist()
    ml_model = train_or_load_traffic_model(G)

    # Stress-test under Friday 8 PM Monsoon Rain Rush Hour!
    rain_time_mat = predict_scenario_time_matrix(G, ml_model, stop_nodes, hour=20, is_rain=1)

    greedy_res = run_greedy_dispatch(orders_df, fleet_df, dist_mat, rain_time_mat)
    ortools_res = solve_cvrptw_ortools(orders_df, fleet_df, dist_mat, rain_time_mat, solve_seconds=2)

    print("\n" + "=" * 88)
    print("BENCHMARK: 8:00 PM MONSOON RUSH HOUR (25 ORDERS, 6 RIDERS — KORAMANGALA / HSR)")
    print("=" * 88)
    comp_df = pd.DataFrame([
        {k: v for k, v in greedy_res.items() if k not in ("routes", "route_details")},
        {k: v for k, v in ortools_res.items() if k not in ("routes", "route_details")},
    ])
    print(comp_df.to_string(index=False))

    km_saved_pct = ((greedy_res["total_fleet_km"] - ortools_res["total_fleet_km"]) / greedy_res["total_fleet_km"]) * 100
    print("\n" + "-" * 88)
    print(f"IMPACT: OR-Tools reduced fleet distance by {km_saved_pct:.1f}% and cut SLA breaches from {greedy_res['sla_breaches']} -> {ortools_res['sla_breaches']}!")
    print("-" * 88)
    print("\nOptimized Multi-Order Rider Batches:")
    print(pd.DataFrame(ortools_res["route_details"]).to_string(index=False))