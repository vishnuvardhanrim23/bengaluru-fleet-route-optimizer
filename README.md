[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bengaluru-fleet-route-optimizer-dqqwmuwxwywjfcjaallvtv.streamlit.app/)

# Bengaluru Hyperlocal Fleet & Dark-Store Route Optimizer

A geospatial **Operations Research** and **Machine Learning** dispatch control room modeled for a quick-commerce dark store in **Koramangala 4th Block, Bengaluru**, serving demand clusters across **Koramangala, HSR Layout, Ejipura, and SG Palya**.

Combines **real OpenStreetMap road networks (OSMnx 2.x)**, **gradient-boosted traffic speed prediction (LightGBM)**, **Capacitated Vehicle Routing with Time Windows (Google OR-Tools CVRPTW)**, and an interactive **Streamlit + PyDeck street-level replay map**.

---

## Problem Statement

In 15-to-20-minute hyperlocal quick commerce, last-mile fleet dispatch fails when systems rely on either:
1. **Unbatched Greedy Dispatch (1 Order = 1 Rider):** Riders shuttle back and forth empty along the same arterial roads, causing severe deadhead kilometers and cascading SLA breaches during evening rushes.
2. **Static Straight-Line Routing:** Euclidean distance and constant speed assumptions ignore Bengaluru one-way streets, junction bottlenecks, and monsoon rain slowdowns.

This engine pairs **predictive road-segment travel times** with **multi-order CVRPTW batch optimization** under heterogeneous vehicle payload, battery range, and strict customer SLA constraints.

---

## Operations Research & ML Formulation

### 1. Strongly Connected Real-Road Graph (src/road_network.py)
* Downloads the drivable street network within a **3.5 km radius** of Koramangala 4th Block (12.9352, 77.6245) using OSMnx 2.x.
* Extracts the **largest strongly connected component** (ox.truncate.largest_component(G, strongly=True)) so one-way streets and medians are respected while guaranteeing 100% round-trip reachability.
* Classifies OSM highway tags into arterial, collector, and residential tiers for downstream traffic modeling.

### 2. Traffic-Aware Edge Traversal Time Model (src/traffic_ml.py)
* Trains a **LightGBM** regressor (LGBMRegressor) on edge length, free-flow speed, road hierarchy tier, junction out-degree, hour-of-day, and monsoon rain flags to predict dynamic segment traversal times.
* Recomputes scenario-specific N x N Dijkstra shortest-time matrices across all customer and depot nodes.

### 3. Capacitated Vehicle Routing with Time Windows (src/ortools_solver.py)
* Solves multi-stop rider batching via **Google OR-Tools** (PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH) subject to:
  * **Heterogeneous Fleet Payload Capacity:** Enforces per-vehicle bag limits (15 kg for EV Bikes, 10 kg for E-Scooters, 14 kg for Petrol Scooters).
  * **Battery & Fuel Range Constraints:** Caps total route distance per trip within vehicle range limits (30-60 km).
  * **Order Prep Release & Soft SLA Deadlines:** Enforces earliest departure after dark-store picking and applies steep soft upper-bound penalties if arrival exceeds the 15-25 minute SLA window.
  * **Capacity-Overflow Disjunctions:** Uses AddDisjunction to isolate unserved overflow orders during extreme demand bursts without solver infeasibility.

---

## Dispatch Strategy Comparison

| Capability | Naive Greedy (src/baseline_greedy.py) | OR-Tools CVRPTW + LightGBM (src/ortools_solver.py) |
| :--- | :--- | :--- |
| **Order Batching** | Unbatched (1 order per outbound trip) | Multi-order neighborhood batching (2-4 stops per loop) |
| **Traffic Awareness** | Reactive Earliest-Free-Rider assignment | Proactive LightGBM rush-hour & monsoon ETA matrix |
| **SLA Enforcement** | Earliest-Deadline-First sorting only | Joint route-wide soft SLA upper bounds + prep release times |
| **Fleet Efficiency** | High empty return mileage along shared corridors | 20-35% reduction in total fleet kilometers & cost per order (INR) |

---

## Repository Structure

* .github/workflows/keep_alive.yml - Automated 8-hour browser keep-alive for Streamlit Cloud
* data/koramangala_drive.graphml - Cached strongly connected Bengaluru drivable road graph
* data/sample_orders.csv - Spatial Bengaluru order clusters (Koramangala / HSR / Ejipura)
* data/fleet_spec.csv - Heterogeneous EV & petrol micro-fleet specifications
* data/depot_meta.json - Koramangala 4th Block dark-store coordinates & node ID
* src/road_network.py - OSMnx 2.x graph builder, road tier classifier & GraphML cache
* src/order_generator.py - Clustered order spawner & N x N Dijkstra matrix builder
* src/traffic_ml.py - LightGBM edge traversal time predictor (Clear vs. Rain)
* src/baseline_greedy.py - Unbatched Nearest-Rider baseline dispatcher
* src/ortools_solver.py - Google OR-Tools CVRPTW batching & routing engine
* src/app.py - Interactive Streamlit + PyDeck street-level control room

---

## Local Quickstart

    git clone [https://github.com/vishnuvardhanrim23/bengaluru-fleet-route-optimizer.git](https://github.com/vishnuvardhanrim23/bengaluru-fleet-route-optimizer.git)
    cd bengaluru-fleet-route-optimizer
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src\road_network.py
    python src\order_generator.py
    python src\ortools_solver.py
    streamlit run src\app.py
