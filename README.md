[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bengaluru-fleet-route-optimizer-dqqwmuwxwywjfcjaallvtv.streamlit.app/)

# Bengaluru Hyperlocal Fleet & Dark-Store Route Optimizer

A geospatial Operations Research and Machine Learning dispatch engine modeled for a quick-commerce dark store in **Koramangala 4th Block, Bengaluru**, serving demand clusters across **Koramangala, HSR Layout, Ejipura, and SG Palya**.

## System Pipeline & Formulation

1. **Real-Road Graph Connectivity (`src/road_network.py`):** Extracts the largest strongly connected drivable component (`ox.truncate.largest_component(G, strongly=True)`) so one-way streets in Bengaluru are respected with 100% round-trip reachability.
2. **Dynamic Edge Traversal Time Prediction (`src/traffic_ml.py`):** Trains a `LightGBM` regressor over edge length, free-flow speed, road hierarchy (`arterial`, `collector`, `residential`), junction degree, hour-of-day, and monsoon rain flags to compute scenario-specific $N \times N$ Dijkstra shortest-time matrices.
3. **Capacitated Vehicle Routing with Time Windows (`src/ortools_solver.py`):** Solves multi-stop rider batching via `Google OR-Tools` (`PARALLEL_CHEAPEST_INSERTION` + `GUIDED_LOCAL_SEARCH`), jointly enforcing vehicle payload capacities (`15 kg` EV bikes vs. `10 kg` e-scooters), battery range limits, order prep release times, and soft-penalized customer SLA upper bounds.
4. **Interactive Control Room (`src/app.py`):** Renders turn-by-turn street paths on an interactive `PyDeck` map of Bengaluru and benchmarks `OR-Tools CVRPTW + LightGBM` head-to-head against a `Naive Greedy` unbatched dispatcher.

## Quickstart

    git clone https://github.com/vishnuvardhanrim23/bengaluru-fleet-route-optimizer.git
    cd bengaluru-fleet-route-optimizer
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src\road_network.py
    python src\order_generator.py
    python src\ortools_solver.py
    streamlit run src\app.py