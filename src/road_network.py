import os
import networkx as nx
import osmnx as ox

# Dark Store Depot: Koramangala 4th Block, Bengaluru
DEPOT_LAT = 12.9352
DEPOT_LON = 77.6245
RADIUS_METERS = 3500
GRAPH_CACHE_PATH = os.path.join("data", "koramangala_drive.graphml")


def _classify_road_tier(highway_tag) -> str:
    """Classifies OSM highway tags into arterial vs. residential tiers for traffic ML."""
    if isinstance(highway_tag, list):
        highway_tag = highway_tag[0]
    if highway_tag in ("trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"):
        return "arterial"
    if highway_tag in ("tertiary", "tertiary_link"):
        return "collector"
    return "residential"


def load_or_build_graph(force_refresh: bool = False) -> nx.MultiDiGraph:
    """
    Loads the cached Bengaluru road graph from disk, or downloads it via OSMnx 2.x,
    extracts the largest strongly connected component, and imputes baseline speeds/travel times.
    """
    if os.path.exists(GRAPH_CACHE_PATH) and not force_refresh:
        print(f"[CACHE HIT] Loading road network from {GRAPH_CACHE_PATH}...")
        G = ox.load_graphml(GRAPH_CACHE_PATH)
        # Convert numeric string attributes restored by GraphML back to float
        for _, _, _, data in G.edges(keys=True, data=True):
            for attr in ("length", "speed_kph", "travel_time"):
                if attr in data:
                    data[attr] = float(data[attr])
        return G

    print(f"[OSM DOWNLOAD] Fetching drivable street network ({RADIUS_METERS}m around Koramangala)...")
    G = ox.graph_from_point(
        center_point=(DEPOT_LAT, DEPOT_LON),
        dist=RADIUS_METERS,
        network_type="drive",
        simplify=True,
    )

    # Keep only the largest strongly connected component so every node can reach every other node
    G = ox.truncate.largest_component(G, strongly=True)

    # Impute baseline free-flow speeds (km/h) and traversal times (seconds)
    G = ox.routing.add_edge_speeds(G)
    G = ox.routing.add_edge_travel_times(G)

    # Tag road tier (arterial / collector / residential) for Week 2 ML traffic modeling
    for _, _, _, data in G.edges(keys=True, data=True):
        data["road_tier"] = _classify_road_tier(data.get("highway", "residential"))

    os.makedirs("data", exist_ok=True)
    ox.save_graphml(G, GRAPH_CACHE_PATH)
    print(f"[SAVED] Cached strongly connected road graph to {GRAPH_CACHE_PATH}")
    return G


if __name__ == "__main__":
    graph = load_or_build_graph()
    depot_node = ox.distance.nearest_nodes(graph, X=DEPOT_LON, Y=DEPOT_LAT)
    print("=" * 75)
    print(f"Road Network Ready | Nodes: {graph.number_of_nodes():,} | Directed Edges: {graph.number_of_edges():,}")
    print(f"Dark Store Depot Snapped Node ID: {depot_node}")
    print("=" * 75)