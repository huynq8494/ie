import networkx as nx
import pandas as pd
import sys

def check_lt_normalization(G):
    results = {}
    for node in G.nodes():
        incoming_edges = G.in_edges(node, data=True)
        total_weight = sum(edge_data.get('weight', 0.0) for _, _, edge_data in incoming_edges)
        needs_norm = total_weight > 1.001
        results[node] = (total_weight, needs_norm)
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python my_check.py <file_path>")
        sys.exit(1)
    graph_file = sys.argv[1]
    # df = pd.read_csv(graph_file, sep="\t", skiprows=1, names=["source", "target", "weight"])
    df = pd.read_csv(graph_file, sep=" ", skiprows=1, names=["source", "target", "weight"])
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(int(row["source"]), int(row["target"]), weight=row["weight"])

    results = check_lt_normalization(G)
    for node, (total, needs_norm) in results.items():
        if needs_norm:
            print(f"Node {node}: sum={total:.2f}, needs_normalization={needs_norm}")
