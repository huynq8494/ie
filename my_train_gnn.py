import os
import argparse
import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


# ----------------------------
# LT Monte Carlo Simulation
# ----------------------------
def lt_influence(G: nx.DiGraph, seed: int, n_mc: int = 200) -> float:
    """Estimate expected cascade size under LT model for a single seed."""
    nodes = list(G.nodes())
    in_neighbors = {v: list(G.predecessors(v)) for v in nodes}
    in_deg = {v: max(1, G.in_degree(v)) for v in nodes}
    weights = {v: {u: 1.0 / in_deg[v] for u in in_neighbors[v]} for v in nodes}

    total = 0
    rng = np.random.RandomState(42)

    for _ in range(n_mc):
        thresholds = {v: rng.uniform(0, 1) for v in nodes}
        active = {seed}
        frontier = {seed}

        while frontier:
            new_frontier = set()
            for v in nodes:
                if v in active:
                    continue
                s = sum(weights[v][u] for u in in_neighbors[v] if u in active)
                if s >= thresholds[v]:
                    new_frontier.add(v)
            new_frontier -= active
            if not new_frontier:
                break
            active |= new_frontier
            frontier = new_frontier

        total += len(active)

    return total / n_mc


def generate_labels(G: nx.DiGraph, n_mc: int = 200) -> np.ndarray:
    """Generate influence labels for all nodes."""
    labels = np.zeros(G.number_of_nodes(), dtype=np.float32)
    for i, n in enumerate(G.nodes()):
        labels[i] = lt_influence(G, n, n_mc=n_mc)
    return labels


# ----------------------------
# Features + PyG Data
# ----------------------------
def make_features(G: nx.DiGraph) -> np.ndarray:
    nodes = list(G.nodes())
    indeg = np.array([G.in_degree(n) for n in nodes], dtype=np.float32)
    outdeg = np.array([G.out_degree(n) for n in nodes], dtype=np.float32)
    pr = nx.pagerank(G)
    pagerank = np.array([pr[n] for n in nodes], dtype=np.float32)
    return np.stack([np.log1p(indeg), np.log1p(outdeg), pagerank], axis=1)


def to_pyg_data(G: nx.DiGraph, X: np.ndarray, y: np.ndarray) -> Data:
    idx_map = {n: i for i, n in enumerate(G.nodes())}
    edge_index = torch.tensor([[idx_map[u], idx_map[v]] for u, v in G.edges()],
                              dtype=torch.long).t().contiguous()
    return Data(x=torch.tensor(X, dtype=torch.float),
                edge_index=edge_index,
                y=torch.tensor(y, dtype=torch.float))


# ----------------------------
# GNN Model
# ----------------------------
class InfluenceGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return self.fc(x).squeeze(-1)


# ----------------------------
# Training + Evaluation
# ----------------------------
def train(data, epochs=50, lr=1e-3, model_path=None):
    # If continuing training, load existing weights
    if model_path and os.path.exists(model_path):
        model = InfluenceGCN(in_dim=data.num_node_features)
        print(f"Continuing training from {model_path}")
        model.load_state_dict(torch.load(model_path))
    else:
        model = InfluenceGCN(in_dim=data.num_node_features)

    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(data)
        loss = F.mse_loss(pred, data.y)
        loss.backward()
        opt.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}, Loss={loss.item():.4f}")

    return model


def evaluate(model, data):
    model.eval()
    with torch.no_grad():
        pred = model(data).numpy()
    mse = np.mean((pred - data.y.numpy()) ** 2)
    corr = np.corrcoef(pred, data.y.numpy())[0, 1]
    print(f"Eval -> MSE={mse:.4f}, Corr={corr:.3f}")

def load_model_for_continue(model_path: str, in_dim: int) -> InfluenceGCN:
    model = InfluenceGCN(in_dim=in_dim)
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path}...")
        ckpt = torch.load(model_path, map_location="cpu")
        model.load_state_dict(ckpt)
    else:
        print("No saved model found, starting fresh.")
    return model


# ----------------------------
# Tests
# ----------------------------
def run_tests(model, data):
    pred = model(data).detach().numpy()
    # print(pred)
    assert np.all(pred >= 1.0), "Influence must be >= 1 (self-activation)."
    print("Test 1 passed: predictions are >= 1.")
    corr = np.corrcoef(pred, data.y.numpy())[0, 1]
    assert corr > 0.5, "Correlation with Monte Carlo labels too low."
    print("Test 2 passed: correlation with labels is acceptable.")


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval", "test"], default="train")
    parser.add_argument("--model_path", default="gnn_lt.pt")
    args = parser.parse_args()

    # Build synthetic graph
    G = nx.barabasi_albert_graph(300, 3, seed=42)
    G = nx.DiGraph(G)  # make directed
    X = make_features(G)
    y = generate_labels(G, n_mc=100)
    data = to_pyg_data(G, X, y)

    if args.mode == "train":
        model = train(data, epochs=500, lr=1e-3, model_path=args.model_path)
        torch.save(model.state_dict(), args.model_path)
        print(f"Model saved to {args.model_path}")
        evaluate(model, data)

    elif args.mode == "eval":
        model = InfluenceGCN(in_dim=data.num_node_features)
        model.load_state_dict(torch.load(args.model_path))
        evaluate(model, data)

    elif args.mode == "test":
        model = InfluenceGCN(in_dim=data.num_node_features)
        model.load_state_dict(torch.load(args.model_path))
        run_tests(model, data)


if __name__ == "__main__":
    main()