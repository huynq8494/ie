import pandas as pd
import matplotlib.pyplot as plt
import urllib.request
import gzip
import networkx as nx
from influence_predictions import GNN_skip_small, gnn_eval, sparse_mx_to_torch_sparse_tensor
import torch
import scipy.sparse as sp
import tqdm
import random
from my_diffusion import estimate_lt_df, estimate_ic_df
from my_ris import generate_rr_sets, estimate_influence

def load_facebook_data():
    url = "https://snap.stanford.edu/data/facebook_combined.txt.gz"
    with urllib.request.urlopen(url) as response:
        with gzip.open(response, 'rt') as f:
            edges = pd.read_csv(f, sep=' ', names=["source", "target"])

    outdegree = edges.groupby("target").agg('count').reset_index()
    outdegree.columns = ["target","weight"]
    outdegree["weight"] = 1/outdegree["weight"]
    outdegree["weight"] = outdegree["weight"].apply(lambda x:float('%s' % float('%.6f' % x)))
    edges = edges.merge(outdegree, on="target")
    edges.to_csv("facebook_combined_weighted.txt",sep=" ",header=None,index=False)

def data_viz():
  # Replace with your actual CSV file paths
  csv_file_1 = 'data/influence_train_set.csv'
  csv_file_2 = 'data/influence_train_set_lt.csv'

  # Read both CSV files
  df1 = pd.read_csv(csv_file_1, header=None, names=['graph', 'seeds', 'influence'])
  df2 = pd.read_csv(csv_file_2, header=None, names=['graph', 'seeds', 'influence'])

  # Function to count seed nodes
  def count_seeds(seed_str):
      return len(str(seed_str).split(','))

  # Apply seed count and clean influence
  df1['seed_count'] = df1['seeds'].apply(count_seeds)
  df1['influence'] = pd.to_numeric(df1['influence'], errors='coerce')

  df2['seed_count'] = df2['seeds'].apply(count_seeds)
  df2['influence'] = pd.to_numeric(df2['influence'], errors='coerce')

  # Drop missing values
  df1.dropna(subset=['seed_count', 'influence'], inplace=True)
  df2.dropna(subset=['seed_count', 'influence'], inplace=True)

  # Plotting both datasets
  plt.figure(figsize=(8, 6))
  plt.scatter(df1['seed_count'], df1['influence'], color='blue', alpha=0.6, label='IC')
  plt.scatter(df2['seed_count'], df2['influence'], color='red', alpha=0.6, label='LT')
  plt.title('Seed Node Count vs Influence')
  plt.xlabel('Number of Seed Nodes')
  plt.ylabel('Influence')
  plt.legend()
  plt.grid(True)
  plt.tight_layout()
  plt.show()

def test_facebook():
    device = torch.device("cuda" if torch.cuda.is_available() else torch.device("cpu"))
    feat_d = 50
    dropout = 0.4
    hidden = 64
    # checkpoint = torch.load('models/model_best_lt.pth.tar', weights_only=False)
    # checkpoint = torch.load('models/model_best13.pth.tar', weights_only=False)
    # checkpoint = torch.load('models/model_best2.pth.tar', weights_only=False)
    # checkpoint = torch.load('models/model_best3.pth.tar', weights_only=False)
    # checkpoint = torch.load('models/model_best4.pth.tar', weights_only=False)
    # checkpoint = torch.load('models/model_best5.pth.tar', weights_only=False)
    # checkpoint = torch.load('models/model_best_ris_lt_14.pth.tar', weights_only=False)
    checkpoint = torch.load('models/model_g.pth.tar', weights_only=False)
    # checkpoint = torch.load('models/model_q.pth.tar', weights_only=False)
    state_keys = list(checkpoint['state_dict'].keys())
    model = GNN_skip_small(feat_d, hidden, int(hidden/2), int(hidden/4), dropout).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    # path = "facebook_combined_weighted.txt"
    # path = "data/new/Celebrity_test_BT.txt"
    # path = "data/new/Celebrity_test_LT.txt"
    # path = "data/new/Celebrity_train_LT.txt"
    path = "data/verify/Extended_train_LT.txt"
    # path = "data/verify/GR.txt"
    # path = "data/sim_graphs/g2.txt"
    G = pd.read_csv(path,header=None, sep=" ", names=["source", "target", "weight"])
    # G = pd.read_csv(path,header=None, sep="\t", skiprows=1, names=["source", "target", "weight"])
    nodes = set(G['source'].unique()).union(set(G['target'].unique()))
    # create a deterministic, contiguous mapping of original node IDs -> 0..n-1
    nodes_list = sorted(nodes)
    node_to_idx = {nid: i for i, nid in enumerate(nodes_list)}
    n = len(nodes_list)

    # map source/target to contiguous indices for constructing the sparse matrix
    src_idx = G['source'].map(node_to_idx).astype(int)
    tgt_idx = G['target'].map(node_to_idx).astype(int)

    # make the sparse transpose adjacency matrix using mapped indices
    adj = sp.coo_matrix((G['weight'].values, (tgt_idx.values, src_idx.values)), shape=(n, n))
    adj = sparse_mx_to_torch_sparse_tensor(adj).to(device)

    # build edge list with remapped node indices for RR-set generation
    edges = [(int(s), int(t), float(w)) for s, t, w in zip(src_idx.values, tgt_idx.values, G['weight'].values)]
    R_ic = generate_rr_sets(n, edges, num_sets=50000, model="IC", seed=42)
    # R_lt = generate_rr_sets(n, edges, num_sets=50000, model="LT", seed=42)

    for i in range(20):
        nb_seeds= random.randint(1,10)
        # sample original node IDs, then map to contiguous indices
        seeds_orig = random.sample(nodes_list, nb_seeds)
        seeds = [node_to_idx[s] for s in seeds_orig]
        pred = gnn_eval(model, adj, seeds, feat_d, device)
        # mc_pred = estimate_lt_df(G, seeds_orig, mc=1000, max_steps=100)
        # mc_pred = estimate_influence(n, set(seeds), R_lt)
        mc_pred = estimate_influence(n, set(seeds), R_ic)
        # mc_pred = estimate_ic_df(G, seeds_orig, mc=1000, max_steps=100)
        print(f"{i}. Facebook prediction (nb_seeds pred mc_pred diff): {nb_seeds} {pred} {mc_pred} {abs(pred - mc_pred)}")
def main():
    # data_viz()
    # load_facebook_data()
    test_facebook()

if __name__ == "__main__":
    main()