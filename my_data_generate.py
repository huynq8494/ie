import pandas as pd
import random
from my_ris import generate_rr_sets, estimate_influence

if __name__ == "__main__":
    num_iters = 2000
    # graph_file = "data/new/Celebrity_train_LT.txt"
    graph_file = "data/new/WannaCry_train_LT.txt"
    # graph_file = "data/new/Extended_train_LT.txt"

    G = pd.read_csv(graph_file, header=None, sep="\t", skiprows=1, names=["source", "target", "weight"])
    edges = [(int(row["source"]), int(row["target"]), float(row["weight"])) for _, row in G.iterrows()]
    nodes = set(G['source'].unique()).union(set(G['target'].unique()))
    n = len(nodes)
    R_lt = generate_rr_sets(n, edges, num_sets=50000, model="LT", seed=42)

    labels = open("data/influence_train_set_ris_lt.csv","a")
    for i in range(num_iters):
        num_seed = random.randint(1, int(n*2/100))
        seed_set = random.sample(nodes, num_seed)
        est_inf = estimate_influence(n, set(seed_set), R_lt)
        labels.write(graph_file+',"'+",".join([str(ng) for ng in seed_set])+'",'+str(est_inf)+"\n")