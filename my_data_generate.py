import pandas as pd
import random
from my_ris import generate_rr_sets, estimate_influence, select_k_seeds_from_rr_sets

if __name__ == "__main__":
    seed_limit = 20
    nb_samples = 200
    graph_file = "data/new/Celebrity_train_LT.txt"
    # graph_file = "data/new/Extended_train_LT.txt"
    # graph_file = "data/new/WannaCry_train_LT.txt"

    G = pd.read_csv(graph_file, header=None, sep="\t", skiprows=1, names=["source", "target", "weight"])
    edges = [(int(row["source"]), int(row["target"]), float(row["weight"])) for _, row in G.iterrows()]
    nodes = set(G['source'].unique()).union(set(G['target'].unique()))
    n = len(nodes)
    R_lt = generate_rr_sets(n, edges, num_sets=50000, model="LT", seed=42)

    # labels = open("data/influence_train_set_ris_lt.csv","a")
    name = graph_file.split("/")[-1].split(".")[0]  # Extract the name of the graph file
    labels = open("data/influence_train_set_ris_lt_20.csv","a")
    for num_seed in range(1, seed_limit):
        print(f"Generating seed set and influence for graph {num_seed}/{seed_limit}")
        im_seeds = select_k_seeds_from_rr_sets(n, R_lt, num_seed)
        im_influence = estimate_influence(n, set(im_seeds), R_lt)
        labels.write(name+',"'+",".join([str(ng) for ng in im_seeds])+'",'+str(im_influence)+"\n")
        # num_seed = random.randint(1, int(n*2/100))
        # num_seed = random.randint(1, 10)
        for _ in range(nb_samples):
            seed_set = random.sample(nodes, num_seed)
            est_inf = estimate_influence(n, set(seed_set), R_lt)
            labels.write(name+',"'+",".join([str(ng) for ng in seed_set])+'",'+str(est_inf)+"\n")