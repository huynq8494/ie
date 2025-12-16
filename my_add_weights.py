import pandas as pd
import sys

def add_weights(file_path):
    G = pd.read_csv(file_path, header=None, sep="\t")
    if len(G.columns) == 3:
        print("[Warning] Rewirting existing weights...")
        G = G.iloc[:, :-1]
    G.columns = ["source", "target"]

    outdegree = G.groupby("target").agg('count').reset_index()
    outdegree.columns = ["target", "weight"]

    outdegree["weight"] = 1 / outdegree["weight"]
    outdegree["weight"] = outdegree["weight"].apply(lambda x: float('%s' % float('%.6f' % x)))

    G = G.merge(outdegree, on="target")
    G.to_csv(file_path, sep=" ", header=None, index=False)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python my_add_weights.py <file_path>")
        sys.exit(1)

    file_path = sys.argv[1]
    add_weights(file_path)
