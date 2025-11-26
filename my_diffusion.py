import networkx as nx
import pandas as pd
import numpy as np
import time

def estimate_lt(G, S, mc=100, max_steps=100):
    nb_active = []
    for _ in range(mc):
        active = set(S)
        thresholds = list(np.random.uniform(0, 1, size=G.number_of_nodes()))
        for _ in range(max_steps):
            new_active = set()
            for node in G.nodes():
                if node in active:
                    continue
                influence = sum(G[neighbor][node]['weight'] for neighbor in G.predecessors(node) if neighbor in active)
                if influence >= thresholds[node]:
                    new_active.add(node)
            if not new_active:
                break
            active.update(new_active)
        nb_active.append(len(active))
    return np.mean(nb_active)

def estimate_ic(G, S, mc=100, max_steps=100):
    nb_active = []
    for _ in range(mc):
        active = set(S)
        newly_active = set(S)
        for _ in range(max_steps):
            if not newly_active:
                break
            next_newly_active = set()
            for u in newly_active:
                for v in G.successors(u):
                    if v in active:
                        continue
                    if np.random.random() <= G[u][v].get('weight', 0):
                        next_newly_active.add(v)
            if not next_newly_active:
                break
            active.update(next_newly_active)
            newly_active = next_newly_active
        nb_active.append(len(active))
    return np.mean(nb_active)


def estimate_lt_df(df, S, mc=100, max_steps=100):
    src = df['source'].astype(int)
    tgt = df['target'].astype(int)
    wt = df['weight'].astype(float)
    preds = {}
    for s, t, w in zip(src, tgt, wt):
        preds.setdefault(t, []).append((s, w))
    nodes = set(src.unique()).union(set(tgt.unique()))
    nb_active = []
    nodes_list = list(nodes)
    for _ in range(mc):
        active = set(S)
        thresholds = {n: np.random.uniform(0, 1) for n in nodes_list}
        for _ in range(max_steps):
            new_active = set()
            for node in nodes_list:
                if node in active:
                    continue
                influence = sum(w for (neighbor, w) in preds.get(node, []) if neighbor in active)
                if influence >= thresholds[node]:
                    new_active.add(node)
            if not new_active:
                break
            active.update(new_active)
        nb_active.append(len(active))
    return np.mean(nb_active)


def estimate_ic_df(df, S, mc=100, max_steps=100):
    src = df['source'].astype(int)
    tgt = df['target'].astype(int)
    wt = df['weight'].astype(float)
    succs = {}
    for s, t, w in zip(src, tgt, wt):
        succs.setdefault(s, []).append((t, w))
    nodes = set(src.unique()).union(set(tgt.unique()))
    nb_active = []
    for _ in range(mc):
        active = set(S)
        newly_active = set(S)
        for _ in range(max_steps):
            if not newly_active:
                break
            next_newly_active = set()
            for u in newly_active:
                for v, w in succs.get(u, []):
                    if v in active:
                        continue
                    if np.random.random() <= w:
                        next_newly_active.add(v)
            if not next_newly_active:
                break
            active.update(next_newly_active)
            newly_active = next_newly_active
        nb_active.append(len(active))
    return np.mean(nb_active)

def read_graph_from_file(file_path):
    df = pd.read_csv(file_path, sep=" ", names=["source", "target", "weight"])
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(int(row["source"]), int(row["target"]), weight=row["weight"])
    return G

if __name__ == "__main__":
    graph_file = "data/sim_graphs_lt/g13_lt.txt"
    threshold_file = "data/sim_graphs_lt/g13_lt_thresholds.txt"

    # G = read_graph_from_file(graph_file)
    df = pd.read_csv(graph_file, sep=" ", names=["source", "target", "weight"])
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(int(row["source"]), int(row["target"]), weight=row["weight"])

    seeds_list = []
    seeds_list.append([6]) # 35.008
    seeds_list.append([6,5])   # 57.54
    seeds_list.append([6,5,51])    # 67.85
    seeds_list.append([6,5,51,21]) # 79.88
    seeds_list.append([6,5,51,21,8])   # 85.18
    seeds_list.append([6,5,51,21,8,227])   # 92.92
    seeds_list.append([6,5,51,21,8,227,9]) # 97.08
    seeds_list.append([6,5,51,21,8,227,9,30])  # 100.04
    seeds_list.append([6,5,51,21,8,227,9,30,2])    # 102.84
    seeds_list.append([6,5,51,21,8,227,9,30,2,33]) # 109.26
    mc = 1000
    for S in seeds_list:
        start_time = time.time()
        nb_lt = estimate_lt(G, S, mc=mc)
        end_time = time.time()
        time_lt = end_time - start_time

        start_time = time.time()
        nb_lt_df = estimate_lt_df(df, S, mc=mc)
        end_time = time.time()
        time_lt_df = end_time - start_time

        start_time = time.time()
        nb_ic = estimate_ic(G, S, mc=mc)
        end_time = time.time()
        time_ic = end_time - start_time

        start_time = time.time()
        nb_ic_df = estimate_ic_df(df, S, mc=mc)
        end_time = time.time()
        time_ic_df = end_time - start_time
        print(f"{S}: \n \
              {nb_ic}({time_ic}) {nb_ic_df}({time_ic_df}) \n \
              {nb_lt}({time_lt}) {nb_lt_df}({time_lt_df})")
