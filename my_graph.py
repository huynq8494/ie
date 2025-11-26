import networkx as nx
import glob
import pandas as pd
from tqdm import tqdm
import random
import ndlib.models.epidemics as ep
import ndlib.models.ModelConfig as mc

def find_smallest_graph():
    min_nodes = 1e9
    graph = ""
    for g in tqdm(glob.glob("data/sim_graphs/*.txt")):
        G = pd.read_csv(g,header=None,sep=" ")
        G.columns = ["source","target","weight"]
        nodes = set(G["target"].unique()).union(set(G["source"].unique()))
        nb_nodes = len(nodes)
        print(f"{g}: {nb_nodes}")
        if nb_nodes<min_nodes:
            min_nodes = nb_nodes
            graph = g
    print(f"Smallest graph is {graph} with {min_nodes} nodes")
    return graph, min_nodes

def load_graph(graph_path, seed_nodes=[]):
    df = pd.read_csv(graph_path,header=None,sep=" ")
    df.columns = ["source","target","weight"]
    # nodes = set(df["target"].unique()).union(set(df["source"].unique()))
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(row["source"], row["target"], weight=row["weight"])

    ic_model = ep.IndependentCascadesModel(G)
    ic_config = mc.Configuration()
    for edge in G.edges():
        ic_config.add_edge_configuration("threshold", edge, G[edge[0]][edge[1]]['weight'])
    ic_config.add_model_initial_configuration("Infected", seed_nodes)

    nb_infl = []
    for i in range(1000):
        ic_model.set_initial_status(ic_config)
        # infected = sum(1 for v in ic_model.status.values() if v == 1)
        # print(f"Run {i+1}: Initially infected count: {infected}")

        # ic_iterations = ic_model.iteration_bunch(100)
        # for idx, it in enumerate(ic_iterations):
        #     print(f"IC Iteration {idx} - {it['status']}")
        active_nodes = set()
        while True:
            result = ic_model.iteration()
            newly_active = [n for n, s in result['status'].items() if s == 1 and n not in active_nodes]
            if not newly_active:
                break
            active_nodes.update(newly_active)
        nb_infl.append(len(active_nodes) + len(seed_nodes))
    avg_infl = sum(nb_infl)/len(nb_infl)
    print(f"Average influence spread for seeds {seed_nodes}: {avg_infl}")
    # return G, nodes

if __name__ == "__main__":
    # find_smallest_graph()
    load_graph("data/sim_graphs/g13.txt", seed_nodes=[6])
    # g13,"6",35.008
    # g13,"6,5",57.54
    # g13,"6,5,51",67.85
    # g13,"6,5,51,21",79.88
    # g13,"6,5,51,21,8",85.18
    # g13,"6,5,51,21,8,227",92.92
    # g13,"6,5,51,21,8,227,9",97.08
    # g13,"6,5,51,21,8,227,9,30",100.04
    # g13,"6,5,51,21,8,227,9,30,2",102.84
    # g13,"6,5,51,21,8,227,9,30,2,33",109.26