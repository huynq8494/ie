from my_ris import generate_rr_sets, select_k_seeds_from_rr_sets, estimate_influence
import pandas as pd
import random
import os
import numpy as np

path = "data/sim_graphs/g2.txt"
G = pd.read_csv(path,header=None, sep=" ", names=["source", "target", "weight"])
edges = [(int(row["source"]), int(row["target"]), float(row["weight"])) for _, row in G.iterrows()]
nodes = set(G['source'].unique()).union(set(G['target'].unique()))
n = len(nodes)
R_ic = generate_rr_sets(n, edges, num_sets=50000, model="IC", seed=42)
R_lt = generate_rr_sets(n, edges, num_sets=50000, model="LT", seed=42)

vList_ic = [
  ([6],45.349),
  ([6,5],67.92),
  ([6,5,13],82.02),
  ([6,5,13,9],91.14),
  ([6,5,13,9,2],106.78),
  ([6,5,13,9,2,51],111.38),
  ([6,5,13,9,2,51,227],116.38),
  ([6,5,13,9,2,51,227,301],120.56),
  ([6,5,13,9,2,51,227,301,39],122.93),
  ([6,5,13,9,2,51,227,301,39,7],124.15)
]
vList_lt = [
  ([6],61.111),
  ([6,5],102.22),
  ([6,5,51],129.64),
  ([6,5,51,8],153.86),
  ([6,5,51,8,10],174.64),
  ([6,5,51,8,10,30],190.97),
  ([6,5,51,8,10,30,9],198.15),
  ([6,5,51,8,10,30,9,256],207.25),
  ([6,5,51,8,10,30,9,256,48],212.25),
  ([6,5,51,8,10,30,9,256,48,45],218.37)
]

errors_ic = []
for seeds, infl in vList_ic:
  est = estimate_influence(n, set(seeds), R_ic)
  error = 100 * abs(est - infl) / infl
  errors_ic.append(error)
  print(f"Seeds: {seeds}, Estimated: {est:.3f}, Actual: {infl:.3f}, Error: {error:.1f}%")
  predicted_seeds = select_k_seeds_from_rr_sets(n, R_ic, len(seeds))
  predicted_est = estimate_influence(n, set(predicted_seeds), R_ic)
  print(f"  Predicted seeds: {predicted_seeds}, Predicted est: {predicted_est:.3f}")

errors_lt = []
for seeds, infl in vList_lt:
  est = estimate_influence(n, set(seeds), R_lt)
  error = 100 * abs(est - infl) / infl
  errors_lt.append(error)
  print(f"Seeds: {seeds}, Predicted seeds: {predicted_seeds}, Estimated: {est:.3f}, Actual: {infl:.3f}, Error: {error:.1f}%")
  predicted_seeds = select_k_seeds_from_rr_sets(n, R_lt, len(seeds))
  predicted_est = estimate_influence(n, set(predicted_seeds), R_lt)
  print(f"  Predicted seeds: {predicted_seeds}, Predicted est: {predicted_est:.3f}")

print(f"IC - Average error: {sum(errors_ic)/len(errors_ic):.2f}%")
print(f"IC - Max error: {max(errors_ic):.2f}%")
print(f"IC - Min error: {min(errors_ic):.2f}%")
print(f"IC - Stddev error: {pd.Series(errors_ic).std():.2f}%")

print(f"LT - Average error: {sum(errors_lt)/len(errors_lt):.2f}%")
print(f"LT - Max error: {max(errors_lt):.2f}%")
print(f"LT - Min error: {min(errors_lt):.2f}%")
print(f"LT - Stddev error: {pd.Series(errors_lt).std():.2f}%")