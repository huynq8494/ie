import pandas as pd
import numpy as np
import os

def convert_ic_to_lt(input_ic, output_dir):
  # Load IC-formatted graph
  file_name = os.path.basename(input_ic)
  base_name = os.path.splitext(file_name)[0]
  os.makedirs(output_dir, exist_ok=True)

  df = pd.read_csv(input_ic, sep=" ", names=["source", "target", "weight"])

  # Normalize incoming weights for each target node
  df["norm_weight"] = df.groupby("target")["weight"].transform(lambda x: x / x.sum())

  # Get all unique nodes
  nodes = pd.unique(df[["source", "target"]].values.ravel())

  # Assign random thresholds to each node
  thresholds = pd.DataFrame({
      "node": nodes,
      "threshold": np.round(np.random.uniform(0, 1, size=len(nodes)), 4)
  })
  thresholds = thresholds.sort_values(by="node").reset_index(drop=True)

  # Save normalized edges
  df[["source", "target", "norm_weight"]].to_csv(os.path.join(output_dir, f"{base_name}_lt.txt"), sep=" ", index=False, header=False)

  # Save thresholds
  thresholds.to_csv(os.path.join(output_dir, f"{base_name}_lt_thresholds.txt"), sep=" ", index=False, header=False)

  print("LT-compatible edge list and thresholds saved.")

if __name__ == "__main__":
    input_ic = "data/sim_graphs/g13.txt"  # Path to IC-formatted graph
    output_dir = "data/sim_graphs_lt/"  # Directory to save LT-compatible files
    convert_ic_to_lt(input_ic, output_dir)