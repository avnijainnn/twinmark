# experiments/dataset.py
import pandas as pd
import numpy as np
import networkx as nx
from torch_geometric.data import Data, InMemoryDataset
import torch

def build_snapshots(log_csv="experiments/data/belief_logs.csv", agents_csv="experiments/data/agent_snapshots.csv"):
    logs = pd.read_csv(log_csv)
    snapshots = []
    timesteps = sorted(logs['time'].unique())
    for t in timesteps:
        sub = logs[logs['time'] == t]
        G = nx.DiGraph()
        nodes = pd.concat([sub['sender'], sub['receiver']]).unique()
        G.add_nodes_from(nodes)
        # node features: current belief for a focus stock or vector summary (here: average change)
        node_feat = {}
        for n in nodes:
            # compute summary feature: recent mean belief change
            sent = sub[sub['sender']==n]['b_after']
            rec = sub[sub['receiver']==n]['b_after']
            vals = pd.concat([sent,rec])
            node_feat[n] = [vals.mean() if len(vals)>0 else 0.0]
        # edges
        edge_index = [[],[]]
        edge_attr = []
        for _, row in sub.iterrows():
            s=int(row.sender); r=int(row.receiver)
            edge_index[0].append(s)
            edge_index[1].append(r)
            edge_attr.append([row.b_after-row.b_before])
        if len(edge_index[0])==0:
            continue
        x = torch.tensor([node_feat[n] for n in sorted(nodes)], dtype=torch.float)
        edge_index = torch.tensor(edge_index, dtype=torch.long)
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        # target: next timestep belief (use agent_snapshots to read true next belief)
        # (simplify: use next timestep's average b_after per node)
        # ...for brevity, set placeholder target:
        y = torch.zeros(x.shape[0],1)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        snapshots.append(data)
    return snapshots
