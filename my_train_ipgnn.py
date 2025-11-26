import os
import igraph as ig
from tqdm import tqdm
import numpy as np
import time
import glob
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import GCNConv
except Exception:
    GCNConv = None
import networkx as nx
import random


class IPGNN(nn.Module):
    """GCN-based IP-GNN.

    Produces node-level outputs via two GCNConv layers and then optionally
    aggregates node outputs per-graph (using `idx`) to return a scalar
    prediction per graph.
    """
    def __init__(self, in_channels, hidden_channels, out_channels=1):
        super(IPGNN, self).__init__()
        if GCNConv is None:
            raise ImportError("torch_geometric is required for IPGNN (GCNConv). Install torch-geometric.")

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index, idx=None, edge_weight=None):
        # x: [num_nodes, in_channels]
        # edge_index: [2, num_edges]
        x = self.conv1(x, edge_index, edge_weight)
        x = self.relu(x)
        x = self.conv2(x, edge_index, edge_weight)
        x = torch.sigmoid(x)  # node-level influence/probability

        # If idx provided, aggregate node-level outputs into graph-level scalar
        if idx is not None:
            # idx shape: [num_nodes]
            idx_exp = idx.unsqueeze(1).repeat(1, x.size(1))
            out = torch.zeros(torch.max(idx_exp) + 1, x.size(1)).to(x.device)
            out = out.scatter_add_(0, idx_exp, x)
            # return scalar per graph
            return out

        return x
def gnn_eval(model, A, tmp, feat_d, device):
    idx = torch.LongTensor(np.array([0] * A.shape[0])).to(device)
    feature = np.zeros([A.shape[0], feat_d])
    feature[tmp, :] = 1

    coo = A.tocoo()
    edge_index = torch.LongTensor(np.vstack((coo.row, coo.col))).to(device)
    edge_weight = torch.FloatTensor(coo.data).to(device)

    output = model(torch.FloatTensor(feature).to(device), edge_index, idx, edge_weight)
    o = output.squeeze().cpu().detach().numpy()

    return o


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """
    Convert a scipy sparse matrix to a torch sparse tensor
    """
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


random.seed(1)
torch.manual_seed(1)


def main():
    os.chdir("data")
    v = "_lt"

    #----- Params
    learn = 0.02
    early_stop = 200

    dropout = 0.5
    hidden = 64
    batch_size = 64
    epochs = 1000
    feat_d = 50
    n_steps = 3

    device = torch.device("cuda" if torch.cuda.is_available() else torch.device("cpu"))

    labels = pd.read_csv("influence_train_set_lt.csv", sep=",", names=["graph", "node", "infl"])

    gs = labels['graph'].unique()

    #----- read the graphs
    graph_dic = {}
    gs = labels['graph'].unique()
    for g in gs:
        G = pd.read_csv("sim_graphs/" + g + ".txt", header=None, sep=" ")
        nodes = set(G[0].unique()).union(set(G[1].unique()))
        graph_dic[g] = sp.coo_matrix((G[2], (G[1], G[0])), shape=(len(nodes), len(nodes))).tocsr()

    random.shuffle(gs)
    sam = round(len(gs) / 5)

    # test
    msk = [i for i in range(0, sam)]
    test_graphs = [gs[i] for i in msk]

    train_graphs = [gs[i] for i in range(len(gs)) if i not in msk]
    val_graphs = [train_graphs[i] for i in msk]
    train_graphs = [train_graphs[i] for i in range(len(train_graphs)) if i not in msk]

    traind = labels[labels['graph'].isin(train_graphs)]
    testd = labels[labels['graph'].isin(test_graphs)]
    vald = labels[labels['graph'].isin(val_graphs)]

    model = IPGNN(in_channels=feat_d, hidden_channels=hidden, out_channels=1).to(device)

    best_val_acc = 1e8
    val_among_epochs = []
    train_among_epochs = []

    os.makedirs("errors", exist_ok=True)
    error_log = open("errors/train_error_ipgnn" + str(v) + ".txt", "w")

    optimizer = optim.Adam(model.parameters(), lr=learn)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)

    # Optionally resume from checkpoint
    checkpoint_path = '../models/model_best_ipgnn' + str(v) + '.pth.tar'
    start_epoch = 0
    if os.path.exists(checkpoint_path):
        print(f"Found checkpoint {checkpoint_path}, attempting to resume...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = checkpoint.get('state_dict', None)
        if state is not None:
            try:
                model.load_state_dict(state)
                print("Model weights loaded from checkpoint.")
            except Exception as e:
                print("Warning: failed to strictly load model state_dict from checkpoint:", e)
        if 'optimizer' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
                print("Optimizer state loaded from checkpoint.")
            except Exception as e:
                print("Warning: failed to load optimizer state:", e)

        # resume epoch if saved
        if 'epoch' in checkpoint:
            start_epoch = int(checkpoint['epoch']) + 1
            print(f"Resuming from epoch {start_epoch}")
        best_val_acc = checkpoint.get('best_val_acc', best_val_acc)
    bigstart = time.time()
    print("Training IPGNN....")

    #------------------- Train
    for epoch in range(start_epoch, epochs):
        start = time.time()

        model.train()
        train_loss = []
        val_loss = []

        #------------- train for one epoch
        for i in range(0, len(traind), batch_size):

            adj_batch = list()
            feature_batch = list()
            y_batch = list()
            idx_batch = list()

            #------------ create batch
            for u in range(i, min(len(traind), i + batch_size)):
                row = traind.iloc[u]

                adj_mat = graph_dic[row["graph"]]
                features = torch.zeros(adj_mat.shape[0], feat_d)

                for st in row["node"].split(","):
                    features[int(st), :] = 1

                adj_batch.append(adj_mat)
                y_batch.append(row["infl"])
                idx_batch.extend([u - i] * adj_mat.shape[0])
                feature_batch.append(features)

            adj_coo = sp.block_diag(adj_batch).tocoo()
            edge_index = torch.LongTensor(np.vstack((adj_coo.row, adj_coo.col))).to(device)
            edge_weight = torch.FloatTensor(adj_coo.data).to(device)

            feature_batch = torch.cat(feature_batch, dim=0).to(device)
            y_batch = torch.FloatTensor(y_batch).to(device)

            idx_batch_ = torch.LongTensor(idx_batch).to(device)

            optimizer.zero_grad()
            output = model(feature_batch, edge_index, idx_batch_, edge_weight).squeeze()

            loss_train = F.mse_loss(output, y_batch)

            loss_train.backward(retain_graph=True)
            optimizer.step()

            train_loss.append(loss_train.data.item() / max(output.size()[0], 1))

        #---------- validation
        model.eval()

        for i in range(0, len(vald), batch_size):

            adj_batch = list()
            feature_batch = list()
            y_batch = list()
            idx_batch = list()

            for u in range(i, min(len(vald), i + batch_size)):
                row = vald.iloc[u]
                adj_mat = graph_dic[row["graph"]]
                features = torch.zeros(adj_mat.shape[0], feat_d)
                for st in row["node"].split(","):
                    features[int(st), :] = 1

                adj_batch.append(adj_mat)
                y_batch.append(row["infl"])
                idx_batch.extend([u - i] * adj_mat.shape[0])
                feature_batch.append(features)

            adj_coo = sp.block_diag(adj_batch).tocoo()
            edge_index = torch.LongTensor(np.vstack((adj_coo.row, adj_coo.col))).to(device)
            edge_weight = torch.FloatTensor(adj_coo.data).to(device)

            feature_batch = torch.cat(feature_batch, dim=0).to(device)
            y_batch = torch.tensor(y_batch).to(device)

            idx_batch_ = torch.LongTensor(idx_batch).to(device)
            output = model(feature_batch, edge_index, idx_batch_, edge_weight).squeeze()

            vloss = F.mse_loss(output, y_batch)

            vloss = int(np.mean(vloss.detach().cpu().numpy()))
            val_loss.append(vloss)

        # Print results
        if epoch % 5 == 0:
            print("Epoch:", '%03d' % (epoch + 1), "train_loss=", "{:.5f}".format(np.mean(train_loss)), "val_loss=", "{:.5f}".format(np.mean(val_loss)), "time=", "{:.5f}".format(time.time() - start))

        error_log.write(str(epoch) + "," + str(np.mean(train_loss)) + "," + str(np.mean(val_loss)) + "\n")

        train_among_epochs.append(np.mean(train_loss))
        val_among_epochs.append(np.mean(val_loss))

        if np.mean(val_loss) < best_val_acc:
            best_val_acc = np.mean(val_loss)
            torch.save({
                'epoch': epoch,
                'best_val_acc': best_val_acc,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, '../models/model_best_ipgnn' + str(v) + '.pth.tar')

        if (epoch > early_stop):
            if (len(set([round(val_e) for val_e in val_among_epochs[-10:]])) == 1):
                print("break")
                break

        scheduler.step(np.mean(val_loss))

    print("Training finished")
    print(time.time() - bigstart)
    print("Now testing")

    checkpoint = torch.load('../models/model_best_ipgnn' + str(v) + '.pth.tar')
    model.load_state_dict(checkpoint['state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    model.eval()

    test_error = []

    fw = open("errors/test_error_ipgnn" + str(v) + ".txt", "w")
    fw.write("graph,nodes,size,infl,real\n")

    for i in range(0, len(testd)):
        row = testd.iloc[i]
        adj_mat = graph_dic[row["graph"]]
        features = torch.zeros(adj_mat.shape[0], feat_d)
        for st in row["node"].split(","):
            features[int(st), :] = 1

        y = row["infl"]
        idx_ = torch.LongTensor(np.array([0] * adj_mat.shape[0])).to(device)
        coo = adj_mat.tocoo()
        edge_index = torch.LongTensor(np.vstack((coo.row, coo.col))).to(device)
        edge_weight = torch.FloatTensor(coo.data).to(device)
        features = torch.FloatTensor(features).to(device)

        output = model(features, edge_index, idx_, edge_weight).squeeze()

        o = output.cpu().detach().numpy()
        error = abs(o - y)

        test_error.append(error)

        fw.write(row["graph"] + "," + row["node"].replace(",", "-") + "," + str(len(row["node"].split(","))) + "," + str(o) + "," + str(y) + "\n")

    fw.close()


if __name__ == "__main__":
    main()
