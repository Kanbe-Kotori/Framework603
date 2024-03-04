import numpy as np
import torch
import torch_geometric.data as torchdata


def knnCls(kValue, xSets, x):
    distances = [np.sqrt(np.sum((x_compare-x)**2)) for x_compare in xSets]   # calculate the distance
    nearest = np.argsort(distances)  # sort the number by distance
    node_index = [i for i in nearest[1:kValue + 1]]  # choose the nearest k number
    top_k = [xSets[i] for i in nearest[1:kValue + 1]]  # choose the nearest k samples

    return node_index, top_k


def knnAttr(feature, kValue):
    edge_raw0 = []
    edge_raw1 = []

    for i, x in enumerate(feature):
        node_index, top_k = knnCls(kValue, feature, x)
        local_index = np.zeros(kValue) + i
        edge_raw0 = np.hstack((edge_raw0, local_index))  # center nodes
        edge_raw1 = np.hstack((edge_raw1, node_index))   # neighbor nodes

    edge_index = [edge_raw0, edge_raw1]
    return edge_index


def genGraph(data, kValue):
    feature, label = [], []
    for singleData, singleLabel in data:
        for i in range(singleData.shape[0]):
            feature.append(singleData[i])
            label.append(singleLabel)
    node_edge = knnAttr(feature, kValue)  # return the edge of graph
    # node_edge = []
    feature = torch.tensor(np.array(feature), dtype=torch.float)
    label = torch.tensor(label, dtype=torch.long).squeeze(0)
    node_edge = torch.tensor(np.array(node_edge), dtype=torch.long)
    graph = torchdata.Data(x=feature, y=label, edge_index=node_edge)
    return graph
