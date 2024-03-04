import numpy as np
import random
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, BatchNorm  # noqa
from torch_geometric.utils import dropout_adj


class DGAT(torch.nn.Module):
    def __init__(self, feature, out_channel):
        super(DGAT, self).__init__()

        self.GConv1 = GATv2Conv(feature, 1024)
        self.bn1 = BatchNorm(1024)

        self.GConv2 = GATv2Conv(1024, 1024)
        self.bn2 = BatchNorm(1024)

        self.fc = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(inplace=True))
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Sequential(nn.Linear(512, out_channel))

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.GConv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        edge_index = dropout_adj(edge_index)
        x = self.GConv2(x, edge_index[0])
        x = self.bn2(x)
        x = F.relu(x)

        x = self.fc(x)
        x = self.dropout(x)
        x = self.fc1(x)
        return x


def LPS(trainGraph, kValue):
    trainList, trainMask, labelMask = [], [], []
    edge_train = trainGraph.edge_index

    for i in range(trainGraph.x.shape[0]):
        feature = trainGraph.x[i]
        label = trainGraph.y[i]
        if label >= 0:
            trainList.append(i)
            trainMask.append(i)
            labelMask.append(label)
            for k in range(kValue):
                lp = edge_train[1][kValue * i + k]
                trainMask.append(lp)
                labelMask.append(label)

    trainList = torch.tensor(trainList)
    trainMask = torch.tensor(trainMask)
    labelMask = torch.tensor(labelMask)

    # calculate acc of fake labels
    labelsTrue = trainGraph.y[trainMask]
    true = torch.eq(labelMask, labelsTrue).float().sum().item() + \
           torch.eq(labelMask, labelsTrue + 100).float().sum().item()

    numTrue = true - trainList.shape[0]
    numLP = labelMask.shape[0] - trainList.shape[0]
    print('LPS acc: {:.3f}'.format(numTrue/numLP))

    return trainList, trainMask, labelMask
