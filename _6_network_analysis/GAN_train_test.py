import torch.nn as nn
import _6_network_analysis.Accuracy as Acc

from typing import Type


def execute(realDataset, genDataset, clsModelClass: Type[nn.Module], trainEpoch, batchSize=64, lr=1e-3, testTimes=10):
    ganTrain, ganTest = 0, 0
    for _ in range(testTimes):
        train = Acc.execute(genDataset, realDataset, clsModelClass(), trainEpoch, batchSize, lr)
        test = Acc.execute(realDataset, genDataset, clsModelClass(), trainEpoch, batchSize, lr)
        print("{:.2f}\t{:.2f}".format(100*train, 100*test))
        ganTrain += train
        ganTest += test

    print('gan-train: {:.2f}'.format(ganTrain * 100 / testTimes))
    print('gan-test: {:.2f}'.format(ganTest * 100 / testTimes))
