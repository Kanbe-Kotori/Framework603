import torch
import torch.nn as nn
import _6_network_analysis.Accuracy as Acc
import _7_visualization.ConfusionMatrix as CM

from typing import Type


def execute(realDataset, genDataset, clsModelClass: Type[nn.Module], trainEpoch, batchSize=64, lr=1e-3, testTimes=10):
    faultType = len(realDataset.getLabels()) + 1
    matrixTrain, matrixTest = torch.zeros(faultType, faultType), torch.zeros(faultType, faultType)

    ganTrain, ganTest = 0, 0
    for _ in range(testTimes):
        trainAcc, trainCM = Acc.execute(genDataset, realDataset, clsModelClass(), trainEpoch, batchSize, lr, faultType)
        testAcc, testCM = Acc.execute(realDataset, genDataset, clsModelClass(), trainEpoch, batchSize, lr, faultType)
        print("{:.2f}\t{:.2f}".format(100*trainAcc, 100*testAcc))
        ganTrain += trainAcc
        ganTest += testAcc
        matrixTrain += trainCM
        matrixTest += testCM

    print('gan-train: {:.2f}'.format(ganTrain * 100 / testTimes))
    print('gan-test: {:.2f}'.format(ganTest * 100 / testTimes))

    CM.render(matrixTrain, True, './matrixTrain.png')
    CM.render(matrixTest, True, './matrixTest.png')
