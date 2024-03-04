import math
import os
import numpy
import torch
import torch.nn as nn
import _1_dataloading.CWRUDataManager as CWRU
import _1_dataloading.PT500DataManager as PT500
import _1_dataloading.PT500CDataManager as PT500C
import _2_preprocessing.MovingWindow as MW
import _3_processing.FourierTranform as FFT
import _3_processing.dataset.Dataset1D as Dataset1D

import GraphUtils
import Modules


GPU: bool = torch.cuda.is_available()
kValue = 5


def execute(graph1, graph2):
    model = Modules.DGAT(256, 10)
    costFunc = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.01, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [100, 150], gamma=0.1)
    if GPU:
        model.cuda()
        costFunc.cuda()

    for epoch in range(1, 201):
        model.train()
        modelOutput = model(graph1)
        loss = costFunc(modelOutput[trainMask], labelMask)
        pred = modelOutput[trainMask].argmax(dim=1)
        correct = torch.eq(pred, graph1.y[trainMask]).float().sum().item()
        trainLoss = loss.item()
        trainAcc = correct / (len(labelMask))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        model.eval()
        modelOutput = model(graph2)  # 输入测试集
        loss = costFunc(modelOutput, graph2.y)
        pred = modelOutput.argmax(dim=1)
        correct = torch.eq(pred, graph2.y).float().sum().item()
        testLoss = loss.item()
        testAcc = correct / graph2.y.shape[0]

        print('Epoch: {} train-Loss: {:.6f} train-Acc: {:.4f} \n test-Loss: {:.6f} test-Acc: {:.4f}'.format(
            epoch, trainLoss, trainAcc, testLoss, testAcc))


if __name__ == '__main__':
    print('------Pipeline start, data preparing------')

    allData = [PT500.serialize(pt500) for pt500 in PT500C.labeledFault(3, None, ['d', 'n'])]
    # allData = [PT500.serialize(pt500) for pt500 in PT500.genericSet(1600)]

    for data in allData:
        data.label = math.ceil(data.label / 2)

    # for noise in [6, 3, 0, -3, -6]:
    #     print('snr is {}'.format(noise))
    #
    #     noiseSeed = 19260817
    #     import _3_processing.GaussianNoise as G
    #     noisyData = G.additiveGaussian(allData, noise, seed=noiseSeed)

    dataLabeled, dataUnlabeled, dataTest = [], [], []
    for singleFaultData in allData:
        dataTrain = MW.fixedNumber(singleFaultData, 512, 800, 0, 0.8)
        dataTrain = FFT.transformAll(dataTrain)
        dataLabeled.append((numpy.vstack(dataTrain.data[:40]), singleFaultData.label))
        dataUnlabeled.append((numpy.vstack(dataTrain.data[40:]), singleFaultData.label))

        test = FFT.transformAll(MW.fixedNumber(singleFaultData, 512, 200, 0.8, 1))
        dataTest.append((numpy.vstack(test.data), test.label))
    dataUnlabeled = [(d, l-100) for (d, l) in dataUnlabeled]

    print('------FFT finish, creating graph------')

    trainGraph = GraphUtils.genGraph(dataLabeled + dataUnlabeled, kValue)
    testGraph = GraphUtils.genGraph(dataTest, kValue)

    print('------create graph finish------')

    trainList, trainMask, labelMask = Modules.LPS(trainGraph, kValue)
    if GPU:
        trainGraph = trainGraph.cuda()
        testGraph = testGraph.cuda()
        trainList = trainList.cuda()
        trainMask = trainMask.cuda()
        labelMask = labelMask.cuda()

    for times in range(10):
        print('------{} times running------'.format(times))
        execute(trainGraph, testGraph)
