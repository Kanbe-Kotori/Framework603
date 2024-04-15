import os
import numpy
from numpy import ndarray
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn

from typing import List

import _1_dataloading.WR2021DataManager as WR2021
import _1_dataloading.WR2023DataManager as WR2023
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.ResNet1D as ResNet
import _4_model.osr.ensemble.DBL as DBL

GPU: bool = torch.cuda.is_available()


def getModel(_modelType: str):
    _model = None
    matrix = G.degreeNorm(WR2021.getAdjMatrix())
    if _modelType == 'CWCNN':
        _model = DBL.CWCNN()
    elif _modelType == 'CNN':
        _model = DBL.CNN()
    elif _modelType == 'LSTM':
        _model = DBL.LSTM()
    elif _modelType == 'BiLSTM':
        _model = DBL.BiLSTM()
    elif _modelType == 'CNNLSTM':
        _model = DBL.CNNLSTM()
    elif _modelType == 'GCN':
        _model = DBL.GCN(matrix)
    elif _modelType == 'GAT':
        _model = DBL.GAT(matrix)
    elif _modelType == 'ResNet':
        _model = ResNet.resnet18_1d(18, 6)
    assert _model is not None
    return _model


def trainDBL(_modelType: str, _trainDataset, _testDataset, trainEpoch=1000):
    trainLoader = _trainDataset.getLoader(64)
    _model = getModel(_modelType)
    costFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(_model.parameters())

    if GPU:
        _model.cuda()
        costFunc.cuda()

    _model.train()
    for epoch in range(1, trainEpoch + 1):
        correctCount, lossCount = 0, 0
        for (feature, label) in trainLoader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            modelOutputs = _model(feature)
            loss = costFunc(modelOutputs, label)
            loss.backward()
            optimizer.step()
            (_, outputType) = torch.max(modelOutputs.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss
        if epoch % 100 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(trainDataset)))
            print('loss: {:.3f}'.format(lossCount))
        # scheduler.step()

    testAcc = calcDBLAcc(_model, testDataset)
    filePath = os.path.join('./result/model/', _modelType, str(unseenClass))
    from datetime import datetime
    fileName = datetime.now().strftime("%H%M%S") + '-{:.2f}.pkl'.format(100 * testAcc)
    fileName = os.path.join(filePath, fileName)
    if not os.path.exists(filePath):
        os.makedirs(filePath)
    torch.save(_model.state_dict(), fileName)


def calcDBLAcc(_model, _testDataset):
    testLoader = _testDataset.getLoader(64)

    _model.eval()
    correctCount = 0
    for (feature, label) in testLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = _model(feature)
        (_, outputType) = torch.max(modelOutputs, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    testAcc = correctCount / len(_testDataset)
    print('test correct rate: {:.2f}%'.format(100 * testAcc))
    return testAcc


def ensemble(_modelTypes: List[str], _seenDataset, _unseenDataset):
    assert len(_modelTypes) == 5

    for _ in range(10):
        DBLs = []
        for _modelType in _modelTypes:
            path = './result/model/{}/{}/'.format(_modelType, unseenClass)
            fileName = sorted(os.listdir(path))[_]
            fullPath = os.path.join(path, fileName)
            _model = getModel(_modelType).cuda()
            _model.load_state_dict(torch.load(fullPath, map_location='cuda:0'))
            _model.eval()
            DBLs.append(_model)

        seenLoader = _seenDataset.getLoader(64)
        unseenLoader = _unseenDataset.getLoader(64)

        scores = []
        for (feature, label) in seenLoader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            batchOutputs = []
            for D in DBLs:
                modelOutputs = nn.functional.softmax(D(feature), dim=1)
                modelOutputs = modelOutputs[:, :6].detach().cpu().numpy()
                batchOutputs.append(modelOutputs)
            batchMean = numpy.mean(batchOutputs, axis=0)
            entropy = -numpy.sum(batchMean * numpy.log(batchMean), axis=1)
            scores.append(entropy)
        realScores = numpy.concatenate(scores, axis=None)
        print(numpy.mean(realScores))

        scores = []
        for feature, label in unseenLoader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            batchOutputs = []
            for D in DBLs:
                modelOutputs = nn.functional.softmax(D(feature), dim=1)
                modelOutputs = modelOutputs[:, :6].detach().cpu().numpy()
                batchOutputs.append(modelOutputs)
            batchMean = numpy.mean(batchOutputs, axis=0)
            entropy = -numpy.sum(batchMean * numpy.log(batchMean), axis=1)
            scores.append(entropy)
        fakeScores = numpy.concatenate(scores, axis=None)
        print(numpy.mean(fakeScores))

        printHist(realScores, fakeScores)
        print('auc: {}'.format(calcAUC(fakeScores, realScores)))

        del DBLs


def calcAUC(_RealScores: ndarray, _FakeScores: ndarray):
    labels = [1] * len(_RealScores) + [0] * len(_FakeScores)
    allScores = numpy.concatenate((_RealScores, _FakeScores), axis=0)
    auc = roc_auc_score(labels, allScores)
    return auc


def printHist(_RealScores: ndarray, _FakeScores: ndarray):
    numpy.set_printoptions(precision=2, suppress=True)
    # hist1, _ = numpy.histogram(_RealScores, bins=numpy.arange(0, 1.01, 0.1), density=True)
    # hist2, _ = numpy.histogram(_FakeScores, bins=numpy.arange(0, 1.01, 0.1), density=True)
    hist1, bin1 = numpy.histogram(_RealScores, bins=10, density=True)
    hist2, bin2 = numpy.histogram(_FakeScores, bins=10, density=True)
    print(bin1)
    print(hist1 * numpy.diff(bin1))
    print(bin2)
    print(hist2 * numpy.diff(bin2))


if __name__ == '__main__':
    # Load WR2021 dataset
    for unseenClass in range(1, 6):
        print(unseenClass)
        # unseenClass = 2
        seenClass = list(range(6))
        seenClass.remove(unseenClass)

        # Load WR2021 dataset
        seenData = [WR2021.serialize(data) for data in WR2021.labeledFault(seenClass)]
        unseenData = WR2021.serialize(WR2021.labeledFault(unseenClass)[0])

        seenData, dataMin, dataMax = N.rangeNormAll(seenData, -1, 1)
        unseenData = N.rangeNorm(unseenData, dataMin, dataMax, -1, 1)

        seenData = [MW.noOverLap(nData, 100) for nData in seenData]
        unseenData = MW.noOverLap(unseenData, 100)
        # seenData = [D.nOrderDiff(w, 4) for w in seenData]
        # unseenData = D.nOrderDiff(unseenData, 4)

        seenDataset = Dataset.SDHandler(seenData)
        trainDataset, testDataset = Dataset.split(seenDataset, 0.7, seed=19260817)
        unseenDataset = Dataset.SDHandler([unseenData])

        # Train DBL
        # for modelType in ['GAT']:  # ['CWCNN', 'CNN', 'LSTM', 'BiLSTM', 'CNNLSTM', 'GCN']:
        #     print(modelType)
        #     for _ in range(1):
        #         print(str(_))
        #         trainDBL(modelType, trainDataset, testDataset, unseenClass)

        # Print DBL result
        # for modelType in ['CNN', 'ResNet', 'CWCNN', 'LSTM', 'BiLSTM', 'CNNLSTM', 'GCN', 'GAT']:
        #     print(modelType)
        #     path = './result/model/{}/{}/'.format(modelType, unseenClass)
        #     for file in sorted(os.listdir(path)):
        #         # print(file)
        #         fullPath = os.path.join(path, file)
        #         model = getModel(modelType)
        #         model.cuda()
        #         model.load_state_dict(torch.load(fullPath, map_location='cuda:0'))
        #         acc = calcDBLAcc(model, testDataset)
        #         print('{}%'.format(100*acc))
        #         del model

        # Calc DBL ensemble
        types = ['ResNet', 'CWCNN', 'LSTM', 'GCN', 'CNNLSTM']
        ensemble(types, testDataset, unseenDataset)
