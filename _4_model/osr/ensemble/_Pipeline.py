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
import _4_model.classifier.multichannel.DBL as DBL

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
    filePath = os.path.join('result/model_backup/', _modelType, str(unseenClass))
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
    # print('test correct rate: {:.2f}%'.format(100 * testAcc))
    return testAcc


def calcEnsembleAcc(_modelTypes: List[str], _testDataset):
    for times in range(10):
        DBLs = []
        for _modelType in _modelTypes:
            _path = './result/model/{}/{}/'.format(_modelType, unseenClass)
            fileName = sorted(os.listdir(_path))[times]
            fullPath = os.path.join(_path, fileName)
            _model = getModel(_modelType).cuda()
            _model.load_state_dict(torch.load(fullPath, map_location='cuda:0'))
            _model.eval()
            DBLs.append(_model)

        _dataloader = _testDataset.getLoader(64)

        correctCount = 0
        for (feature, label) in _dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            batchOutputs = []
            for D in DBLs:
                modelOutputs = nn.functional.softmax(D(feature), dim=1)
                modelOutputs = modelOutputs[:, :6]
                batchOutputs.append(modelOutputs)
            batchOutputs = torch.stack(batchOutputs, dim=2)
            batchMean = torch.mean(batchOutputs, dim=2)
            (_, outputType) = torch.max(batchMean, 1)
            correctCount += torch.eq(outputType, label).sum().item()

        del DBLs
        testAcc = correctCount / len(_testDataset)
        print('test correct rate: {}%'.format(100 * testAcc))


def confOSR(_FEModel, _testDataset1, _testDataset2):
    _FEModel.eval()

    allTestDataset = Dataset.merge(_testDataset1, _testDataset2)
    _dataloader = allTestDataset.getLoader(64)

    labels, scores = [], []
    for (feature, label) in _dataloader:
        labels.append(label)
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = nn.functional.softmax(_FEModel(feature), dim=1)
        (conf, outputType) = torch.max(modelOutputs, 1)
        scores.append(conf.detach().cpu())

    labels = torch.cat(labels).numpy()
    labels01 = numpy.where(labels == unseenClass, 0, 1)
    scores = torch.cat(scores).numpy()
    testAuc = roc_auc_score(labels01, scores)
    print('{}'.format(testAuc))
    return testAuc


def ensembleConfOSR(_modelTypes: List[str], _seenDataset, _unseenDataset):
    assert len(_modelTypes) == 5
    allTestDataset = Dataset.merge(_seenDataset, _unseenDataset)

    for _ in range(10):
        DBLs = []
        for _modelType in _modelTypes:
            _path = './result/model/{}/{}/'.format(_modelType, unseenClass)
            fileName = sorted(os.listdir(_path))[_]
            fullPath = os.path.join(_path, fileName)
            _model = getModel(_modelType).cuda()
            _model.load_state_dict(torch.load(fullPath, map_location='cuda:0'))
            _model.eval()
            DBLs.append(_model)

        _dataloader = allTestDataset.getLoader(64)

        labels, scores = [], []
        for (feature, label) in _dataloader:
            labels.append(label)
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

        labels = torch.cat(labels).numpy()
        labels01 = numpy.where(labels == unseenClass, 1, 0)
        scores = numpy.concatenate(scores, axis=None)
        testAuc = roc_auc_score(labels01, scores)
        print('{}'.format(testAuc))

        del DBLs


if __name__ == '__main__':
    # Load WR2021 dataset
    for unseenClass in range(1, 6):
        print(unseenClass)
        # unseenClass = 2
        seenClass = list(range(6))
        seenClass.remove(unseenClass)

        # Load WR2021 dataset
        # seenData = [WR2021.serialize(data) for data in WR2021.labeledFault(seenClass)]
        # unseenData = WR2021.serialize(WR2021.labeledFault(unseenClass)[0])
        #
        # seenData, dataMin, dataMax = N.rangeNormAll(seenData, -1, 1)
        # unseenData = N.rangeNorm(unseenData, dataMin, dataMax, -1, 1)
        #
        # seenData = [MW.noOverLap(nData, 100) for nData in seenData]
        # unseenData = MW.noOverLap(unseenData, 100)
        #
        # seenDataset = Dataset.SDHandler(seenData)
        # trainDataset, testDataset = Dataset.split(seenDataset, 0.7, seed=19260817)
        # unseenDataset = Dataset.SDHandler([unseenData])
        # _, unseenDataset = Dataset.split(unseenDataset, 0.7, seed=19260817)

        # OR
        path = '../../../_0_rawdata/WR2021_4090dataset_backup/{}/'.format(unseenClass)
        trainDataset = Dataset.load(path + 'dataset_train.pkl')
        testDataset = Dataset.load(path + 'dataset_test.pkl')
        unseenDataset = Dataset.load(path + 'dataset_unseen.pkl')
        _, unseenDataset = Dataset.split(unseenDataset, 0.7, seed=19260817)

        # Train DBL
        # for modelType in ['GAT']:  # ['CWCNN', 'CNN', 'LSTM', 'BiLSTM', 'CNNLSTM', 'GCN']:
        #     print(modelType)
        #     for _ in range(1):
        #         print(str(_))
        #         trainDBL(modelType, trainDataset, testDataset, 300)

        # Print DBL result
        # for modelType in ['CNN', 'ResNet', 'CWCNN', 'LSTM', 'CNNLSTM', 'GCN']:  # 'GAT' 'BiLSTM'
        #     print(modelType)
        #     path = './result/model/{}/{}/'.format(modelType, unseenClass)
        #     for file in sorted(os.listdir(path)):
        #         # print(file)
        #         fullPath = os.path.join(path, file)
        #         model = getModel(modelType)
        #         model.cuda()
        #         model.load_state_dict(torch.load(fullPath, map_location='cuda:0'))
        #         # acc = calcDBLAcc(model, testDataset)
        #         # print('{}%'.format(100*acc))
        #         confOSR(model, testDataset, unseenDataset)
        #         del model

        # Calc DBL ensemble
        types = ['ResNet', 'CWCNN', 'CNNLSTM', 'GCN', 'CNNLSTM']
        calcEnsembleAcc(types, testDataset)
        # ensembleConfOSR(types, testDataset, unseenDataset)
