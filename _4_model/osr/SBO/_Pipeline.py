import os
import numpy
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import _1_dataloading.WR2021DataManager as WR2021
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.osr.SBO.Models as Models
import _4_model.osr.SBO.Utils as SBOUtils
import _6_network_analysis.TSNE as TSNE

GPU: bool = torch.cuda.is_available()


def trainAE(_trainDataset, _testDataset, epochs=500, saveModel=True):
    dataloader = _trainDataset.getLoader(64)

    _model = Models.AE_A()
    optimizer = torch.optim.Adam(_model.parameters())
    if GPU:
        _model.cuda()

    for epoch in range(1, epochs + 1):
        _model.train()
        listL1, listL2 = [], []
        for (feature, _) in dataloader:
            if GPU:
                (feature, _) = (feature.cuda(), _.cuda())
            latent, featureRecon, l1 = _model(feature)
            l2 = torch.sum(latent ** 2) * 1e-3
            listL1.append(l1.item())
            listL2.append(l2.item())
            (l1 + l2).backward()
            # l1.backward()
            optimizer.step()
            _model.zero_grad()
        meanL1 = numpy.mean(listL1)
        meanL2 = numpy.mean(listL2)

        if epoch % 100 == 0:
            print('Epoch {} completed. Mean Loss: {:.3f} + {:.3f}'.format(epoch, meanL1, meanL2))

    _model.eval()
    testSample, _ = _testDataset.listData[0]
    feature = torch.tensor(testSample, dtype=torch.float).unsqueeze(0).cuda()
    _, featureRecon, _ = _model(feature)
    import _7_visualization.WaveformVisualization as Wave
    Wave.multiSensor(feature.cpu().detach().squeeze(), './wave', '{}'.format(unseenClass))
    Wave.multiSensor(featureRecon.cpu().detach().squeeze(), './wave', '{}-recon'.format(unseenClass))

    if saveModel:
        path = './result/model/'
        if not os.path.exists(path):
            os.makedirs(path)
        torch.save(_model.state_dict(), path + 'aea_{}.pkl'.format(unseenClass))
    return _model


def genAugmentedDataset(_model, _trainDataset, dLikely, dOffset):
    aDataset = SBOUtils.AugmentedDataset()

    _model.eval()
    _listLatent = []
    for (feature, label) in _trainDataset.listData:
        if GPU:
            feature = feature.cuda()
        feature = feature.unsqueeze(0)
        latent, featureRecon, _ = _model(feature)
        _listLatent.append(latent.detach().cpu().numpy())
    _listLatent = numpy.vstack(_listLatent)

    for (feature, label), latent in zip(_trainDataset.listData, _listLatent):
        if GPU:
            feature = feature.cuda()
        sbo1 = SBOUtils.genSBOSample(_listLatent, latent, dLikely, dOffset)
        sbo2 = SBOUtils.genSBOSample(_listLatent, latent, dLikely, dOffset)
        sbo1 = _model.decode(torch.tensor(sbo1).cuda()).squeeze()
        sbo2 = _model.decode(torch.tensor(sbo2).cuda()).squeeze()
        aDataset.listData.append((feature, sbo1, sbo2, label))

    return aDataset


def contraLearning(_aDataset, epochs=100, temp=10, lbd=0.1):
    dataloader = _aDataset.getLoader(16)
    _contraModel = Models.contraModel()
    optimizer = torch.optim.Adam(_contraModel.parameters())
    if GPU:
        _contraModel.cuda()

    for epoch in range(1, epochs + 1):
        _contraModel.train()
        listLoss1, listLoss2 = [], []
        for (feature, sbo1, sbo2, label) in dataloader:
            if GPU:
                (feature, sbo1, sbo2, label) = (feature.cuda(), sbo1.cuda(), sbo2.cuda(), label.cuda())
            sboAll = torch.cat((sbo1, sbo2))
            labelAll = label.repeat(2)

            featureOutputs = _contraModel(feature)
            sboOutputs = _contraModel(sboAll)

            loss1 = torch.tensor(0, dtype=torch.float).cuda()
            for i in range(labelAll.shape[0]):
                srcSample = sboOutputs[i]
                indicesPositive = torch.where(labelAll == labelAll[i])[0]
                indicesPositive = indicesPositive[indicesPositive != i]
                indicesNegative = torch.where(labelAll != labelAll[i])[0]

                b = torch.sum(
                    torch.exp(
                        torch.matmul(sboOutputs[indicesNegative, :], srcSample.unsqueeze(1)) / temp
                    )
                )
                for p in indicesPositive:
                    a = torch.exp(torch.matmul(sboOutputs[p], srcSample) / temp)
                    loss1 += torch.log(a / b) / -indicesPositive.shape[0]

            loss2 = torch.tensor(0, dtype=torch.float).cuda()
            for i in range(feature.shape[0]):
                srcSample = featureOutputs[i]

                b = torch.sum(
                    torch.exp(
                        torch.matmul(sboOutputs, srcSample.unsqueeze(1)) / temp
                    )
                )
                for p in range(feature.shape[0]):
                    if p == i:
                        continue
                    a = torch.exp(torch.matmul(featureOutputs[p], srcSample) / temp)
                    loss2 += lbd * torch.log(a / b) / -(feature.shape[0] - 1)

            listLoss1.append(loss1.item())
            listLoss2.append(loss2.item())
            (loss1 + loss2).backward()
            optimizer.step()
            _contraModel.zero_grad()
        print('epoch {} loss {:.3f}+{:.3f}'.format(epoch, numpy.mean(listLoss1), numpy.mean(listLoss2)))
        # print(a)
        # print(b)
    return _contraModel


def genTSNE(_trainDataset, _contraModel):
    dataloader = _trainDataset.getLoader(32)
    _contraModel.eval()

    listFeature, listLabel = [], []
    for (feature, label) in dataloader:
        listLabel.append(label)
        if GPU:
            feature = feature.cuda()
        output = _contraModel(feature)
        output = output.detach().cpu()
        listFeature.append(output)

    listFeature = numpy.vstack(listFeature)
    listLabel = numpy.concatenate(listLabel)
    TSNE.execute(listFeature, listLabel, '{}'.format(unseenClass))


def trainClassifier(_contraModel, _aDataset, epochs=2000, printInterval=100):
    _contraModel.eval()
    dataloader = _aDataset.getLoader(64)

    _classifier = Models.Classifier()
    costFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(_classifier.parameters())
    if GPU:
        _classifier.cuda()
        costFunc.cuda()

    for epoch in range(1, epochs + 1):
        _classifier.train()
        correctCount, lossCount = 0, 0
        for (feature, sbo1, sbo2, label) in dataloader:
            if GPU:
                (feature, sbo1, sbo2, label) = (feature.cuda(), sbo1.cuda(), sbo2.cuda(), label.cuda())
            allFeature = torch.cat([feature, sbo1, sbo2])
            newLabel = torch.full((len(label) * 2,), 6).cuda()
            allLabel = torch.cat([label, newLabel])

            modelOutputs = _classifier(_contraModel(allFeature))
            loss = costFunc(modelOutputs, allLabel)
            loss.backward()
            optimizer.step()
            _classifier.zero_grad()
            (_, outputType) = torch.max(modelOutputs.data, 1)
            correctCount += torch.eq(outputType, allLabel).sum().item()
            lossCount += loss
        if epoch % printInterval == 0:
            print('epoch {} correct rate: {:.3f}%'.format(epoch, correctCount / len(_aDataset) * 100 / 3))
    return _classifier


def calcAUC(_contraModel, _classifier, _tDataset1, _tDataset2):
    _contraModel.eval()
    _classifier.eval()

    allTestDataset = Dataset.merge(_tDataset1, _tDataset2)
    _dataloader = allTestDataset.getLoader(64)

    labels, scores = [], []
    for (feature, label) in _dataloader:
        labels.append(label)
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = nn.functional.softmax(_classifier(_contraModel(feature)), dim=1)
        score = modelOutputs[:, 6]
        scores.append(score.detach().cpu())

    labels = torch.cat(labels).numpy()
    labels01 = numpy.where(labels == unseenClass, 0, 1)
    scores = torch.cat(scores).numpy()
    testAuc = roc_auc_score(labels01, scores)
    print('{}'.format(testAuc))
    return testAuc


if __name__ == '__main__':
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

        seenDataset = Dataset.SDHandler(seenData)
        trainDataset, testDataset = Dataset.split(seenDataset, 0.7, seed=19260817)
        unseenDataset = Dataset.SDHandler([unseenData])
        _, unseenDataset = Dataset.split(unseenDataset, 0.7, seed=19260817)

        # OR
        # path = '../../../_0_rawdata/WR2021_4090dataset_backup/{}/'.format(unseenClass)
        # trainDataset = Dataset.load(path + 'dataset_train.pkl')
        # testDataset = Dataset.load(path + 'dataset_test.pkl')
        # unseenDataset = Dataset.load(path + 'dataset_unseen.pkl')
        # _, unseenDataset = Dataset.split(unseenDataset, 0.7, seed=19260817)

        print(trainDataset.count())
        print(testDataset.count())
        print(unseenDataset.count())

        # Step 1
        # model = trainAE(trainDataset, 500)
        # OR
        model = Models.AE_A()
        model.load_state_dict(torch.load('./result/model/aea_{}.pkl'.format(unseenClass)))
        model.cuda()

        # Step 2
        augDataset = genAugmentedDataset(model, trainDataset, 0.5, 0.3)
        augDataset.save('./result/data/', 'dataset_{}.pkl'.format(unseenClass))
        # OR
        augDataset = SBOUtils.AugmentedDataset.load('./result/data/dataset_{}.pkl'.format(unseenClass))

        contraModel = contraLearning(augDataset)
        genTSNE(trainDataset, contraModel)

        classifier = trainClassifier(contraModel, augDataset)
        calcAUC(contraModel, classifier, testDataset, unseenDataset)
