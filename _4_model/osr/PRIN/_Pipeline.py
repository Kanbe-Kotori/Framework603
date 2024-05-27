# doi:10.1109/TIM.2022.3222494

import os
import numpy
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr, spearmanr

import _1_dataloading.WR2021DataManager as WR2021
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.osr.PRIN.Models as Models

GPU: bool = torch.cuda.is_available()


def trainAE(_trainDataset, saveModel=True):
    _dataloader = _trainDataset.getLoader(64)

    _encoder = Models.Encoder()
    _decoder = Models.Decoder()
    optimizerE = torch.optim.Adam(_encoder.parameters(), lr=1e-5)
    optimizerD = torch.optim.Adam(_decoder.parameters(), lr=1e-5)
    costFunc = nn.CrossEntropyLoss()

    if GPU:
        _encoder.cuda()
        _decoder.cuda()
        costFunc.cuda()

    for epoch in range(1, 10001):
        # calc centers
        _encoder.eval()
        labels, latents = [], []
        for (feature, label) in _dataloader:
            labels.append(label)
            if GPU:
                feature = feature.cuda()
            latent = _encoder(feature).detach()
            latents.append(latent)

        labels = torch.cat(labels)
        latents = torch.cat(latents)
        centers = torch.full((6, 128), 10000.).cuda()
        for label in range(6):
            if label == unseenClass:
                continue
            mask = (labels == label)
            centers[label, :] = latents[mask].mean(dim=0)

        # Train
        _encoder.train()
        _decoder.train()
        listL1, listL2 = [], []
        correctCount = 0
        for (feature, label) in _dataloader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizerE.zero_grad()
            optimizerD.zero_grad()
            latent = _encoder(feature)

            distances = torch.cdist(latent.unsqueeze(0), centers.unsqueeze(0)).squeeze(0)
            prob = nn.functional.softmax(-distances, dim=1)
            lossCls = costFunc(prob, label)
            xRecon, lossRecon = _decoder(latent, feature)

            listL1.append(lossCls.item())
            listL2.append(lossRecon.item())
            (lossCls + lossRecon).backward()
            optimizerE.step()
            optimizerD.step()

            (_, outputType) = torch.max(prob.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()

        meanL1, meanL2 = numpy.mean(listL1), numpy.mean(listL2)
        if epoch % 100 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(_trainDataset)))
            print('Mean Loss: {:.3f} + {:.3f}'.format(meanL1, meanL2))
        if epoch % 1000 == 0:
            calcAUC(_encoder, _decoder, testDataset, unseenDataset)

    if saveModel:
        from datetime import datetime
        fileName = datetime.now().strftime("%H%M%S")
        path = './result/model/{}/'.format(unseenClass)
        if not os.path.exists(path):
            os.makedirs(path)
        torch.save(encoder.state_dict(), path + 'encoder_{}.pkl'.format(fileName))
        torch.save(decoder.state_dict(), path + 'decoder_{}.pkl'.format(fileName))
    return _encoder, _decoder


def calcAUC(_encoder, _decoder, _tDataset1, _tDataset2):
    _encoder.eval()
    _decoder.eval()

    testSample, _ = _tDataset1.listData[0]
    feature = testSample.clone().unsqueeze(0).cuda()
    latent = _encoder(feature)
    featureRecon, _ = _decoder(latent, feature)
    featureRecon = featureRecon.detach()
    import _7_visualization.WaveformVisualization as Wave
    Wave.multiSensor(feature.cpu().detach().squeeze(), './wave', '{}'.format(unseenClass))
    Wave.multiSensor(featureRecon.cpu().detach().squeeze(), './wave', '{}-recon'.format(unseenClass))

    allTestDataset = Dataset.merge(_tDataset1, _tDataset2)
    _dataloader = allTestDataset.getLoader(64)

    labels, scores = [], []
    for (feature, label) in _dataloader:
        labels.append(label)
        if GPU:
            feature = feature.cuda()
        latent, _ = _encoder(feature)
        featureRecon, _ = _decoder(latent, feature)
        featureRecon = featureRecon.detach()
        score = batchedCor(feature, featureRecon)
        scores.append(score.cpu())

    labels = torch.cat(labels).numpy()
    labels01 = numpy.where(labels == unseenClass, 0, 1)
    scores = torch.cat(scores).numpy()

    labels0 = numpy.where(labels == unseenClass)[0]
    labels1 = numpy.where(labels != unseenClass)[0]
    print('open scores: {}'.format(numpy.mean(scores[labels0], axis=0)))
    print('close scores: {}'.format(numpy.mean(scores[labels1], axis=0)))

    scores = numpy.mean(scores, axis=1)
    testAuc = roc_auc_score(labels01, scores)
    print('{}'.format(testAuc))
    return testAuc


def batchedCor(x, y):
    batchSize, numChannel = x.shape[0], x.shape[1]
    correlations = torch.zeros(batchSize, numChannel)

    for i in range(batchSize):
        for j in range(numChannel):
            x_channel = x[i, j, :].cpu()
            y_channel = y[i, j, :].cpu()
            correlations[i, j], _ = pearsonr(x_channel, y_channel)

    # return torch.mean(correlations, dim=1)
    return correlations


def batchedMSE(x, y):
    diff = (x - y) ** 2
    return diff.mean(dim=2)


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
        encoder, decoder = trainAE(trainDataset, False)
        # OR
        # model = Models.AE_A()
        # model.load_state_dict(torch.load('./result/model/aea_{}.pkl'.format(unseenClass)))
        # model.cuda()

        # Step 2
        # calcAUC(encoder, decoder, testDataset, unseenDataset)
