import copy
import os
import torch
import torch.nn as nn
import numpy
from numpy import ndarray
from sklearn.metrics import roc_auc_score

import _1_dataloading.WR2021DataManager as WR2021
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.STDGCN as STDGCN
import _4_model.classifier.STGCNeXt as STGCNeXt
import _4_model.osr.MMOGAN.Models as Models
import _6_network_analysis.TSNE as TSNE

GPU: bool = torch.cuda.is_available()


def trainFEModel(_trainDataset, _testDataset, trainEpoch, printInfo=True, saveModel=False):
    """
    Train and return the feature extraction model
    """
    # _FEModel = Models.CNN(inputChannel=18)
    matrix = G.degreeNorm(WR2021.getAdjMatrix())
    # _FEModel = STDGCN.STDGCN(18, 5, 8, matrix)
    _FEModel = STGCNeXt.STGCNeXt(18, 1, 8, matrix)

    trainLoader = _trainDataset.getLoader(64)

    costFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(_FEModel.parameters(), lr=0.001, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [80, 160, 240], gamma=0.5)

    if GPU:
        _FEModel.cuda()
        costFunc.cuda()

    _FEModel.train()
    for epoch in range(1, trainEpoch + 1):
        correctCount, lossCount = 0, 0
        for (feature, label) in trainLoader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            if feature.ndim == 3:
                feature = feature.unsqueeze(3)
            modelOutputs = _FEModel(feature)
            loss = costFunc(modelOutputs, label)
            loss.backward()
            optimizer.step()
            (_, outputType) = torch.max(modelOutputs.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss
        if printInfo and epoch % 100 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(trainDataset)))
            print('loss: {:.3f}'.format(lossCount))
        scheduler.step()

    testAcc = calcFEAcc(_FEModel, _testDataset)
    if saveModel:
        filePath = './result/model/STGCNeXt/{}'.format(unseenClass)
        from datetime import datetime
        fileName = datetime.now().strftime("%H%M%S") + '-{:.2f}.pkl'.format(100 * testAcc)
        fileName = os.path.join(filePath, fileName)
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        torch.save(_FEModel.state_dict(), fileName)
        if printInfo:
            print('model saved: {}'.format(fileName))

    return _FEModel


def calcFEAcc(_FEModel, _testDataset):
    testLoader = _testDataset.getLoader(64)

    _FEModel.eval()
    correctCount = 0
    for (feature, label) in testLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        if feature.ndim == 3:
            feature = feature.unsqueeze(3)
        modelOutputs = _FEModel(feature)
        (_, outputType) = torch.max(modelOutputs, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    testAcc = correctCount / len(_testDataset)
    print('{}%'.format(100 * testAcc))
    return testAcc


def confOSR(_testDataset1, _testDataset2, _FEModel):
    """
    Show AUC result of Open-set Recognition
    """
    _FEModel.eval()

    seenLoader = _testDataset1.getLoader(64)
    unseenLoader = _testDataset2.getLoader(64)

    correctCount = 0
    outputs = []
    for (feature, label) in seenLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        if feature.ndim == 3:
            feature = feature.unsqueeze(3)
        modelOutputs = nn.functional.softmax(_FEModel(feature), dim=1)
        (conf, outputType) = torch.max(modelOutputs, 1)
        correctCount += torch.eq(outputType, label).sum().item()
        outputs.append(conf.detach().cpu())
    testAcc = correctCount / len(_testDataset1)
    print('test correct rate: {}'.format(testAcc))
    realScores = torch.cat(outputs).numpy()

    outputs = []
    for feature, label in unseenLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        if feature.ndim == 3:
            feature = feature.unsqueeze(3)
        modelOutputs = nn.functional.softmax(_FEModel(feature), dim=1)
        (conf, outputType) = torch.max(modelOutputs, 1)
        outputs.append(conf.detach().cpu())
    fakeScores = torch.cat(outputs).numpy()

    printHist(realScores, fakeScores)
    print('auc: {}'.format(calcAUC(realScores, fakeScores)))


def getFeatureDataset(_FEModel, _dataset):
    featureDataset = Dataset.Dataset1D()
    dataloader = _dataset.getLoader(64)
    _FEModel.eval()
    for (feature, label) in dataloader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        if feature.ndim == 3:
            feature = feature.unsqueeze(3)
        latent = _FEModel.latent(feature).detach().cpu()
        label = label.cpu()
        for i in range(feature.shape[0]):
            featureDataset.listData.append((latent[i], int(label[i])))
    # print(len(featureDataset.listData))
    return featureDataset


def advTrain(_trainDatasetF, _seenDatasetF, _unseenDatasetF, trainEpoch):
    """
    Adversarial training
    """
    trainLoader = _trainDatasetF.getLoader(64)

    _GenModel = Models.Generator(100, 512)
    _DisModel = Models.Discriminator(512)
    _GenModel.apply(Models.weights_init)
    _DisModel.apply(Models.weights_init)
    costFunc = nn.BCELoss()
    optimizerG = torch.optim.Adam(_GenModel.parameters(), lr=1e-5)
    optimizerD = torch.optim.Adam(_DisModel.parameters(), lr=1e-5)

    if GPU:
        _GenModel.cuda()
        _DisModel.cuda()
        costFunc.cuda()

    savePath = './result/model/stgcnext_gan/{}/{}/'.format(unseenClass, file)
    if not os.path.exists(savePath):
        os.makedirs(savePath)

    listAUC = []
    for epoch in range(1, trainEpoch + 1):
        _GenModel.train()
        _DisModel.train()

        listG, listR, listF = [], [], []
        for i, (data, label) in enumerate(trainLoader):
            if GPU:
                (data, label) = (data.cuda(), label.cuda())

            batchSize = data.shape[0]
            valid = torch.ones((batchSize, 1), dtype=torch.float, requires_grad=False).cuda()
            fake = torch.zeros((batchSize, 1), dtype=torch.float, requires_grad=False).cuda()

            # -----------------
            #  Train Generator
            # -----------------

            for _ in range(5):
                optimizerG.zero_grad()
                z = torch.tensor(numpy.random.normal(0, 1, (batchSize, 100)), dtype=torch.float).cuda()
                genFeature = _GenModel(z)
                lossG = costFunc(_DisModel(genFeature), valid)
                # lossG = -torch.mean(DisModel(genFeature))
                listG.append(lossG.item())
                lossG.backward()
                optimizerG.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------

            optimizerD.zero_grad()
            z = torch.tensor(numpy.random.normal(0, 1, (batchSize, 100)), dtype=torch.float).cuda()
            genFeature = _GenModel(z)
            lossR = costFunc(_DisModel(data), valid)
            lossF = costFunc(_DisModel(genFeature.detach()), fake)
            # lossR = -torch.mean(DisModel(data))
            # lossF = torch.mean(DisModel(genFeature.detach()))
            listR.append(lossR.item())
            listF.append(lossF.item())
            lossD = (lossR + lossF) / 2
            lossD.backward()
            optimizerD.step()

            # for p in DisModel.parameters():
            #     p.data.clamp_(-0.03, 0.03)

        if epoch % 1 == 0:
            print(
                "[Epoch %d/%d] [D loss: %.3f, %.3f] [G loss: %.3f]"
                % (epoch, trainEpoch, numpy.mean(listR).item(), numpy.mean(listF).item(), numpy.mean(listG).item())
            )

        if epoch % 10 == 0:
            print("epoch {}:".format(epoch))
            auc = calcAdvAUC(_DisModel, _seenDatasetF, _unseenDatasetF)
            listAUC.append(auc)

        if epoch % 100 == 0:
            torch.save(_GenModel.state_dict(), savePath + 'gen{}.pkl'.format(epoch))
            torch.save(_DisModel.state_dict(), savePath + 'dis{}_{:.2f}.pkl'.format(epoch, 100*auc))

    import _7_visualization.WaveformVisualization as Wave
    aucArr = numpy.array(listAUC)
    Wave.singleSensor(aucArr, savePath, 'auc.png')


def calcAdvAUC(_DisModel, _seenDatasetF, _unseenDatasetF, saveDB=None):
    DisModelClone = copy.deepcopy(_DisModel)
    DisModelClone.train()

    seenLoader = _seenDatasetF.getLoader(64)
    unseenLoader = _unseenDatasetF.getLoader(64)

    features, labels, outputs, scores = [], [], [], []
    for data, label in seenLoader:
        labels.append(label)
        if GPU:
            (data, label) = (data.cuda(), label.cuda())
        predict = DisModelClone(data)
        features.append(data.cpu())
        # count += torch.sum(predict > 0.5).item()
        scores.append(predict.cpu().detach())
    # print(count / len(testDataset))
    outputs += scores
    realScores = torch.cat(scores).numpy()

    # count = 0
    scores = []
    for data, label in unseenLoader:
        labels.append(label)
        if GPU:
            (data, label) = (data.cuda(), label.cuda())
        predict = DisModelClone(data)
        features.append(data.cpu())
        # count += torch.sum(predict > 0.5).item()
        scores.append(predict.cpu().detach())
    # print(count / len(testDataset))
    outputs += scores
    fakeScores = torch.cat(scores).numpy()

    del DisModelClone

    printHist(realScores, fakeScores)
    auc = calcAUC(realScores, fakeScores)
    print('{}%'.format(100 * auc))

    if saveDB is not None:
        import _6_network_analysis.DecisionBoundary as DB
        features = torch.cat(features).numpy()
        labels = torch.cat(labels).numpy()
        outputs = torch.cat(outputs).numpy()
        DB.TSNEAndExecute(features, labels, outputs, fileName=str(saveDB))

    return auc


def genTSNE(_dataset, _FEModel):
    _FEModel.eval()
    listFeature = []
    listLabel = []
    for (feature, label) in _dataset.getLoader(64):
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        if feature.ndim == 3:
            feature = feature.unsqueeze(3)
        hiddenOutputs = _FEModel.latent(feature).cpu().detach().numpy()
        for i in range(label.shape[0]):
            listFeature.append(hiddenOutputs[i])
            listLabel.append(label.data[i].item())

    TSNE.execute(listFeature, listLabel)


def calcAUC(_RealScores: ndarray, _FakeScores: ndarray):
    labels = [1] * len(_RealScores) + [0] * len(_FakeScores)
    allScores = numpy.concatenate((_RealScores, _FakeScores), axis=0)
    auc = roc_auc_score(labels, allScores)
    return auc


def printHist(_RealScores: ndarray, _FakeScores: ndarray):
    # numpy.set_printoptions(precision=2, suppress=True)
    # hist1, _ = numpy.histogram(_RealScores, bins=numpy.arange(0, 1.01, 0.1), density=True)
    # hist2, _ = numpy.histogram(_FakeScores, bins=numpy.arange(0, 1.01, 0.1), density=True)
    # hist1, bin1 = numpy.histogram(_RealScores, bins=10, density=True)
    # hist2, bin2 = numpy.histogram(_FakeScores, bins=10, density=True)
    # print(hist1 * 10)  # numpy.diff(bin1)
    # print(hist2 * 10)
    print('real score: {:.2f}±{:.2f}'.format(numpy.mean(_RealScores), numpy.std(_RealScores)))
    print('fake score: {:.2f}±{:.2f}'.format(numpy.mean(_FakeScores), numpy.std(_FakeScores)))


if __name__ == '__main__':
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
        # # seenData = [D.nOrderDiff(w, 4) for w in seenData]
        # # unseenData = D.nOrderDiff(unseenData, 4)
        #
        # seenDataset = Dataset.SDHandler(seenData)
        # trainDataset, testDataset = Dataset.split(seenDataset, 0.7, seed=19260817)
        # unseenDataset = Dataset.SDHandler([unseenData])

        # OR
        path = '../../../_0_rawdata/WR2021_4090dataset_backup/{}/'.format(unseenClass)
        trainDataset = Dataset.load(path + 'dataset_train.pkl')
        testDataset = Dataset.load(path + 'dataset_test.pkl')
        unseenDataset = Dataset.load(path + 'dataset_unseen.pkl')

        print(trainDataset.count())
        print(testDataset.count())
        print(unseenDataset.count())

        # step 1
        # for _ in range(10):
        #     print(_)
        #     FEModel = trainFEModel(trainDataset, testDataset, trainEpoch=300, printInfo=False, saveModel=True)
        # or
        matrix = G.degreeNorm(WR2021.getAdjMatrix())
        path = './result/model/STGCNeXt_V3.6/{}'.format(unseenClass)
        for file in sorted(os.listdir(path)):
            # print('file: {}'.format(file))
            fullPath = os.path.join(path, file)
            # FEModel = STDGCN.STDGCN(18, 5, 8, matrix).cuda()
            FEModel = STGCNeXt.STGCNeXt(18, 1, 8, matrix).cuda()
            FEModel.load_state_dict(torch.load(fullPath, map_location='cuda:0'))

            # calcTestAcc(FEModel, testDataset)
            # confOSR(testDataset, unseenDataset, FEModel)

            trainDatasetF = getFeatureDataset(FEModel, trainDataset)
            testDatasetF = getFeatureDataset(FEModel, testDataset)
            unseenDatasetF = getFeatureDataset(FEModel, unseenDataset)

            advTrain(trainDatasetF, testDatasetF, unseenDatasetF, trainEpoch=500)
            # disPath = './result/model/stgcnext_gan_v2/{}/{}/'.format(unseenClass, file)
            # fullDisPath = ''
            # for disFile in os.listdir(disPath):
            #     if disFile.startswith('dis200_'):
            #         fullDisPath = os.path.join(disPath, disFile)
            # assert fullDisPath != ''
            # DisModel = Models.Discriminator().cuda()
            # DisModel.load_state_dict(torch.load(fullDisPath, map_location='cuda:0'))
            # calcAdvAUC(DisModel, testDatasetF, unseenDatasetF)
            # del DisModel
            del FEModel

        # draw tsne
        # genTSNE(Dataset.merge(testDataset, unseenDataset), FEModel)

        # test through conf
        # confOSR(testDataset, unseenDataset, FEModel)

        # step 2
        # advTrain(trainDataset, testDataset, unseenDataset, FEModel, trainEpoch=4000)
