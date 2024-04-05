import os
import torch
import torch.nn as nn
import numpy
import Models
import _4_model.classifier.STDGCN as STDGCN
import _4_model.classifier.STGCNeXt as STGCNeXt
import _6_network_analysis.TSNE as TSNE

from numpy import ndarray
from sklearn.metrics import roc_auc_score

GPU: bool = torch.cuda.is_available()


def trainFEModel(_trainDataset, _testDataset, trainEpoch, saveModel=False):
    """
    Train and return the feature extraction model
    """
    # _FEModel = Models.CNN(inputChannel=18)
    import _1_dataloading.WR2021DataManager as WR2021
    import _2_preprocessing.GraphUtils as G
    matrix = G.degreeNorm(WR2021.getAdjMatrix())
    _FEModel = STDGCN.STDGCN(18, 5, 8, matrix)
    # _FEModel = STGCNeXt.STGCNeXt(18, 1, 8, matrix)

    trainLoader = _trainDataset.getLoader(64)
    testLoader = _testDataset.getLoader(64)

    costFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(_FEModel.parameters(), lr=0.001, weight_decay=5e-4)
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [80, 160, 240], gamma=0.5)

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
        if epoch % 10 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(trainDataset)))
            print('loss: {:.3f}'.format(lossCount))
        # scheduler.step()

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
    print('test correct rate: {:.2f}%'.format(100 * testAcc))

    if saveModel:
        filePath = './result/model/STDGCN/{}'.format(unseenClass)
        from datetime import datetime
        fileName = datetime.now().strftime("%H%M%S") + '-{:.2f}.pkl'.format(100 * testAcc)
        fileName = os.path.join(filePath, fileName)
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        torch.save(_FEModel.state_dict(), fileName)

    return _FEModel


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


def advTrain(_trainDataset, _testDataset1, _testDataset2, _FEModel, trainEpoch):
    """
    Adversarial training
    """
    _FEModel.eval()

    trainLoader = _trainDataset.getLoader(64)
    seenLoader = _testDataset1.getLoader(64)
    unseenLoader = _testDataset2.getLoader(64)

    GenModel = Models.Generator(100, 512)
    DisModel = Models.Discriminator(512)
    GenModel.apply(Models.weights_init)
    DisModel.apply(Models.weights_init)
    costFunc = nn.BCELoss()
    optimizerG = torch.optim.Adam(GenModel.parameters(), lr=1e-5)
    optimizerD = torch.optim.Adam(DisModel.parameters(), lr=1e-5)

    if GPU:
        GenModel.cuda()
        DisModel.cuda()
        costFunc.cuda()

    for epoch in range(1, trainEpoch + 1):
        GenModel.train()
        DisModel.train()
        for i, (data, label) in enumerate(trainLoader):
            if GPU:
                (data, label) = (data.cuda(), label.cuda())
            if data.ndim == 3:
                data = data.unsqueeze(3)

            batchSize = data.shape[0]
            valid = torch.ones((batchSize, 1), dtype=torch.float, requires_grad=False).cuda()
            fake = torch.zeros((batchSize, 1), dtype=torch.float, requires_grad=False).cuda()

            realFeatures = _FEModel.latent(data).detach()

            # -----------------
            #  Train Generator
            # -----------------

            optimizerG.zero_grad()
            z = torch.tensor(numpy.random.normal(0, 1, (batchSize, 100)), dtype=torch.float).cuda()
            genFeature = GenModel(z)
            # lossG = costFunc(DisModel(genFeature), valid)
            lossG = -torch.mean(DisModel(genFeature))
            lossG.backward()
            optimizerG.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------

            optimizerD.zero_grad()
            # lossR = costFunc(DisModel(realFeatures), valid)
            # lossF = costFunc(DisModel(genFeature.detach()), fake)
            lossR = -torch.mean(DisModel(realFeatures))
            lossF = torch.mean(DisModel(genFeature.detach()))
            lossD = (lossR + lossF) / 2
            lossD.backward()
            optimizerD.step()

            for p in DisModel.parameters():
                p.data.clamp_(-0.03, 0.03)

            if epoch % 10 == 0 and i == 0:
                print(
                    "[Epoch %d/%d] [Batch %d/%d] [D loss: %f, %f] [G loss: %f]"
                    % (epoch, trainEpoch, i, len(_trainDataset), lossR.item(), lossF.item(), lossG.item())
                )
        if epoch % 100 == 0:
            print("epoch {}:".format(epoch))
            DisModel.eval()
            # count = 0
            features = []
            labels = []
            outputs = []
            scores = []

            for data, label in seenLoader:
                labels.append(label)
                if GPU:
                    (data, label) = (data.cuda(), label.cuda())
                if data.ndim == 3:
                    data = data.unsqueeze(3)
                realFeatures = _FEModel.latent(data).detach()
                predict = DisModel(realFeatures)
                features.append(realFeatures.cpu())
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
                if data.ndim == 3:
                    data = data.unsqueeze(3)
                realFeatures = _FEModel.latent(data).detach()
                predict = DisModel(realFeatures)
                features.append(realFeatures.cpu())
                # count += torch.sum(predict > 0.5).item()
                scores.append(predict.cpu().detach())
            # print(count / len(testDataset))
            outputs += scores
            fakeScores = torch.cat(scores).numpy()

            printHist(realScores, fakeScores)
            print('auc: {:.2f}'.format(100 * calcAUC(realScores, fakeScores)))

            import _6_network_analysis.DecisionBoundary as DB
            features = torch.cat(features).numpy()
            labels = torch.cat(labels).numpy()
            outputs = torch.cat(outputs).numpy()
            DB.TSNEAndExecute(features, labels, outputs, fileName=str(epoch))

        if epoch % 1000 == 0:
            path = './result/model/stgcnext_gan/'
            if not os.path.exists(path):
                os.makedirs(path)
            torch.save(GenModel.state_dict(), path + 'gen{}.pkl'.format(epoch))
            torch.save(DisModel.state_dict(), path + 'dis{}.pkl'.format(epoch))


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
    import _1_dataloading.WR2021DataManager as WR2021
    import _1_dataloading.WR2023DataManager as WR2023
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    import _2_preprocessing.Difference as D
    import _2_preprocessing.GraphUtils as G
    import _3_processing.dataset.Dataset1D as Dataset

    # Load WR2021 dataset
    # seenData = WR2021.labeledFault([0, 1, 2, 3, 5])  # unusedSensor=['E1', 'E2', 'E3', 'E4']
    # seenData = [WR2021.serialize(data) for data in seenData]
    # seenData, rangeMin, rangeMax = N.rangeNormAll(seenData, -1, 1)
    # unseenData = WR2021.labeledFault(4)  # unusedSensor=['E1', 'E2', 'E3', 'E4']
    # unseenData = WR2021.serialize(unseenData[0])
    # unseenData = N.rangeNorm(unseenData, rangeMin, rangeMax)
    #
    # seenSamples = [MW.noOverLap(nData, 128) for nData in seenData]
    # seenSamples = [D.nOrderDiff(w, 4) for w in seenSamples]
    # unseenSamples = MW.noOverLap(unseenData, 128)
    # unseenSamples = D.nOrderDiff(unseenSamples, 4)
    #
    # seenDataset = Dataset.SDHandler(seenSamples)
    # trainDataset, testDataset = Dataset.split(seenDataset, 0.7, seed=19260817)
    # unseenDataset = Dataset.SDHandler([unseenSamples])
    # print(trainDataset.count())
    # print(testDataset.count())

    for unseenClass in range(1, 6):
        print(unseenClass)
        # unseenClass = 2
        seenClass = list(range(6))
        seenClass.remove(unseenClass)

        # Load WR2023 dataset
        # trainData = [WR2023.serialize(data) for data in WR2023.readTrain(seenClass)]
        # testData = [WR2023.serialize(data) for data in WR2023.readTest(seenClass)]
        # unseenData = [WR2023.serialize(data) for data in WR2023.readTest(unseenClass)]
        #
        # trainData, dataMin, dataMax = N.rangeNormAll(trainData, -1, 1)
        # testData = [N.rangeNorm(tData, dataMin, dataMax, -1, 1) for tData in testData]
        # unseenData = [N.rangeNorm(tData, dataMin, dataMax, -1, 1) for tData in unseenData]
        #
        # trainSamples = [MW.noOverLap(nData, 100) for nData in trainData]
        # testSamples = [MW.noOverLap(nData, 100) for nData in testData]
        # unseenSamples = [MW.noOverLap(nData, 100) for nData in unseenData]
        # trainSamples = [D.nOrderDiff(w, 4) for w in trainSamples]
        # testSamples = [D.nOrderDiff(w, 4) for w in testSamples]
        # unseenSamples = [D.nOrderDiff(w, 4) for w in unseenSamples]
        #
        # trainDataset = Dataset.SDHandler(trainSamples)
        # testDataset = Dataset.SDHandler(testSamples)
        # unseenDataset = Dataset.SDHandler(unseenSamples)

        # OR
        # Load WR2021 dataset
        seenData = [WR2021.serialize(data) for data in WR2021.labeledFault(seenClass)]
        unseenData = WR2021.serialize(WR2021.labeledFault(unseenClass)[0])

        seenData, dataMin, dataMax = N.rangeNormAll(seenData, -1, 1)
        unseenData = N.rangeNorm(unseenData, dataMin, dataMax, -1, 1)

        seenData = [MW.noOverLap(nData, 100) for nData in seenData]
        unseenData = MW.noOverLap(unseenData, 100)
        seenData = [D.nOrderDiff(w, 4) for w in seenData]
        unseenData = D.nOrderDiff(unseenData, 4)

        seenDataset = Dataset.SDHandler(seenData)
        trainDataset, testDataset = Dataset.split(seenDataset, 0.7, seed=19260817)
        unseenDataset = Dataset.SDHandler([unseenData])

        print(trainDataset.count())
        print(testDataset.count())
        print(unseenDataset.count())

        # step 1
        for _ in range(12):
            FEModel = trainFEModel(trainDataset, testDataset, trainEpoch=300, saveModel=True)
        # or
        # matrix = G.degreeNorm(WR2021.getAdjMatrix())
        # FEModel = STDGCN.STDGCN(18, 5, 8, matrix).cuda()
        # FEModel = STGCNeXt.STGCNeXt(18, 1, 8, matrix).cuda()
        # FEModel.load_state_dict(torch.load('./result/model/stgcnext/2/2-93.17.pkl'))

        # draw tsne
        # genTSNE(Dataset.merge(testDataset, unseenDataset), FEModel)

        # test through conf
        # confOSR(testDataset, unseenDataset, FEModel)

        # step 2
        # advTrain(trainDataset, testDataset, unseenDataset, FEModel, trainEpoch=4000)
