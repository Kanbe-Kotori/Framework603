import os
import torch
import torch.nn as nn

import _1_dataloading.WR603ADataManager as WR603A
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN
import _4_model.classifier.multichannel.STGCNeXt as STGCNeXt
import _4_model.classifier.multichannel.ModernTCN as ModernTCN
import _4_model.classifier.multichannel.DBL as DBL
import _7_visualization.ConfusionMatrix as CM


if __name__ == '__main__':

    GPU: bool = torch.cuda.is_available()

    fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    normalizedData, _, _ = N.rangeNormAll(fullData, -1, 1)

    # random split
    samples = [MW.noOverLap(nData, 128, 0, 0.7) + MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]
    samples = [D.nOrderDiff(w, 4) for w in samples]

    trainDataset = Dataset.Dataset1D()
    testDataset = Dataset.Dataset1D()
    for sample in samples:
        dataset = Dataset.SDHandler([sample])
        train, test = Dataset.split(dataset, 0.7, seed=19260817)
        trainDataset = Dataset.merge(trainDataset, train)
        testDataset = Dataset.merge(testDataset, test)

    # Or: Front 7 back 3
    # trainSamples = [MW.noOverLap(nData, 128, 0, 0.7) for nData in normalizedData]
    # testSamples = [MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]
    # # trainSamples = [D.nOrderDiff(w, 4) for w in trainSamples]
    # # testSamples = [D.nOrderDiff(w, 4) for w in testSamples]
    # trainDataset = Dataset.SDHandler(trainSamples)
    # testDataset = Dataset.SDHandler(testSamples)

    print(trainDataset.count())
    print(testDataset.count())

    trainDataLoader = trainDataset.getLoader(64)
    testDataLoader = testDataset.getLoader(64)

    for times in range(1, 10):
        adjMatrix = G.degreeNorm(WR603A.getAdjMatrix())
        model = STDGCN.STDGCN(18, 5, 6, adjMatrix)
        # model = DBL.CWCNN()
        # model = ModernTCN.ModernTCN(patchSize=8, patchStride=8, c_in=18)

        costFunc = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [80, 160, 240], gamma=0.5)

        if GPU:
            model.cuda()
            costFunc.cuda()

        model.train()
        for epoch in range(1, 301):
            correctCount, lossCount = 0, 0
            for (feature, label) in trainDataLoader:
                if GPU:
                    (feature, label) = (feature.cuda(), label.cuda())
                optimizer.zero_grad()
                modelOutputs = model(feature)
                loss = costFunc(modelOutputs, label)
                loss.backward()
                optimizer.step()
                (_, outputType) = torch.max(modelOutputs.data, 1)
                correctCount += torch.eq(outputType, label).sum().item()
                lossCount += loss
            # if epoch % 100 == 0:
            #     print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(trainDataset)))
            #     print('loss: {:.3f}'.format(lossCount))
            scheduler.step()

        filePath = './result/model/STDGCN'
        fileName = os.path.join(filePath, '{}.pkl'.format(times))
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        torch.save(model.state_dict(), fileName)

        model.eval()
        correctCount = 0
        confusionMatrix = torch.zeros(6, 6)
        for (feature, label) in testDataLoader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            modelOutputs = model(feature)
            (_, outputType) = torch.max(modelOutputs, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            confusionMatrix = CM.updateMatrix(outputType, labels=label, matrix=confusionMatrix)
        testAcc = correctCount / len(testDataset)
        print('test correct rate: {:.2f}%'.format(100 * testAcc))
        # print(confusionMatrix)
        CM.render(confusionMatrix, savePath='./render/cm_{}.png'.format(times), doNormalize=False)
