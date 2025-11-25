import os

import numpy
import torch
import torch.nn as nn

import _1_dataloading.WR603ADataManager as WR603A
import _1_dataloading.ToyCarDataManager as T
import _1_dataloading.WR2021DataManager as WR2021
import _1_dataloading.WR2023DataManager as WR2023
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN
import _4_model.classifier.multichannel.STGCNeXt as STGCNeXt
import _4_model.classifier.Transformer as Transformer
import _4_model.classifier.PatchTST as PatchTST
import _4_model.classifier.TimesNet as TimesNet
import _4_model.classifier.TimeMixer as TimeMixer
import _4_model.classifier.Nonstationary_Transformer as NTransformer
import _4_model.classifier.iTransformer as iTransformer
import _4_model.classifier.Crossformer as Crossformer
import _4_model.classifier.Liconvformer as Liconvformer
import _4_model.classifier.ResNet1D as ResNet
import _4_model.classifier.multichannel.FCSTGNN_fail as FCSTGNN
import _4_model.classifier.multichannel.DBL as DBL
import _6_network_analysis.TSNE as TSNE
import _7_visualization.ConfusionMatrix as CM

if __name__ == '__main__':

    GPU: bool = torch.cuda.is_available()

    # fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    # fullData = [T.serialize(data) for data in T.readAll()]
    fullData = [WR2021.serialize(data) for data in WR2021.readAll()]
    # normalizedData = [N.zNorm(data) for data in fullData]
    # normalizedData = N.zNormAll(fullData)
    normalizedData, dataMin, dataMax = N.rangeNormAll(fullData, -1, 1)

    # random split
    # samples = [MW.noOverLap(nData, 128, 0, 0.7) + MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]
    # samples = [D.nOrderDiff(w, 4) for w in samples]
    samples = [MW.noOverLap(nData, 128, 0, 1) for nData in normalizedData]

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

    confusionMatrix = torch.zeros(8, 8)
    for modelName in ['Timesnet', 'PatchTST168', 'CWCNN', 'LiconvFormer', 'FCSTGNN168']:
        for times in range(12):
            adjMatrix = G.degreeNorm(WR2021.getAdjMatrix())
            model = None
            if modelName == 'Timesnet':
                model = TimesNet.Model(numNode=18, numClass=6)
            elif modelName == 'PatchTST168':
                model = PatchTST.Model(numNode=18, numClass=6)
            elif modelName == 'CWCNN':
                model = DBL.CWCNN(outputType=6)
            elif modelName == 'LiconvFormer':
                model = Liconvformer.Liconvformer(18, 6)
            elif modelName == 'FCSTGNN168':
                model = FCSTGNN.FCSTGNN(patchSize=16, numNode=18, numClass=6)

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

            filePath = 'result/model/WR2021/{}'.format(modelName)
            fileName = os.path.join(filePath, '{}.pkl'.format(times))
            if not os.path.exists(filePath):
                os.makedirs(filePath)
            torch.save(model.state_dict(), fileName)
            # model.load_state_dict(torch.load(fileName))
            model.eval()
            correctCount = 0
            # confusionMatrix = torch.zeros(8, 8)
            # featureList, labelList = [], []
            for (feature, label) in testDataLoader:
                # labelList.append(label)
                if GPU:
                    (feature, label) = (feature.cuda(), label.cuda())
                modelOutputs = model(feature)
                (_, outputType) = torch.max(modelOutputs, 1)
                correctCount += torch.eq(outputType, label).sum().item()
                # confusionMatrix = CM.updateMatrix(outputType, labels=label, matrix=confusionMatrix)
                # featureList.append(model.latent(feature).detach().cpu())
            testAcc = correctCount / len(testDataset)
            print('test correct rate: {:.2f}%'.format(100 * testAcc))
            # CM.render(confusionMatrix, savePath='./render/cm_{}.png'.format(times), doNormalize=False)
            # featureList = numpy.vstack(featureList)
            # labelList = numpy.concatenate(labelList)
            # TSNE.execute(featureList, labelList)
        # torch.set_printoptions(precision=4, sci_mode=False)
        # print(confusionMatrix)
