import torch
import torch.nn as nn
import _4_model.classifier.Classifier1D as Classifier

GPU: bool = torch.cuda.is_available()


def trainAndTest(trainDataset, testDataset, clsModel: nn.Module, trainEpoch):
    trainLoader = trainDataset.getLoader(64)
    testLoader = testDataset.getLoader(64)

    costFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(clsModel.parameters(), lr=0.001)

    if GPU:
        clsModel.cuda()
        costFunc.cuda()

    for epoch in range(1, trainEpoch + 1):
        correctCount, lossCount = 0, 0
        for (feature, label) in trainLoader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            modelOutputs = clsModel(feature)
            loss = costFunc(modelOutputs, label)
            loss.backward()
            optimizer.step()
            (_, outputType) = torch.max(modelOutputs.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            lossCount += loss
        if epoch % 10 == 0:
            print('epoch ' + str(epoch) + ' correct rate:' + str(100 * correctCount / len(trainDataset)) + '%')

    clsModel.eval()

    correctCount = 0
    for (feature, label) in testLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = clsModel(feature)
        (_, outputType) = torch.max(modelOutputs.data, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    testAcc = correctCount / len(testDataset)
    return testAcc


def execute(realDataset, genDataset):
    clsModel = Classifier.WDCNN512()
    print('gan-train')
    print(trainAndTest(genDataset, realDataset, clsModel, 200))
    print('gan-test')
    print(trainAndTest(realDataset, genDataset, clsModel, 200))

