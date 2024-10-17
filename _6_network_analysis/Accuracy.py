import torch
import torch.nn as nn
import _7_visualization.ConfusionMatrix as CM

GPU: bool = torch.cuda.is_available()


def execute(trainDataset, testDataset, clsModel: nn.Module, trainEpoch, batchSize=64, lr=1e-3, faultType=None):
    trainLoader = trainDataset.getLoader(batchSize)
    testLoader = testDataset.getLoader(batchSize)

    costFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(clsModel.parameters(), lr=lr)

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
        # if epoch % 100 == 0:
        #     print('epoch ' + str(epoch) + ' correct rate:' + str(100 * correctCount / len(trainDataset)) + '%')

    clsModel.eval()

    if faultType is None:
        faultType = len(testDataset.getLabels())
    cm = torch.zeros(faultType, faultType)

    correctCount = 0
    for (feature, label) in testLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = clsModel(feature)
        (_, outputType) = torch.max(modelOutputs.data, 1)
        correctCount += torch.eq(outputType, label).sum().item()
        cm = CM.updateMatrix(outputType, labels=label, matrix=cm)
    testAcc = correctCount / len(testDataset)
    return testAcc, cm
