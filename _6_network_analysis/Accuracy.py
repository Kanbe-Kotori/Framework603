import torch
import torch.nn as nn

GPU: bool = torch.cuda.is_available()


def execute(trainDataset, testDataset, clsModel: nn.Module, trainEpoch, batchSize=64, lr=1e-3):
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

    correctCount = 0
    for (feature, label) in testLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = clsModel(feature)
        (_, outputType) = torch.max(modelOutputs.data, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    testAcc = correctCount / len(testDataset)
    return testAcc
