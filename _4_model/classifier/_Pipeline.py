import torch
import torch.nn as nn

import _1_dataloading.PT500DataManager as PT500
import _1_dataloading.PT500CDataManager as PT500C
import _2_preprocessing.MovingWindow as M
import _3_processing.dataset.Dataset1D as D
import _4_model.classifier.Classifier1D as C
import _7_visualization.ConfusionMatrix as CM

GPU = torch.cuda.is_available()

model = C.WDCNN512(faultType=16)

allData = [PT500.serialize(pt500) for pt500 in PT500C.genericSet(3)]
trainData = [M.fixedNumber(data, 512, 800, 0, 0.8) for data in allData]
testData = [M.fixedNumber(data, 512, 200, 0.8, 1) for data in allData]

trainDataset = D.SDHandler(trainData)
testDataset = D.SDHandler(testData)
trainLoader = trainDataset.getLoader(64)
testLoader = testDataset.getLoader(64)

costFunc = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())

if GPU:
    model.cuda()
    costFunc.cuda()

model.train()
for epoch in range(1, 501):
    correctCount, lossCount = 0, 0
    for (feature, label) in trainLoader:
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
    if epoch % 10 == 0:
        print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(trainDataset)))
        print('loss: {:.3f}'.format(lossCount))
    # scheduler.step()

model.eval()
correctCount = 0
confusionMatrix = torch.zeros(16, 16)
for (feature, label) in testLoader:
    if GPU:
        (feature, label) = (feature.cuda(), label.cuda())
    modelOutputs = model(feature)
    (_, outputType) = torch.max(modelOutputs, 1)
    correctCount += torch.eq(outputType, label).sum().item()
    CM.updateMatrix(outputType, labels=label, matrix=confusionMatrix)
testAcc = correctCount / len(testDataset)
print('test correct rate: {:.2f}%'.format(100 * testAcc))
CM.render(confusionMatrix)
