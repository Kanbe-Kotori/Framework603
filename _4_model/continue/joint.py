import torch

import _1_dataloading.WR603RDataManager as WR603R
import _2_preprocessing.Normalization as N
import _2_preprocessing.MovingWindow as MW
import _2_preprocessing.Difference as D
import _2_preprocessing.GraphUtils as G
import _3_processing.dataset.Dataset1D as Dataset
import _4_model.classifier.multichannel.STDGCN as STDGCN

GPU: bool = torch.cuda.is_available()

if __name__ == '__main__':
    rawData = WR603R.labeledFault(["normal", "falan", "gunziguding", "gunzimosun", "gunziqueshi", "tanhuang2",
                                   "xuangua", "gunzikasi_rightback", "gunziqueshi_rightback", "falan_2mm", "tanhuang"], 0)
    fullData = [WR603R.serialize(data) for data in rawData]
    normalizedData, _, _ = N.rangeNormAll(fullData, -1, 1)

    samples = [MW.noOverLap(nData, 100) for nData in normalizedData]
    samples = [D.nOrderDiff(w, 4) for w in samples]
    dataset = Dataset.SDHandler(samples)

    trainDataset, testDataset = Dataset.split(dataset, 0.7)
    # print(trainDataset.count())
    # print(testDataset.count())

    trainDataLoader = trainDataset.getLoader(64)
    testDataLoader = testDataset.getLoader(64)

    adjMatrix = G.degreeNorm(WR603R.getAdjMatrix())
    model = STDGCN.STDGCN(18, 5, 11, adjMatrix)

    costFunc = torch.nn.CrossEntropyLoss()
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
        if epoch % 100 == 0:
            print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(trainDataset)))
            print('loss: {:.3f}'.format(lossCount))
        scheduler.step()

    model.eval()
    correctCount = 0
    for (feature, label) in testDataLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelOutputs = model(feature)
        (_, outputType) = torch.max(modelOutputs, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    testAcc = correctCount / len(testDataset)
    print('test correct rate: {:.2f}%'.format(100 * testAcc))
