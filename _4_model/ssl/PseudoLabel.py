import os

import numpy
import torch
import torch.utils.data.dataset as dataset
import _1_dataloading.CWRUDataManager as CWRU
import _1_dataloading.PT500DataManager as PT500
import _2_preprocessing.MovingWindow as M
import _3_processing.dataset.Dataset1D as Dataset1D
import _4_model.classifier.Classifier1D as Classifier
import _4_model.classifier.ResNet1D as ResNet


GPU: bool = torch.cuda.is_available()


def semiTrain(dataset1, dataset2):
    model = Classifier.WDCNN512()
    costFunc = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())
    if GPU:
        model.cuda()
        costFunc.cuda()

    for semi in range(5):
        print('semi turn {}, data num: {}, rest extend num: {}'.format(semi, len(dataset1), len(dataset2)))
        dataloader = dataset1.getLoader(20)
        model.train()
        totalEpoch = 100 if semi == 0 else 50
        for epoch in range(1, totalEpoch + 1):
            lossCount, correctCount = 0, 0
            for (feature, label) in dataloader:
                if GPU:
                    (feature, label) = (feature.cuda(), label.cuda())
                optimizer.zero_grad()
                modelInputs = feature.reshape(feature.shape[0], 1, -1)
                modelOutputs = model(modelInputs)
                loss = costFunc(modelOutputs, label)
                lossCount += loss
                loss.backward()
                optimizer.step()
                (_, outputType) = torch.max(modelOutputs.data, 1)
                correctCount += torch.eq(outputType, label).sum().item()
            # if epoch % 100 == 0:
            #     print('epoch {} correct rate: {:.3f}%'.format(epoch, correctCount / len(dataset1) * 100))
            #     print('aver loss: {:.3f}'.format(lossCount / len(dataloader)))

        model.eval()
        calcAccuracy(model, testData)
        threshold = 0.95
        listI = []
        correctCount, pseuCorrectCount = 0, 0
        for i in range(len(dataset2)):
            feature, label = dataset2.__getitem__(i)
            if GPU:
                feature = feature.cuda()
            modelInputs = feature.reshape(1, 1, -1)
            modelOutputs = model(modelInputs).squeeze().detach()
            predictLabel = torch.argmax(modelOutputs).item()
            if predictLabel == label:
                correctCount += 1
            if torch.max(torch.softmax(modelOutputs, dim=0)) > threshold:
                listI.append(i)
                dataset1.listData.append((feature.cpu(), predictLabel))
                if label == predictLabel:
                    pseuCorrectCount += 1
        if len(dataset2) > 0:
            print('pseudo total correct rate: {:.3f}%'.format(100 * correctCount / len(dataset2)))
        if len(listI) > 0:
            print('pseudo confident num: {}, correct rate: {:.3f}%'.format(len(listI), 100 * pseuCorrectCount / len(listI)))
        else:
            print('pseudo confident num: 0')
        dataset2 = dataset.Subset(dataset2, list(set(range(len(dataset2))) - set(listI)))
    return model


def calcAccuracy(classifier, testDataset):
    correctCount = 0
    dataloader = testDataset.getLoader(20)
    for (feature, label) in dataloader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        modelInputs = feature.reshape(feature.shape[0], 1, -1)
        modelOutputs = classifier(modelInputs)
        (_, outputType) = torch.max(modelOutputs.data, 1)
        correctCount += torch.eq(outputType, label).sum().item()
    print('test correct rate: {:.3f}%'.format(correctCount / len(testDataset) * 100))


if __name__ == '__main__':
    for number in [10, 20, 30, 40]:
        allData = [PT500.serialize(data) for data in PT500.genericSet(1600)]
        dataLabeled, dataUnlabeled, dataTest = [], [], []
        print(number)
        for singleFaultData in allData:
            dataTrain = M.fixedNumber(singleFaultData, 512, 800, 0, 0.8)
            dataLabeled.append((numpy.vstack(dataTrain.data[:number]), singleFaultData.label))
            dataUnlabeled.append((numpy.vstack(dataTrain.data[number:]), singleFaultData.label))
            dataTest.append(M.fixedNumber(singleFaultData, 512, 200, 0.8, 1))

        for times in range(10):
            print(times)
            trainData = Dataset1D.NdarrayHandler(dataLabeled)
            extendData = Dataset1D.NdarrayHandler(dataUnlabeled)
            testData = Dataset1D.SDHandler(dataTest)
            WDCNN = semiTrain(trainData, extendData)
            WDCNN.eval()
            calcAccuracy(WDCNN, testData)
