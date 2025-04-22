import os

import matplotlib.pyplot as plt
import seaborn as sb
import torch


def render(matrix: torch.Tensor, doNormalize: bool = True, savePath=None):
    """
    Render the confusion matrix.

    :param matrix: the confusion matrix.
    :param doNormalize: whether do normalize.
    :param savePath: save path for the rendered image, None for directly display without saving.
    :return: nil
    """
    if doNormalize:
        matrix = normalize(matrix)
    sb.set(rc={"font.sans-serif": 'Times New Roman'})
    sb.set(rc={"font.size": 12})
    plt.figure(figsize=[10, 8])
    vmin = 0 if doNormalize else matrix.min().item()
    vmax = 1 if doNormalize else matrix.max().item()
    cm = sb.heatmap(matrix, annot=True, fmt=".2f", cmap='Blues', vmin=vmin, vmax=vmax)
    cm.set_xlabel("True label", fontsize=24)
    cm.set_ylabel("Predicted label", fontsize=24)
    cm.collections[0].colorbar.ax.tick_params(labelsize=24)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    if savePath is None:
        plt.show()
    else:
        if not os.path.exists(os.path.dirname(savePath)):
            os.makedirs(os.path.dirname(savePath))
        plt.savefig(savePath)


def updateMatrix(preds, labels, matrix):
    """
    Update the confusion matrix from each batch.

    :param preds: predicted labels
    :param labels: real labels
    :param matrix: matrix to be updated
    :return: matrix
    """
    for p, t in zip(preds, labels):
        matrix[p, t] += 1
    return matrix


def normalize(matrix):
    actualNum = torch.sum(matrix, dim=0)
    actualNum[actualNum == 0] = 1e-8
    matrix = matrix / actualNum
    return matrix


if __name__ == '__main__':
    import _1_dataloading.CWRUDataManager as CWRU
    import _2_preprocessing.MovingWindow as MW
    import _3_processing.dataset.Dataset1D as Dataset
    import _4_model.classifier.ResNet1D as ResNet

    fullData = [CWRU.serializeDE(cwru) for cwru in CWRU.general12kSet(1)]
    trainData = [MW.noOverLap(data, 512, 0, 0.7) for data in fullData]
    testData = [MW.noOverLap(data, 512, 0.7, 1) for data in fullData]

    trainDataset = Dataset.SDHandler(trainData)
    testDataset = Dataset.SDHandler(testData)
    print(trainDataset.count())
    print(testDataset.count())
    trainDataLoader = trainDataset.getLoader(64)
    testDataLoader = testDataset.getLoader(64)

    GPU: bool = torch.cuda.is_available()
    model = ResNet.resnet18_1d(1, 10)
    costFunc = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())  # torch.optim.SGD(model.parameters(), lr=0.01)
    if GPU:
        model.cuda()
        costFunc.cuda()

    for epoch in range(1, 51):
        correctCount = 0
        for (feature, label) in trainDataLoader:
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            predLabel = model(feature)
            loss = costFunc(predLabel, label)
            loss.backward()
            optimizer.step()
            (_, outputType) = torch.max(predLabel.data, 1)
            correctCount += torch.eq(outputType, label).sum().item()
        print(str(epoch) + ' epoch correct rate:' + str(100 * correctCount / len(trainDataset)) + '%')

    model.eval()

    correctCount = 0
    confusionMatrix = torch.zeros(10, 10)
    for (feature, label) in testDataLoader:
        if GPU:
            (feature, label) = (feature.cuda(), label.cuda())
        predLabel = model(feature)
        (_, outputType) = torch.max(predLabel.data, 1)
        correctCount += torch.eq(outputType, label).sum().item()
        confusionMatrix = updateMatrix(outputType, labels=label, matrix=confusionMatrix)
    rate = 100 * correctCount / len(testDataset)
    print('test correct rate:' + str(rate))
    print(confusionMatrix)

    render(confusionMatrix, savePath='./render/cm.png')
