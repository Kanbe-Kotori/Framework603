import os

import numpy
import torch
import torch.nn as nn


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class TimeBlock(nn.Module):
    def __init__(self, channel, length, kernel_size=7, dropRate=0.5):
        super(TimeBlock, self).__init__()
        padding = (kernel_size - 1) // 2

        self.gamma = nn.Parameter(1e-6 * torch.ones(channel), requires_grad=True)
        self.dwConv = nn.Conv2d(channel, channel, (1, kernel_size), padding=(0, padding), groups=channel)
        self.norm = nn.LayerNorm([channel, 18, length])
        self.pwConv = nn.Sequential(
            nn.Linear(channel, 4 * channel),
            nn.GELU(),
            nn.Linear(4 * channel, channel)
        )
        self.dropPath = nn.Identity()
        if dropRate > 0.:
            self.dropPath = DropPath(dropRate)

    def forward(self, x):
        """
        :param x: [BatchSize, Node, Length, Channel]
        :return: [BatchSize, Node, Length, Channel]
        """
        identity = x
        x = x.permute(0, 3, 1, 2)  # [B, C, N, L]
        x = self.dwConv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)  # [B, N, L, C]
        x = self.pwConv(x)
        x = self.gamma * x
        x = self.dropPath(x) + identity
        return x


class STGCNBlock(nn.Module):
    """
    TBlock + SBlock + TBlock
    """
    def __init__(self, inChannel, outChannel, numNode, length):
        super(STGCNBlock, self).__init__()
        self.tBlock1 = TimeBlock(inChannel, length)
        self.sBlockTheta = nn.Parameter(torch.FloatTensor(inChannel, outChannel))
        self.tBlock2 = TimeBlock(outChannel, length)
        self.BN = nn.BatchNorm2d(numNode)
        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(inChannel, outChannel, 1, 1, 0),
                nn.BatchNorm2d(outChannel),
            )

        stdV = 1. / numpy.sqrt(self.sBlockTheta.shape[1])
        self.sBlockTheta.data.uniform_(-stdV, stdV)

    def forward(self, x, matrix):
        """
        :param x: [BatchSize, Node, Length, Channel(inChannel)]
        :param matrix: normalized adjacency matrix.
        :return: [BatchSize, Node, Length, Channel(outChannel)]
        """

        res = self.residual(x.permute(0, 3, 1, 2))
        t1 = self.tBlock1(x)
        lfs = torch.einsum("ij,jklm->kilm", [matrix, t1.permute(1, 0, 2, 3)])
        s = nn.functional.relu(torch.matmul(lfs, self.sBlockTheta))
        t2 = self.tBlock2(s) + res.permute(0, 2, 3, 1)
        return self.BN(t2)


class STGCNeXt(nn.Module):

    def __init__(self, numNode, inChannel, numClass, matrix):
        super(STGCNeXt, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()

        length = 100
        self.conv1 = nn.Sequential(
            nn.Conv2d(inChannel, 16, (1, 5), padding=(0, 2)),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.block1 = STGCNBlock(16, 16, numNode, length)

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, (1, 2), stride=(1, 2)),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        length //= 2
        self.block2 = STGCNBlock(32, 32, numNode, length)

        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, (1, 2), stride=(1, 2)),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        length //= 2
        self.block3 = STGCNBlock(64, 64, numNode, length)

        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Flatten()
        )
        self.fc = nn.Linear(numNode * 64, 512)
        self.output = nn.Linear(512, numClass)

    def forward(self, x):
        """
        :param x: [Batch, Node, Length, Diff]
        :return: numClass
        """
        x = x.permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block1(x, self.matrix)

        x = x.permute(0, 3, 1, 2)
        x = self.conv2(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block2(x, self.matrix)

        x = x.permute(0, 3, 1, 2)
        x = self.conv3(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block3(x, self.matrix)

        x = self.pooling(x)
        z = self.fc(x)
        return self.output(z)

    def outputFeature(self, x):
        """
        :param x: [Batch, Node, Length, Diff]
        :return: feature before output layer.
        """
        x = self.block1(x, self.matrix)
        x = self.block2(x, self.matrix)
        x = self.block3(x)
        x = self.pooling(x)
        z = self.fc(x)
        return z


if __name__ == '__main__':
    import _1_dataloading.WR2021DataManager as WR2021
    import _1_dataloading.WR2023DataManager as WR2023
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    import _2_preprocessing.Difference as D
    import _2_preprocessing.GraphUtils as G
    import _3_processing.dataset.Dataset1D as Dataset
    import _4_model.classifier.STDGCN as STDGCN

    GPU: bool = torch.cuda.is_available()

    trainData = [WR2023.serialize(data) for data in WR2023.readTrain()]
    testData = [WR2023.serialize(data) for data in WR2023.readTest()]

    dataMin, dataMax = WR2023.getDataRange()
    trainData = [N.rangeNorm(tData, dataMin, dataMax, -1, 1) for tData in trainData]
    testData = [N.rangeNorm(tData, dataMin, dataMax, -1, 1) for tData in testData]

    trainSamples = [MW.noOverLap(nData, 100) for nData in trainData]
    testSamples = [MW.noOverLap(nData, 100) for nData in testData]
    # trainSamples = [D.nOrderDiff(w, 4) for w in trainSamples]
    # testSamples = [D.nOrderDiff(w, 4) for w in testSamples]

    trainDataset = Dataset.SDHandler(trainSamples)
    testDataset = Dataset.SDHandler(testSamples)

    print(trainDataset.count())
    print(testDataset.count())

    # trainSamples = numpy.load('../../_0_rawdata/WR2023_processed/x_train.npy')
    # testSamples = numpy.load('../../_0_rawdata/WR2023_processed/x_test.npy')
    #
    # trainSamples = [D.nOrderDiffSingle(x, 4) for x in trainSamples]
    # testSamples = [D.nOrderDiffSingle(x, 4) for x in testSamples]
    #
    # trainLabels = numpy.load('../../_0_rawdata/WR2023_processed/y_train.npy')
    # testLabels = numpy.load('../../_0_rawdata/WR2023_processed/y_test.npy')
    #
    # trainDataset = Dataset.NdarrayHandler(list(zip(trainSamples, trainLabels)), False)
    # testDataset = Dataset.NdarrayHandler(list(zip(testSamples, testLabels)), False)
    # print(trainDataset.count())
    # print(testDataset.count())

    adjMatrix = G.degreeNorm(WR2021.getAdjMatrix())
    model = STGCNeXt(18, 1, 8, adjMatrix)
    # model = STDGCN.STDGCN(18, 5, 8, adjMatrix)

    # model.load_state_dict(torch.load('./stgcnext/4/300_93.17.pkl'))

    costFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [80, 160, 240], gamma=0.5)

    if GPU:
        model.cuda()
        costFunc.cuda()

    for epoch in range(1, 301):
        model.train()
        correctCount, lossCount = 0, 0
        for (feature, label) in trainDataset.getLoader(64):
            if GPU:
                (feature, label) = (feature.cuda(), label.cuda())
            optimizer.zero_grad()
            if feature.ndim == 3:
                feature = feature.unsqueeze(3)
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

            model.eval()
            correctCount = 0
            for (feature, label) in testDataset.getLoader(64):
                if GPU:
                    (feature, label) = (feature.cuda(), label.cuda())
                if feature.ndim == 3:
                    feature = feature.unsqueeze(3)
                modelOutputs = model(feature)
                (_, outputType) = torch.max(modelOutputs, 1)
                correctCount += torch.eq(outputType, label).sum().item()
            testAcc = correctCount / len(testDataset)
            print('test correct rate: {:.2f}%'.format(100 * testAcc))

            times = 0
            path = './stgcnext/{}'.format(times)
            if not os.path.exists(path):
                os.makedirs(path)
            torch.save(model.state_dict(), path + '/{}_{:.2f}.pkl'.format(epoch, 100 * testAcc))
        # scheduler.step()
