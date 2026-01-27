import numpy
import torch
import torch.nn as nn


class TimeBlock(nn.Module):
    def __init__(self, inChannel, outChannel, kernel_size=3):
        super(TimeBlock, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, padding))
        self.conv2 = nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, padding))

    def forward(self, x):
        """
        :param x: [BatchSize, Node, Length, Channel(Diff)]
        :return: [BatchSize, Node, Length, Channel]
        """
        x = x.permute(0, 3, 1, 2)  # [B, C, N, L]
        out = torch.mul((self.conv1(x)), torch.sigmoid(self.conv2(x)))
        return out.permute(0, 2, 3, 1)  # [B, N, L, C]


class STGCNBlock(nn.Module):
    """
    TBlock + SBlock + TBlock
    """
    def __init__(self, inChannel, sChannel, outChannel, numNode):
        super(STGCNBlock, self).__init__()
        self.tBlock1 = TimeBlock(inChannel=inChannel, outChannel=outChannel)
        self.sBlockTheta = nn.Parameter(torch.FloatTensor(outChannel, sChannel))
        self.tBlock2 = TimeBlock(inChannel=sChannel, outChannel=outChannel)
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


class STDGCN(nn.Module):
    """
    https://arxiv.org/abs/1709.04875v3
    """

    def __init__(self, numNode, inChannel, numClass, matrix):
        super(STDGCN, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()

        self.block1 = STGCNBlock(inChannel, 32, 32, numNode)
        self.block2 = STGCNBlock(32, 64, 64, numNode)
        self.block3 = TimeBlock(inChannel=64, outChannel=16)

        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Flatten()
        )
        # Note: This is equivalent to one layer FC.
        self.fc = nn.Linear(numNode * 16, 512)
        self.output = nn.Linear(512, numClass)

    def forward(self, x, diffed=True):
        """
        :param x: [Batch, Node, Length, Diff] or [Batch, Node, Length]
        :param diffed: whether x has already been differentiated
        :return: numClass
        """
        if not diffed:
            B, N, L = x.shape
            diffs = [x]
            cur = x
            for _ in range(4):
                cur = torch.diff(cur, dim=-1).cuda()
                diffs.append(torch.cat([cur, torch.zeros(B, N, L - cur.shape[-1], dtype=x.dtype).cuda()], dim=-1))
            x = torch.stack(diffs, dim=-1)
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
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


class STDGCN_RNN(nn.Module):

    def __init__(self, numNode, inChannel, numClass, matrix, length=128):
        super(STDGCN_RNN, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()

        self.block1 = STGCNBlock(inChannel, 32, 32, numNode)
        self.block2 = STGCNBlock(32, 64, 64, numNode)
        self.block3 = nn.LSTM(input_size=18*64, hidden_size=64, num_layers=1, bidirectional=True, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(length),
        )
        self.pooling = lambda x, dim: torch.mean(x, dim)
        self.output = nn.Linear(64, numClass)

    def forward(self, x):
        """
        :param x: [Batch, Node, Length, Diff]
        :return: numClass
        """
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        """
        :param x: [Batch, Node, Length, Diff]
        :return: feature before output layer.
        """
        x = self.block1(x, self.matrix)
        x = self.block2(x, self.matrix)
        x = x.permute([0, 2, 3, 1]).reshape([x.shape[0], -1, 18 * 64])
        x, _ = self.block3(x)
        x = self.fc(x)
        z = self.pooling(x, dim=1)
        return z


if __name__ == '__main__':
    import _1_dataloading.WR2021DataManager as WR2021
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    import _2_preprocessing.Difference as D
    import _2_preprocessing.GraphUtils as G
    import _3_processing.dataset.Dataset1D as Dataset

    GPU: bool = torch.cuda.is_available()

    # Generate dataset from raw data
    fullData = [WR2021.serialize(data) for data in WR2021.readAll()]
    normalizedData, _, _ = N.rangeNormAll(fullData, -1, 1)

    samples = [MW.noOverLap(nData, 100) for nData in normalizedData]
    samples = [D.nOrderDiff(w, 4) for w in samples]
    dataset = Dataset.SDHandler(samples)

    trainDataset, testDataset = Dataset.split(dataset, 0.7)
    # print(trainDataset.count())
    # print(testDataset.count())

    # Or: Directly read processed data
    # trainSamples = numpy.load('../../_0_rawdata/WR2021_processed/x_train.npy')
    # testSamples = numpy.load('../../_0_rawdata/WR2021_processed/x_test.npy')
    #
    # trainSamples = [D.nOrderDiffSingle(x, 4) for x in trainSamples]
    # testSamples = [D.nOrderDiffSingle(x, 4) for x in testSamples]
    #
    # trainLabels = numpy.load('../../_0_rawdata/WR2021_processed/y_train.npy')
    # testLabels = numpy.load('../../_0_rawdata/WR2021_processed/y_test.npy')
    #
    # trainDataset = Dataset.NdarrayHandler(list(zip(trainSamples, trainLabels)), False)
    # testDataset = Dataset.NdarrayHandler(list(zip(testSamples, testLabels)), False)
    # print(trainDataset.count())
    # print(testDataset.count())

    trainDataLoader = trainDataset.getLoader(64)
    testDataLoader = testDataset.getLoader(64)

    adjMatrix = G.degreeNorm(WR2021.getAdjMatrix())
    model = STDGCN(18, 5, 6, adjMatrix)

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
