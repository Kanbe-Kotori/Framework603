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
        lfs = torch.einsum("bij,bjlm->bilm", matrix, t1)
        s = nn.functional.relu(torch.matmul(lfs, self.sBlockTheta))
        t2 = self.tBlock2(s) + res.permute(0, 2, 3, 1)
        return self.BN(t2)


class STDGCN_LLM(nn.Module):
    def __init__(self, numNode, inChannel, numClass):
        super(STDGCN_LLM, self).__init__()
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

    def forward(self, x, matrix):
        """
        :param x: [Batch, Node, Length, Diff]
        :param matrix: [Batch, Node, Node]
        :return: numClass
        """
        z = self.latent(x, matrix)
        return self.output(z)

    def latent(self, x, matrix):
        """
        :param x: [Batch, Node, Length, Diff]
        :param matrix: [Batch, Node, Node]
        :return: feature before output layer.
        """
        x = self.block1(x, matrix)
        x = self.block2(x, matrix)
        x = self.block3(x)
        x = self.pooling(x)
        z = self.fc(x)
        return z


class STDGCN_ablation(nn.Module):
    def __init__(self, numNode, inChannel, numClass):
        super(STDGCN_ablation, self).__init__()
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

    def forward(self, x, matrix):
        """
        :param x: [Batch, Node, Length, Diff]
        :param matrix: [Batch, Node, Node]
        :return: numClass
        """
        z = self.latent(x, matrix)
        return self.output(z)

    def latent(self, x, matrix):
        """
        :param x: [Batch, Node, Length, Diff]
        :param matrix: [Batch, Node, Node]
        :return: feature before output layer.
        """
        matrix = torch.tensor(G.degreeNorm(WR603A.getAdjMatrix()), dtype=torch.float).unsqueeze(0).repeat(x.shape[0], 1, 1).cuda()
        x = self.block1(x, matrix)
        x = self.block2(x, matrix)
        x = self.block3(x)
        x = self.pooling(x)
        z = self.fc(x)
        return z


if __name__ == '__main__':
    import _1_dataloading.WR603ADataManager as WR603A
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    import _2_preprocessing.Difference as D
    import _2_preprocessing.GraphUtils as G
    import _3_processing.dataset.Dataset1DWithMetadata as Dataset

    GPU: bool = torch.cuda.is_available()

    fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    normalizedData, _, _ = N.rangeNormAll(fullData, -1, 1)

    # random split
    # samples = [MW.noOverLap(nData, 100) for nData in normalizedData]
    # samples = [D.nOrderDiff(w, 4) for w in samples]
    # dataset = Dataset.SDHandler(samples)
    # trainDataset, testDataset = Dataset.split(dataset, 0.7)

    # Or: Front 7 back 3
    trainSamples = [MW.noOverLap(nData, 128, 0, 0.7) for nData in normalizedData]
    testSamples = [MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]
    trainSamples = [D.nOrderDiff(w, 4) for w in trainSamples]
    testSamples = [D.nOrderDiff(w, 4) for w in testSamples]

    trainMetaData = []
    testMetaData = []
    for i in range(6):
        trainMetaFile = './llm_output/deepseek v3/prior/train_{}.npy'.format(i)
        testMetaFile = './llm_output/deepseek v3/prior/test_{}.npy'.format(i)
        trainMetaData.append(G.degreeNormAll(numpy.load(trainMetaFile)))
        testMetaData.append(G.degreeNormAll(numpy.load(testMetaFile)))

    trainDataset = Dataset.Dataset1DWithMetadata()
    testDataset = Dataset.Dataset1DWithMetadata()

    for sample in trainSamples:
        trainDataset = Dataset.merge(trainDataset, Dataset.SDHandler(sample, trainMetaData[sample.label]))
    for sample in testSamples:
        testDataset = Dataset.merge(testDataset, Dataset.SDHandler(sample, testMetaData[sample.label]))

    print(trainDataset.count())
    print(testDataset.count())

    trainDataLoader = trainDataset.getLoader(64)
    testDataLoader = testDataset.getLoader(64)

    for times in range(10):
        model = STDGCN_LLM(18, 5, 6)

        costFunc = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [80, 160, 240], gamma=0.5)

        if GPU:
            model.cuda()
            costFunc.cuda()

        model.train()
        for epoch in range(1, 301):
            correctCount, lossCount = 0, 0
            for (feature, label, matrix) in trainDataLoader:
                if GPU:
                    (feature, label, matrix) = (feature.cuda(), label.cuda(), matrix.cuda())
                optimizer.zero_grad()
                modelOutputs = model(feature, matrix)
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

        model.eval()
        correctCount = 0
        for (feature, label, matrix) in testDataLoader:
            if GPU:
                (feature, label, matrix) = (feature.cuda(), label.cuda(), matrix.cuda())
            modelOutputs = model(feature, matrix)
            (_, outputType) = torch.max(modelOutputs, 1)
            correctCount += torch.eq(outputType, label).sum().item()
        testAcc = correctCount / len(testDataset)
        print('test correct rate: {:.2f}%'.format(100 * testAcc))
