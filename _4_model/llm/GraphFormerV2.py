import os
import numpy
import torch
import torch.nn as nn


class GCN(nn.Module):
    def __init__(self, inChannel, outChannel):
        super(GCN, self).__init__()
        self.theta = nn.Parameter(torch.FloatTensor(inChannel, outChannel))
        stdV = 1. / numpy.sqrt(self.theta.shape[1])
        self.theta.data.uniform_(-stdV, stdV)

    def forward(self, x, matrix):
        """
        :param x: [BatchSize, Node, Length, Channel(Diff)]
        :return: [BatchSize, Node, Length, Channel]
        """
        x = torch.einsum("bij,bjlm->bilm", matrix, x)
        x = nn.functional.relu(torch.matmul(x, self.theta))
        return x


class GAT(nn.Module):
    def __init__(self, inChannel, outChannel):
        super(GAT, self).__init__()
        self.inChannel = inChannel
        self.outChannel = outChannel

        self.W = nn.Linear(inChannel, outChannel, bias=False)
        self.attn = nn.Linear(2 * outChannel, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, x):
        """
        :param x: [BatchSize, Node, Length, Channel]
        :return: [BatchSize, Node, Length, Channel]
        """
        B, N, L, C = x.shape

        x = self.W(x)  # [B, N, L, C]
        xi = x.unsqueeze(2).repeat(1, 1, N, 1, 1)  # [B, N, N, L, C]
        xj = x.unsqueeze(1).repeat(1, N, 1, 1, 1)  # [B, N, N, L, C]

        xAttnInput = torch.cat([xi, xj], dim=-1)  # [B, N, N, T, 2*C]
        e = self.leakyrelu(self.attn(xAttnInput)).squeeze(-1)  # [B, N, N, L]

        alpha = nn.functional.softmax(e, dim=2)  # [B, N, N, L]
        alpha = alpha.permute(0, 3, 1, 2)  # [B, L, N, N]
        x = x.permute(0, 2, 1, 3)  # [B, L, N, C]
        out = torch.matmul(alpha, x)  # [B, L, N, C]
        out = out.permute(0, 2, 1, 3)  # [B, N, L, C]

        return self.leakyrelu(out)


class ModernBlock(nn.Module):
    def __init__(self, kernelSize, channel, length, numNode=18, ratio=4, drop=0.):
        super(ModernBlock, self).__init__()
        padding = (kernelSize - 1) // 2

        self.dw = nn.Conv2d(channel, channel, (1, kernelSize), padding=(0, padding), groups=channel)
        self.bn = nn.BatchNorm1d(channel)
        self.ln = nn.LayerNorm([channel, numNode, length])

        self.ffn1 = nn.Sequential(
            nn.Conv1d(numNode * channel, numNode * channel * ratio, 1, 1, 0, groups=numNode),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(numNode * channel * ratio, numNode * channel, 1, 1, 0, groups=numNode),
            nn.Dropout(drop)
        )

        self.ffn2 = nn.Sequential(
            nn.Conv1d(numNode * channel, numNode * channel * ratio, 1, 1, 0, groups=channel),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(numNode * channel * ratio, numNode * channel, 1, 1, 0, groups=channel),
            nn.Dropout(drop)
        )

    def forward(self, x):
        xRes = x
        B, N, C, L = x.shape
        x = x.permute(0, 2, 1, 3)  # [B, C, N, L]
        x = self.dw(x)
        # x = self.ln(x)
        x = x.permute(0, 2, 1, 3)  # [B, N, C, L]
        x = x.reshape(B * N, C, L)
        x = self.bn(x)
        x = x.reshape(B, N, C, L)
        x = x.reshape(B, N * C, L)

        x = self.ffn1(x)
        x = x.reshape(B, N, C, L)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(B, C * N, L)

        x = self.ffn2(x)
        x = x.reshape(B, C, N, L)
        x = x.permute(0, 2, 1, 3)

        x = xRes + x
        return x


class GraphFormerBlock(nn.Module):
    """
    GAT + ModernBlock
    """
    def __init__(self, inChannel, outChannel, numNode, length, kernelSize=3):
        super(GraphFormerBlock, self).__init__()
        self.sBlock = GCN(inChannel, outChannel)
        self.tBlock = ModernBlock(kernelSize, channel=outChannel, length=length)
        self.bn = nn.BatchNorm2d(numNode)
        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(inChannel, outChannel, 1, 1, 0),
                nn.BatchNorm2d(outChannel),
            )

    def forward(self, x, matrix):
        """
        :param x: [BatchSize, Node, Length, Channel(inChannel)]
        :param matrix: normalized adjacency matrix.
        :return: [BatchSize, Node, Length, Channel(outChannel)]
        """
        res = self.residual(x.permute(0, 3, 1, 2))   # [B, C, N, L]
        s = self.sBlock(x, matrix)
        s = s.permute(0, 1, 3, 2)  # [B, N, C, L]
        t = self.tBlock(s).permute(0, 1, 3, 2)  # [B, N, L, C]
        out = t + res.permute(0, 2, 3, 1)

        return self.bn(out)


class TestModel(nn.Module):
    def __init__(self, numNode, inChannel, numClass, length=128):
        super(TestModel, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(inChannel, 16, (1, 7), padding=(0, 3)),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.block = GraphFormerBlock(1, 16, numNode, length, kernelSize=3)

        self.lstm = nn.LSTM(input_size=18*16, hidden_size=64, num_layers=1, bidirectional=True, batch_first=True)
        self.pooling = lambda x, dim: torch.mean(x, dim)

        self.fc = nn.Linear(128, 512)
        self.output = nn.Linear(512, numClass)

    def forward(self, x, matrix):
        """
        :param x: [Batch, Node, Length, Diff]
        :param matrix:
        :return: numClass
        """
        z = self.latent(x, matrix)
        return self.output(z)

    def latent(self, x, matrix):
        """
        :param x: [Batch, Node, Length, Diff]
        :param matrix:
        :return: feature before output layer.
        """
        if x.ndim == 3:
            x = x.unsqueeze(3)
        x = x.permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block(x, matrix)

        x = x.permute([0, 2, 3, 1]).reshape([x.shape[0], -1, 18 * 16])
        x, _ = self.lstm(x)
        x = self.pooling(x, dim=1)
        # x = x[:, -1, :]
        z = self.fc(x)
        return z


if __name__ == '__main__':
    import _1_dataloading.WR603ADataManager as WR603A
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    import _2_preprocessing.Difference as D
    import _2_preprocessing.GraphUtils as G
    import _3_processing.dataset.Dataset1DWithMetadata as Dataset
    import _7_visualization.ConfusionMatrix as CM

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
    # trainSamples = [D.nOrderDiff(w, 4) for w in trainSamples]
    # testSamples = [D.nOrderDiff(w, 4) for w in testSamples]

    trainMetaData = []
    testMetaData = []
    for i in range(6):
        # trainMetaFile = './pearson_output/0.6/train_{}.npy'.format(i)
        # testMetaFile = './pearson_output/0.6/test_{}.npy'.format(i)
        trainMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v1c/prior/train_{}.npy'.format(i)
        testMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v1c/prior/test_{}.npy'.format(i)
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
        model = TestModel(18, 1, 6)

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

        filePath = './result/model/GraphFormerV2'
        fileName = os.path.join(filePath, '{}.pkl'.format(times))
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        torch.save(model.state_dict(), fileName)

        model.eval()
        correctCount = 0
        confusionMatrix = torch.zeros(6, 6)
        for (feature, label, matrix) in testDataLoader:
            if GPU:
                (feature, label, matrix) = (feature.cuda(), label.cuda(), matrix.cuda())
            modelOutputs = model(feature, matrix)
            (_, outputType) = torch.max(modelOutputs, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            confusionMatrix = CM.updateMatrix(outputType, labels=label, matrix=confusionMatrix)
        testAcc = correctCount / len(testDataset)
        print('test correct rate: {:.2f}%'.format(100 * testAcc))
        # print(confusionMatrix)
        CM.render(confusionMatrix, savePath='./render/cm_{}.png'.format(times), doNormalize=False)
