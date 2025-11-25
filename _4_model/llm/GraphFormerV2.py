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
        self.W = nn.Parameter(torch.Tensor(inChannel, outChannel))
        self.attn = nn.Parameter(torch.Tensor(2 * outChannel, 1))

        stdv = 1. / (self.outChannel ** 0.5)
        self.W.data.uniform_(-stdv, stdv)
        self.attn.data.uniform_(-stdv, stdv)

    def forward(self, x, matrix=None):
        """
        :param x: [BatchSize, Node, Length, Channel]
        :param matrix: [BatchSize, Node, Node]
        :return: [BatchSize, Node, Length, outChannel]
        """
        B, N, L, C = x.shape

        h = torch.matmul(x, self.W)  # [B, N, L, C]
        h_i = h.unsqueeze(2).repeat(1, 1, N, 1, 1)   # [B, N, N, L, C]
        h_j = h.unsqueeze(1).repeat(1, N, 1, 1, 1)   # [B, N, N, L, C]
        attn_input = torch.cat([h_i, h_j], dim=-1)   # [B, N, N, L, C]
        e = nn.functional.leaky_relu(torch.matmul(attn_input, self.attn).squeeze(-1))  # [B, N, N, T]

        if matrix is not None:
            e = e.masked_fill(matrix.unsqueeze(-1) == 0, float('-inf'))

        alpha = nn.functional.softmax(e, dim=2)  # [B, N, N, T]
        out = torch.einsum('bijn,bjnd->bind', alpha, h)  # [B, N, T, outC]
        out = nn.functional.relu(out)

        return out


class MPNN(nn.Module):
    def __init__(self, inChannel, outChannel, k):
        super(MPNN, self).__init__()
        self.k = k
        self.theta = nn.ParameterList([nn.Parameter(torch.FloatTensor(inChannel, outChannel)) for _ in range(k)])
        for param in self.theta:
            stdV = 1. / numpy.sqrt(param.size(1))
            param.data.uniform_(-stdV, stdV)

    def forward(self, x, matrix):
        """
        :param x: [BatchSize, Node, Length, Channel]
        :param matrix: [BatchSize, Node, Node]
        :return: [BatchSize, Node, Length, Channel]
        """
        output = []
        for _ in range(self.k):
            x = torch.einsum("bij,bjlm->bilm", matrix, x)
            output.append(torch.matmul(x, self.theta[_]))
        output = sum(output)
        return nn.functional.relu(output)


class ModernBlock(nn.Module):
    def __init__(self, kernelSize, channel, length, numNode=18, ratio=4, drop=0.1):
        super(ModernBlock, self).__init__()
        padding = (kernelSize - 1) // 2

        self.dw = nn.Conv2d(channel, channel, (1, kernelSize), padding=(0, padding), groups=channel)
        # self.dw = nn.Conv1d(channel, channel, kernelSize, padding=padding, groups=channel)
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
        # self.sBlock = GCN(inChannel, outChannel)
        # self.sBlock = GAT(inChannel, outChannel)
        self.sBlock = MPNN(inChannel, outChannel, k=1)
        self.tBlock = ModernBlock(kernelSize, channel=outChannel, length=length, numNode=numNode)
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

        # res once
        s = s.permute(0, 1, 3, 2)  # [B, N, C, L]
        t = self.tBlock(s).permute(0, 1, 3, 2)  # [B, N, L, C]
        out = t + res.permute(0, 2, 3, 1)

        # or: res twice
        # res1 = s + res.permute(0, 2, 3, 1)
        # s = res1.permute(0, 1, 3, 2)  # [B, N, C, L]
        #
        # t = self.tBlock(s)
        # t = t.permute(0, 1, 3, 2)  # [B, N, L, C]
        # out = t + res1
        return self.bn(out)


class TestModel(nn.Module):
    def __init__(self, numNode, inChannel, numClass, length=128):
        super(TestModel, self).__init__()
        self.numNode = numNode
        self.conv1 = nn.Sequential(
            nn.Conv2d(inChannel, 16, (1, 7), padding=(0, 3)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.block = GraphFormerBlock(32, 32, numNode, length, kernelSize=31)

        self.lstm = nn.LSTM(input_size=self.numNode*32, hidden_size=64, num_layers=2, bidirectional=True, batch_first=True)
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

        x = x.permute([0, 2, 3, 1]).reshape([x.shape[0], -1, self.numNode * 32])
        x, _ = self.lstm(x)
        x = self.pooling(x, dim=1)
        # x = x[:, -1, :]

        z = self.fc(x)
        return z


if __name__ == '__main__':
    import _1_dataloading.WR603ADataManager as WR603A
    import _1_dataloading.ToyCarDataManager as T
    import _1_dataloading.WR2021DataManager as WR2021
    import _2_preprocessing.Normalization as N
    import _2_preprocessing.MovingWindow as MW
    import _2_preprocessing.Difference as D
    import _2_preprocessing.GraphUtils as G
    import _3_processing.dataset.Dataset1DWithMetadata as Dataset
    import _6_network_analysis.TSNE as TSNE
    import _7_visualization.ConfusionMatrix as CM

    GPU: bool = torch.cuda.is_available()

    # fullData = [WR603A.serialize(data) for data in WR603A.readAll()]
    # fullData = [T.serialize(data) for data in T.readAll()]
    fullData = [WR2021.serialize(data) for data in WR2021.readAll()]
    # normalizedData = [N.zNorm(data) for data in fullData]
    # normalizedData = N.zNormAll(fullData)
    normalizedData, dataMin, dataMax = N.rangeNormAll(fullData, -1, 1)

    # random split
    # samples = [MW.noOverLap(nData, 128, 0, 0.7) + MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]
    # samples = [D.nOrderDiff(w, 4) for w in samples]
    samples = [MW.noOverLap(nData, 128, 0, 1) for nData in normalizedData]

    trainDataset = Dataset.Dataset1DWithMetadata()
    testDataset = Dataset.Dataset1DWithMetadata()
    for sample in samples:
        label = sample.label
        # trainMetaFile = './pearson_output/0.5/train_{}.npy'.format(label)
        # testMetaFile = './pearson_output/0.5/test_{}.npy'.format(label)
        # trainMetaFile = './fixed_output/prior2/train_{}.npy'.format(label)
        # testMetaFile = './fixed_output/prior2/test_{}.npy'.format(label)
        # trainMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v6/prior/train_{}.npy'.format(label)
        # testMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v6/prior/test_{}.npy'.format(label)
        # fullMetaData = numpy.vstack((numpy.load(trainMetaFile), numpy.load(testMetaFile)))
        # fullMetaData = G.degreeNormAll(fullMetaData)
        fullMetaData = numpy.ones([len(sample.data), 18, 18])
        # fullMetaData = numpy.tile(T.getAdjMatrix(), [len(sample.data), 1, 1])
        dataset = Dataset.SDHandler(sample, fullMetaData)
        train, test = Dataset.split(dataset, 0.7, seed=19260817)
        trainDataset = Dataset.merge(trainDataset, train)
        testDataset = Dataset.merge(testDataset, test)

    # Or: Front 7 back 3
    # trainSamples = [MW.noOverLap(nData, 128, 0, 0.7) for nData in normalizedData]
    # testSamples = [MW.noOverLap(nData, 128, 0.7, 1) for nData in normalizedData]
    # # trainSamples = [D.nOrderDiff(w, 4) for w in trainSamples]
    # # testSamples = [D.nOrderDiff(w, 4) for w in testSamples]
    #
    # trainMetaData = []
    # testMetaData = []
    # for i in range(6):
    #     # trainMetaFile = './pearson_output/0.5/train_{}.npy'.format(i)
    #     # testMetaFile = './pearson_output/0.5/test_{}.npy'.format(i)
    #     # trainMetaFile = './fixed_output/eye/train_{}.npy'.format(i)
    #     # testMetaFile = './fixed_output/eye/test_{}.npy'.format(i)
    #     trainMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v6/prior/train_{}.npy'.format(i)
    #     testMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v6/prior/test_{}.npy'.format(i)
    #     trainMetaData.append(G.degreeNormAll(numpy.load(trainMetaFile)))
    #     testMetaData.append(G.degreeNormAll(numpy.load(testMetaFile)))
    #
    # trainDataset = Dataset.Dataset1DWithMetadata()
    # testDataset = Dataset.Dataset1DWithMetadata()
    #
    # for sample in trainSamples:
    #     trainDataset = Dataset.merge(trainDataset, Dataset.SDHandler(sample, trainMetaData[sample.label]))
    # for sample in testSamples:
    #     testDataset = Dataset.merge(testDataset, Dataset.SDHandler(sample, testMetaData[sample.label]))

    print(trainDataset.count())
    print(testDataset.count())

    trainDataLoader = trainDataset.getLoader(64)
    testDataLoader = testDataset.getLoader(64)

    confusionMatrix = torch.zeros(6, 6)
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
            # if epoch % 10 == 0:
            #     print('epoch {} correct rate: {:.2f}%'.format(epoch, 100 * correctCount / len(trainDataset)))
            #     print('loss: {:.3f}'.format(lossCount))
            scheduler.step()

        filePath = './result/model/GraphFormerV2'
        fileName = os.path.join(filePath, '{}.pkl'.format(times))
        if not os.path.exists(filePath):
            os.makedirs(filePath)
        torch.save(model.state_dict(), fileName)
        # OR
        # model.load_state_dict(torch.load(fileName))
        model.eval()
        correctCount = 0
        # confusionMatrix = torch.zeros(6, 6)
        featureList, labelList = [], []
        for (feature, label, matrix) in testDataLoader:
            labelList.append(label)
            if GPU:
                (feature, label, matrix) = (feature.cuda(), label.cuda(), matrix.cuda())
            modelOutputs = model(feature, matrix)
            (_, outputType) = torch.max(modelOutputs, 1)
            correctCount += torch.eq(outputType, label).sum().item()
            confusionMatrix = CM.updateMatrix(outputType, labels=label, matrix=confusionMatrix)
            featureList.append(model.latent(feature, matrix).detach().cpu())
        testAcc = correctCount / len(testDataset)
        print('test correct rate: {:.2f}%'.format(100 * testAcc))
        # CM.render(confusionMatrix, savePath='./render gatformer/cm_{}.png'.format(times), doNormalize=False)
        featureList = numpy.vstack(featureList)
        labelList = numpy.concatenate(labelList)
        # TSNE.execute(featureList, labelList)
    # torch.set_printoptions(precision=4, sci_mode=False)
    # print(confusionMatrix)
