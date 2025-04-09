import numpy
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class ModernBlock(nn.Module):
    def __init__(self, kernelSize, channel, numNode=18, ratio=4, drop=0.1):
        super(ModernBlock, self).__init__()
        padding = (kernelSize - 1) // 2

        self.dw = nn.Conv2d(channel, channel, (1, kernelSize), padding=(0, padding), groups=channel)
        # self.dw = nn.Conv1d(channel, channel, kernelSize, padding=padding, groups=channel)
        self.norm = nn.BatchNorm1d(channel)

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
        x = self.norm(x)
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
    def __init__(self, inChannel, outChannel, numNode, length, kernelSize=5):
        super(GraphFormerBlock, self).__init__()
        self.sBlock = GATv2Conv(inChannel, outChannel//4, 4, edge_dim=1)
        self.tBlock = ModernBlock(kernelSize, channel=outChannel)
        self.BN = nn.BatchNorm2d(numNode)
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
        res = self.residual(x.permute(0, 3, 1, 2))

        B, N, L, C = x.shape
        x = x.reshape([-1, C])
        edges, values = matrix2edges(matrix)
        s = self.sBlock(x, edges, values)
        s = s.reshape([B, N, L, -1])
        s = s.permute(0, 1, 3, 2)  # [B, N, C, L]

        t = self.tBlock(s).permute(0, 1, 3, 2)  # [B, N, L, C]
        out = t + res.permute(0, 2, 3, 1)
        return self.BN(out)


def matrix2edges(matrix):
    B, N, _ = matrix.shape
    edges = []
    values = []
    for bi in range(B):
        adj_i = matrix[bi]  # shape: [N, N]
        row, col = torch.nonzero(adj_i, as_tuple=True)  # indices of edges
        value = adj_i[row, col]

        offset = bi * N
        row += offset
        col += offset

        edge_idx = torch.stack([row, col], dim=0)  # shape: [2, num_edges]
        edges.append(edge_idx)
        values.append(value)

    # Concatenate along edge dimension
    edges = torch.cat(edges, dim=1)
    values = torch.cat(values, dim=0)

    return edges.long().cuda(), values.cuda()


class TestModel(nn.Module):
    def __init__(self, numNode, inChannel, numClass, length=128):
        super(TestModel, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(inChannel, 16, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.block1 = GraphFormerBlock(16, 16, numNode, length)

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        # length //= 2
        self.block2 = GraphFormerBlock(32, 32, numNode, length)

        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        # length //= 2
        self.block3 = GraphFormerBlock(64, 64, numNode, length)
        # self.block3 = nn.Sequential(
        #     TimeBlock(64, length),
        #     nn.ReLU()
        # )

        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Flatten()
        )
        self.fc = nn.Linear(numNode * 64, 512)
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
        x = self.block1(x, matrix)

        x = x.permute(0, 3, 1, 2)
        x = self.conv2(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block2(x, matrix)

        x = x.permute(0, 3, 1, 2)
        x = self.conv3(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block3(x, matrix)
        # x = self.block3(x)

        x = self.pooling(x)
        z = self.fc(x)
        return z


class TestModel_ablation(nn.Module):
    def __init__(self, numNode, inChannel, numClass, length=128):
        super(TestModel_ablation, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(inChannel, 16, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.block1 = GraphFormerBlock(16, 16, numNode, length)

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        # length //= 2
        self.block2 = GraphFormerBlock(32, 32, numNode, length)

        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        # length //= 2
        self.block3 = GraphFormerBlock(64, 64, numNode, length)
        # self.block3 = nn.Sequential(
        #     TimeBlock(64, length),
        #     nn.ReLU()
        # )

        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Flatten()
        )
        self.fc = nn.Linear(numNode * 64, 512)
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
        matrix = torch.tensor(G.degreeNorm(WR603A.getAdjMatrix()), dtype=torch.float).unsqueeze(0).repeat(x.shape[0], 1, 1).cuda()

        if x.ndim == 3:
            x = x.unsqueeze(3)
        x = x.permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block1(x, matrix)

        x = x.permute(0, 3, 1, 2)
        x = self.conv2(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block2(x, matrix)

        x = x.permute(0, 3, 1, 2)
        x = self.conv3(x)
        x = x.permute(0, 2, 3, 1)
        x = self.block3(x, matrix)
        # x = self.block3(x)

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
    # trainSamples = [D.nOrderDiff(w, 4) for w in trainSamples]
    # testSamples = [D.nOrderDiff(w, 4) for w in testSamples]

    trainMetaData = []
    testMetaData = []
    for i in range(6):
        trainMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v6/prior/train_{}.npy'.format(i)
        testMetaFile = './llm_output/silicon-Qwen2.5-7B-Instruct-prompt-v6/prior/test_{}.npy'.format(i)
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
