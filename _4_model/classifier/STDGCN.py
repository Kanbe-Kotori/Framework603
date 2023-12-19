import numpy
import torch
import torch.nn as nn


class TimeBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(TimeBlock, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, padding))
        self.conv2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, padding))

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
        self.tBlock1 = TimeBlock(in_channels=inChannel, out_channels=outChannel)
        self.sBlockTheta = nn.Parameter(torch.FloatTensor(outChannel, sChannel))
        self.tBlock2 = TimeBlock(in_channels=sChannel, out_channels=outChannel)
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
        self.block3 = TimeBlock(in_channels=64, out_channels=16)

        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Flatten()
        )
        self.fc = nn.Linear(numNode * 16, 512)
        self.output = nn.Linear(512, numClass)

    def forward(self, x):
        """
        :param x: [Batch, Node, Length, Diff]
        :return: numClass
        """
        x = self.block1(x, self.matrix)
        x = self.block2(x, self.matrix)
        x = self.block3(x)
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
