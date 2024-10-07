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

    def __init__(self, numNode, inChannel, numClass, matrix, device=0):
        super(STGCNeXt, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda(device)

        length = 100
        self.conv1 = nn.Sequential(
            nn.Conv2d(inChannel, 16, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.block1 = STGCNBlock(16, 16, numNode, length)

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        # length //= 2
        self.block2 = STGCNBlock(32, 32, numNode, length)

        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        # length //= 2
        # self.block3 = STGCNBlock(64, 64, numNode, length)
        self.block3 = nn.Sequential(
            TimeBlock(64, length),
            nn.ReLU()
        )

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
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        """
        :param x: [Batch, Node, Length, Diff]
        :return: feature before output layer.
        """
        if x.ndim == 3:
            x = x.unsqueeze(3)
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
        # x = self.block3(x, self.matrix)
        x = self.block3(x)

        x = self.pooling(x)
        z = self.fc(x)
        return z
