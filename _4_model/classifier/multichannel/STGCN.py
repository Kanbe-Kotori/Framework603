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


class STGCN(nn.Module):
    def __init__(self, numNode, inChannel, numClass):
        super(STGCN, self).__init__()
        self.adj = nn.Parameter(torch.randn(numNode, numNode))
        self.eye = torch.eye(numNode).cuda()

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
        A = nn.functional.softmax(self.adj, dim=-1) + self.eye
        x = self.block1(x, A)
        x = self.block2(x, A)
        x = self.block3(x)
        x = self.pooling(x)
        z = self.fc(x)
        return z
