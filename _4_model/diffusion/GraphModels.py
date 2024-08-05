import math
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

tembDim = 32


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class TimeEmbedding(nn.Module):
    def __init__(self, T, dim, dout):
        assert dim % 2 == 0
        super().__init__()
        emb = torch.arange(0, dim, step=2) / dim * math.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        assert list(emb.shape) == [T, dim // 2]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        assert list(emb.shape) == [T, dim // 2, 2]
        emb = emb.view(T, dim)

        self.embedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb),
            nn.Linear(dim, dout),
            Swish(),
            nn.Linear(dout, dout),
        )

    def forward(self, t):
        emb = self.embedding(t)
        return emb


class GCNBlock(nn.Module):
    def __init__(self, inChannel, outChannel):
        super(GCNBlock, self).__init__()
        self.conv1 = GCNConv(inChannel, outChannel)
        self.bn1 = nn.Sequential(
            nn.BatchNorm1d(18),
            Swish(),
        )
        self.tembProj = nn.Sequential(
            nn.Linear(tembDim, 18),
        )
        self.conv2 = GCNConv(outChannel, outChannel)
        self.bn2 = nn.Sequential(
            nn.BatchNorm1d(18),
            Swish(),
        )

    def forward(self, x, edge, temb):
        x = self.conv1(x, edge)
        x = self.bn1(x)
        temb = self.tembProj(temb)[:, :, None]
        x += temb
        x = self.conv2(x, edge)
        return self.bn2(x)


class FCBlock(nn.Module):
    def __init__(self, inChannel, outChannel):
        super(FCBlock, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(inChannel, outChannel),
            nn.BatchNorm1d(18),
            Swish(),
        )
        self.tembProj = nn.Sequential(
            nn.Linear(tembDim, 18),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(outChannel, outChannel),
            nn.BatchNorm1d(18),
            Swish(),
        )

    def forward(self, x, temb):
        x = self.fc1(x)
        temb = self.tembProj(temb)[:, :, None]
        x += temb
        return self.fc2(x)


class GAE(nn.Module):
    def __init__(self, T, matrix):
        super(GAE, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()
        self.edge = self.matrix.nonzero(as_tuple=False).t().contiguous()

        self.tembLayer = TimeEmbedding(T, 32, tembDim)

        self.gcn1 = GCNBlock(128, 64)
        self.gcn2 = GCNBlock(64, 32)
        self.gcn3 = GCNBlock(32, 16)

        self.fc1 = FCBlock(16, 32)
        self.fc2 = FCBlock(32, 64)
        self.fc3 = FCBlock(64, 128)

        self.output = nn.Linear(128, 128)

    def forward(self, x, t):
        temb = self.tembLayer(t)

        x = self.gcn1(x, self.edge, temb)
        x = self.gcn2(x, self.edge, temb)
        x = self.gcn3(x, self.edge, temb)
        x = self.fc1(x, temb)
        x = self.fc2(x, temb)
        x = self.fc3(x, temb)
        return self.output(x)


# if __name__ == '__main__':
#     matrix = numpy.ones([18, 18])
#     model = GAE(1000, matrix)
#     x = torch.randn((20, 18, 128))
#     t = torch.randint(1000, size=(x.shape[0], ), device=x.device)
#     output = model(x, t)
#     print(output.shape)
