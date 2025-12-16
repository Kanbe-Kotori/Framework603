import math

import numpy
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, GATv2Conv, BatchNorm

import _2_preprocessing.GraphUtils as G

tembDim = 32
GSUnetFeatures = [32, 64, 96, 128]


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


class TimeBlock(nn.Module):
    def __init__(self, inChannel, outChannel, kernel_size=3):
        super(TimeBlock, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, padding))
        self.conv2 = nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, padding))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)  # [B, C, N, L]
        out = torch.mul((self.conv1(x)), torch.sigmoid(self.conv2(x)))
        return out.permute(0, 2, 3, 1)  # [B, N, L, C]


class Down(nn.Module):
    def __init__(self, inChannel, conv=False):
        super(Down, self).__init__()
        if conv:
            self.main = nn.Conv2d(inChannel, 16, (1, 3), (1, 2), (0, 1)),
        else:
            self.main = nn.MaxPool2d((1, 2))

    def forward(self, x, temb):
        x = x.permute(0, 3, 1, 2)
        x = self.main(x)
        x = x.permute(0, 2, 3, 1)
        return x


class Up(nn.Module):
    def __init__(self, inChannel, outChannel, conv=False):
        super(Up, self).__init__()
        if conv:
            self.main = nn.ConvTranspose2d(inChannel, outChannel, (1, 3), (1, 2), (0, 1))
        else:
            self.main = nn.Sequential(
                nn.Upsample(scale_factor=(1, 2)),
                nn.Conv2d(inChannel, outChannel, (1, 3), (1, 1), (0, 1))
            )

    def forward(self, x, temb):
        x = x.permute(0, 3, 1, 2)
        x = self.main(x)
        x = x.permute(0, 2, 3, 1)
        return x


class STGATBlock(nn.Module):
    def __init__(self, inChannel, sChannel, outChannel, length, numNode=18):
        super(STGATBlock, self).__init__()
        self.tembProj = nn.Sequential(
            Swish(),
            nn.Linear(tembDim, sChannel*numNode),
        )
        self.tBlock1 = TimeBlock(inChannel=inChannel, outChannel=sChannel)
        self.tBlock2 = TimeBlock(inChannel=sChannel, outChannel=sChannel)
        self.LN = nn.LayerNorm([18, length, sChannel])

        self.sBlock = GATv2Conv(sChannel, outChannel//4, 4, edge_dim=1)

        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(inChannel, outChannel, 1, 1, 0),
                nn.BatchNorm2d(outChannel),
            )

    def forward(self, x, edges, values, temb):
        res = self.residual(x.permute(0, 3, 1, 2))
        temb = self.tembProj(temb).reshape([temb.shape[0], 18, -1])
        temb = temb[:, :, None, :]

        t1 = self.tBlock1(x)
        t1 += temb
        t2 = self.tBlock2(t1)
        t2 = self.LN(t2)

        B, N, L, C = t2.shape

        s = []
        for l in range(L):
            t2l = t2[:, :, l, :]
            t2l = t2l.reshape(B * N, C)

            out = self.sBlock(t2l, edges, values)
            out = nn.functional.relu(out)
            out = out.view(B, N, -1)  # [B, N, out_channels]
            s.append(out)
        s = torch.stack(s, dim=2)

        # t2 = t2.reshape([-1, C])
        # s = self.sBlock(t2, edges, values)
        # s = s.reshape([B, N, L, -1])
        return s + res.permute(0, 2, 3, 1)


class GSAttnUNet(nn.Module):
    def __init__(self, T, matrix, features=GSUnetFeatures):
        super(GSAttnUNet, self).__init__()
        self.matrix = matrix
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.tembLayer = TimeEmbedding(T, features[0], tembDim)

        currentChannel = 1
        currentLength = 128
        channels = []
        # Encoder
        for feature in features:
            self.encoder.append(STGATBlock(currentChannel, feature, feature, currentLength))
            self.encoder.append(Down(currentChannel, False))
            currentLength //= 2
            currentChannel = feature
            channels.append(currentChannel)

        # Bottleneck
        self.bottleneck = STGATBlock(features[-1], features[-1], features[-1], currentLength)
        currentChannel = features[-1]

        # Decoder
        for feature in reversed(features):
            self.decoder.append(Up(currentChannel, feature, False))
            currentLength *= 2
            self.decoder.append(STGATBlock(feature + channels.pop(), feature, feature, currentLength))
            currentChannel = feature

        # output
        self.output = nn.Sequential(
            TimeBlock(features[0], 1, kernel_size=1)
        )

    def forward(self, x, t):
        x = x.unsqueeze(3)

        temb = self.tembLayer(t)
        skipConnections = []

        edges = []
        values = []
        for i in range(x.shape[0]):
            random_graph = G.degreeNorm(numpy.eye(18) + G.genRandomGraph(18, prob=0.25))
            blend_ratio = t[i].item() / 1000
            mixed_matrix = (1 - blend_ratio) * self.matrix + blend_ratio * random_graph
            mixed_matrix = torch.tensor(mixed_matrix, dtype=torch.float, requires_grad=False).cuda()
            edge, value = G.tensorToIndex(mixed_matrix, True)
            edge += i * 18
            edges.append(edge)
            values.append(value)
        edges = torch.cat(edges, dim=1)
        values = torch.cat(values, dim=0)

        # Encoder
        for ind in range(0, len(self.encoder), 2):
            x = self.encoder[ind](x, edges, values, temb)
            skipConnections.append(x)
            x = self.encoder[ind+1](x, temb)

        # Bottleneck
        x = self.bottleneck(x, edges, values, temb)
        skipConnections = skipConnections[::-1]

        # Decoder
        for ind in range(0, len(self.decoder), 2):
            x = self.decoder[ind](x, temb)
            skip = skipConnections[ind//2]
            concat = torch.cat((skip, x), dim=3)
            x = self.decoder[ind+1](concat, edges, values, temb)

        x = self.output(x)
        return x.squeeze()
