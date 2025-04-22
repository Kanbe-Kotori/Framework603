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


class STGCNBlock(nn.Module):
    def __init__(self, inChannel, sChannel, outChannel, numNode=18):
        super(STGCNBlock, self).__init__()
        self.tembProj = nn.Sequential(
            Swish(),
            # nn.Linear(tembDim, sChannel),
            nn.Linear(tembDim, sChannel*numNode),
        )
        self.tBlock1 = TimeBlock(inChannel=inChannel, outChannel=sChannel)
        self.tBlock2 = TimeBlock(inChannel=sChannel, outChannel=sChannel)
        self.BN = nn.BatchNorm2d(numNode)

        self.sBlockTheta = nn.Parameter(torch.FloatTensor(sChannel, outChannel))
        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(inChannel, outChannel, 1, 1, 0),
                nn.BatchNorm2d(outChannel),
            )

        stdV = 1. / numpy.sqrt(self.sBlockTheta.shape[1])
        self.sBlockTheta.data.uniform_(-stdV, stdV)

    def forward(self, x, matrix, temb):
        res = self.residual(x.permute(0, 3, 1, 2))
        # temb = self.tembProj(temb)[:, None, None, :]
        temb = self.tembProj(temb).reshape([temb.shape[0], 18, -1])
        temb = temb[:, :, None, :]

        t1 = self.tBlock1(x)
        t1 += temb
        t2 = self.tBlock2(t1)
        t2 = self.BN(t2)

        lfs = torch.einsum("ij,jklm->kilm", [matrix, t2.permute(1, 0, 2, 3)])
        s = nn.functional.relu(torch.matmul(lfs, self.sBlockTheta))
        return s + res.permute(0, 2, 3, 1)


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


class GSUNet(nn.Module):
    def __init__(self, T, matrix, features=GSUnetFeatures):
        super(GSUNet, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.tembLayer = TimeEmbedding(T, features[0], tembDim)

        currentChannel = 1
        channels = []
        # Encoder
        for feature in features:
            self.encoder.append(STGCNBlock(currentChannel, feature, feature))
            self.encoder.append(Down(currentChannel, False))
            currentChannel = feature
            channels.append(currentChannel)

        # Bottleneck
        self.bottleneck = STGCNBlock(features[-1], features[-1], features[-1])
        currentChannel = features[-1]

        # Decoder
        for feature in reversed(features):
            self.decoder.append(Up(currentChannel, feature, False))
            self.decoder.append(STGCNBlock(feature + channels.pop(), feature, feature))
            currentChannel = feature

        # output
        self.output = nn.Sequential(
            TimeBlock(features[0], 1, kernel_size=1)
        )

    def forward(self, x, t):
        x = x.unsqueeze(3)

        temb = self.tembLayer(t)
        skipConnections = []

        # Encoder
        for ind in range(0, len(self.encoder), 2):
            x = self.encoder[ind](x, self.matrix, temb)
            skipConnections.append(x)
            x = self.encoder[ind+1](x, temb)

        # Bottleneck
        x = self.bottleneck(x, self.matrix, temb)
        skipConnections = skipConnections[::-1]

        # Decoder
        for ind in range(0, len(self.decoder), 2):
            x = self.decoder[ind](x, temb)
            skip = skipConnections[ind//2]
            concat = torch.cat((skip, x), dim=3)
            x = self.decoder[ind+1](concat, self.matrix, temb)

        x = self.output(x)
        return x.squeeze()


class STGATBlock(nn.Module):
    def __init__(self, inChannel, sChannel, outChannel, length, numNode=18):
        super(STGATBlock, self).__init__()
        self.tembProj = nn.Sequential(
            Swish(),
            # nn.Linear(tembDim, sChannel),
            nn.Linear(tembDim, sChannel*numNode),
        )
        self.tBlock1 = TimeBlockSmall(inChannel=inChannel, outChannel=sChannel)
        self.tBlock2 = TimeBlockSmall(inChannel=sChannel, outChannel=sChannel)
        # self.BN = nn.BatchNorm2d(numNode)
        self.LN = nn.LayerNorm([18, length, sChannel])

        # self.sBlock = GATConv(sChannel, outChannel//4, 4)
        self.sBlock = GATv2Conv(sChannel, outChannel//4, 4, edge_dim=1)

        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(inChannel, outChannel, 1, 1, 0),
                nn.BatchNorm2d(outChannel),
            )

    def forward(self, x, matrix, temb):
        res = self.residual(x.permute(0, 3, 1, 2))
        # temb = self.tembProj(temb)[:, None, None, :]
        temb = self.tembProj(temb).reshape([temb.shape[0], 18, -1])
        temb = temb[:, :, None, :]

        t1 = self.tBlock1(x)
        t1 += temb
        t2 = self.tBlock2(t1)
        t2 = self.LN(t2)

        B, N, L, C = t2.shape

        edge, value = G.tensorToIndex(matrix, True)
        offsets = torch.arange(B).cuda() * N
        offsets = offsets.view(-1, 1, 1)
        edge = edge + offsets
        edge = edge.view(2, -1)
        value = value.repeat(B)

        # s = []
        # for l in range(L):
        #     t2l = t2[:, :, l, :]
        #     t2l = t2l.reshape(B * N, C)
        #
        #     out = self.sBlock(t2l, edges, values)
        #     out = nn.functional.relu(out)
        #     out = out.view(B, N, -1)  # [B, N, out_channels]
        #     s.append(out)
        # s = torch.stack(s, dim=2)

        t2 = t2.reshape([-1, C])
        s = self.sBlock(t2, edge, value)
        s = s.reshape([B, N, L, -1])
        return s + res.permute(0, 2, 3, 1)


class NeXtTimeBlock(nn.Module):
    def __init__(self, channel, length, kernel_size=7):
        super(NeXtTimeBlock, self).__init__()
        padding = (kernel_size - 1) // 2

        self.gamma = nn.Parameter(1e-6 * torch.ones(channel), requires_grad=True)
        self.dwConv = nn.Conv2d(channel, channel, (1, kernel_size), padding=(0, padding), groups=channel)
        self.norm = nn.LayerNorm([channel, 18, length])
        self.pwConv = nn.Sequential(
            nn.Linear(channel, 4 * channel),
            nn.GELU(),
            nn.Linear(4 * channel, channel)
        )

    def forward(self, x):
        identity = x
        x = x.permute(0, 3, 1, 2)  # [B, C, N, L]
        x = self.dwConv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)  # [B, N, L, C]
        x = self.pwConv(x)
        x = self.gamma * x + identity
        return x


class STGATBlock2(nn.Module):
    def __init__(self, inChannel, sChannel, outChannel, length, numNode=18):
        super(STGATBlock2, self).__init__()
        self.tembProj = nn.Sequential(
            Swish(),
            # nn.Linear(tembDim, sChannel),
            nn.Linear(tembDim, sChannel*numNode),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(inChannel, sChannel, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(sChannel),
            nn.ReLU()
        )
        self.tBlock1 = NeXtTimeBlock(channel=sChannel, length=length)
        self.tBlock2 = NeXtTimeBlock(channel=sChannel, length=length)
        self.BN = nn.BatchNorm2d(numNode)

        # self.sBlock = GATConv(sChannel, outChannel//4, 4)
        self.sBlock = GATv2Conv(sChannel, outChannel//4, 4, edge_dim=1)

        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(sChannel, outChannel, 1, 1, 0),
                nn.BatchNorm2d(outChannel),
            )

    def forward(self, x, matrix, temb):
        x = x.permute(0, 3, 1, 2)
        x = self.conv(x)
        x = x.permute(0, 2, 3, 1)

        res = self.residual(x.permute(0, 3, 1, 2))
        # temb = self.tembProj(temb)[:, None, None, :]
        temb = self.tembProj(temb).reshape([temb.shape[0], 18, -1])
        temb = temb[:, :, None, :]

        t1 = self.tBlock1(x)
        t1 += temb
        t2 = self.tBlock2(t1)
        t2 = self.BN(t2)

        B, N, L, C = t2.shape
        t2 = t2.reshape([-1, C])

        edge, value = G.tenserToIndex(matrix, True)
        offsets = torch.arange(B).cuda() * N
        offsets = offsets.view(-1, 1, 1)
        edge = edge + offsets
        edge = edge.view(2, -1)
        value = value.repeat(B)

        s = self.sBlock(t2, edge, value)
        s = s.reshape([B, N, L, -1])
        return s + res.permute(0, 2, 3, 1)


class TimeAttnBlock(nn.Module):
    def __init__(self, inChannel, outChannel, kernel_size=3, numHeads=4):
        super(TimeAttnBlock, self).__init__()
        self.mha = nn.MultiheadAttention(embed_dim=inChannel, num_heads=numHeads)
        self.conv = nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, (kernel_size - 1) // 2))

    def forward(self, x):
        B, N, L, C = x.shape
        z = x.view(B * N, L, C).permute(1, 0, 2)  # [L, B * N, C]

        z, _ = self.mha(z, z, z)
        z = z.view(L, B, N, C).permute(1, 3, 2, 0)  # [B, C, N, L]

        z = self.conv(z)
        return z.permute(0, 2, 3, 1)  # [B, N, L, C]


class TimeBlockSmall(nn.Module):
    def __init__(self, inChannel, outChannel, kernel_size=3):
        super(TimeBlockSmall, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, padding)),
            # nn.BatchNorm2d(outChannel),
            # Swish()
        )

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)  # [B, C, N, L]
        x = self.conv(x)
        return x.permute(0, 2, 3, 1)  # [B, N, L, C]


class GSAttnUNet(nn.Module):
    def __init__(self, T, matrix, features=GSUnetFeatures):
        super(GSAttnUNet, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.tembLayer = TimeEmbedding(T, features[0], tembDim)

        currentChannel = 1
        currentLength = 128
        channels = []
        # Encoder
        for feature in features:
            self.encoder.append(STGATBlock(currentChannel, feature, feature, currentLength))
            # self.encoder.append(STGATBlock2(currentChannel, feature, feature, currentLength))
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
            # self.decoder.append(STGATBlock2(feature + channels.pop(), feature, feature, currentLength))
            currentChannel = feature

        # output
        self.output = nn.Sequential(
            TimeBlock(features[0], 1, kernel_size=1)
        )

    def forward(self, x, t):
        x = x.unsqueeze(3)

        temb = self.tembLayer(t)
        skipConnections = []

        # Encoder
        for ind in range(0, len(self.encoder), 2):
            x = self.encoder[ind](x, self.matrix, temb)
            skipConnections.append(x)
            x = self.encoder[ind+1](x, temb)

        # Bottleneck
        x = self.bottleneck(x, self.matrix, temb)
        skipConnections = skipConnections[::-1]

        # Decoder
        for ind in range(0, len(self.decoder), 2):
            x = self.decoder[ind](x, temb)
            skip = skipConnections[ind//2]
            concat = torch.cat((skip, x), dim=3)
            x = self.decoder[ind+1](concat, self.matrix, temb)

        x = self.output(x)
        return x.squeeze()


class ResidualMHA(nn.Module):
    def __init__(self, sDim, numHead=4):
        super(ResidualMHA, self).__init__()
        self.mha = nn.MultiheadAttention(embed_dim=sDim, num_heads=numHead, batch_first=True)
        self.layernorm = nn.LayerNorm(sDim)
        self.feedforward = nn.Sequential(
            nn.Linear(sDim, sDim),
            nn.ReLU(),
            nn.Linear(sDim, sDim)
        )
        self.layernorm2 = nn.LayerNorm(sDim)

    def forward(self, x):
        B, N, L, C = x.shape
        x = x.view(B * N, L, C)

        attn, _ = self.mha(x, x, x)
        attn = self.layernorm(attn + x)  # Residual connection 1

        ff = self.feedforward(attn)
        ff = self.layernorm2(ff + attn)  # Residual connection 2
        output = ff.view(B, N, L, C)

        return output


class GSAttnUNet2(nn.Module):
    def __init__(self, T, matrix, features=GSUnetFeatures):
        super(GSAttnUNet2, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.tembLayer = TimeEmbedding(T, features[0], tembDim)

        currentChannel = 1
        currentLength = 128
        channels = []
        # Encoder
        for feature in features:
            self.encoder.append(STGATBlock(currentChannel, feature, feature))
            self.encoder.append(Down(currentChannel, False))
            currentLength //= 2
            currentChannel = feature
            channels.append(currentChannel)

        # Bottleneck
        self.bottleneck = STGATBlock(features[-1], features[-1], features[-1])
        currentChannel = features[-1]

        # Decoder
        for feature in reversed(features):
            self.decoder.append(Up(currentChannel, feature, False))
            currentLength *= 2
            self.decoder.append(STGATBlock(feature + channels.pop(), feature, feature))
            currentChannel = feature

        # skip
        self.mha_blocks = nn.ModuleList([ResidualMHA(feature, 4) for feature in features])

        # Output layer
        self.output = nn.Sequential(
            TimeBlock(features[0], 1, kernel_size=1)
        )

    def forward(self, x, t):
        x = x.unsqueeze(3)

        temb = self.tembLayer(t)
        skipConnections = []

        # Encoder
        for ind in range(0, len(self.encoder), 2):
            x = self.encoder[ind](x, self.matrix, temb)
            skip = self.mha_blocks[ind // 2](x)
            skipConnections.append(skip)
            x = self.encoder[ind + 1](x, temb)

        # Bottleneck
        x = self.bottleneck(x, self.matrix, temb)
        skipConnections = skipConnections[::-1]

        # Decoder
        for ind in range(0, len(self.decoder), 2):
            x = self.decoder[ind](x, temb)
            skip = skipConnections[ind // 2]

            # Concatenate skip connection and decoder output
            concat = torch.cat((skip, x), dim=3)
            x = self.decoder[ind + 1](concat, self.matrix, temb)

        x = self.output(x)
        return x.squeeze()
