"""
ICLR2023 paper
https://arxiv.org/abs/2210.02186
https://openreview.net/forum?id=ju_Uqw384Oq
From https://github.com/thuml/Time-Series-Library
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from _4_model.layer.Embedding import DataEmbedding
from _4_model.layer.Inception import InceptionV1


def FFT_for_Period(x, k=2):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=1)
    # find period by amplitudes
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    def __init__(self, seqLen=128, embDim=64, ffnDim=128, k=2, numKernel=6):
        super(TimesBlock, self).__init__()
        self.seqLen = seqLen
        self.k = k
        # parameter-efficient design
        self.conv = nn.Sequential(
            InceptionV1(embDim, ffnDim, numKernel),
            nn.GELU(),
            InceptionV1(ffnDim, embDim, numKernel)
        )

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)

        res = []
        for i in range(self.k):
            period = period_list[i]
            # padding
            if self.seqLen % period != 0:
                length = (self.seqLen//period + 1) * period
                padding = torch.zeros([x.shape[0], (length - self.seqLen), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = self.seqLen
                out = x
            # reshape
            out = out.reshape(B, length // period, period,
                              N).permute(0, 3, 1, 2).contiguous()
            # 2D conv: from 1d Variation to 2d Variation
            out = self.conv(out)
            # reshape back
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :self.seqLen, :])
        res = torch.stack(res, dim=-1)
        # adaptive aggregation
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(
            1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * period_weight, -1)
        # residual connection
        res = res + x
        return res


class Model(nn.Module):
    """
    Paper link: https://openreview.net/pdf?id=ju_Uqw384Oq
    """

    def __init__(self, numNode=18, seqLen=128, layer=2, embDim=64, numClass=6):
        super(Model, self).__init__()
        self.model = nn.ModuleList([TimesBlock() for _ in range(layer)])
        self.enc_embedding = DataEmbedding(numNode, embDim, embed_type='fixed', dropout=.1)  # embed_type='timeF'
        self.layer = layer
        self.layerNorm = nn.LayerNorm(embDim)

        self.act = F.gelu
        self.dropout = nn.Dropout(.1)
        self.output1 = nn.Linear(embDim * seqLen, 512)
        self.output2 = nn.Linear(512, numClass)

    def latent(self, x):
        x = x.permute([0, 2, 1])  # [B, L, C]
        xEnc = self.enc_embedding(x, None)

        # TimesNet
        for i in range(self.layer):
            xEnc = self.layerNorm(self.model[i](xEnc))

        # Output
        z = self.act(xEnc)
        z = self.dropout(z)
        # no need to mask
        # z = z * x_mark_enc.unsqueeze(-1)
        z = z.reshape(z.shape[0], -1)
        return self.output1(z)

    def forward(self, x):
        z = self.latent(x)
        return self.output2(z)


if __name__ == "__main__":
    model = Model()
    x_test = torch.randn(64, 18, 128)
    modelOutput = model(x_test)
    print("Output shape:", modelOutput.shape)
