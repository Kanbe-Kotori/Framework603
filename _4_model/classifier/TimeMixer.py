"""
ICLR2024 paper
https://arxiv.org/abs/2405.14616
https://openreview.net/forum?id=7oLshfEIC2
From https://github.com/thuml/Time-Series-Library
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from _4_model.layer.Autoformer import series_decomp
from _4_model.layer.Embedding import DataEmbeddingWithoutPos


class Normalize(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=False, subtract_last=False, non_norm=False):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        """
        super(Normalize, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if self.affine:
            self._init_params()

    def forward(self, x, mode: str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.non_norm:
            return x
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.non_norm:
            return x
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x


class DFTSeriesDecomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, topK=5):
        super(DFTSeriesDecomp, self).__init__()
        self.topK = topK

    def forward(self, x):
        xf = torch.fft.rfft(x)
        freq = abs(xf)
        freq[0] = 0
        top_k_freq, top_list = torch.topk(freq, self.topK)
        xf[freq <= top_k_freq.min()] = 0
        x_season = torch.fft.irfft(xf)
        x_trend = x - x_season
        return x_season, x_trend


class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up mixing season pattern
    """
    def __init__(self, seqLen=128, downSampleRatio=2):
        super(MultiScaleSeasonMixing, self).__init__()

        self.downSampleLayers = torch.nn.ModuleList([
            nn.Sequential(
                torch.nn.Linear(
                    seqLen // (downSampleRatio ** i),
                    seqLen // (downSampleRatio ** (i + 1)),
                ),
                nn.GELU(),
                torch.nn.Linear(
                    seqLen // (downSampleRatio ** (i + 1)),
                    seqLen // (downSampleRatio ** (i + 1)),
                ),
            )
            for i in range(2)  # downSampleLayers
        ])

    def forward(self, seasonList):
        # mixing high->low
        out_high = seasonList[0]
        out_low = seasonList[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(seasonList) - 1):
            out_low_res = self.downSampleLayers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(seasonList) - 1:
                out_low = seasonList[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """
    Top-down mixing trend pattern
    """
    def __init__(self, seqLen=128, downSampleRatio=2):
        super(MultiScaleTrendMixing, self).__init__()

        self.up_sampling_layers = torch.nn.ModuleList([
            nn.Sequential(
                torch.nn.Linear(
                    seqLen // (downSampleRatio ** (i + 1)),
                    seqLen // (downSampleRatio ** i),
                ),
                nn.GELU(),
                torch.nn.Linear(
                    seqLen // (downSampleRatio ** i),
                    seqLen // (downSampleRatio ** i),
                ),
            )
            for i in reversed(range(2))  # downSampleLayers
        ])

    def forward(self, trend_list):
        # mixing low->high
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    def __init__(self, useDFT=True, embDim=64, ffnDim=128, movingAvg=25, channelIndependence=False):
        super(PastDecomposableMixing, self).__init__()

        self.layer_norm = nn.LayerNorm(embDim)
        self.dropout = nn.Dropout(.1)

        if useDFT:
            self.decompsition = DFTSeriesDecomp(topK=5)
        else:
            self.decompsition = series_decomp(movingAvg)

        if not channelIndependence:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=embDim, out_features=ffnDim),
                nn.GELU(),
                nn.Linear(in_features=ffnDim, out_features=embDim),
            )
        else:
            self.cross_layer = None

        # Mixing season
        self.mixing_multi_scale_season = MultiScaleSeasonMixing()

        # Mxing trend
        self.mixing_multi_scale_trend = MultiScaleTrendMixing()

        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=embDim, out_features=ffnDim),
            nn.GELU(),
            nn.Linear(in_features=ffnDim, out_features=embDim),
        )

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)

        # Decompose to obtain the season and trend
        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decompsition(x)
            if self.cross_layer is not None:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        # bottom-up season mixing
        out_season_list = self.mixing_multi_scale_season(season_list)
        # top-down trend mixing
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list,
                                                      length_list):
            out = out_season + out_trend
            if self.cross_layer is None:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class Model(nn.Module):

    def __init__(self, numNode=18, seqLen=128, outputType=6, embDim=64, movingAvg=25, channelIndependence=False):
        super(Model, self).__init__()
        self.downSampleRatio = 2
        self.downSampleLayers = 2
        self.downSampleFunc = 'avg'
        self.pdm_blocks = nn.ModuleList([PastDecomposableMixing() for _ in range(2)])  # eLayers

        self.preprocess = series_decomp(movingAvg)
        self.numNode = numNode

        if channelIndependence:
            # embed_type='timeF'
            self.enc_embedding = DataEmbeddingWithoutPos(1, embDim, 'fixed', dropout=.1)
        else:
            # embed_type='timeF'
            self.enc_embedding = DataEmbeddingWithoutPos(numNode, embDim, 'fixed', dropout=.1)

        self.normalize_layers = torch.nn.ModuleList([
            Normalize(numNode, affine=True, non_norm=False)
            for _ in range(self.downSampleLayers + 1)
        ])

        self.act = F.gelu
        self.dropout = nn.Dropout(.1)
        self.output = nn.Linear(embDim * seqLen, outputType)

    def __multi_scale_process_inputs(self, x):
        if self.downSampleFunc == 'max':
            down_pool = torch.nn.MaxPool1d(self.downSampleRatio, return_indices=False)
        elif self.downSampleFunc == 'avg':
            down_pool = torch.nn.AvgPool1d(self.downSampleRatio)
        elif self.downSampleFunc == 'conv':
            down_pool = nn.Conv1d(self.numNode, self.numNode, 3, self.downSampleRatio, 1, padding_mode='circular', bias=False)
            down_pool.cuda()
        else:
            return x
        # B,T,C -> B,C,T
        x = x.permute(0, 2, 1)

        xTemp = x
        xList = [x.permute(0, 2, 1)]
        for i in range(self.downSampleLayers):
            xSampling = down_pool(xTemp)
            xList.append(xSampling.permute(0, 2, 1))
            xTemp = xSampling

        return xList

    def forward(self, x):
        x = x.permute([0, 2, 1])  # [B, L, C]
        xList = self.__multi_scale_process_inputs(x)

        embOutList = []
        for x in xList:
            embOut = self.enc_embedding(x, None)  # [B,T,C]
            embOutList.append(embOut)

        for i in range(len(self.pdm_blocks)):
            embOutList = self.pdm_blocks[i](embOutList)

        embOut = embOutList[0]
        # Output
        z = self.act(embOut)
        z = self.dropout(z)
        # no need to mask
        # z = z * x_mark_enc.unsqueeze(-1)
        z = z.reshape(z.shape[0], -1)
        z = self.output(z)
        return z


if __name__ == '__main__':
    model = Model()
    x_test = torch.randn(64, 18, 128)
    modelOutput = model(x_test)
    print("Output shape:", modelOutput.shape)
