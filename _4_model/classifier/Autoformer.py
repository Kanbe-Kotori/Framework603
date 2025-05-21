"""
NIPS2021 paper
https://arxiv.org/abs/2106.13008
https://openreview.net/forum?id=I55UqU-M11y
From https://github.com/thuml/Time-Series-Library
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from _4_model.layer.Embedding import DataEmbeddingWithoutPos
from _4_model.layer.Autoformer import Encoder, EncoderLayer, my_Layernorm, series_decomp, AutoCorrelation, AutoCorrelationLayer


class Model(nn.Module):
    def __init__(self, seqLen=128, numNode=18, embDim=64, ffnDim=128, movingAvg=25, outputType=6):
        super(Model, self).__init__()
        self.decomp = series_decomp(movingAvg)
        self.enc_embedding = DataEmbeddingWithoutPos(numNode, embDim, 'fixed', dropout=.1)
        # Encoder
        self.encoder = Encoder([
            EncoderLayer(
                AutoCorrelationLayer(
                    AutoCorrelation(False, factor=5, attention_dropout=.1, output_attention=False),
                    embDim, n_heads=4),
                embDim,
                ffnDim,
                moving_avg=movingAvg,
                dropout=.1,
                activation='gelu'
            ) for _ in range(2)],
            norm_layer=my_Layernorm(embDim)
        )
        # Decoder
        self.act = F.gelu
        self.dropout = nn.Dropout(.1)
        self.output = nn.Linear(embDim * seqLen, outputType)

    def forward(self, x):
        x = x.permute([0, 2, 1])  # [B, L, C]
        xEnc = self.enc_embedding(x, None)
        xEnc, attns = self.encoder(xEnc, attn_mask=None)

        z = self.act(xEnc)
        z = self.dropout(z)
        # no need to mask
        # z = z * x_mark_enc.unsqueeze(-1)
        z = z.reshape(z.shape[0], -1)
        z = self.output(z)
        return z


if __name__ == "__main__":
    model = Model()
    x_test = torch.randn(64, 18, 128)
    modelOutput = model(x_test)
    print("Output shape:", modelOutput.shape)
