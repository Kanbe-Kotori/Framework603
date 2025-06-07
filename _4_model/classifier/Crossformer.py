"""
ICLR2023 paper
https://openreview.net/forum?id=vSVLM2j9eie
From https://github.com/thuml/Time-Series-Library
"""
import torch
import torch.nn as nn
from einops import rearrange
from _4_model.layer.Crossformer import scale_block, Encoder
from _4_model.layer.Embedding import PatchEmbedding

from math import ceil


class Model(nn.Module):
    def __init__(self, seqLen=128, numNode=18, embDim=64, ffnDim=128, outputType=6):
        super(Model, self).__init__()
        self.seg_len = 12
        self.win_size = 2

        # The padding operation to handle invisible sgemnet length
        self.inLen = ceil(1.0 * seqLen / self.seg_len) * seqLen
        self.in_seg_num = self.inLen // self.seg_len
        self.out_seg_num = ceil(self.in_seg_num / (self.win_size ** (2 - 1)))  # e_layers=2
        self.head_nf = embDim * self.out_seg_num

        # Embedding
        self.enc_value_embedding = PatchEmbedding(embDim, self.seg_len, self.seg_len, self.inLen - seqLen, 0)
        self.enc_pos_embedding = nn.Parameter(torch.randn(1, numNode, self.in_seg_num, embDim))
        self.pre_norm = nn.LayerNorm(embDim)

        # Encoder
        self.encoder = Encoder(
            [scale_block(
                1 if l == 0 else self.win_size, embDim, 4, ffnDim, 1, 0.1,
                self.in_seg_num if l == 0 else ceil(self.in_seg_num / self.win_size ** l), 5  # factor=5
            ) for l in range(2)]  # e_layers=2
        )

        self.flatten = nn.Flatten(start_dim=-2)
        self.dropout = nn.Dropout(0.1)
        self.projection = nn.Linear(self.head_nf * numNode, outputType)

    def forward(self, x):
        x, n_vars = self.enc_value_embedding(x)

        x = rearrange(x, '(b d) seg_num embDim -> b d seg_num embDim', d=n_vars)
        x += self.enc_pos_embedding
        x = self.pre_norm(x)
        enc_out, _ = self.encoder(x)

        z = self.flatten(enc_out[-1].permute(0, 1, 3, 2))
        z = self.dropout(z)
        z = z.reshape(z.shape[0], -1)
        z = self.projection(z)
        return z


if __name__ == "__main__":
    model = Model()
    x_test = torch.randn(64, 18, 128)
    modelOutput = model(x_test)
    print("Output shape:", modelOutput.shape)
