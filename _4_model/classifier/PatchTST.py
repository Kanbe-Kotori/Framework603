"""
ICLR2023 paper
https://arxiv.org/abs/2211.14730
https://openreview.net/forum?id=Jbdc0vTOcol
From https://github.com/thuml/Time-Series-Library
"""
import torch
from torch import nn
from _4_model.layer.Transformer import Encoder, EncoderLayer
from _4_model.layer.Attention import FullAttention, AttentionLayer
from _4_model.layer.Embedding import PatchEmbedding


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [B x nvars x embDim x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):
    """
    Paper link: https://arxiv.org/pdf/2211.14730.pdf
    """

    def __init__(self, seqLen=128, numNode=18, patchLen=16, stride=8, embDim=64, numClass=6):
        super().__init__()

        self.patch_embedding = PatchEmbedding(embDim, patchLen, stride, stride, dropout=.1)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(FullAttention(False, attention_dropout=.1), embDim, n_heads=4),
                    embDim,
                    128,  # ffnDim
                    dropout=.1,
                    activation='gelu'
                ) for _ in range(2)  # numEncoder
            ],
            norm_layer=torch.nn.LayerNorm(embDim)
        )

        self.head = embDim * int((seqLen - patchLen) / stride + 2)
        self.flatten = nn.Flatten(start_dim=-2)
        self.dropout = nn.Dropout(.1)
        self.output1 = nn.Linear(self.head * numNode, 512)
        self.output2 = nn.Linear(512, numClass)

    def latent(self, x):
        xEnc, N = self.patch_embedding(x)  # [B*N, patchLen, patchNum] or [B*N, C, L]

        xEnc, _ = self.encoder(xEnc)  # [B*N, C, L]
        xEnc = xEnc.reshape([-1, N, xEnc.shape[-2], xEnc.shape[-1]])  # [B, N, C, L]
        xEnc = xEnc.permute(0, 1, 3, 2)  # [B, N, L, C]

        z = self.flatten(xEnc)
        z = self.dropout(z)
        z = z.reshape(z.shape[0], -1)
        z = self.output1(z)
        return z

    def forward(self, x):
        z = self.latent(x)
        return self.output2(z)


if __name__ == '__main__':
    model = Model()
    x_test = torch.randn(64, 18, 128)
    modelOutput = model(x_test)
    print("Output shape:", modelOutput.shape)
