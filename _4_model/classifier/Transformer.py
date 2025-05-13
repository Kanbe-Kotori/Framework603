"""
https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf
From https://github.com/thuml/Time-Series-Library
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from _4_model.layer.Transformer import Encoder, EncoderLayer
from _4_model.layer.Attention import FullAttention, AttentionLayer
from _4_model.layer.Embedding import DataEmbedding


class Model(nn.Module):
    def __init__(self, numNode=18, seqLen=128, embDim=64, ffnDim=128, outputType=6):
        super(Model, self).__init__()
        # Embedding
        self.enc_embedding = DataEmbedding(numNode, embDim, embed_type='fixed', dropout=.1)  # embed_type='timeF'
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(FullAttention(False, attention_dropout=.1), embDim, n_heads=4),
                    embDim,
                    ffnDim,
                    dropout=.1,
                    activation='gelu'
                ) for _ in range(2)  # e_layers
            ],
            norm_layer=torch.nn.LayerNorm(embDim)
        )
        # Decoder
        self.act = F.gelu
        self.dropout = nn.Dropout(.1)
        self.output = nn.Linear(embDim * seqLen, outputType)

    def forward(self, x):
        x = x.permute([0, 2, 1])  # [B, L, C]

        xEnc = self.enc_embedding(x, None)
        xEnc, _ = self.encoder(xEnc, attn_mask=None)

        # Output
        z = self.act(xEnc)
        z = self.dropout(z)
        # no need to mask
        # z = z * x_mark_enc.unsqueeze(-1)
        z = z.reshape(z.shape[0], -1)  # (B, L * embDim)
        z = self.output(z)
        return z


if __name__ == '__main__':
    model = Model()
    x_test = torch.randn(64, 18, 128)
    output = model(x_test)
    print("Output shape:", output.shape)
