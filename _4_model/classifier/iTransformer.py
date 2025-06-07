"""
ICLR2024 paper
https://arxiv.org/abs/2310.06625
https://openreview.net/forum?id=JePfAI8fah
From https://github.com/thuml/Time-Series-Library
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from _4_model.layer.Transformer import Encoder, EncoderLayer
from _4_model.layer.Attention import FullAttention, AttentionLayer
from _4_model.layer.Embedding import DataEmbeddingInverted


class Model(nn.Module):
    def __init__(self, seqLen=128, numNode=18, embDim=64, ffnDim=128, outputType=6):
        super(Model, self).__init__()
        # Embedding
        self.enc_embedding = DataEmbeddingInverted(seqLen, embDim, dropout=.1)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, attention_dropout=.1, output_attention=False), embDim, n_heads=4),
                    embDim,
                    ffnDim,
                    dropout=.1,
                    activation='gelu'
                ) for _ in range(2)  # e_layers = 2
            ],
            norm_layer=torch.nn.LayerNorm(embDim)
        )
        # Decoder
        self.act = F.gelu
        self.dropout = nn.Dropout(.1)
        self.output = nn.Linear(embDim * numNode, outputType)

    def forward(self, x):
        x = x.permute([0, 2, 1])  # [B, L, C]

        # Embedding
        enc_out = self.enc_embedding(x, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # Output
        output = self.act(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.output(output)
        return output


if __name__ == "__main__":
    model = Model()
    x_test = torch.randn(64, 18, 128)
    modelOutput = model(x_test)
    print("Output shape:", modelOutput.shape)
