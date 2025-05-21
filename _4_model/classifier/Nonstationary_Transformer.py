"""
NIPS2022 paper
https://arxiv.org/abs/2205.14415
https://openreview.net/forum?id=ucNDIDRNjjv
From https://github.com/thuml/Time-Series-Library
"""
import torch
import torch.nn as nn
from _4_model.layer.Transformer import Encoder, EncoderLayer
from _4_model.layer.Attention import DSAttention, AttentionLayer
from _4_model.layer.Embedding import DataEmbedding
import torch.nn.functional as F


class Projector(nn.Module):
    def __init__(self, numNode, seqLen, output_dim, hidden_dims=[64, 32], hidden_layers=2, kernel_size=3):
        super(Projector, self).__init__()

        self.series_conv = nn.Conv1d(seqLen, 1, kernel_size, padding=1, padding_mode='circular', bias=False)

        layers = [nn.Linear(2 * numNode, hidden_dims[0]), nn.ReLU()]
        for i in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dims[i], hidden_dims[i + 1]), nn.ReLU()]

        layers += [nn.Linear(hidden_dims[-1], output_dim, bias=False)]
        self.backbone = nn.Sequential(*layers)

    def forward(self, x, stats):
        # x:     B x S x E
        # stats: B x 1 x E
        # y:     B x O
        batch_size = x.shape[0]
        x = self.series_conv(x)  # B x 1 x E
        x = torch.cat([x, stats], dim=1)  # B x 2 x E
        x = x.view(batch_size, -1)  # B x 2E
        y = self.backbone(x)  # B x O

        return y


class Model(nn.Module):
    def __init__(self, seqLen=128, numNode=18, embDim=64, ffnDim=128, outputType=6):
        super(Model, self).__init__()
        # Embedding
        self.enc_embedding = DataEmbedding(numNode, embDim, embed_type='fixed', dropout=.1)  # embed_type='timeF'

        # Encoder
        self.encoder = Encoder([
            EncoderLayer(
                AttentionLayer(DSAttention(False, attention_dropout=.1, output_attention=False), embDim, 4),
                embDim,
                ffnDim,
                dropout=.1,
                activation='gelu'
            ) for _ in range(2)],  # e_layers
            norm_layer=torch.nn.LayerNorm(embDim)
        )
        # Decoder
        self.act = F.gelu
        self.dropout = nn.Dropout(.1)
        self.projection = nn.Linear(embDim * seqLen, outputType)

        self.tau_learner = Projector(numNode=numNode, seqLen=seqLen, output_dim=1)
        self.delta_learner = Projector(numNode=numNode, seqLen=seqLen, output_dim=seqLen)

    def forward(self, x):
        x = x.permute([0, 2, 1])  # [B, L, C]

        x_raw = x.clone().detach()

        # Normalization
        mean_enc = x.mean(1, keepdim=True).detach()  # B x 1 x E
        std_enc = torch.sqrt(torch.var(x - mean_enc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()  # B x 1 x E
        # B x S x E, B x 1 x E -> B x 1, positive scalar
        tau = self.tau_learner(x_raw, std_enc).exp()
        # B x S x E, B x 1 x E -> B x S
        delta = self.delta_learner(x_raw, mean_enc)
        # embedding
        enc_out = self.enc_embedding(x, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None, tau=tau, delta=delta)

        # Output
        z = self.act(enc_out)  # the output transformer encoder/decoder embeddings don't include non-linearity
        z = self.dropout(z)
        # no need to mask
        # z = z * x_mark_enc.unsqueeze(-1)
        z = z.reshape(z.shape[0], -1)
        z = self.projection(z)
        return z


if __name__ == "__main__":
    model = Model()
    x_test = torch.randn(64, 18, 128)
    modelOutput = model(x_test)
    print("Output shape:", modelOutput.shape)
