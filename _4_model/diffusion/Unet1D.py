import math
import torch
import torch.nn as nn

UnetFeatures = [128, 256, 384, 512]
tembDim = 128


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


class ConvBlock(nn.Module):
    def __init__(self, inChannel, outChannel):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(inChannel, outChannel, 3, 1, 1),
            nn.BatchNorm1d(outChannel),
            Swish(),
        )
        self.tembProj = nn.Sequential(
            nn.Linear(tembDim, outChannel),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(outChannel, outChannel, kernel_size=3, padding=1),
            nn.BatchNorm1d(outChannel),
            Swish(),
        )

    def forward(self, x, temb):
        x = self.conv1(x)
        temb = self.tembProj(temb)[:, :, None]
        x += temb
        return self.conv2(x)


class Down(nn.Module):
    def __init__(self, inChannel, conv=False):
        super(Down, self).__init__()
        if conv:
            self.main = nn.Conv1d(inChannel, inChannel, 3, 2, 1)
        else:
            self.main = nn.MaxPool1d(2)

    def forward(self, x, temb):
        return self.main(x)


class Up(nn.Module):
    def __init__(self, inChannel, outChannel, conv=False):
        super(Up, self).__init__()
        if conv:
            self.main = nn.ConvTranspose1d(inChannel, outChannel, 3, 2, 1)
        else:
            self.main = nn.Sequential(
                nn.Upsample(scale_factor=2),
                nn.Conv1d(inChannel, outChannel, 3, 1, 1)
            )

    def forward(self, x, temb):
        return self.main(x)


class UNet(nn.Module):
    def __init__(self, T, inChannel, features=UnetFeatures):
        super(UNet, self).__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.tembLayer = TimeEmbedding(T, features[0], tembDim)

        currentChannel = inChannel
        channels = []
        # Encoder
        for feature in features:
            self.encoder.append(ConvBlock(currentChannel, feature))
            self.encoder.append(Down(currentChannel, False))
            currentChannel = feature
            channels.append(currentChannel)

        # Bottleneck
        self.bottleneck = ConvBlock(features[-1], features[-1])
        currentChannel = features[-1]

        # Decoder
        for feature in reversed(features):
            self.decoder.append(Up(currentChannel, feature, False))
            self.decoder.append(ConvBlock(feature + channels.pop(), feature))
            currentChannel = feature

        # output
        self.output = nn.Sequential(
            nn.Conv1d(features[0], inChannel, kernel_size=1),
        )

    def forward(self, x, t):
        temb = self.tembLayer(t)
        skipConnections = []

        # Encoder
        for ind in range(0, len(self.encoder), 2):
            x = self.encoder[ind](x, temb)
            skipConnections.append(x)
            x = self.encoder[ind+1](x, temb)

        # Bottleneck
        x = self.bottleneck(x, temb)
        skipConnections = skipConnections[::-1]

        # Decoder
        for ind in range(0, len(self.decoder), 2):
            x = self.decoder[ind](x, temb)
            skip = skipConnections[ind//2]
            concat = torch.cat((skip, x), dim=1)
            x = self.decoder[ind+1](concat, temb)

        return self.output(x)


class AttnBlock(nn.Module):
    def __init__(self, inChannel):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, inChannel)
        self.proj_q = nn.Conv1d(inChannel, inChannel, 1, stride=1, padding=0)
        self.proj_k = nn.Conv1d(inChannel, inChannel, 1, stride=1, padding=0)
        self.proj_v = nn.Conv1d(inChannel, inChannel, 1, stride=1, padding=0)
        self.proj = nn.Conv1d(inChannel, inChannel, 1, stride=1, padding=0)

    def forward(self, x):
        B, C, L = x.shape
        h = self.group_norm(x)
        q = self.proj_q(h)
        k = self.proj_k(h)
        v = self.proj_v(h)

        q = q.permute(0, 2, 1).view(B, L, C)
        k = k.view(B, C, L)
        w = torch.bmm(q, k) * (int(C) ** (-0.5))
        assert list(w.shape) == [B, L, L]
        w = nn.functional.softmax(w, dim=-1)

        v = v.permute(0, 2, 1).view(B, L, C)
        h = torch.bmm(w, v)
        assert list(h.shape) == [B, L, C]
        h = h.view(B, L, C).permute(0, 2, 1)
        h = self.proj(h)

        return x + h


class ResBlock(nn.Module):
    def __init__(self, inChannel, outChannel, dropout, attn=False):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, inChannel),
            Swish(),
            nn.Conv1d(inChannel, outChannel, 3, stride=1, padding=1),
        )
        self.temb_proj = nn.Sequential(
            Swish(),
            nn.Linear(tembDim, outChannel),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, outChannel),
            Swish(),
            nn.Dropout(dropout),
            nn.Conv1d(outChannel, outChannel, 3, stride=1, padding=1),
        )
        if inChannel != outChannel:
            self.shortcut = nn.Conv1d(inChannel, outChannel, 1, stride=1, padding=0)
        else:
            self.shortcut = nn.Identity()
        if attn:
            self.attn = AttnBlock(outChannel)
        else:
            self.attn = nn.Identity()

    def forward(self, x, temb):
        h = self.block1(x)
        h += self.temb_proj(temb)[:, :, None]
        h = self.block2(h)

        h = h + self.shortcut(x)
        h = self.attn(h)
        return h


class AttnUNet(nn.Module):
    def __init__(self, T, channel, multipliers, attn, numResBlocks, dropout):
        super().__init__()
        assert all([i < len(multipliers) for i in attn]), 'attn index out of bound'
        self.time_embedding = TimeEmbedding(T, channel, tembDim)

        self.head = nn.Conv1d(18, channel, kernel_size=3, stride=1, padding=1)
        self.downBlocks = nn.ModuleList()
        chs = [channel]
        now_ch = channel
        for i, mult in enumerate(multipliers):
            out_ch = channel * mult
            for _ in range(numResBlocks):
                self.downBlocks.append(
                    ResBlock(now_ch, out_ch, dropout, attn=(i in attn))
                )
                now_ch = out_ch
                chs.append(now_ch)
            if i != len(multipliers) - 1:
                self.downBlocks.append(Down(now_ch, True))
                chs.append(now_ch)

        self.middleBlocks = nn.ModuleList([
            ResBlock(now_ch, now_ch, dropout, attn=True),
            ResBlock(now_ch, now_ch, dropout, attn=False),
        ])

        self.upBlocks = nn.ModuleList()
        for i, mult in reversed(list(enumerate(multipliers))):
            out_ch = channel * mult
            for _ in range(numResBlocks + 1):
                self.upBlocks.append(
                    ResBlock(chs.pop() + now_ch, out_ch, dropout=dropout, attn=(i in attn))
                )
                now_ch = out_ch
            if i != 0:
                self.upBlocks.append(Up(now_ch, now_ch))
        assert len(chs) == 0

        self.tail = nn.Sequential(
            nn.GroupNorm(32, now_ch),
            Swish(),
            nn.Conv1d(now_ch, 18, 3, stride=1, padding=1)
        )

    def forward(self, x, t):
        temb = self.time_embedding(t)
        h = self.head(x)
        hs = [h]
        for layer in self.downBlocks:
            h = layer(h, temb)
            hs.append(h)
        for layer in self.middleBlocks:
            h = layer(h, temb)
        for layer in self.upBlocks:
            if isinstance(layer, ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = layer(h, temb)
        h = self.tail(h)

        assert len(hs) == 0
        return h


# if __name__ == '__main__':
#     model = UNet(1000, 18)
#     x = torch.randn((20, 18, 128))
#     t = torch.randint(1000, size=(x.shape[0], ), device=x.device)
#     output = model(x, t)
#     print(output.shape)
