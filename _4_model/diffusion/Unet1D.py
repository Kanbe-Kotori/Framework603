import math
import torch
import torch.nn as nn

UnetFeatures = [32, 64, 128, 256]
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
            Swish(),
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
    def __init__(self, inChannel, conv=False):
        super(Up, self).__init__()
        if conv:
            self.main = nn.ConvTranspose1d(inChannel, inChannel // 2, 3, 2, 1)
        else:
            self.main = nn.Sequential(
                nn.Upsample(scale_factor=2),
                nn.Conv1d(inChannel, inChannel // 2, 3, 1, 1)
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
        # Encoder
        for feature in features:
            self.encoder.append(ConvBlock(currentChannel, feature))
            self.encoder.append(Down(currentChannel, False))
            currentChannel = feature

        # Bottleneck
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)

        # Decoder
        for feature in reversed(features):
            self.decoder.append(Up(feature * 2, False))
            self.decoder.append(ConvBlock(feature * 2, feature))

        # output
        self.output = nn.Conv1d(features[0], inChannel, kernel_size=1)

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


# if __name__ == '__main__':
#     model = UNet(1000, 18)
#     x = torch.randn((20, 18, 128))
#     t = torch.randint(1000, size=(x.shape[0], ), device=x.device)
#     output = model(x, t)
#     print(output.shape)
