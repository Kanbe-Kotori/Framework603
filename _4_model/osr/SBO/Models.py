import torch
import torch.nn as nn


class AE_A(nn.Module):
    def __init__(self):
        super(AE_A, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(18, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        self.bottleNeck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7, 128)
        )

        self.bottleNeckT = nn.Sequential(
            nn.Linear(128, 64*7),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.BatchNorm1d(64),
            nn.ConvTranspose1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.ConvTranspose1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.ConvTranspose1d(32, 18, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

        self.lossFunc = nn.MSELoss()
        self.lossWeights = [1] * 8 + [2] * 4 + [4] * 6

    def encode(self, x):
        z = self.encoder(x)
        z = self.bottleNeck(z)
        return z

    def decode(self, z):
        x = self.bottleNeckT(z)
        x = x.reshape([-1, 64, 7])
        x = self.decoder(x)
        return x

    def forward(self, x):
        z = self.encode(x)
        xRecon = self.decode(z)
        loss = torch.tensor(0., requires_grad=True).cuda()
        for i in range(18):
            loss += self.lossWeights[i] * self.lossFunc(x[:, i, :], xRecon[:, i, :])
        return z, xRecon, loss


class AE_B(nn.Module):
    def __init__(self):
        super(AE_B, self).__init__()
        self.encoders = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(100, 50),
                nn.ReLU(),
                nn.Linear(50, 25),
                nn.ReLU(),
            ) for _ in range(18)]
        )

        self.bottleNeck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(18*25, 128),
            nn.Tanh()
        )

        self.bottleNeckT = nn.Sequential(
            nn.Linear(128, 18*25),
            nn.ReLU()
        )

        self.decoders = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(25, 50),
                nn.ReLU(),
                nn.Linear(50, 100),
                nn.Tanh()
            ) for _ in range(18)]
        )

    def encode(self, x):
        xChannels = torch.split(x, 1, dim=1)
        z = [encoder(channel) for encoder, channel in zip(self.encoders, xChannels)]
        z = torch.cat(z, dim=1)
        return self.bottleNeck(z)

    def decode(self, z):
        z = self.bottleNeckT(z)
        z = z.reshape([-1, 18, 25])
        zChannels = torch.split(z, 1, dim=1)
        x = [decoder(channel) for decoder, channel in zip(self.decoders, zChannels)]
        return torch.cat(x, dim=1)

    def forward(self, x):
        z = self.encode(x)
        x = self.decode(z)
        return z, x


class AE_C(nn.Module):
    def __init__(self):
        super(AE_C, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(18, 36, kernel_size=4, stride=2, padding=1, groups=18),
            nn.BatchNorm1d(36),
            nn.ReLU(),
            nn.Conv1d(36, 72, kernel_size=4, stride=2, padding=1, groups=18),
            nn.BatchNorm1d(72),
            nn.ReLU(),
            nn.Conv1d(72, 72, kernel_size=3, stride=2, padding=1, groups=18),
            nn.BatchNorm1d(72),
            nn.ReLU(),
            nn.Conv1d(72, 72, kernel_size=3, stride=2, padding=1, groups=18),
            nn.BatchNorm1d(72),
            nn.ReLU(),
        )

        self.bottleNeck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(72*7, 128),
        )

        self.bottleNeckT = nn.Sequential(
            nn.Linear(128, 72*7),
        )

        self.decoder = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm1d(72),
            nn.ConvTranspose1d(72, 72, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(72),
            nn.ConvTranspose1d(72, 72, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(72),
            nn.ConvTranspose1d(72, 36, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(36),
            nn.ConvTranspose1d(36, 18, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def encode(self, x):
        z = self.encoder(x)
        z = self.bottleNeck(z)
        return z

    def decode(self, z):
        x = self.bottleNeckT(z)
        x = x.reshape([-1, 72, 7])
        x = self.decoder(x)
        return x

    def forward(self, x):
        z = self.encode(x)
        x = self.decode(z)
        return z, x


class contraModel(nn.Module):
    def __init__(self, inChannel=18):
        super(contraModel, self).__init__()

        self.CWConv1 = nn.Conv1d(inChannel, inChannel, 7, 1, 3, groups=inChannel)
        self.bn = nn.BatchNorm1d(inChannel)
        self.FA_pooling = lambda x, dim: torch.mean(x, dim=dim, keepdim=True)

        self.CWConv2 = nn.Sequential(
            nn.Conv1d(in_channels=inChannel, out_channels=inChannel * 3, kernel_size=3, stride=1,
                      padding=1, groups=inChannel),
            nn.BatchNorm1d(18*3),
            nn.ReLU()
        )  # [batch, 18, 100]

        self.CWConv3 = nn.Sequential(
            nn.Conv1d(in_channels=inChannel * 3, out_channels=inChannel * 6, kernel_size=3, stride=1,
                      padding=1, groups=inChannel),
            nn.BatchNorm1d(18*6),
            nn.ReLU()
        )

        self.CWConv4 = nn.Sequential(
            nn.Conv1d(in_channels=inChannel * 6, out_channels=inChannel * 6, kernel_size=3, stride=1,
                      padding=1, groups=inChannel),
            nn.BatchNorm1d(18*6),
            nn.ReLU()
        )

        # self.pooling = nn.MaxPool1d(kernel_size=2)
        self.pooling = lambda x, dim: torch.mean(x, dim)

        self.fc = nn.Sequential(
            nn.Linear(108, 32),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.CWConv1(x)
        w = self.FA_pooling(x, dim=2)
        x = nn.functional.relu(self.bn(x*w))

        x = self.CWConv2(x)
        x = self.CWConv3(x)
        x = self.CWConv4(x)

        x = self.pooling(x, dim=-1).reshape(-1, 108)
        return self.fc(x)


class Classifier(nn.Module):
    def __init__(self):
        super(Classifier, self).__init__()
        self.fc = nn.Linear(32, 7)

    def forward(self, x):
        return self.fc(x)
