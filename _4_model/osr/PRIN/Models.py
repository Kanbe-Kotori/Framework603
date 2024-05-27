import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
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

    def forward(self, x):
        z = self.encoder(x)
        z = self.bottleNeck(z)
        return z


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.bottleNeckT = nn.Sequential(
            nn.Linear(128, 64 * 7),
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
        self.lossWeights = [1] * 8 + [2] * 4 + [4] * 6

    def forward(self, z, x):
        z = self.bottleNeckT(z)
        z = z.reshape([-1, 64, 7])
        xRecon = self.decoder(z)

        lossFunc = nn.MSELoss().cuda()
        loss = torch.tensor(0., requires_grad=True).cuda()
        for i in range(18):
            loss += self.lossWeights[i] * lossFunc(x[:, i, :], xRecon[:, i, :])
        return xRecon, loss
