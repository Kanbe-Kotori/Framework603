import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, noiseSize=100, outputSize=512):
        super(Generator, self).__init__()

        self.main = nn.Sequential(
            nn.Linear(noiseSize, 2048),
            nn.ReLU(True),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(True),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, outputSize),
        )

    def forward(self, x):
        x = self.main(x)
        return x


class Discriminator(nn.Module):
    def __init__(self, inputSize=512):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(inputSize, 512),
            nn.ReLU(True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.main(x)


def weights_init(m):
    className = m.__class__.__name__
    if className.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif className.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
