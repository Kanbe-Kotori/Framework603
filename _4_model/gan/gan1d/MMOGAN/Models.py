import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, inputChannel=18, outputType=6):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(inputChannel, 64, 3, 1, 1),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, 3, 1, 1),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, 3, 1, 1),
            nn.BatchNorm1d(256),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 512, 3, 1, 1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(512, outputType)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.fc(x)
        return x

    def outputFeature(self, x):
        """
        :param x: input tensor.
        :return: feature before output layer.
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        z = self.conv4(x)
        return z

    def predict(self, z):
        """
        :param z: feature.
        :return: model prediction result.
        """
        return self.fc(z)


class CWCNN(nn.Module):
    def __init__(self, inputChannel=18, outputType=6):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(inputChannel, 54, 3, 1, 1, groups=inputChannel),
            nn.BatchNorm1d(54),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(54, 128, 3, 1, 1),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, 3, 1, 1),
            nn.BatchNorm1d(256),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 512, 3, 1, 1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(512, outputType)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.fc(x)
        return x

    def outputFeature(self, x):
        """
        :param x: input tensor.
        :return: feature before output layer.
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        z = self.conv4(x)
        return z

    def predict(self, z):
        """
        :param z: feature.
        :return: model prediction result.
        """
        return self.fc(z)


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
            nn.Linear(inputSize, 256),
            nn.ReLU(True),
            nn.Linear(256, 128),
            nn.ReLU(True),
            nn.Linear(128, 64),
            nn.ReLU(True),
            # nn.Linear(64, 32),
            # nn.ReLU(True),
            nn.Linear(64, 1),
            nn.Sigmoid()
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
