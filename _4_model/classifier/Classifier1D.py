import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    A general 2 layer MLP.
    """

    def __init__(self, inputNum: int = 512, outputNum: int = 10):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(in_features=inputNum, out_features=128),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Linear(in_features=128, out_features=32),
            nn.ReLU()
        )
        self.output = nn.Linear(32, outputNum)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.output(x)


class C4L2(nn.Module):
    def __init__(self, inputNum: int = 512, inputChannel: int = 1, faultType=10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(inputChannel, 16, 3, 1, 1),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, 3, 1, 1),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(64, 64, 3, 1, 1),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.LeakyReLU(0.1)
        )
        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (inputNum // 16), 128),
            nn.LeakyReLU(0.1)
        )
        self.output = nn.Linear(128, faultType)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.dense(x)
        return self.output(x)


class WDCNN512(nn.Module):
    """
    A general WDCNN model for 512 length samples.
    """

    def __init__(self, inputChannel: int = 1, faultType: int = 10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(inputChannel, 16, 64, 16, 24),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, 3, 1, 0),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3, 128),
            nn.ReLU()
        )
        self.output = nn.Linear(128, faultType)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.dense(x)
        return self.output(x)


class WDCNN2048(nn.Module):
    """
    A general WDCNN model for 2048 length samples.
    """

    def __init__(self, inputChannel: int = 1, faultType: int = 10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(inputChannel, 16, 64, 16, 24),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, 3, 1, 1),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(64, 64, 3, 1, 1),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(64, 64, 3, 1, 0),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3, 128),
            nn.ReLU()
        )
        self.output = nn.Linear(128, faultType)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.dense(x)
        return self.output(x)


class WDCNN512mini(nn.Module):
    """
    A simplified version of WDCNN.
    """

    def __init__(self, inputChannel: int = 1, outputNum: int = 10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=inputChannel, out_channels=16, kernel_size=64, stride=8, padding=28),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.ReLU()
        )
        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3, 256),
            nn.ReLU()
        )
        self.output = nn.Linear(256, outputNum)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.dense(x)
        return self.output(x)


class LSTM(nn.Module):
    def __init__(self, inputNum: int = 512, num_classes=10):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=16, num_layers=3, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * inputNum, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        h0 = torch.zeros(3, x.size(0), 16).cuda()
        c0 = torch.zeros(3, x.size(0), 16).cuda()
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out)
        return out


class CNNLSTM(nn.Module):
    def __init__(self, inputNum: int = 512, num_classes=10):
        super(CNNLSTM, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.lstm = nn.LSTM(input_size=32, hidden_size=64, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        h0 = torch.zeros(2, x.size(0), 64).cuda()
        c0 = torch.zeros(2, x.size(0), 64).cuda()
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.fc(out)
        return out
