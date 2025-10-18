import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, BatchNorm


class LSTM(nn.Module):
    def __init__(self, numClass=8):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(18, 64, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 512)
        )
        self.output = nn.Linear(512, numClass)

    def forward(self, x):
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        x = x.permute(0, 2, 1)
        z, _ = self.lstm(x, None)
        return self.fc(z[:, -1, :])


class BiLSTM(nn.Module):
    def __init__(self, numClass=8):
        super(BiLSTM, self).__init__()
        self.lstm = nn.LSTM(18, 64, num_layers=1, bidirectional=True, batch_first=True)
        self.fc = nn.Sequential(
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 512)
        )
        self.output = nn.Linear(512, numClass)

    def forward(self, x):
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        x = x.permute(0, 2, 1)
        z, _ = self.lstm(x, None)
        return self.fc(z[:, -1, :])


class CNNLSTM(nn.Module):
    def __init__(self):
        super(CNNLSTM, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(18, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, 3, 1, 1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        self.pooling = lambda x, dim: torch.mean(x, dim=dim)

        self.lstm1 = nn.LSTM(18, 64, batch_first=True, num_layers=1)
        self.lstm2 = nn.LSTM(64, 64, batch_first=True, num_layers=1)

        self.fc = nn.Linear(128, 512)
        self.output = nn.Linear(512, 8)

    def forward(self, x):
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        x1 = x.permute(0, 2, 1)

        x = self.conv(x)
        x = self.pooling(x, dim=-1)  # [64, 64]

        h1, _ = self.lstm1(x1, None)
        h2, _ = self.lstm2(h1, None)

        out = torch.cat([h2[:, -1, :], x], dim=-1)
        out = self.fc(out)
        return out


class CWCNN(nn.Module):
    def __init__(self, inChannel=18, outputType=8):
        super(CWCNN, self).__init__()
        self.channel = inChannel

        self.CWConv1 = nn.Conv1d(inChannel, inChannel, 7, 1, 3, groups=inChannel)
        self.bn = nn.BatchNorm1d(inChannel)
        self.FA_pooling = lambda x, dim: torch.mean(x, dim=dim, keepdim=True)

        self.CWConv2 = nn.Sequential(
            nn.Conv1d(in_channels=inChannel, out_channels=inChannel * 3, kernel_size=3, stride=1,
                      padding=1, groups=inChannel),
            nn.BatchNorm1d(inChannel*3),
            nn.ReLU()
        )  # [batch, 18, 100]

        self.CWConv3 = nn.Sequential(
            nn.Conv1d(in_channels=inChannel * 3, out_channels=inChannel * 6, kernel_size=3, stride=1,
                      padding=1, groups=inChannel),
            nn.BatchNorm1d(inChannel*6),
            nn.ReLU()
        )

        self.CWConv4 = nn.Sequential(
            nn.Conv1d(in_channels=inChannel * 6, out_channels=inChannel * 6, kernel_size=3, stride=1,
                      padding=1, groups=inChannel),
            nn.BatchNorm1d(inChannel*6),
            nn.ReLU()
        )

        # self.pooling = nn.MaxPool1d(kernel_size=2)
        self.pooling = lambda x, dim: torch.mean(x, dim)

        self.fc = nn.Linear(inChannel*6, 512)
        self.output = nn.Linear(512, outputType)

    def forward(self, x):
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        x = self.CWConv1(x)
        w = self.FA_pooling(x, dim=2)
        x = nn.functional.relu(self.bn(x*w))

        x = self.CWConv2(x)
        x = self.CWConv3(x)
        x = self.CWConv4(x)

        x = self.pooling(x, dim=-1).reshape(-1, 6*self.channel)
        z = self.fc(x)
        return z


class CNN(nn.Module):
    def __init__(self, inChannel=18, faultType=6):
        super(CNN, self).__init__()

        self.convBlock = nn.Sequential(
            nn.Conv1d(inChannel, 32, 5, 1, 2),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, 1, 2),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.ReLU(),
        )

        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 32, 512)
        )
        self.output = nn.Linear(512, faultType)

    def forward(self, x):
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        x = self.convBlock(x)
        x = self.dense(x)
        return x


class GCN(nn.Module):
    def __init__(self, matrix, outType=6):
        super(GCN, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()
        self.edge = torch.nonzero(self.matrix, as_tuple=False).t().contiguous()
        self.weight = self.matrix[self.matrix != 0]

        self.gcn1 = GCNConv(1, 32)
        self.bn1 = nn.Sequential(
            BatchNorm(18),
            nn.ReLU()
        )
        self.gcn2 = GCNConv(32, 32)
        self.bn2 = nn.Sequential(
            BatchNorm(18),
            nn.ReLU()
        )

        self.pooling = lambda x, dim: x.mean(dim=dim)
        self.fc = nn.Linear(18 * 32, 512)
        self.output = nn.Linear(512, outType)

    def forward(self, x):
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        B, N, L = x.shape

        x = x.permute([0, 2, 1]).reshape([-1, N, 1])  # 64,18,100 -> 6400,18,1
        x = self.gcn1(x, self.edge, self.weight)
        x = self.bn1(x)
        x = self.gcn2(x, self.edge, self.weight)
        x = x.reshape([-1, L, N*32])
        x = self.pooling(x, dim=1)

        x = self.fc(x)
        return x


class GAT(nn.Module):
    def __init__(self, matrix, outType=6):
        super(GAT, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()
        self.edge = torch.nonzero(self.matrix, as_tuple=False).t().contiguous()

        self.gat1 = GATConv(1, 8, 4)
        self.bn1 = nn.Sequential(
            BatchNorm(32),
            nn.ReLU()
        )
        self.gat2 = GATConv(32, 8, 4)

        self.pooling = lambda x, dim: x.mean(dim=dim)
        self.fc = nn.Linear(18 * 32, 512)
        self.output = nn.Linear(512, outType)

    def forward(self, x):
        z = self.latent(x)
        return self.output(z)

    def latent(self, x):
        B, N, L = x.shape

        x = x.permute([0, 2, 1]).reshape([-1, 1])  # 64,18,100 -> 6400,18
        x = self.gat1(x, self.edge)
        x = self.bn1(x)
        x = self.gat2(x, self.edge)
        x = x.reshape([-1, L, N * 32])
        x = self.pooling(x, dim=1)

        x = self.fc(x)
        return x
