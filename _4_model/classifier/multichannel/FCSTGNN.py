import math
from collections import OrderedDict

import torch
import torch.nn as nn


class FCSTGNN(nn.Module):
    def __init__(self, patchSize=16, cnnHidden=8, cnnOut=16, cnnKernel=3, hiddenDim=16, numNode=18, numWindow=9, numClass=6):
        super(FCSTGNN, self).__init__()
        self.patchSize = patchSize

        self.fe1 = FeatureExtractorCNN(1, cnnHidden, cnnOut, kernelSize=cnnKernel)
        self.fe2 = nn.Sequential(
            nn.Linear(cnnOut * patchSize, 2 * hiddenDim),
            nn.BatchNorm1d(2 * hiddenDim)
        )

        self.positionalEncoding = PositionalEncoding(2 * hiddenDim, 0.1, max_len=5000)

        self.MPNN1 = GraphMPNNBlock(2 * hiddenDim, hiddenDim, numNode, windowSize=3, stride=1, decay=0.7, pool='mean')
        self.MPNN2 = GraphMPNNBlock(2 * hiddenDim, hiddenDim, numNode, windowSize=3, stride=2, decay=0.7, pool='mean')

        # self.fc = nn.Sequential(OrderedDict([
        #     ('fc1', nn.Linear(hiddenDim * numWindow * numNode, 2 * hiddenDim)),
        #     ('relu1', nn.ReLU(inplace=True)),
        #     ('fc2', nn.Linear(2 * hiddenDim, 2 * hiddenDim)),
        #     ('relu2', nn.ReLU(inplace=True)),
        #     ('fc3', nn.Linear(2 * hiddenDim, hiddenDim)),
        #     ('relu3', nn.ReLU(inplace=True)),
        #     ('fc4', nn.Linear(hiddenDim, numClass)),
        # ]))
        self.output1 = nn.Sequential(
            nn.Linear(hiddenDim * numWindow * numNode, 2 * hiddenDim),
            nn.ReLU(),
            nn.Linear(2 * hiddenDim, 2 * hiddenDim),
            nn.ReLU(),
            nn.Linear(2 * hiddenDim, 512)
        )
        self.output2 = nn.Linear(512, numClass)

    def latent(self, x):
        assert x.shape[2] % self.patchSize == 0
        x = x.reshape([x.shape[0], x.shape[1], -1, self.patchSize])
        B, N, L, P = x.size()  # batchSize, numNode, timeLen, patchSize

        x = torch.reshape(x, [B * N * L, 1, P])
        x = self.fe1(x)
        x = torch.reshape(x, [B * N * L, -1])
        x = self.fe2(x)
        x = torch.reshape(x, [B, N, L, -1])
        # print('fe shape: ' + str(x.size()))

        # positional encoding
        x = torch.reshape(x, [B * N, L, -1])
        x = self.positionalEncoding(x)
        x = torch.reshape(x, [B, N, L, -1])
        x = torch.transpose(x, 1, 2)  # (B, L, N, F)
        # print('pe shape: ' + str(x.size()))

        MPNNOut1 = self.MPNN1(x)
        # print('mpnn1 shape: ' + str(MPNNOut1.size()))
        MPNNOut2 = self.MPNN2(x)
        # print('mpnn2 shape: ' + str(MPNNOut2.size()))

        features1 = torch.reshape(MPNNOut1, [B, -1])
        features2 = torch.reshape(MPNNOut2, [B, -1])
        x = torch.cat([features1, features2], -1)
        # print('cat shape: ' + str(x.size()))

        z = self.output1(x)
        return z

    def forward(self, x):
        z = self.latent(x)
        return self.output2(z)


class FeatureExtractorCNN(nn.Module):
    def __init__(self, inChannel, hiddenChannel, outChannel, kernelSize=3, stride=1, dropout=0):
        super(FeatureExtractorCNN, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(inChannel, hiddenChannel, kernelSize, stride=stride, bias=False, padding=(kernelSize - 1) // 2),
            nn.BatchNorm1d(hiddenChannel),
            nn.ReLU(),
            # nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(hiddenChannel, outChannel, kernelSize, stride=1, bias=False, padding=(kernelSize - 1) // 2),
            nn.BatchNorm1d(outChannel),
            nn.ReLU(),
            # nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).cuda()
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(100.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x = x + torch.Tensor(self.pe[:, :x.size(1)],
        #                  requires_grad=False)
        # print(self.pe[0, :x.size(1),2:5])
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
        # return x


class GraphMPNNBlock(nn.Module):
    def __init__(self, inDim, outDim, num_sensors, windowSize, stride, decay, pool='mean'):
        super(GraphMPNNBlock, self).__init__()
        self.windowSize = windowSize
        self.stride = stride
        self.outDim = outDim

        self.graph_construction = BatchGraphAdj(inDim)
        self.BN = nn.BatchNorm1d(inDim)

        # equals to GraphConv + BN
        self.MPNN = MPNN(inDim, outDim, k=1)

        self.decayMatrix = decayMatrix(num_sensors, windowSize, decay)
        self.pool = pool

    def forward(self, x):
        # input size (B, L, N, F)
        x = movingWindow(x, self.windowSize, self.stride)
        # print('mw shape: ' + str(x.size()))
        B, numWindow, N, windowSize, F = x.size()
        x = torch.transpose(x, 2, 3)  # (B, numWindow, windowSize, N, F)
        x = torch.reshape(x, [B * numWindow, windowSize * N, F])    # (B * numWindow, windowSize * N, F)

        graph = self.graph_construction(x)
        graph = graph * self.decayMatrix

        x = torch.transpose(x, -1, -2)
        x = self.BN(x)
        x = torch.transpose(x, -1, -2)  # (B * numWindow, windowSize * N, F)
        x = self.MPNN(x, graph)  # (B * numWindow, windowSize * N, outDim)

        x = torch.reshape(x, [B, numWindow, windowSize, N, self.outDim])
        # print('mpnnOut shape: ' + str(x.size()))

        if self.pool == 'mean':
            x = torch.mean(x, 2)
        elif self.pool == 'max':
            x, ind = torch.max(x, 2)
        else:
            print('input choice for pooling cannot be read')

        return x


class BatchGraphAdj(nn.Module):
    """
    Generate similarity matrix from normalized Gram matrix.
    """
    def __init__(self, inDim):
        super().__init__()
        self.mapping = nn.Linear(inDim, inDim)

    def forward(self, x):
        x = self.mapping(x)
        # node_features = F.leaky_relu(node_features)
        B, N, F = x.size()

        xT = torch.transpose(x, 1, 2)
        Adj = torch.bmm(x, xT)

        eyeRepeat = torch.eye(N).repeat(B, 1, 1).cuda()
        eyeRepeatInf = eyeRepeat * 1e8
        Adj = nn.functional.leaky_relu(Adj - eyeRepeatInf)  # remove diagonal elements
        Adj = nn.functional.softmax(Adj, dim=-1)
        Adj = Adj + eyeRepeat

        return Adj


class MPNN(nn.Module):
    """
    k-hop GCN
    """
    def __init__(self, imDim, outDim, k):
        # In GCN, k means the size of receptive field. Different receptive fields can be concatnated or summed
        # k=1 means the traditional GCN
        super(MPNN, self).__init__()
        self.way_multi_field = 'sum'  # two choices 'cat' (concatnate) or 'sum' (sum up)
        self.k = k
        theta = []
        for kk in range(self.k):
            theta.append(nn.Linear(imDim, outDim))
        self.theta = nn.ModuleList(theta)
        self.bn1 = nn.BatchNorm1d(outDim)

    def forward(self, X, A):
        # size of X is (bs, N, A)
        # size of A is (bs, N, N)
        GCN_output_ = []
        for kk in range(self.k):
            if kk == 0:
                A_ = A
            else:
                A_ = torch.bmm(A_, A)
            out_k = self.theta[kk](torch.bmm(A_, X))
            GCN_output_.append(out_k)

        if self.way_multi_field == 'cat':
            GCN_output_ = torch.cat(GCN_output_, -1)

        elif self.way_multi_field == 'sum':
            GCN_output_ = sum(GCN_output_)

        GCN_output_ = torch.transpose(GCN_output_, -1, -2)
        GCN_output_ = self.bn1(GCN_output_)
        GCN_output_ = torch.transpose(GCN_output_, -1, -2)

        return nn.functional.leaky_relu(GCN_output_)


def decayMatrix(numNode, timeLen, decay):
    """
    matrix with decay in timeLen
    """
    Adj = torch.ones(numNode * timeLen, numNode * timeLen).cuda()
    for i in range(timeLen):
        v = 0
        for r_i in range(i, timeLen):
            idx_s_row = i * numNode
            idx_e_row = (i + 1) * numNode
            idx_s_col = (r_i) * numNode
            idx_e_col = (r_i + 1) * numNode
            Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] = Adj[idx_s_row:idx_e_row, idx_s_col:idx_e_col] * (decay ** (v))
            v = v+1
        v=0
        for r_i in range(i+1):
            idx_s_row = i * numNode
            idx_e_row = (i + 1) * numNode
            idx_s_col = (i-r_i) * numNode
            idx_e_col = (i-r_i + 1) * numNode
            Adj[idx_s_row:idx_e_row,idx_s_col:idx_e_col] = Adj[idx_s_row:idx_e_row,idx_s_col:idx_e_col] * (decay ** (v))
            v = v+1

    return Adj


def movingWindow(x, windowSize, stride):
    B, L, N, F = x.size()
    x = torch.transpose(x, 1, 3)  # (B, F, N, L)
    z = nn.functional.unfold(x, (N, windowSize), stride=stride)    # (B, F*N*windowSize, numWindow)
    z = torch.reshape(z, [B, F, N, windowSize, -1])  # (B, F, N, windowSize, numWindow)
    z = torch.transpose(z, 1, -1)  # (B, numWindow, N, windowSize, F)
    return z


if __name__ == '__main__':
    model = FCSTGNN()
    model.cuda()

    a = torch.randn([64, 18, 128]).cuda()
    print(model(a).size())

