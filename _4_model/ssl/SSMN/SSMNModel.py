import numpy
import torch
import torch.nn as nn
import _4_model.ssl.SSMN.Utils as Utils


'''
10.1016/j.isatra.2021.03.013
'''


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),  # [N, 64,2048]
        nn.BatchNorm1d(out_channels, track_running_stats=True),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2)
    )


class SELayer1(nn.Module):
    """
     SELayer1: the initial block of the author
    """

    def __init__(self, in_planes, reduction=16):
        super(SELayer1, self).__init__()
        # 返回1X1大小的特征图，通道数不变
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_planes, in_planes // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_planes // reduction, in_planes, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        :param x: [b, c, n]
        :return: [b, c, n]
        """
        b, c, _, = x.size()
        # Squeeze: 全局平均池化. n个池化层后:
        # [b, c, 2048/(2^n)]=>[b, c, 1]=>[b, c], batch和channel和原来一样保持不变
        y = self.avg_pool(x).view(b, c)

        # Excitation: 全连接层 [b, c]=>[b, c]=>[b, c, 1]
        y = self.fc(y).view(b, c, 1)

        # 和原特征图相乘 [b, c, n]*[b, c, 1]=>[b, c, n]
        return x * y  # x*y <=> x*y.expand_as(x)  broadcasting


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.channel = 1
        self.conv1 = conv_block(self.channel, 64)
        self.conv2 = conv_block(64, 64)
        self.conv3 = conv_block(64, 64)
        self.conv4 = conv_block(64, 64)
        self.se1 = SELayer1(64)
        self.se2 = SELayer1(64)

    def forward(self, x):
        net = self.conv1(x)
        net = self.conv2(net)
        net = self.conv3(net)
        net = self.se1(net)
        net = self.conv4(net)
        net = self.se2(net)
        net = net.squeeze()
        return net


class SSProto(nn.Module):
    def __init__(self, dataLen):
        super(SSProto, self).__init__()
        self.encoder = Encoder()
        self.dataLen = dataLen
        self.inChannel = 1
        self.num_cluster_steps = 3  # 1~5
        print('---The num_cluster_steps is: %d ---\n' % self.num_cluster_steps)

    def encode(self, *x_list):
        """Runs the reference and candidate data through the feature model Encoder.
        Returns:
          h_s: [B, N, D]
          h_u: [B, P, D]
          h_q: [B, M, D]
        """
        bsize = x_list[0].shape[0]
        num = [xx.shape[1] for xx in x_list]
        x_all = torch.cat(x_list, dim=1)
        x_all = x_all.view(-1, self.inChannel, self.dataLen)  # [B*N, 1, 2048]
        h_all = self.encoder(x_all)
        h_all = h_all.view(bsize, sum(num), -1)
        h_list = torch.split(h_all, num, dim=1)
        return h_list

    def computeProto(self, h_s):
        """Computes the prototypes, cluster centers.
        Args:
          h_s: [K or B, N, D], Train features.其中B即为n_way or K
        Returns:
          p: [K, D], Test prediction.
        """
        p = h_s.mean(dim=1)
        return p

    def kmeans_predict(self, n_class, y_s, x_s, x_u, x_q, cm):
        """
        x_s: [B, Ns, 2048, 1]
        x_u: [B, Nu, 2048, 1]
        x_q: [B, Nq, 2048, 1]
        y_s: [B, Ns, 1]
        :returns: logits [B, N, K]
        """
        h_s, h_u, h_q = self.encode(x_s, x_u, x_q)  # 3个均为 [B, N, D]

        y_s = y_s.squeeze(dim=-1)

        protos = self.computeProto(h_s)  # [K, D] 即 [Nc, D]

        # Hard assignment for training images.
        prob_s = []
        for kk in range(n_class):
            prob_s.append(torch.unsqueeze(torch.eq(y_s, kk).float(), dim=2))  # [B, N, 1]
        prob_s = torch.cat(prob_s, dim=2)  # [B, N, K] the probability of support_data

        h_all = torch.cat([h_s, h_u], dim=1)  # [B, Ns+Nu, D]

        # Run clustering.
        for tt in range(self.num_cluster_steps):
            prob_u = Utils.assign_cluster(protos, h_u)  # [B, P, K]
            prob_all = torch.cat([prob_s, prob_u], dim=1)  # [B, N+P, K]
            prob_all = torch.detach(prob_all)
            # ##################################问题所在############################
            # protos = protos + update_cluster(h_all, prob_all)  # [K, D]
            protos = Utils.update_cluster(h_all, prob_all)  # [K, D]

        logits = Utils.compute_logits(protos, h_q)  # [B, N, K]
        return logits, h_q

    def forward(self, faultType, dataSup, dataU, dataQ, cm=False):
        bsize = dataSup.shape[0]
        nq, ns = dataQ.shape[1], dataSup.shape[1]
        assert faultType == bsize

        y_q = torch.arange(0, faultType, dtype=torch.long).reshape(faultType, 1, 1).repeat(1, nq, 1).cuda()  # [C, N, 1]
        y_s = torch.arange(0, faultType, dtype=torch.long).reshape(faultType, 1, 1).repeat(1, ns, 1).cuda()
        logits, h_q = self.kmeans_predict(faultType, y_s, dataSup, dataU, dataQ, cm=cm)  # [B, N, K]
        log_p_y = torch.log_softmax(logits, dim=-1)  # [B, M, K]
        loss = -log_p_y.gather(dim=2, index=y_q).squeeze().view(-1).mean()  # [B, M, 1]==>[B*M]
        y_hat = log_p_y.max(dim=2)[1]  # [B, M]
        acc = torch.eq(y_hat, y_q.squeeze(dim=-1)).float().mean()

        return loss, {'loss': loss.item(), 'acc': acc.item()}, h_q.reshape(faultType * ns, -1).cpu()


def weights_init(L):
    if isinstance(L, nn.Conv1d):
        n = L.kernel_size[0] * L.out_channels
        L.weight.data.normal_(mean=0, std=numpy.sqrt(2.0 / float(n)))
    elif isinstance(L, nn.BatchNorm1d):
        L.weight.data.fill_(1)
        L.bias.data.fill_(0)
        # print(L.bias.data)
    elif isinstance(L, nn.Linear):
        L.weight.data.normal_(0, 0.01)
        if L.bias is not None:
            L.bias.data.fill_(1)
