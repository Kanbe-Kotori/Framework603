"""
Proposed by paper WaveletKernelNet: An Interpretable Deep Neural Network for Industrial Intelligent Diagnosis
https://ieeexplore.ieee.org/abstract/document/9328876
And code from
https://github.com/HazeDT/WaveletKernelNet

According to the original paper, Laplace has the best effect.
Usage:
self.conv1 = nn.Sequential(
    Laplace_fast(64, 32),
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.MaxPool1d(kernel_size=2, stride=2),
)
"""
import math
import torch
import torch.nn as nn


def Laplace(p, A=0.08, ep=0.03, tal=0.1, f=20):
    w = 2 * torch.pi * f
    q = torch.tensor(1 - pow(ep, 2))
    # 0.08*e^(-0.03/sqrt(1-0.03^2)*2*pi*20*(x-0.1)) * -sin(2*pi*20*(x-0.1)) from -1 to 1
    y = A * torch.exp((-ep / (torch.sqrt(q))) * (w * (p - tal))) * (-torch.sin(w * (p - tal)))
    return y


class LaplaceFast(nn.Module):
    def __init__(self, out_channels, kernel_size):
        super(LaplaceFast, self).__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.a_ = nn.Parameter(torch.linspace(1, 10, out_channels))
        self.b_ = nn.Parameter(torch.linspace(0, 10, out_channels))

    def forward(self, waveforms):
        time_disc = torch.linspace(0, 1, steps=int(self.kernel_size))
        p1 = time_disc.cuda() - self.b_.view(-1, 1).cuda() / self.a_.view(-1, 1).cuda()
        laplace_filter = Laplace(p1)
        filters = laplace_filter.view(self.out_channels, 1, self.kernel_size).cuda()
        return nn.functional.conv1d(waveforms, filters, stride=1, padding=self.kernel_size//2, dilation=1, bias=None, groups=1)


def Mexihat(p):
    # p = 0.04 * p  # 将时间转化为在[-5,5]这个区间内
    return (1 - torch.pow(p, 2)) * torch.exp(-torch.pow(p, 2) / 2)


class MexihatFast(nn.Module):
    def __init__(self, out_channels, kernel_size):
        super(MexihatFast, self).__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.a_ = nn.Parameter(torch.linspace(1, 10, out_channels))
        self.b_ = nn.Parameter(torch.linspace(0, 10, out_channels))

    def forward(self, waveforms):
        time_disc_right = torch.linspace(
            0, math.ceil((self.kernel_size / 2)) - 1, steps=math.ceil((self.kernel_size / 2))
        )

        time_disc_left = torch.linspace(
            -(self.kernel_size // 2) + 1, -1, steps=self.kernel_size // 2
        )

        p1 = time_disc_right.cuda() - self.b_.view(-1, 1).cuda() / self.a_.view(-1, 1).cuda()
        p2 = time_disc_left.cuda() - self.b_.view(-1, 1).cuda() / self.a_.view(-1, 1).cuda()

        Mexh_right = Mexihat(p1)
        Mexh_left = Mexihat(p2)
        Mexh_filter = torch.cat([Mexh_left, Mexh_right], dim=1)  # 40x1x250
        filters = (Mexh_filter).view(self.out_channels, 1, self.kernel_size).cuda()
        return nn.functional.conv1d(waveforms, filters, stride=1, padding=self.kernel_size//2, dilation=1, bias=None, groups=1)


def Morlet(p):
    C = pow(torch.pi, 0.25)
    # p = 0.03 * p
    y = C * torch.exp(-torch.pow(p, 2) / 2) * torch.cos(2 * torch.pi * p)
    return y


class MorletFast(nn.Module):
    def __init__(self, out_channels, kernel_size):
        super(MorletFast, self).__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.a_ = nn.Parameter(torch.linspace(1, 10, out_channels))
        self.b_ = nn.Parameter(torch.linspace(0, 10, out_channels))

    def forward(self, waveforms):
        time_disc_right = torch.linspace(
            0, math.ceil((self.kernel_size / 2)) - 1, steps=math.ceil((self.kernel_size / 2))
        )

        time_disc_left = torch.linspace(
            -(self.kernel_size // 2) + 1, -1, steps=self.kernel_size // 2
        )

        p1 = time_disc_right.cuda() - self.b_.view(-1, 1).cuda() / self.a_.view(-1, 1).cuda()
        p2 = time_disc_left.cuda() - self.b_.view(-1, 1).cuda() / self.a_.view(-1, 1).cuda()

        Morlet_right = Morlet(p1)
        Morlet_left = Morlet(p2)
        Morlet_filter = torch.cat([Morlet_left, Morlet_right], dim=1)  # 40x1x250
        filters = Morlet_filter.view(self.out_channels, 1, self.kernel_size).cuda()
        return nn.functional.conv1d(waveforms, filters, stride=1, padding=self.kernel_size//2, dilation=1, bias=None, groups=1)


class CWConvModel(nn.Module):
    """
    An experimental network using CWConv.
    """
    def __init__(self, inputNum: int = 512, outputNum: int = 10, exp=True):
        super().__init__()
        if exp:
            self.conv1 = nn.Sequential(
                LaplaceFast(64, 32),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=3, stride=3),
            )
        else:
            self.conv1 = nn.Sequential(
                nn.Conv1d(1, 64, 32, 1, 1, 1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=3, stride=3),
            )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 16, 7),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.1),
            nn.MaxPool1d(5),
        )
        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 31, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.1),
        )
        self.output = nn.Linear(128, outputNum)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.dense(x)
        return self.output(x)
