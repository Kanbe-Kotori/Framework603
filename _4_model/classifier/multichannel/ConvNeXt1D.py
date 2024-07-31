import torch
import torch.nn as nn


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class ConvBlock1D(nn.Module):
    """
    Basic residual block of ConvNeXt-1D
    """

    def __init__(self, dim, length, scaleInit=1e-6, dropRate=0.):
        super(ConvBlock1D, self).__init__()
        self.dwConv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm([dim, length])
        self.pwConv = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )
        self.gamma = None
        if scaleInit > 0:
            self.gamma = nn.Parameter(scaleInit * torch.ones((dim,)), requires_grad=True)
        self.dropPath = nn.Identity()
        if dropRate > 0.:
            self.dropPath = DropPath(dropRate)

    def forward(self, x):
        identity = x
        x = self.dwConv(x)
        x = self.norm(x)
        x = x.permute(0, 2, 1)
        x = self.pwConv(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 2, 1)
        x = identity + self.dropPath(x)
        return x


class DownSampleBlock1D(nn.Module):
    def __init__(self, inDim, outDim, length):
        super().__init__()
        self.norm = nn.LayerNorm([inDim, length])
        self.conv = nn.Conv1d(inDim, outDim, kernel_size=2, stride=2, padding=0)

    def forward(self, x):
        x = self.norm(x)
        x = self.conv(x)
        return x


class ConvNeXt1D(nn.Module):
    """
    1D version of ConvNeXt model.
    """

    def __init__(self, inDim, inLength, num_classes, layers, dims, dropRate=0.):
        super(ConvNeXt1D, self).__init__()
        self.layers = nn.ModuleList()

        inLength //= 2
        self.ds1 = nn.Sequential(
            nn.Conv1d(inDim, dims[0], kernel_size=4, stride=2, padding=1, bias=False),
            nn.LayerNorm([dims[0], inLength])
        )
        self.layers.append(self.ds1)
        convBlocks = nn.Sequential(
            *[ConvBlock1D(dims[0], inLength, dropRate=dropRate) for _ in range(layers[0])]
        )
        self.layers.append(convBlocks)

        for i in range(3):
            self.layers.append(DownSampleBlock1D(dims[i], dims[i + 1], inLength))
            inLength //= 2
            convBlocks = nn.Sequential(
                *[ConvBlock1D(dims[i + 1], inLength, dropRate=dropRate) for _ in range(layers[i+1])]
            )
            self.layers.append(convBlocks)

        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        """
        :param x: input tensor.
        :return: model prediction result.
        """
        for layer in self.layers:
            x = layer(x)
        z = self.pooling(x)
        return self.fc(z)

    def outputFeature(self, x):
        """
        :param x: input tensor.
        :return: feature before output layer.
        """
        for layer in self.layers:
            x = layer(x)
        z = self.pooling(x)
        return z

    def predict(self, z):
        """
        :param z: feature.
        :return: model prediction result.
        """
        return self.fc(z)


# Generic usages:
# Tiny:  [3, 3,  9, 3], [96, 192, 384, 768]
# Small: [3, 3, 27, 3], [96, 192, 384, 768]
# Base:  [3, 3, 27, 3], [128, 256, 512, 1024]
# Large: [3, 3, 27, 3], [192, 384, 768, 1536]
# XL:    [3, 3, 27, 3], [256, 512, 1024, 2048]
