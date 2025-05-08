import torch
import torch.nn as nn


class ModernBlock(nn.Module):
    def __init__(self, kernelSize, channel, numNode=18, ratio=4, drop=0.1):
        super(ModernBlock, self).__init__()
        padding = (kernelSize - 1) // 2

        self.dw = nn.Conv2d(channel, channel, (1, kernelSize), padding=(0, padding), groups=channel)
        # self.dw = nn.Conv1d(channel, channel, kernelSize, padding=padding, groups=channel)
        self.bn = nn.BatchNorm1d(channel)

        self.ffn1 = nn.Sequential(
            nn.Conv1d(numNode * channel, numNode * channel * ratio, 1, 1, 0, groups=numNode),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(numNode * channel * ratio, numNode * channel, 1, 1, 0, groups=numNode),
            nn.Dropout(drop)
        )

        self.ffn2 = nn.Sequential(
            nn.Conv1d(numNode * channel, numNode * channel * ratio, 1, 1, 0, groups=channel),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(numNode * channel * ratio, numNode * channel, 1, 1, 0, groups=channel),
            nn.Dropout(drop)
        )

    def forward(self, x):
        xRes = x
        B, N, C, L = x.shape
        x = x.permute(0, 2, 1, 3)  # [B, C, N, L]
        x = self.dw(x)
        x = x.permute(0, 2, 1, 3)  # [B, N, C, L]
        x = x.reshape(B * N, C, L)
        x = self.bn(x)
        x = x.reshape(B, N, C, L)
        x = x.reshape(B, N * C, L)

        x = self.ffn1(x)
        x = x.reshape(B, N, C, L)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(B, C * N, L)

        x = self.ffn2(x)
        x = x.reshape(B, C, N, L)
        x = x.permute(0, 2, 1, 3)

        x = xRes + x
        return x


class Stage(nn.Module):
    def __init__(self, channel, numBlock=2, drop=0.1):
        super(Stage, self).__init__()
        blocks = []
        for i in range(numBlock):
            blk = ModernBlock(kernelSize=31, channel=channel, drop=drop)
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class ModernTCN(nn.Module):
    def __init__(self, patchSize, patchStride, seqLen=128, c_in=18, faultType=6):
        super(ModernTCN, self).__init__()
        self.patchSize = patchSize
        self.patchStride = patchStride

        self.downsample = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=patchSize, stride=patchStride),
            nn.BatchNorm1d(16)
        )
        self.backbone = Stage(channel=16)
        self.output = nn.Linear(c_in * 16 * seqLen // patchStride, faultType)

    def forward_feature(self, x):
        x = x.unsqueeze(-2)  # [B, N, L] -> [B, N, 1, L]
        B, N, C, L = x.shape  # C=1
        x = x.reshape(B * N, C, L)
        if self.patchSize != self.patchStride:
            pad_len = self.patchSize - self.patchStride
            pad = x[:, :, -1:].repeat(1, 1, pad_len)
            x = torch.cat([x, pad], dim=-1)
        x = self.downsample(x)
        _, C_, L_ = x.shape
        x = x.reshape(B, N, C_, L_)
        x = self.backbone(x)
        return x

    def forward(self, x):
        x = self.forward_feature(x)
        x = nn.functional.gelu(x)
        x = x.reshape(x.shape[0], -1)
        x = self.output(x)
        return x


if __name__ == '__main__':
    model = ModernTCN(patchSize=16, patchStride=8)
    model.cuda()

    a = torch.randn([64, 18, 128]).cuda()
    print(model(a).size())
