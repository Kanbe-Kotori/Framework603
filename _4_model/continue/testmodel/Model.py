import numpy
import torch
import torch.nn as nn


class CrossAttentionMoE(nn.Module):
    def __init__(self, C, numExperts):
        super().__init__()
        self.C = C
        self.Wq = nn.Linear(C, C)
        self.Wk = nn.ModuleList([nn.Linear(C, C) for _ in range(numExperts)])
        self.register_buffer("frozenMask", torch.zeros(numExperts, dtype=torch.bool))
        self.freezeQ = False
        self.out = nn.Linear(C, C)

    def freezeForIncremental(self):
        self.freezeQ = True
        self.updateFreeze()

    def updateFreeze(self):
        assert len(self.Wk) == len(self.frozenMask)
        for i, wk in enumerate(self.Wk):
            for p in wk.parameters():
                p.requires_grad = not bool(self.frozenMask[i])

        if self.freezeQ:
            for p in self.Wq.parameters():
                p.requires_grad = False
            for p in self.out.parameters():
                p.requires_grad = False

    def addExperts(self, numNewExperts: int):
        maskOld = torch.ones_like(self.frozenMask, dtype=torch.bool, device=self.frozenMask.device)  # True
        for _ in range(numNewExperts):
            self.Wk.append(nn.Linear(self.C, self.C))

        maskNew = torch.zeros(numNewExperts, dtype=torch.bool, device=self.frozenMask.device)
        self.frozenMask.data = torch.cat([maskOld, maskNew], dim=0)
        self.updateFreeze()

    def forward(self, listZ, qBase, temperature=1, returnAttn=False):
        numExperts = len(self.frozenMask)
        assert len(listZ) == numExperts

        B, N, L, C = listZ[0].shape

        pooled = qBase.mean(dim=1).mean(dim=1)  # [B, C]
        Q = self.Wq(pooled).unsqueeze(1)  # [B, 1, C]

        listK = []
        for i, z in enumerate(listZ):
            pooled = z.mean(dim=1).mean(dim=1)  # [B, C]
            listK.append(self.Wk[i](pooled))  # [B, C]

        K = torch.stack(listK, dim=1)  # [B, numExperts, C]

        attn = torch.matmul(Q, K.transpose(-1, -2)) / (C**0.5) / temperature  # [B,1,K]
        attn = nn.functional.softmax(attn, dim=-1)  # [B,1,K]
        attn = attn.view(B, numExperts, 1, 1, 1)

        stack = torch.stack(listZ, dim=1)  # [B,K,N,L,C]
        fused = (stack * attn).sum(dim=1)  # [B,N,L,C]

        if returnAttn:
            return self.out(fused), attn.squeeze(1)
        return self.out(fused)


class CrossAttentionMoEV2(nn.Module):
    def __init__(self, N, C, numExperts):
        super().__init__()
        self.C = C
        self.alpha = nn.Parameter(torch.ones(N) / N)
        self.Wq = nn.Linear(C, C)
        self.Wk = nn.ModuleList([nn.Linear(C, C) for _ in range(numExperts)])
        self.register_buffer("frozenMask", torch.zeros(numExperts, dtype=torch.bool))
        self.freezeQA = False
        self.out = nn.Linear(C, C)

    def freezeForIncremental(self):
        self.freezeQA = True
        self.updateFreeze()

    def updateFreeze(self):
        assert len(self.Wk) == len(self.frozenMask)
        for i, wk in enumerate(self.Wk):
            for p in wk.parameters():
                p.requires_grad = not bool(self.frozenMask[i])

        if self.freezeQA:
            self.alpha.requires_grad = False
            for p in self.Wq.parameters():
                p.requires_grad = False
            for p in self.out.parameters():
                p.requires_grad = False

    def addExperts(self, numNewExperts: int):
        maskOld = torch.ones_like(self.frozenMask, dtype=torch.bool, device=self.frozenMask.device)  # True
        for _ in range(numNewExperts):
            self.Wk.append(nn.Linear(self.C, self.C))

        maskNew = torch.zeros(numNewExperts, dtype=torch.bool, device=self.frozenMask.device)
        self.frozenMask.data = torch.cat([maskOld, maskNew], dim=0)
        self.updateFreeze()

    def forward(self, listZ, qBase, temperature=1, returnAttn=False):
        numExperts = len(self.frozenMask)
        assert len(listZ) == numExperts

        B, N, L, C = listZ[0].shape

        pooled1 = qBase.mean(dim=2)  # [B, N, C]
        alpha = self.alpha / (self.alpha.sum() + 1e-6)
        pooled2 = (pooled1 * alpha[None, :, None]).sum(dim=1)
        Q = self.Wq(pooled2).unsqueeze(1)  # [B, 1, C]

        listK = []
        for i, z in enumerate(listZ):
            pooled = z.mean(dim=1).mean(dim=1)  # [B, C]
            listK.append(self.Wk[i](pooled))  # [B, C]

        K = torch.stack(listK, dim=1)  # [B, numExperts, C]

        attn = torch.matmul(Q, K.transpose(-1, -2)) / (C**0.5) / temperature  # [B,1,K]
        attn = nn.functional.softmax(attn, dim=-1)  # [B,1,K]
        attn = attn.view(B, numExperts, 1, 1, 1)

        stack = torch.stack(listZ, dim=1)  # [B,K,N,L,C]
        fused = (stack * attn).sum(dim=1)  # [B,N,L,C]

        if returnAttn:
            return self.out(fused), attn.squeeze(1)
        return self.out(fused)


class TimeBlock(nn.Module):
    def __init__(self, inChannel, outChannel, kernel_size=3):
        super(TimeBlock, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, padding))
        self.conv2 = nn.Conv2d(inChannel, outChannel, (1, kernel_size), padding=(0, padding))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)  # [B, C, N, L]
        out = torch.mul((self.conv1(x)), torch.sigmoid(self.conv2(x)))
        return out.permute(0, 2, 3, 1)  # [B, N, L, C]


class STGCNBlock(nn.Module):
    def __init__(self, inChannel, sChannel, outChannel, numNode):
        super(STGCNBlock, self).__init__()
        self.tBlock1 = TimeBlock(inChannel=inChannel, outChannel=outChannel)
        self.sBlockTheta = nn.Parameter(torch.FloatTensor(outChannel, sChannel))
        self.tBlock2 = TimeBlock(inChannel=sChannel, outChannel=outChannel)
        # self.BN = nn.BatchNorm2d(numNode)
        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(inChannel, outChannel, 1, 1, 0),
                # nn.BatchNorm2d(outChannel),
            )

        stdV = 1. / numpy.sqrt(self.sBlockTheta.shape[1])
        self.sBlockTheta.data.uniform_(-stdV, stdV)

    def forward(self, x, matrix):
        res = self.residual(x.permute(0, 3, 1, 2))
        t1 = self.tBlock1(x)
        lfs = torch.einsum("ij,jklm->kilm", [matrix, t1.permute(1, 0, 2, 3)])
        s = nn.functional.relu(torch.matmul(lfs, self.sBlockTheta))
        t2 = self.tBlock2(s) + res.permute(0, 2, 3, 1)
        # return self.BN(t2)
        return t2


class STGCNExpert(nn.Module):
    def __init__(self, inChannel, sChannel, outChannel, numNode):
        super().__init__()
        self.block = STGCNBlock(inChannel, sChannel, outChannel, numNode)
        self.adj = nn.Parameter(torch.randn(numNode, numNode))

    def forward(self, x):
        A = nn.functional.softmax(self.adj, dim=-1)
        return nn.functional.normalize(self.block(x, A))


class STGCNMoEBlock(nn.Module):
    def __init__(self, matrix, inChannel, sChannel, outChannel, numNode, numExperts):
        super().__init__()

        self.qBlock = STGCNBlock(inChannel=inChannel, sChannel=sChannel, outChannel=outChannel, numNode=numNode)
        self.matrix = matrix

        self.experts = nn.ModuleList([
            STGCNExpert(inChannel, sChannel, outChannel, numNode)
            for _ in range(numExperts)
        ])

        self.moe = CrossAttentionMoE(C=outChannel, numExperts=numExperts)
        # self.moe = CrossAttentionMoEV2(N=18, C=outChannel, numExperts=numExperts)

        self.register_buffer("frozenMask", torch.zeros(numExperts, dtype=torch.bool))

    def freezeForIncremental(self):
        for p in self.qBlock.parameters():
            p.requires_grad = False
        self.moe.freezeForIncremental()

    def updateFreeze(self):
        assert len(self.experts) == len(self.frozenMask)
        for i, expert in enumerate(self.experts):
            for p in expert.parameters():
                p.requires_grad = not bool(self.frozenMask[i])

        self.moe.updateFreeze()

    def addExperts(self, numNewExperts: int):
        device = self.frozenMask.device
        maskOld = torch.ones_like(self.frozenMask, dtype=torch.bool)

        for _ in range(numNewExperts):
            self.experts.append(
                STGCNExpert(
                    inChannel=self.experts[0].block.tBlock1.conv1.in_channels,
                    sChannel=self.experts[0].block.sBlockTheta.shape[1],
                    outChannel=self.experts[0].block.sBlockTheta.shape[0],
                    numNode=self.matrix.shape[0],
                )
            )

        maskNew = torch.zeros(numNewExperts, dtype=torch.bool, device=device)
        self.frozenMask.data = torch.cat([maskOld, maskNew], dim=0)

        self.moe.addExperts(numNewExperts)
        self.updateFreeze()

    def forward(self, x, temperature=1.0, returnAttn=False):
        qBase = self.qBlock(x, self.matrix)

        listZ = [expert(x) for expert in self.experts]

        if returnAttn:
            out, attn = self.moe(listZ=listZ, qBase=qBase, temperature=temperature, returnAttn=True)
            return out, attn

        out = self.moe(listZ=listZ, qBase=qBase, temperature=temperature)
        return out


class STDGCN_CL(nn.Module):
    def __init__(self, numNode, inChannel, numClass, numExpert, matrix):
        super(STDGCN_CL, self).__init__()
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()

        self.block1 = STGCNBlock(inChannel, 32, 32, numNode)
        self.block2 = STGCNMoEBlock(self.matrix, 32, 64, 64, numNode, numExpert)
        self.block3 = TimeBlock(inChannel=64, outChannel=16)

        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Flatten()
        )
        # Note: This is equivalent to one layer FC.
        self.fc = nn.Linear(numNode * 16, 512)
        self.output = nn.Linear(512, numClass)

    def forward(self, x, diffed=True, returnAttn=False):
        if not diffed:
            B, N, L = x.shape
            diffs = [x]
            cur = x
            for _ in range(4):
                cur = torch.diff(cur, dim=-1).cuda()
                diffs.append(torch.cat([cur, torch.zeros(B, N, L - cur.shape[-1], dtype=x.dtype).cuda()], dim=-1))
            x = torch.stack(diffs, dim=-1)

        if returnAttn:
            z, attn = self.latent(x, True)
            return self.output(z), attn
        z = self.latent(x)
        return self.output(z)

    def latent(self, x, returnAttn=False):
        x = self.block1(x, self.matrix)
        if returnAttn:
            x, attn = self.block2(x, temperature=.1, returnAttn=True)
        else:
            x = self.block2(x, temperature=.1)
        x = self.block3(x)
        x = self.pooling(x)
        z = self.fc(x)

        if returnAttn:
            return z, attn
        return z

    def freezeForIncremental(self):
        for p in self.block1.parameters():
            p.requires_grad = False
        # self.block1.BN.eval()

        self.block2.freezeForIncremental()

        for p in self.block3.parameters():
            p.requires_grad = False

        for p in self.fc.parameters():
            p.requires_grad = False

    def addExperts(self, numNew):
        self.block2.addExperts(numNew)

    def updateMoE(self):
        self.block2.updateFreeze()


if __name__ == '__main__':
    testInput = torch.randn([64, 18, 128, 5])
    model = STDGCN_CL(18, 5, 6, 3, numpy.ones([18, 18]))

    testInput = testInput.cuda()
    model.cuda()

    testOutput = model(testInput)
    print(testOutput.shape)
