import numpy
import torch
import torch.nn as nn

from _4_model.cil.MoST_CIL import Function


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
    def __init__(self, inChannel, sChannel, outChannel, numNode, BN=True):
        super(STGCNBlock, self).__init__()
        self.tBlock1 = TimeBlock(inChannel=inChannel, outChannel=outChannel)
        self.sBlockTheta = nn.Parameter(torch.FloatTensor(outChannel, sChannel))
        self.tBlock2 = TimeBlock(inChannel=sChannel, outChannel=outChannel)
        self.Norm = nn.BatchNorm2d(numNode) if BN else nn.Identity()
        self.residual = nn.Identity()
        if inChannel != outChannel:
            self.residual = nn.Sequential(
                nn.Conv2d(inChannel, outChannel, 1, 1, 0),
                nn.BatchNorm2d(outChannel),
            )

        stdV = 1. / numpy.sqrt(self.sBlockTheta.shape[1])
        self.sBlockTheta.data.uniform_(-stdV, stdV)

    def forward(self, x, matrix):
        res = self.residual(x.permute(0, 3, 1, 2))
        t1 = self.tBlock1(x)
        lfs = torch.einsum("ij,jklm->kilm", [matrix, t1.permute(1, 0, 2, 3)])
        s = nn.functional.relu(torch.matmul(lfs, self.sBlockTheta))
        t2 = self.tBlock2(s) + res.permute(0, 2, 3, 1)
        return self.Norm(t2)


class STGCNExpert(nn.Module):
    def __init__(self, inChannel, sChannel, outChannel, numNode):
        super().__init__()
        self.block = STGCNBlock(inChannel, sChannel, outChannel, numNode, BN=False)
        self.adj = nn.Parameter(torch.randn(numNode, numNode))
        self.eye = nn.Parameter(torch.eye(numNode))

    def forward(self, x):
        A = nn.functional.softmax(self.adj, dim=-1) + self.eye
        return nn.functional.tanh(self.block(x, A))


class STGCNExpertBank(nn.Module):
    def __init__(self, numExperts: int, inChannel: int, sChannel: int, outChannel: int, numNode: int,
                 routerHidden: int = 64, temperature: float = 1.0, ):
        super().__init__()

        self.inChannel = inChannel
        self.sChannel = sChannel
        self.outChannel = outChannel
        self.numNode = numNode
        self.temperature = temperature

        self.experts = nn.ModuleList([
            STGCNExpert(
                inChannel=inChannel,
                sChannel=sChannel,
                outChannel=outChannel,
                numNode=numNode,
            )
            for _ in range(numExperts)
        ])

        # 1 = current experts, 0 = old experts
        self.currentStageMask = nn.Parameter(torch.ones(numExperts), requires_grad=False)

        self.router = nn.Sequential(
            nn.Linear(inChannel * numNode, routerHidden),
            nn.ReLU(inplace=True),
            nn.Linear(routerHidden, numExperts),
        )

    @property
    def numExperts(self):
        return len(self.experts)

    @torch.no_grad()
    def resetStageMask(self, numNewExperts: int):
        mask = torch.zeros(self.numExperts)

        if numNewExperts > 0:
            mask[-numNewExperts:] = 1.0

        mask = mask.to(
            device=self.currentStageMask.device,
            dtype=self.currentStageMask.dtype,
        )

        self.currentStageMask = nn.Parameter(mask, requires_grad=False)

    def addExperts(self, n: int):
        assert n > 0

        old_num = self.numExperts
        new_num = old_num + n

        for _ in range(n):
            self.experts.append(
                STGCNExpert(
                    inChannel=self.inChannel,
                    sChannel=self.sChannel,
                    outChannel=self.outChannel,
                    numNode=self.numNode,
                )
            )

        # expand router
        old_last = self.router[-1]
        assert isinstance(old_last, nn.Linear)
        new_last = nn.Linear(old_last.in_features, new_num)
        with torch.no_grad():
            new_last.weight[:old_num].copy_(old_last.weight)
            new_last.bias[:old_num].copy_(old_last.bias)
            nn.init.normal_(new_last.weight[old_num:], mean=0.0, std=0.02)
            nn.init.zeros_(new_last.bias[old_num:])
        self.router[-1] = new_last

        self.resetStageMask(numNewExperts=n)

    def getStageMasks(self, labels, currentStageLabels):
        if labels is None:
            return None, None

        if not torch.is_tensor(labels):
            labels = torch.tensor(labels, device=self.currentStageMask.device)
        else:
            labels = labels.to(self.currentStageMask.device)

        currentStageLabels = torch.tensor(
            list(currentStageLabels),
            device=labels.device,
            dtype=labels.dtype,
        )

        is_new = torch.isin(labels, currentStageLabels)
        is_replay = ~is_new

        return is_new, is_replay

    def freezeOld(self):
        for i, expert in enumerate(self.experts):
            if self.currentStageMask[i].item() > 0:
                Function.unfreeze(expert)
            else:
                Function.freeze(expert)

    def freezeAll(self):
        for expert in self.experts:
            Function.freeze(expert)

    def unfreezeAll(self):
        for expert in self.experts:
            Function.unfreeze(expert)

    def freezeRouter(self):
        Function.freeze(self.router)

    def unfreezeRouter(self):
        Function.unfreeze(self.router)

    def prepareNewStage(self, trainRouter=True):
        self.freezeOld()
        if trainRouter:
            self.unfreezeRouter()
        else:
            self.freezeRouter()

    def forward(self, x, labels=None, currentStageLabels=None, returnAux=True):
        """
        x: [B, N, L, C_in]
        """
        expertOutputs = []
        for expert in self.experts:
            y = expert(x)  # [B, N, L, C_out]
            expertOutputs.append(y)
        expertOutputs = torch.stack(expertOutputs, dim=1)

        # soft router
        router_feat = x.mean(dim=2)  # [B, N, C]
        router_feat = router_feat.flatten(1)  # [B, N * C]
        route_logits = self.router(router_feat)  # [B, E]
        route_weights = nn.functional.softmax(route_logits / self.temperature, dim=-1)

        # Weighted Expert Output
        out = torch.sum(expertOutputs * route_weights[:, :, None, None, None], dim=1)

        if not returnAux:
            return out

        # Determine new or replay based on label
        is_new = None
        is_replay = None

        if labels is not None:
            if currentStageLabels is None:
                is_new = torch.zeros_like(labels, dtype=torch.bool)
                is_replay = torch.ones_like(labels, dtype=torch.bool)
            else:
                is_new, is_replay = self.getStageMasks(
                    labels=labels,
                    currentStageLabels=currentStageLabels,
                )

        aux = {
            # [B, E, N, L, C_out]
            "expert_outputs": expertOutputs,

            # [B, E]
            "route_logits": route_logits,
            "route_weights": route_weights,

            # [E]
            "current_stage_mask": self.currentStageMask,

            # [E]
            "old_stage_mask": 1.0 - self.currentStageMask,

            # [B]
            "is_new": is_new,

            # [B]
            "is_replay": is_replay,
        }

        return out, aux


class MoST_CIL(nn.Module):
    def __init__(self, numNode, inChannel, numClass, matrix, initExperts=1):
        super().__init__()
        self.numNode = numNode
        self.block1 = STGCNBlock(inChannel, 32, 32, numNode)
        self.block2 = STGCNExpertBank(
            numExperts=initExperts,
            inChannel=32,
            sChannel=64,
            outChannel=64,
            numNode=numNode,
        )

        self.block3 = TimeBlock(inChannel=64, outChannel=16)
        self.pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Flatten()
        )

        self.fc = nn.Sequential(
            nn.Linear(numNode * 16, 512),
            # nn.Tanh()
        )
        self.output = nn.Linear(512, numClass)
        self.matrix = torch.tensor(matrix, dtype=torch.float, requires_grad=False).cuda()

    def freezeBackbone(self):
        Function.freeze(self.block1)
        Function.freeze(self.block3)
        Function.freeze(self.fc)

    def prepareNewStage(self, numNewExpert: int, trainRouter: bool = True):
        self.block2.addExperts(numNewExpert)
        self.freezeBackbone()
        self.block2.prepareNewStage(trainRouter)

    def latent(self, x, y=None, currentStageLabels=None, return_aux=False):
        """
        x: [B, Node, Length, Diff]
        """
        x = self.block1(x, self.matrix)
        x, block2Aux = self.block2(x, y, currentStageLabels, True)
        x = self.block3(x)
        x = self.pooling(x)
        if return_aux:
            return self.fc(x), block2Aux
        else:
            return self.fc(x)

    def forward(self, x, y=None, currentStageLabels=None, return_feature=False, return_aux=False):
        z, block2Aux = self.latent(x, y, currentStageLabels, True)
        logits = self.output(z)

        if return_feature and return_aux:
            return logits, z, block2Aux
        elif return_feature:
            return logits, z
        elif return_aux:
            return logits, block2Aux
        else:
            return logits


if __name__ == '__main__':
    testInput = torch.randn([64, 18, 128, 5])
    model = MoST_CIL(18, 5, 6, numpy.ones([18, 18]), 3)

    testInput = testInput.cuda()
    model.cuda()

    testOutput = model(testInput)
    print(testOutput.shape)
