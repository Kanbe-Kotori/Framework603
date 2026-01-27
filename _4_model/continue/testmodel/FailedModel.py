import torch
from torch import nn


class CrossAttentionMoEV3(nn.Module):
    def __init__(self, N, C, numExperts):
        super().__init__()
        self.N = N
        self.C = C
        self.D = N * C

        self.Wq = nn.Linear(self.D, self.D)
        self.Wk = nn.ModuleList([nn.Linear(self.D, self.D) for _ in range(numExperts)])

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
        device = self.frozenMask.device
        maskOld = torch.ones_like(self.frozenMask, dtype=torch.bool)

        for _ in range(numNewExperts):
            self.Wk.append(nn.Linear(self.D, self.D))

        maskNew = torch.zeros(numNewExperts, dtype=torch.bool, device=device)
        self.frozenMask.data = torch.cat([maskOld, maskNew], dim=0)

        self.updateFreeze()

    def forward(self, listZ, qBase, temperature=1.0, returnAttn=False):
        numExperts = len(self.frozenMask)
        assert len(listZ) == numExperts

        B, N, L, C = qBase.shape
        assert N == self.N and C == self.C
        q_pooled = qBase.mean(dim=2)            # [B, N, C]
        Q = self.Wq(q_pooled.reshape(B, -1))    # [B, N*C]
        Q = Q.unsqueeze(1)                      # [B, 1, D]

        listK = []
        for i, z in enumerate(listZ):
            z_pooled = z.mean(dim=2)             # [B, N, C]
            Ki = self.Wk[i](z_pooled.reshape(B, -1))  # [B, D]
            listK.append(Ki)

        K = torch.stack(listK, dim=1)            # [B, K, D]

        attn = torch.matmul(Q, K.transpose(-1, -2))   # [B, 1, K]
        attn = attn / (self.D ** 0.5) / temperature
        attn = nn.functional.softmax(attn, dim=-1)    # [B, 1, K]

        attn_view = attn.view(B, numExperts, 1, 1, 1)

        stack = torch.stack(listZ, dim=1)        # [B, K, N, L, C]
        fused = (stack * attn_view).sum(dim=1)   # [B, N, L, C]

        out = self.out(fused)

        if returnAttn:
            return out, attn.squeeze(1)  # [B, K]
        return out
