"""BiGRU and ST-GCN++ variants used in the 2D fine-tuning follow-up."""

import numpy as np
import torch
from torch import nn

import tcn
from common import best_threshold, scores


def pool(h, mask):
    """Masked mean + max over time. h (B,T,H), mask (B,T) -> (B,2H)"""
    m = mask[..., None]
    mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
    mx = h.masked_fill(m == 0, -1e9).max(1).values
    return torch.cat([mean, mx], 1)


class GRU(nn.Module):
    """2-layer bidirectional GRU; padding frames are skipped with packed sequences."""

    def __init__(self, c_in=51, hidden=64, layers=2, drop=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(c_in, hidden), nn.ReLU())
        self.rnn = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=drop)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(4 * hidden, 1)

    def forward(self, x, mask):
        lens = mask.sum(1).clamp(min=1).long().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.inp(x), lens, batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return self.head(self.drop(pool(h, mask))).squeeze(1)


# ---------------- ST-GCN++ (Duan et al. 2022, PYSKL: https://github.com/kennymckormick/pyskl) ----------------
# Graph conv over the skeleton + multi-branch temporal conv. "++" = learnable graph (initialised from the
# skeleton), residual inside the graph conv, and the multi-scale temporal conv (dilations 1-4 + max-pool branch).
# Edges point toward the center joint (child -> parent), like PYSKL's 'spatial' layout.
EDGES = {
    "coco": [
        (15, 13),
        (13, 11),
        (16, 14),
        (14, 12),
        (11, 5),
        (12, 6),
        (9, 7),
        (7, 5),
        (10, 8),
        (8, 6),
        (5, 0),
        (6, 0),
        (1, 0),
        (3, 1),
        (2, 0),
        (4, 2),
    ],
}


def skeleton_A(layout, V=17):
    """(3,V,V): self links, inward edges, outward edges, each column-normalised."""

    def norm(A):
        d = A.sum(0)
        d[d == 0] = 1
        return A / d

    inward = np.zeros((V, V), np.float32)
    for i, j in EDGES[layout]:
        inward[j, i] = 1
    return torch.tensor(np.stack([np.eye(V, dtype=np.float32), norm(inward), norm(inward.T.copy())]))


class GraphConv(nn.Module):
    def __init__(self, c_in, c_out, A):
        super().__init__()
        self.A = nn.Parameter(A.clone())  # adaptive graph, init from the skeleton
        self.conv = nn.Conv2d(c_in, c_out * A.shape[0], 1)
        self.bn = nn.BatchNorm2d(c_out)
        self.res = (
            nn.Identity()
            if c_in == c_out
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1), nn.BatchNorm2d(c_out))
        )

    def forward(self, x):  # (B,C,T,V)
        B, _, T, V = x.shape
        y = self.conv(x).view(B, self.A.shape[0], -1, T, V)
        y = torch.einsum("bkctv,kvw->bctw", y, self.A)
        return torch.relu(self.bn(y) + self.res(x))


class MSTCN(nn.Module):
    """Multi-scale temporal conv: 4 dilated branches + max-pool branch + 1x1 branch, concatenated."""

    def __init__(self, c_in, c_out, stride=1, drop=0.0):
        super().__init__()
        n = 6
        mid = c_out // n
        rem = c_out - mid * (n - 1)

        def head(c):
            return [nn.Conv2d(c_in, c, 1), nn.BatchNorm2d(c), nn.ReLU()]

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    *head(mid), nn.Conv2d(mid, mid, (3, 1), (stride, 1), (d, 0), (d, 1)), nn.BatchNorm2d(mid)
                )
                for d in (1, 2, 3, 4)
            ]
            + [nn.Sequential(*head(mid), nn.MaxPool2d((3, 1), (stride, 1), (1, 0)), nn.BatchNorm2d(mid))]
            + [nn.Sequential(nn.Conv2d(c_in, rem, 1, (stride, 1)), nn.BatchNorm2d(rem))]
        )
        self.out = nn.Sequential(
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
            nn.Conv2d(c_out, c_out, 1),
            nn.BatchNorm2d(c_out),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.out(torch.cat([b(x) for b in self.branches], 1))


class STBlock(nn.Module):
    def __init__(self, c_in, c_out, A, stride=1, drop=0.0):
        super().__init__()
        self.gcn, self.tcn = GraphConv(c_in, c_out, A), MSTCN(c_out, c_out, stride, drop)
        self.res = (
            nn.Identity()
            if c_in == c_out and stride == 1
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))
        )

    def forward(self, x):
        return torch.relu(self.tcn(self.gcn(x)) + self.res(x))


class STGCNpp(nn.Module):
    """PYSKL ST-GCN++ backbone: 10 blocks, channels 64 x4 -> 128 x3 -> 256 x3, time stride 2 at blocks 5 and 8."""

    def __init__(self, layout="coco", base=64, drop=0.2, c=3, V=17):
        super().__init__()
        A = skeleton_A(layout, V)
        self.data_bn = nn.BatchNorm1d(c * V)
        ch = [c] + [base] * 4 + [base * 2] * 3 + [base * 4] * 3
        strides = [1, 1, 1, 1, 2, 1, 1, 2, 1, 1]
        self.blocks = nn.ModuleList([STBlock(ch[i], ch[i + 1], A, strides[i], drop) for i in range(10)])
        self.stride = int(np.prod(strides))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * ch[-1], 1))

    def forward(self, x, mask):  # x (B,T,51), mask (B,T)
        B, T, _ = x.shape
        x = x.view(B, T, 17, 3)
        x = self.data_bn(x.permute(0, 2, 3, 1).reshape(B, 17 * 3, T))  # normalise each joint/channel
        x = x.view(B, 17, 3, T).permute(0, 2, 3, 1).contiguous()  # (B,3,T,V)
        for blk in self.blocks:
            x = blk(x)
        h = x.mean(-1).transpose(1, 2)  # average joints -> (B,T',C)
        m = mask[:, :: self.stride][:, : h.shape[1]]
        return self.head(pool(h, m)).squeeze(1)


def run(seed, tr, va, te, a):
    """Use the shared TCN training protocol with gradient clipping for these two models."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if a.model == "BiGRU":
        model = GRU(hidden=a.hidden, drop=a.drop)
        eval_bs = 256
    elif a.model == "ST-GCN++":
        model = STGCNpp(layout="coco", base=a.hidden, drop=a.drop)
        eval_bs = 32
    else:
        raise ValueError(a.model)
    model = model.to(tcn.DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    pos_w = torch.tensor((1 - tr[2].mean()) / tr[2].mean(), device=tcn.DEV)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xtr, Mtr, ytr = (torch.from_numpy(t).to(tcn.DEV) for t in tr)
    best, best_state, wait = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=tcn.DEV).split(a.bs):
            loss = lossf(model(tcn.augment(Xtr[idx]), Mtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ap = scores(va[2], tcn.predict(model, *va[:2], bs=eval_bs), 0.5)["pr_auc"]
        if ap > best:
            best, best_state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(best_state)
    thr = best_threshold(va[2], tcn.predict(model, *va[:2], bs=eval_bs))
    res = scores(te[2], tcn.predict(model, *te[:2], bs=eval_bs), thr)
    res.update(epochs=ep + 1, val_pr_auc=best)
    return res
