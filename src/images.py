"""Image data and convolutional networks."""

import gzip, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from data import fetch

BASE = {
    "fashion": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "notmnist": "https://raw.githubusercontent.com/davidflanagan/notMNIST-to-MNIST/master/",
    "mnist": "https://raw.githubusercontent.com/fgnt/mnist/master/",
}


def _idx(kind, f, img):
    b = gzip.open(fetch(BASE[kind] + f, f"{kind}-{f}")).read()
    return (
        np.frombuffer(b, np.uint8, offset=16).reshape(-1, 28, 28)
        if img
        else np.frombuffer(b, np.uint8, offset=8).astype(int)
    )


def load(kind):
    X = np.r_[_idx(kind, "train-images-idx3-ubyte.gz", 1), _idx(kind, "t10k-images-idx3-ubyte.gz", 1)]
    y = np.r_[_idx(kind, "train-labels-idx1-ubyte.gz", 0), _idx(kind, "t10k-labels-idx1-ubyte.gz", 0)]
    return (X / 255.0).astype(np.float32)[:, None], y


class CNN(nn.Module):
    def __init__(s, w=16, K=10, ch=1, side=28):
        super().__init__()
        m = side // 8
        s.a = nn.Conv2d(ch, w, 3, padding=1)
        s.b = nn.Conv2d(w, 2 * w, 3, padding=1)
        s.c = nn.Conv2d(2 * w, 4 * w, 3, padding=1)
        s.n1 = nn.BatchNorm2d(w)
        s.n2 = nn.BatchNorm2d(2 * w)
        s.n3 = nn.BatchNorm2d(4 * w)
        s.f = nn.Linear(4 * w * m * m, 128)
        s.o = nn.Linear(128, K)

    def feat(s, x):
        for c, b in ((s.a, s.n1), (s.b, s.n2), (s.c, s.n3)):
            x = Fn.max_pool2d(Fn.relu(b(c(x))), 2)
        return Fn.relu(s.f(x.flatten(1)))

    def forward(s, x):
        return s.o(s.feat(x))


def fit(net, X, T, ep=8, lr=3e-3, bs=128, seed=0, wd=1e-4, each=None):
    """Cross-entropy training on labels T whose rows sum to one."""
    torch.manual_seed(seed)
    X = torch.as_tensor(X)
    T = torch.as_tensor(np.asarray(T, np.float32))
    n = len(X)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=ep * (n // bs))
    g = torch.Generator().manual_seed(seed)
    for e in range(ep):
        net.train()
        p = torch.randperm(n, generator=g)
        for i in range(n // bs):
            j = p[i * bs : (i + 1) * bs]
            opt.zero_grad()
            (-(T[j] * Fn.log_softmax(net(X[j]), 1)).sum(1).mean()).backward()
            opt.step()
            sch.step()
        if each:
            net.eval()
            each(e, net)
    net.eval()
    return net


@torch.no_grad()
def forward(net, X, f=None):
    net.eval()
    return torch.cat([(f or net)(torch.as_tensor(x)) for x in np.array_split(X, max(1, len(X) // 1000))]).numpy()


def softmax(z, T=1.0):
    e = np.exp((z - z.max(1, keepdims=True)) / T)
    return e / e.sum(1, keepdims=True)


def scores(Q, P, y):
    """Q student probabilities, P teacher probabilities, y true classes."""
    return dict(
        acc=float((Q.argmax(1) == y).mean()),
        agree=float((Q.argmax(1) == P.argmax(1)).mean()),
        kl=float((P * (np.log(P + 1e-12) - np.log(Q + 1e-12))).sum(1).mean()),
        r2=float(1 - ((P - Q) ** 2).sum() / ((P - P.mean(0)) ** 2).sum()),
    )
