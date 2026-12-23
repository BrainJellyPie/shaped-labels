"""Response of learners to test patterns of known frequency."""

import sys, os, json, time, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import *
from shaping import *
from learners import *
from comparison_rules import ROW
import torch

DATA_SETS = ["537_houses", "564_fried", "344_mv", "218_house_8L", "574_house_16H", "1203_BNG_pwLinear"]
N = 3000
AMPLITUDE = 0.3
NB = 20


def basic_patterns(X, k=10):
    n = len(X)
    Z = standardize(X)
    D, I = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    h = np.maximum(D[:, -1:], 1e-6)
    A = np.zeros((n, n), np.float32)
    A[np.repeat(np.arange(n), k), I[:, 1:].ravel()] = np.exp(-((D[:, 1:] / h) ** 2)).ravel()
    A = np.maximum(A, A.T)
    d = np.sqrt(A.sum(1))
    w, U = np.linalg.eigh(np.eye(n, dtype=np.float32) - A / d[:, None] / d[None])
    return np.maximum(w, 0), U


def bands(n):
    return np.unique(np.round(np.geomspace(1, n, NB + 1)).astype(int))


def test_pattern(U, a, b, rng):
    t = U[:, a:b] @ rng.normal(size=b - a)
    t = t - (t.mean() if a > 0 else 0)
    return t / np.sqrt((t**2).mean())


def response(mk, X, y, Xt, T, amp=AMPLITUDE):
    f0 = mk().fit(X, y).predict(Xt)
    return [float(np.sqrt(((mk().fit(X, y + amp * t).predict(Xt) - f0) ** 2).mean()) / amp) for t in T]


def train_curve(X, y, Xt, T, epochs, width=256, amp=AMPLITUDE, seed=0):
    """Response of a neural network after each listed epoch. All test patterns are trained side by side as separate networks with the same initial weights."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = torch.as_tensor(((X - mu) / sd).astype(np.float32))
    B = torch.as_tensor(((Xt - mu) / sd).astype(np.float32))
    Y = torch.as_tensor(np.stack([y] + [y + amp * t for t in T]).astype(np.float32))
    m = len(Y)
    g = torch.Generator().manual_seed(seed)
    p = A.shape[1]
    par = [
        torch.randn(1, a, b, generator=g)
        .mul_(np.sqrt(2 / a) * (0.1 if b == 1 else 1.0))
        .repeat(m, 1, 1)
        .requires_grad_()
        for a, b in ((p, width), (width, width), (width, 1))
    ]
    bi = [torch.zeros(m, 1, b, requires_grad=True) for b in (width, width, 1)]
    net = lambda x: torch.relu(torch.relu(x @ par[0] + bi[0]) @ par[1] + bi[1]) @ par[2] + bi[2]
    opt = torch.optim.Adam(par + bi, lr=1e-3)
    out = []
    for e in range(1, max(epochs) + 1):
        o = torch.randperm(len(A), generator=g)
        for i in range(0, len(A), 128):
            j = o[i : i + 128]
            opt.zero_grad()
            ((net(A[j].expand(m, -1, -1))[..., 0] - Y[:, j]) ** 2).mean(1).sum().backward()
            opt.step()
        if e in epochs:
            with torch.no_grad():
                f = net(B.expand(m, -1, -1))[..., 0]
                out.append(((f[1:] - f[:1]) ** 2).mean(1).sqrt().div(amp).tolist())
    return out


def main(out, log=print):
    torch.set_num_threads(1)
    R = dict(learners=[], spectra=[], capacity=[], training=[])
    t0 = time.time()
    for name in DATA_SETS:
        X, y, Xt, yt = scalar_task(name, 21, N, 2000)
        keep = X.std(0) > 0
        X, Xt = X[:, keep], Xt[:, keep]
        w, U = basic_patterns(X)
        E = bands(len(X))
        rng = np.random.default_rng(3)
        eigenvalue = [float(w[a:b].mean()) for a, b in zip(E[:-1], E[1:])]
        T = [test_pattern(U, a, b, rng) for a, b in zip(E[:-1], E[1:]) for _ in range(2)]
        mean2 = lambda v: np.sqrt((np.asarray(v).reshape(-1, 2) ** 2).mean(1)).tolist()
        for k, L in LEARNERS.items():
            R["learners"].append(
                dict(
                    name=name,
                    learner=k,
                    eigenvalue=eigenvalue,
                    frequency=[float(np.sqrt((a + 1) * b)) for a, b in zip(E[:-1], E[1:])],
                    gain=mean2(response(lambda: L(5), X, y, Xt, T)),
                )
            )
        for s in range(3):
            for m, f in (
                ("coin flips", ROW["coin flips"]),
                ("path-based rounding", ROW["path-based rounding"]),
                ("local pivotal method", ROW["local pivotal method"]),
                ("shaped labels", shaped_labels),
            ):
                e = y - f(X, y, 31 + s)
                c = (U.T @ e) ** 2
                R["spectra"].append(
                    dict(
                        name=name,
                        seed=s,
                        method=m,
                        eigenvalue=eigenvalue,
                        power=[float(c[a:b].mean()) for a, b in zip(E[:-1], E[1:])],
                    )
                )
        if name in DATA_SETS[:3]:
            for ml in (1, 3, 10, 30, 100, 300):
                R["capacity"].append(
                    dict(
                        name=name,
                        family="random forest",
                        size=ml,
                        gain=mean2(
                            response(
                                lambda: RandomForestRegressor(
                                    40, min_samples_leaf=ml, max_features=0.5, random_state=5
                                ),
                                X,
                                y,
                                Xt,
                                T,
                            )
                        ),
                    )
                )
            for k in (1, 3, 10, 30, 100, 300):
                R["capacity"].append(
                    dict(
                        name=name,
                        family="nearest neighbors",
                        size=k,
                        gain=mean2(
                            response(lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(k)), X, y, Xt, T)
                        ),
                    )
                )
            ep = [1, 2, 4, 8, 16, 32, 64, 128, 256]
            for e, g in zip(ep, train_curve(X, y, Xt, T[::2], ep)):
                R["training"].append(dict(name=name, epoch=e, gain=g))
        json.dump(R, open(out, "w"))
        log(name, round(time.time() - t0), "s", flush=True)
