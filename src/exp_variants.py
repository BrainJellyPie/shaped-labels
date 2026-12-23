"""Variants of the method, compressed labels, sample size, training loss and training time."""

import sys, os, json, time, numpy as np, torch, lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import *
from shaping import *
from learners import *
from comparison_rules import *
from sklearn.cluster import KMeans

SELECTION = ["537_houses", "564_fried", "344_mv", "218_house_8L"]
OTHERS = ["574_house_16H", "1203_BNG_pwLinear", "1193_BNG_lowbwt", "adult"]


def lloyd(y, L):
    km = KMeans(L, n_init=3, random_state=0).fit(y[:, None])
    return km.cluster_centers_[km.labels_, 0]


def long_training(X, Y, Xt, yt, epochs, width=256, seed=0):
    """One network per set of labels, trained side by side from the same initial weights with the squared loss."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A, B = (torch.as_tensor(((Z - mu) / sd).astype(np.float32)) for Z in (X, Xt))
    T = torch.as_tensor(np.stack(Y).astype(np.float32))
    m, p = len(T), X.shape[1]
    g = torch.Generator().manual_seed(seed)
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
            ((net(A[j].expand(m, -1, -1))[..., 0] - T[:, j]) ** 2).mean(1).sum().backward()
            opt.step()
        if e in epochs:
            with torch.no_grad():
                f = net(B.expand(m, -1, -1))[..., 0].numpy()
                out.append([r2(yt, v) for v in f])
    return out


def main(out, log=print, parts=("parts", "codes", "subset", "loss", "training")):
    torch.set_num_threads(1)
    R = json.load(open(out)) if os.path.exists(out) else {}
    t0 = time.time()

    def fit_all(name, m, X, y, Xt, yt, s, sink, **kw):
        ok = np.isfinite(y)
        for k, L in LEARNERS.items():
            sink.append(
                dict(name=name, seed=s, method=m, learner=k, r2=r2(yt, L(s).fit(X[ok], y[ok]).predict(Xt)), **kw)
            )

    for part in parts:
        if part in R:
            continue
        S = []
        if part == "parts":
            for name in SELECTION + OTHERS:
                s = 51
                X, y, Xt, yt = scalar_task(name, s)
                w = lambda *v: averaging_model(X, y, s, weight=v)
                full = averaging_model(X, y, s)
                q0 = row_path(X, y, s)
                V = {
                    "coin flips": row_coin(X, y, s),
                    "full method": shaped_labels(X, y, s, full),
                    "tree leaves only": shaped_labels(X, y, s, w(1.0, 0.0, 0.0)),
                    "neighborhoods only": shaped_labels(X, y, s, w(0.0, 1.0, 0.0)),
                    "smooth functions only": shaped_labels(X, y, s, w(0.0, 0.0, 1.0)),
                    "temperature of zero": shaped_labels(X, y, s, full, hot=0.0),
                    "initial labels from coin flips": shaped_labels(X, y, s, full, init=row_coin(X, y, s)),
                    "no penalty on error size": shaped_labels(X, y, s, full, mu=0.0),
                    "initial labels only": q0,
                    "trees fitted to random targets": shaped_labels(
                        X, y, s, averaging_model(X, np.random.default_rng(s).random(len(y)), s)
                    ),
                    "continuous labels": y,
                }
                for m, q in V.items():
                    fit_all(name, m, X, q, Xt, yt, s, S)
                log(part, name, round(time.time() - t0), flush=True)
        if part == "codes":
            for name in DEVELOPMENT_VALUES + DEVELOPMENT_CLASSES + EVALUATION_VALUES + EVALUATION_CLASSES:
                s = 11
                X, y, Xt, yt = scalar_task(name, s)
                keep = X.std(0) > 0
                X, Xt = X[:, keep], Xt[:, keep]
                model = averaging_model(X, y, s)
                V = {
                    "two fitted levels": lloyd(y, 2),
                    "subset of labels": joint_subset(X, y, s),
                    "cluster means": joint_cluster_means(X, y, s),
                    "small tree model": joint_small_tree_model(X, y, s),
                    "four fitted levels": lloyd(y, 4),
                    "shaped labels, four levels": shaped_levels(X, y, s, 2, model, 0.3),
                }
                for m, q in V.items():
                    fit_all(name, m, X, q, Xt, yt, s, S)
                log(part, name, round(time.time() - t0), flush=True)
        if part == "subset":
            for name in SELECTION + OTHERS:
                s = 52
                X, y, Xt, yt = scalar_task(name, s)
                C = {"coin flips": row_coin(X, y, s), "shaped labels": shaped_labels(X, y, s), "continuous labels": y}
                for f in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
                    j = np.random.default_rng(s).permutation(len(y))[: int(f * len(y))]
                    for m, q in C.items():
                        for k in ("kernel ridge", "nearest neighbors", "random forest", "gradient boosting"):
                            S.append(
                                dict(
                                    name=name,
                                    method=m,
                                    learner=k,
                                    share=f,
                                    r2=r2(yt, LEARNERS[k](s).fit(X[j], q[j]).predict(Xt)),
                                )
                            )
                log(part, name, round(time.time() - t0), flush=True)
        if part == "loss":
            for name in SELECTION + OTHERS:
                s = 53
                X, y, Xt, yt = scalar_task(name, s)
                C = {"coin flips": row_coin(X, y, s), "shaped labels": shaped_labels(X, y, s), "continuous labels": y}
                for m, q in C.items():
                    for lab, mk in (
                        (
                            "squared",
                            lambda: lgb.LGBMRegressor(
                                n_estimators=120,
                                learning_rate=0.06,
                                num_leaves=24,
                                min_child_samples=40,
                                verbose=-1,
                                n_jobs=1,
                                random_state=s,
                            ),
                        ),
                        (
                            "cross-entropy",
                            lambda: lgb.LGBMRegressor(
                                objective="cross_entropy",
                                n_estimators=120,
                                learning_rate=0.06,
                                num_leaves=24,
                                min_child_samples=40,
                                verbose=-1,
                                n_jobs=1,
                                random_state=s,
                            ),
                        ),
                        (
                            "absolute",
                            lambda: lgb.LGBMRegressor(
                                objective="l1",
                                n_estimators=120,
                                learning_rate=0.06,
                                num_leaves=24,
                                min_child_samples=40,
                                verbose=-1,
                                n_jobs=1,
                                random_state=s,
                            ),
                        ),
                    ):
                        S.append(dict(name=name, method=m, loss=lab, r2=r2(yt, mk().fit(X, q).predict(Xt))))
                log(part, name, round(time.time() - t0), flush=True)
        if part == "training":
            ep = [1, 2, 4, 8, 16, 32, 64, 128, 256]
            for name in SELECTION + OTHERS:
                s = 54
                X, y, Xt, yt = scalar_task(name, s, 3000, 2000)
                keep = X.std(0) > 0
                X, Xt = X[:, keep], Xt[:, keep]
                ms = ["continuous labels", "coin flips", "path-based rounding", "shaped labels"]
                Y = [y, row_coin(X, y, s), row_path(X, y, s), shaped_labels(X, y, s)]
                for e, v in zip(ep, long_training(X, Y, Xt, yt, ep)):
                    S += [dict(name=name, epoch=e, method=m, r2=a) for m, a in zip(ms, v)]
                log(part, name, round(time.time() - t0), flush=True)
        R[part] = S
        json.dump(R, open(out, "w"))


def further_repetitions(out, seeds=(61, 62), log=print):
    """Two further repetitions of the variants."""
    S = []
    for s in seeds:
        for name in SELECTION + OTHERS:
            X, y, Xt, yt = scalar_task(name, s)
            w = lambda *v: averaging_model(X, y, s, weight=v)
            full = averaging_model(X, y, s)
            q0 = row_path(X, y, s)
            V = {
                "coin flips": row_coin(X, y, s),
                "full method": shaped_labels(X, y, s, full),
                "tree leaves only": shaped_labels(X, y, s, w(1.0, 0.0, 0.0)),
                "neighborhoods only": shaped_labels(X, y, s, w(0.0, 1.0, 0.0)),
                "smooth functions only": shaped_labels(X, y, s, w(0.0, 0.0, 1.0)),
                "temperature of zero": shaped_labels(X, y, s, full, hot=0.0),
                "initial labels from coin flips": shaped_labels(X, y, s, full, init=row_coin(X, y, s)),
                "no penalty on error size": shaped_labels(X, y, s, full, mu=0.0),
                "initial labels only": q0,
                "trees fitted to random targets": shaped_labels(
                    X, y, s, averaging_model(X, np.random.default_rng(s).random(len(y)), s)
                ),
                "continuous labels": y,
            }
            for m, q in V.items():
                for k, L in LEARNERS.items():
                    S.append(dict(name=name, seed=s, method=m, learner=k, r2=r2(yt, L(s).fit(X, q).predict(Xt))))
            json.dump(S, open(out, "w"))
            log(name, s, flush=True)
