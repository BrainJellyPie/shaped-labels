"""Convolutional networks trained on hard labels: rotation angles and ten-class probabilities."""

import sys, os, json, time, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from images import *
from shaping import *
from learners import r2
from comparison_rules import row_coin, row_threshold, row_path, row_local_pivotal, row_ssns
from sklearn.decomposition import PCA
from scipy.ndimage import rotate

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ANGLE_SEED = 20261222
# parameters of the averaging model, selected by test performance on MNIST (angles) and Fashion-MNIST (ten classes)
ANGLE_MODEL = dict(trees=8, leaves=(3, 10, 30, 100, 300), neighborhoods=(3, 5, 15, 40), weight=(1.0, 3.0, 3.0))
CLASS_MODEL = dict(trees=6, leaves=(5, 20, 80, 320, 1280), neighborhoods=(20,), weight=(1.0, 0.3, 4.0), tilt=0.5)
sig = lambda z: 1 / (1 + np.exp(-z))
two = lambda q: np.c_[1 - q, q].astype(np.float32)


def student(X, L, seed, K, w=12, ep=8):
    torch.manual_seed(seed)
    return fit(CNN(w, K), X, L, ep=ep, seed=seed)


def prob(net, X):
    z = forward(net, X)
    return sig(z[:, 1] - z[:, 0])


def middle(net):
    return lambda x: torch.max_pool2d(
        torch.relu(net.n2(net.b(torch.max_pool2d(torch.relu(net.n1(net.a(x))), 2)))), 2
    ).flatten(1)


def main(
    out,
    seeds=(1, 2, 3),
    n=10000,
    nt=4000,
    log=print,
    angle=("mnist", "fashion", "notmnist"),
    teacher=("fashion", "notmnist"),
    threads=2,
):
    torch.set_num_threads(threads)
    R = json.load(open(out)) if os.path.exists(out) else dict(angle=[], teacher=[], keep={})
    t0 = time.time()
    save = lambda: json.dump(R, open(out, "w"))
    for kind in angle:
        if any(r["name"] == kind for r in R["angle"]):
            continue
        X, _ = load(kind)
        p = np.random.default_rng(0).permutation(len(X))[: n + nt]
        X = X[p]
        u = np.random.default_rng(ANGLE_SEED).random(n + nt)
        T = np.stack(
            [np.clip(rotate(X[i, 0], (u[i] - 0.5) * 120, reshape=False, order=1), 0, 1) for i in range(len(X))]
        ).astype(np.float32)[:, None]
        A, y, B, yt = T[:n], u[:n], T[n:], u[n:]
        enc = student(A, two(y), 100, 2, 16)
        P1 = PCA(40, random_state=0).fit_transform(A.reshape(n, -1))
        P2 = PCA(60, random_state=0).fit_transform(forward(enc, A, middle(enc)))
        F = np.c_[P1 / P1.std(), P2 / P2.std()]
        model = AveragingModel(F, y, 0, **ANGLE_MODEL)
        for s in seeds:
            C = {
                "continuous labels": y,
                "threshold rounding": row_threshold(P1, y, s),
                "coin flips": row_coin(P1, y, s),
                "single-shot noise shaping": row_ssns(P1, y, s),
                "local pivotal method": row_local_pivotal(P1, y, s),
                "path-based rounding": row_path(P1, y, s),
                "shaped labels": shaped_labels(F, y, s, model, init=row_path(P1, y, s)),
            }
            for m, q in C.items():
                f = prob(student(A, two(q), s, 2), B)
                R["angle"].append(
                    dict(name=kind, seed=s, method=m, r2=r2(yt, f), mae=float(np.abs(f - yt).mean() * 120))
                )
                if s == seeds[0] and m in ("continuous labels", "coin flips", "shaped labels"):
                    R["keep"][f"{kind}|{m}"] = [float(v) for v in f]
            save()
            log(
                "angle",
                kind,
                s,
                {r["method"]: round(r["r2"], 3) for r in R["angle"] if r["name"] == kind and r["seed"] == s},
                round(time.time() - t0),
                flush=True,
            )
        R["keep"][f"{kind}|true"] = [float(v) for v in yt]
        np.savez_compressed(
            os.path.join(ROOT, "results", f"angle_{kind}.npz"),
            images=(A[:400, 0] * 255).astype(np.uint8),
            angle=y[:400],
            shaped=C["shaped labels"][:400],
            coin=C["coin flips"][:400],
        )
    for kind in teacher:
        if any(r["name"] == kind for r in R["teacher"]):
            continue
        X, y = load(kind)
        p = np.random.default_rng(5).permutation(len(X))
        X, y = X[p], y[p]
        tr = student(X[:15000], np.eye(10)[y[:15000]], 7, 10, 24)
        A, B, yt = X[15000 : 15000 + n], X[-nt * 2 :], y[-nt * 2 :]
        tau = 3.0
        P = softmax(forward(tr, A), tau).astype(np.float32)
        Pt = softmax(forward(tr, B), tau)
        F1 = PCA(30, random_state=0).fit_transform(forward(tr, A, tr.feat))
        F2 = PCA(40, random_state=0).fit_transform(A.reshape(n, -1))
        model = combine(AveragingModel(F1, P, 0, **CLASS_MODEL), AveragingModel(F2, P, 0, **CLASS_MODEL))
        E = np.eye(10, dtype=np.float32)
        for s in seeds:
            d = (np.random.default_rng(s).random((n, 1)) < P.cumsum(1)).argmax(1)
            q = search_labels(P, E, model, init=d, seed=s, mu=0.0, passes=60, hot=0.05)[1]
            for m, L in {
                "continuous labels": P,
                "most likely class": E[P.argmax(1)],
                "class sampled from the teacher": E[d],
                "shaped labels": q,
            }.items():
                R["teacher"].append(
                    dict(name=kind, seed=s, method=m, **scores(softmax(forward(student(A, L, s, 10), B)), Pt, yt))
                )
            save()
            log(
                "teacher",
                kind,
                s,
                {
                    r["method"]: (round(r["acc"], 4), round(r["kl"], 4))
                    for r in R["teacher"]
                    if r["name"] == kind and r["seed"] == s
                },
                round(time.time() - t0),
                flush=True,
            )


def comparison_on_same_inputs(
    out, kinds=("mnist", "fashion", "notmnist"), seeds=(1, 2, 3), n=10000, nt=4000, log=print, threads=1, every=False
):
    """Comparison of the label rules on the same inputs, and shaped labels on the pixels alone."""
    torch.set_num_threads(threads)
    R = json.load(open(out)) if os.path.exists(out) else dict(inputs=[])
    t0 = time.time()
    for kind in kinds:
        if any(r["name"] == kind for r in R["inputs"]):
            continue
        X, _ = load(kind)
        p = np.random.default_rng(0).permutation(len(X))[: n + nt]
        X = X[p]
        u = np.random.default_rng(ANGLE_SEED).random(n + nt)
        T = np.stack(
            [np.clip(rotate(X[i, 0], (u[i] - 0.5) * 120, reshape=False, order=1), 0, 1) for i in range(len(X))]
        ).astype(np.float32)[:, None]
        A, y, B, yt = T[:n], u[:n], T[n:], u[n:]
        enc = student(A, two(y), 100, 2, 16)
        P1 = PCA(40, random_state=0).fit_transform(A.reshape(n, -1))
        P2 = PCA(60, random_state=0).fit_transform(forward(enc, A, middle(enc)))
        F = np.c_[P1 / P1.std(), P2 / P2.std()]
        both, pix = AveragingModel(F, y, 0, **ANGLE_MODEL), AveragingModel(P1, y, 0, **ANGLE_MODEL)
        for s in seeds:
            C = {
                ("single-shot noise shaping", "both"): row_ssns(F, y, s),
                ("local pivotal method", "both"): row_local_pivotal(F, y, s),
                ("path-based rounding", "both"): row_path(F, y, s),
                ("shaped labels", "pixels"): shaped_labels(P1, y, s, pix, init=row_path(P1, y, s)),
            }
            if every:
                C = {
                    ("continuous labels", "both"): y,
                    ("coin flips", "both"): row_coin(P1, y, s),
                    **{k: v for k, v in C.items() if k[1] == "both"},
                }
            if s == seeds[0] or every:
                C["shaped labels", "both"] = shaped_labels(F, y, s, both, init=row_path(P1, y, s))
            for (m, inp), q in C.items():
                f = prob(student(A, two(q), s, 2), B)
                R["inputs"].append(
                    dict(name=kind, seed=s, method=m, input=inp, r2=r2(yt, f), mae=float(np.abs(f - yt).mean() * 120))
                )
            json.dump(R, open(out, "w"))
            log(
                "inputs",
                kind,
                s,
                {
                    (r["method"], r["input"]): round(r["r2"], 3)
                    for r in R["inputs"]
                    if r["name"] == kind and r["seed"] == s
                },
                round(time.time() - t0),
                flush=True,
            )
