"""Remaining error and prediction change by the number of training examples, and one shaped label against averages of several coin flips."""

import sys, os, json, time, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import *
from shaping import *
from shaping import _L
from learners import *
from comparison_rules import row_coin, row_path


class Dense(AveragingModel):
    def __init__(s, F):
        s.n = len(F)
        s.ptr = np.zeros(s.n + 1, np.int32)
        s.grp = np.zeros(1, np.int32)
        s.val = np.zeros(1, np.float32)
        s.ng = 0
        s.F = np.ascontiguousarray(F, np.float32)


def construction(Q, y, seed):
    """Construction in the proof of Theorem 1, followed by independent rounding of the remaining labels."""
    z = np.ascontiguousarray(2 * y - 1, np.float64).copy()
    _L.null_space_rounding(
        len(y),
        Q.shape[1],
        np.ascontiguousarray(Q, np.float64),
        z,
        np.random.default_rng(seed).permutation(len(y)).astype(np.int32),
    )
    p = (z + 1) / 2
    frac = int(((p > 1e-6) & (p < 1 - 1e-6)).sum())
    return (np.random.default_rng(seed + 1).random(len(y)) < p) * 1.0, frac


def main(out, log=print):
    R = dict(fixed=[], learners=[])
    t0 = time.time()
    save = lambda: json.dump(R, open(out, "w"))
    for name in ("564_fried", "344_mv", "1203_BNG_pwLinear"):
        X, y, Xt, yt = scalar_task(name, 41, 32000, 4000)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        keep = sd > 1e-8
        g = np.random.default_rng(0)
        for d in (16, 32, 64, 128):
            W = g.normal(size=(keep.sum(), d - 1)) / np.sqrt(keep.sum()) * g.choice([0.7, 1.4], d - 1)
            b = g.uniform(0, 2 * np.pi, d - 1)
            phi = lambda A: np.c_[np.ones(len(A)), np.sqrt(2) * np.cos(((A - mu) / sd)[:, keep] @ W + b)]
            for n in (500, 1000, 2000, 4000, 8000, 16000, 32000):
                if n < 6 * d or n > len(y):
                    continue
                for r in range(3):
                    if n >= 16000 and r > 0:
                        continue
                    j = np.random.default_rng(100 * r + 7).permutation(len(y))[:n]
                    Q, Rr = np.linalg.qr(phi(X[j]))
                    G = phi(Xt) @ np.linalg.inv(Rr)
                    lev = (Q**2).sum(1)
                    yj = y[j]
                    q_w, fr = construction(Q, yj, r)
                    codes = {"coin flips": row_coin(None, yj, r), "construction": q_w}
                    if n <= 16000:
                        codes["path-based rounding"] = row_path(X[j], yj, r)
                    codes["shaped labels"] = search_labels(
                        yj[:, None], BITS, Dense(Q), init=q_w.astype(int), seed=r, mu=0.0, passes=300, hot=0.2
                    )[1][:, 0]
                    for m, q in codes.items():
                        c = Q.T @ (yj - q)
                        R["fixed"].append(
                            dict(
                                name=name,
                                d=d,
                                n=n,
                                rep=r,
                                method=m,
                                remaining_error=float((c**2).sum() / n),
                                test=float(((G @ c) ** 2).mean()),
                                white=float((lev * yj * (1 - yj)).sum() / n),
                                bound=float(lev.max() * d / 4 / n),
                                frac=fr,
                            )
                        )
            save()
            log("fixed", name, d, round(time.time() - t0), "s", flush=True)
    LK = ["kernel ridge", "nearest neighbors", "random forest", "gradient boosting"]
    for name in ("564_fried", "344_mv", "215_2dplanes", "1203_BNG_pwLinear"):
        X, y, Xt, yt = scalar_task(name, 42, 16000, 4000)
        for n in (500, 1000, 2000, 4000, 8000, 16000):
            for r in range(2 if n < 8000 else 1):
                j = np.random.default_rng(r).permutation(len(y))[:n]
                A, yj = X[j], y[j]
                base = {k: LEARNERS[k](r).fit(A, yj).predict(Xt) for k in LK}
                codes = {
                    "coin flips": row_coin(A, yj, r),
                    "path-based rounding": row_path(A, yj, r),
                    "shaped labels": shaped_labels(A, yj, r),
                }
                if n == 8000:
                    for f in (2, 4, 8, 16, 32):
                        codes[f"{f} flips"] = np.mean([row_coin(A, yj, 1000 * f + i) for i in range(f)], 0)
                for k in LK:
                    R["learners"].append(
                        dict(
                            name=name, n=n, rep=r, learner=k, method="continuous labels", extra=0.0, r2=r2(yt, base[k])
                        )
                    )
                for m, q in codes.items():
                    for k in LK:
                        p = LEARNERS[k](r).fit(A, q).predict(Xt)
                        R["learners"].append(
                            dict(
                                name=name,
                                n=n,
                                rep=r,
                                learner=k,
                                method=m,
                                extra=float(((p - base[k]) ** 2).mean()),
                                r2=r2(yt, p),
                            )
                        )
        save()
        log("learners", name, round(time.time() - t0), "s", flush=True)
