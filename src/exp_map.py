"""House prices on the map of California: labels, learned maps and error spectra."""

import sys, os, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import *
from shaping import *
from comparison_rules import row_coin
from sklearn.ensemble import RandomForestRegressor
from exp_response import basic_patterns, bands


def main(out):
    X, y = pmlb("537_houses")
    la = [i for i in range(X.shape[1]) if 32 < X[:, i].min() < 42.5 and X[:, i].max() < 43][0]
    lo = [i for i in range(X.shape[1]) if X[:, i].max() < -110][0]
    P = np.c_[X[:, lo], X[:, la]]
    y = unit_labels(y.astype(float), len(y))
    model = averaging_model(P, y, 0)
    C = dict(coin=row_coin(P, y, 0), shaped=shaped_labels(P, y, 0, model))
    D = dict(P=P, y=y, **C)
    fit = (
        lambda t: RandomForestRegressor(
            200, min_samples_leaf=10, max_features=1, random_state=0, n_jobs=1, oob_score=True
        )
        .fit(P, t)
        .oob_prediction_
    )
    D["map_real"] = fit(y)
    for k, q in C.items():
        D["map_" + k] = fit(q)
        print(
            k,
            "ones",
            int(q.sum()),
            "mean squared error",
            round(float(((y - q) ** 2).mean()), 4),
            "change of the learned map (rms)",
            round(float(np.sqrt(((D["map_" + k] - D["map_real"]) ** 2).mean())), 4),
        )
    j = np.random.default_rng(0).permutation(len(y))[:4000]
    w, U = basic_patterns(P[j])
    E = bands(len(j))
    yj = y[j]
    model2 = averaging_model(P[j], yj, 1)
    D["eigenvalue"] = np.array([w[a:b].mean() for a, b in zip(E[:-1], E[1:])])
    D["frequency"] = np.sqrt((E[:-1] + 1.0) * E[1:])
    for k in ("coin", "shaped"):
        D["spec_" + k] = np.mean(
            [
                [
                    (
                        (U.T @ (yj - (row_coin(P[j], yj, s) if k == "coin" else shaped_labels(P[j], yj, s, model2))))
                        ** 2
                    )[a:b].mean()
                    for a, b in zip(E[:-1], E[1:])
                ]
                for s in range(5)
            ],
            0,
        )
    np.savez_compressed(out, **D)
