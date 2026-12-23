"""Four additional learners on all 24 data sets."""

import sys, os, time, json, numpy as np, lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import *
from shaping import *
from learners import r2
from comparison_rules import ROW
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

FURTHER = {
    "equal-weight neighbors": lambda s: make_pipeline(StandardScaler(), KNeighborsRegressor(30)),
    "additive splines": lambda s: make_pipeline(
        StandardScaler(), SplineTransformer(n_knots=8, degree=3), Ridge(alpha=1.0)
    ),
    "boosting, cross-entropy": lambda s: lgb.LGBMRegressor(
        objective="cross_entropy",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        verbose=-1,
        n_jobs=1,
        random_state=s,
    ),
    "bagged trees": lambda s: RandomForestRegressor(
        100, min_samples_leaf=5, max_features=1.0, random_state=s, n_jobs=1
    ),
}
RULES = ["coin flips", "error diffusion", "local pivotal method", "path-based rounding"]


def main(seeds, out, names=None, log=print):
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["name"], r["seed"]) for r in rows}
    for s in seeds:
        for name in names or DEVELOPMENT_VALUES + DEVELOPMENT_CLASSES + EVALUATION_VALUES + EVALUATION_CLASSES:
            if (name, s) in done:
                continue
            t0 = time.time()
            X, y, Xt, yt = scalar_task(name, s)
            keep = X.std(0) > 0
            X, Xt = X[:, keep], Xt[:, keep]
            new = []
            C = {"continuous labels": y, **{m: ROW[m](X, y, s) for m in RULES}, "shaped labels": shaped_labels(X, y, s)}
            for k, L in FURTHER.items():
                P = {m: L(s).fit(X, q).predict(Xt) for m, q in C.items()}
                new += [
                    dict(
                        name=name,
                        seed=s,
                        method=m,
                        learner=k,
                        r2=r2(yt, p),
                        extra=float(((p - P["continuous labels"]) ** 2).mean()),
                    )
                    for m, p in P.items()
                ]
            rows += new
            json.dump(rows, open(out + ".tmp", "w"))
            os.replace(out + ".tmp", out)
            log(
                name,
                s,
                {m: round(np.mean([r["r2"] for r in new if r["method"] == m]), 3) for m in C},
                round(time.time() - t0),
                flush=True,
            )
