"""Main comparison: 12 label rules, six learners and 24 public data sets."""

import sys, os, time, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import *
from shaping import *
from learners import *
from comparison_rules import ROW


def main(seeds, out, names=None, jobs=1, log=print):
    rows = []
    codes = []
    if os.path.exists(out):
        d = json.load(open(out))
        rows, codes = d["rows"], d["codes"]
    done = {(c["name"], c["seed"]) for c in codes}
    for s in seeds:
        for name in names or DEVELOPMENT_VALUES + DEVELOPMENT_CLASSES + EVALUATION_VALUES + EVALUATION_CLASSES:
            if (name, s) in done:
                continue
            t0 = time.time()
            X, y, Xt, yt = scalar_task(name, s)
            keep = X.std(0) > 0
            X, Xt = X[:, keep], Xt[:, keep]
            separate = AveragingModel(X, y, s + 500, **MODEL)  # separate averaging model for the evaluation
            base = {k: L(s, jobs).fit(X, y).predict(Xt) for k, L in LEARNERS.items()}
            rows += [
                dict(name=name, seed=s, method="continuous labels", learner=k, r2=r2(yt, p), extra=0.0)
                for k, p in base.items()
            ]
            for m, f in {
                **{k: v for k, v in ROW.items() if k != "subtractive dither"},
                "shaped labels": shaped_labels,
                "subtractive dither": ROW["subtractive dither"],
            }.items():
                q = np.asarray(f(X, y, s), float)
                e = y - q
                codes.append(
                    dict(
                        name=name,
                        seed=s,
                        method=m,
                        remaining_error=separate.remaining_error(e),
                        total_squared_error=float((e**2).sum()),
                        n=len(y),
                        p=X.shape[1],
                    )
                )
                for k, L in LEARNERS.items():
                    pr = L(s, jobs).fit(X, q).predict(Xt)
                    rows.append(
                        dict(
                            name=name,
                            seed=s,
                            method=m,
                            learner=k,
                            r2=r2(yt, pr),
                            extra=float(((pr - base[k]) ** 2).mean()),
                        )
                    )
            with open(out + ".tmp", "w") as h:
                json.dump(dict(rows=rows, codes=codes), h)
            os.replace(out + ".tmp", out)
            w = lambda m: np.mean([r["r2"] for r in rows if (r["name"], r["seed"], r["method"]) == (name, s, m)])
            log(
                f"{name} seed {s} n={len(y)}: continuous {w('continuous labels'):.3f} coin flips {w('coin flips'):.3f} path-based {w('path-based rounding'):.3f} shaped {w('shaped labels'):.3f} dither {w('subtractive dither'):.3f}  {time.time() - t0:.0f}s",
                flush=True,
            )
