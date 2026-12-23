"""Shaped labels: hard labels chosen together so that their errors cancel in the averages that learning algorithms form."""

import ctypes, os, subprocess, numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neighbors import NearestNeighbors

_H = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_H, "libcore.so")
if not os.path.exists(_SO):
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffast-math",
            "-shared",
            "-fPIC",
            os.path.join(_H, "core.c"),
            "-o",
            _SO,
            "-lm",
        ],
        check=True,
    )
_L = ctypes.CDLL(_SO)
_f = lambda t, *s: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
_F, _I, _D = _f(np.float32), _f(np.int32), _f(np.float64)
c_int, c_dbl, u64 = ctypes.c_int, ctypes.c_double, ctypes.c_uint64
_L.nn_path.argtypes = [c_int, c_int, _F, c_int, _I]
_L.null_space_rounding.argtypes = [c_int, c_int, _D, _D, _I]
_L.nn_path.restype = _L.null_space_rounding.restype = None


def standardize(X):
    return ((X - X.mean(0)) / (X.std(0) + 1e-9)).astype(np.float32)


def nearest_neighbor_path(X, start=0):
    Z = np.ascontiguousarray(standardize(X))
    o = np.zeros(len(Z), np.int32)
    _L.nn_path(len(Z), Z.shape[1], Z, start, o)
    return o


class AveragingModel:
    """Averaging model A: tree leaves and neighborhoods as a sparse matrix, stored by example, and smooth functions as a dense matrix."""

    def __init__(
        s,
        X,
        y,
        seed=0,
        trees=20,
        leaves=(3, 8, 20, 60),
        neighborhoods=(5, 15, 40),
        cosines=128,
        weight=(1.0, 1.0, 1.0),
        tilt=0.0,
        mfs=(0.5, 0.7),
    ):
        n = len(X)
        rows, cols, vals, off = [], [], [], 0
        rng = np.random.default_rng(seed)
        if weight[0] > 0:
            g = np.asarray(leaves, float) ** tilt
            g *= weight[0] / g.sum() / (2 * trees)
            for ml, wl in zip(leaves, g):
                for M, mf in ((RandomForestRegressor, mfs[0]), (ExtraTreesRegressor, mfs[1])):
                    A = M(trees, min_samples_leaf=ml, max_features=mf, n_jobs=1, random_state=seed).fit(X, y).apply(X)
                    for t in range(trees):
                        _, inv, c = np.unique(A[:, t], return_inverse=True, return_counts=True)
                        rows.append(np.arange(n))
                        cols.append(inv + off)
                        vals.append(np.sqrt(wl / c[inv]))
                        off += len(c)
        Z = standardize(X)
        if weight[1] > 0 and neighborhoods:
            N = NearestNeighbors(n_neighbors=max(neighborhoods)).fit(Z).kneighbors(Z, return_distance=False)
            for k in neighborhoods:
                rows.append(N[:, :k].ravel())
                cols.append(np.repeat(np.arange(n), k) + off)
                vals.append(np.full(n * k, np.sqrt(weight[1] / len(neighborhoods)) / k))
                off += n
        if rows:
            r = np.concatenate(rows)
            o = np.argsort(r, kind="stable")
            s.ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=n))].astype(np.int32)
            s.grp = np.concatenate(cols)[o].astype(np.int32)
            s.val = np.concatenate(vals)[o].astype(np.float32)
            s.ng = int(off)
        else:
            s.ptr = np.zeros(n + 1, np.int32)
            s.grp = np.zeros(1, np.int32)
            s.val = np.zeros(1, np.float32)
            s.ng = 0
        if weight[2] > 0 and cosines:
            W = rng.normal(size=(Z.shape[1], cosines)) / np.sqrt(Z.shape[1]) * rng.choice([0.5, 1.0, 2.0], cosines)
            B = np.c_[
                np.ones(n), Z / np.sqrt(Z.shape[1]), np.sqrt(2) * np.cos(Z @ W + rng.uniform(0, 2 * np.pi, cosines))
            ]
            U, sv, _ = np.linalg.svd(B, full_matrices=False)
            s.F = np.ascontiguousarray((U[:, sv > 1e-6 * sv[0]] * np.sqrt(weight[2])).astype(np.float32))
        else:
            s.F = np.zeros((n, 0), np.float32)
        s.n = n

    def remaining_error(s, e):
        """Remaining error of the label errors e, without the penalty on the size of the errors."""
        if np.ndim(e) == 2:
            return sum(s.remaining_error(e[:, k]) for k in range(e.shape[1]))
        g = np.bincount(s.grp, weights=s.val * np.repeat(e, np.diff(s.ptr)), minlength=s.ng) if s.ng else np.zeros(1)
        return float((g**2).sum() + ((s.F.T @ e) ** 2).sum())


def running_sum_rounding(y, order, rng, lo=0.0, step=1.0):
    """Running-sum rounding along a given order of the examples."""
    lo = np.broadcast_to(lo, y.shape)
    step = np.broadcast_to(step, y.shape)
    q = np.zeros(len(y), np.int32)
    a = (rng.random() - 0.5) * step.mean()
    for i in order:
        a += y[i] - lo[i]
        q[i] = a > step[i] / 2
        a -= q[i] * step[i]
    return q


# ---------- search ----------
_L.search_labels.argtypes = [
    c_int,
    c_int,
    _F,
    c_int,
    _F,
    c_int,
    _I,
    _I,
    _I,
    _I,
    _F,
    c_int,
    c_int,
    _F,
    c_dbl,
    c_int,
    c_dbl,
    u64,
    _D,
]


def search_labels(Y, C, model, cand=None, init=None, seed=0, mu=0.0, passes=120, hot=0.1, trace=False):
    """Choose one row of C for every example. Y: n x K continuous labels; C: M x K possible labels; cand: n x L indices of the candidates of
    every example (default: all rows of C)."""
    Y = np.ascontiguousarray(np.asarray(Y, np.float32).reshape(len(Y), -1))
    C = np.ascontiguousarray(np.asarray(C, np.float32).reshape(-1, Y.shape[1]))
    n, K = Y.shape
    cand = np.tile(np.arange(len(C)), (n, 1)) if cand is None else cand
    cand = np.ascontiguousarray(cand, np.int32)
    L = cand.shape[1]
    if init is None:  # nearest candidate
        init = np.concatenate(
            [((Y[a : a + 4096, None] - C[cand[a : a + 4096]]) ** 2).sum(2).argmin(1) for a in range(0, n, 4096)]
        )
    code = np.ascontiguousarray(init, np.int32).copy()
    tr = np.zeros(passes)
    s = _L.search_labels(
        n,
        K,
        Y,
        len(C),
        C,
        L,
        cand,
        code,
        model.ptr,
        model.grp,
        model.val,
        model.ng,
        model.F.shape[1],
        model.F,
        mu,
        passes,
        hot,
        seed,
        tr,
    )
    out = C[cand[np.arange(n), code]]
    return (code, out, tr[:s]) if trace else (code, out)


def combine(*models):
    """Combine several averaging models of the same examples."""
    o = object.__new__(AveragingModel)
    n = models[0].n
    o.n = n
    R = []
    G = []
    V = []
    off = 0
    for b in models:
        R.append(np.repeat(np.arange(n), np.diff(b.ptr)))
        G.append(b.grp + off)
        V.append(b.val)
        off += b.ng
    r = np.concatenate(R)
    i = np.argsort(r, kind="stable")
    o.ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=n))].astype(np.int32)
    o.grp = np.concatenate(G)[i].astype(np.int32)
    o.val = np.concatenate(V)[i]
    o.ng = off
    o.F = np.ascontiguousarray(np.hstack([b.F for b in models]))
    return o


# ---------- parameters (selected on houses, fried, mv and house 8L) ----------
MODEL = dict(trees=8, leaves=(3, 10, 30, 100, 300), neighborhoods=(5, 15, 40), cosines=128, weight=(1.0, 1.0, 1.0))
SEARCH = dict(mu=0.1, passes=300, hot=0.2)
BITS = np.array([[0.0], [1.0]], np.float32)
SEED_SHIFT = 1000


def averaging_model(X, y, seed=0, **kw):
    return AveragingModel(X, y, SEED_SHIFT + seed, **{**MODEL, **kw})


def shaped_labels(X, y, seed=0, model=None, init=None, **kw):
    """Shaped labels for two classes: one ordinary 0/1 label per example."""
    model = averaging_model(X, y, seed) if model is None else model
    init = running_sum_rounding(y, nearest_neighbor_path(X), np.random.default_rng(seed)) if init is None else init
    return search_labels(
        np.asarray(y)[:, None], BITS, model, init=init.astype(np.int32), seed=seed, **{**SEARCH, **kw}
    )[1][:, 0].astype(float)


GRID = np.linspace(-1, 2, 3 * 256 + 1).astype(np.float32)  # possible values of labels with several levels


def candidate_levels(n, bits, spread, scatter, seed):
    """Candidate levels of every example: 2**bits equally spaced values, shifted by scatter*step*d_i with a random offset d_i known in training."""
    L = 2**bits
    step = spread / max(L - 1, 1)
    d = np.random.default_rng(10007 + seed).random(n) - 0.5
    lv = 0.5 - spread / 2 + step * np.arange(L)[None] + scatter * step * d[:, None]
    return np.clip(np.round((lv + 1) * 256), 0, len(GRID) - 1).astype(np.int32)


def shaped_levels(
    X, y, seed=0, bits=1, model=None, floor=1.0, spreads=(1.0, 0.85, 0.7), scatters=(0.0, 0.5, 1.0), full=False, **kw
):
    """Shaped labels with 2**bits levels. The range and the shift factor minimize the remaining error plus floor times the total squared error."""
    model = averaging_model(X, y, seed) if model is None else model
    best = None
    y = np.asarray(y)
    for sp in spreads:
        for sc in scatters:
            cand = candidate_levels(len(y), bits, sp, sc, seed)
            q = search_labels(y[:, None], GRID[:, None], model, cand=cand, seed=seed, **{**SEARCH, "passes": 60, **kw})[
                1
            ][:, 0]
            J = model.remaining_error(y - q) + floor * ((y - q) ** 2).sum()
            if best is None or J < best[0]:
                best = (J, sp, sc, cand)
    q = search_labels(y[:, None], GRID[:, None], model, cand=best[3], seed=seed, **{**SEARCH, **kw})[1][:, 0].astype(
        float
    )
    return (q, best[1:3]) if full else q
