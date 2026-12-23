"""Comparison rules for hard labels and compressed labels. Every function returns the labels on which a learner is trained.
row_*   : one bit per example
joint_* : compressed labels with the same total number of bits, which need extra information in training"""

import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from shaping import standardize, nearest_neighbor_path, _L

# ---------- shared functions ----------
_cache = {}


def low_frequency_patterns(X, r, k=10):
    """The r patterns of lowest frequency: eigenvectors of the normalized Laplacian matrix of a graph of k nearest neighbors."""
    key = (X.shape, float(X.sum()), k)
    if key not in _cache or _cache[key][1].shape[1] < r:
        n = len(X)
        Z = standardize(X)
        D, N = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
        h = np.maximum(D[:, -1:], 1e-6)
        A = sp.csr_matrix(
            (np.exp(-((D[:, 1:] / h) ** 2)).ravel(), (np.repeat(np.arange(n), k), N[:, 1:].ravel())), (n, n)
        )
        A = A.maximum(A.T)
        d = np.asarray(A.sum(1)).ravel()
        S = sp.diags(1 / np.sqrt(d))
        M = (S @ A @ S).tocsc()
        w, U = eigsh(M, k=min(r, n - 2), which="LA", tol=1e-5)
        o = np.argsort(-w)
        if len(_cache) > 3:
            _cache.clear()
        _cache[key] = (1 - w[o], U[:, o], np.sqrt(d))
    w, U, d = _cache[key]
    return w[:r], U[:, :r], d


def random_cosines(X, D, rng):
    Z = standardize(X)
    W = rng.normal(size=(Z.shape[1], D)) / np.sqrt(Z.shape[1])
    return np.sqrt(2 / D) * np.cos(Z @ W + rng.uniform(0, 2 * np.pi, D))


# ---------- one bit per example ----------
def row_threshold(X, y, seed):
    return (y > 0.5) * 1.0


def row_coin(X, y, seed):
    return (np.random.default_rng(seed).random(len(y)) < y) * 1.0


def row_dither(X, y, seed):
    """Subtractive dither (Schuchman 1964)."""
    d = np.random.default_rng(seed).random(len(y)) - 0.5
    return np.clip(np.round(y - d), 0, 1) + d


def _systematic(y, order, rng):
    c = np.cumsum(y[order]) + rng.random()
    q = np.zeros(len(y))
    q[order] = np.floor(c) - np.floor(np.r_[c[0] - y[order][0], c[:-1]])
    return np.clip(q, 0, 1)


def row_value(X, y, seed):
    return _systematic(y, np.argsort(y), np.random.default_rng(seed))


def row_cluster(X, y, seed, k=10):
    rng = np.random.default_rng(seed)
    g = KMeans(max(2, len(y) // k), n_init=1, random_state=seed).fit_predict(standardize(X))
    return _systematic(y, np.lexsort((rng.random(len(y)), g)), rng)


def row_component(X, y, seed):
    Z = standardize(X)
    return _systematic(
        y, np.argsort(Z @ np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]), np.random.default_rng(seed)
    )


def row_path(X, y, seed):
    return _systematic(y, nearest_neighbor_path(X), np.random.default_rng(seed))


def row_error_diffusion(X, y, seed, k=5):
    """Error diffusion on the graph of nearest neighbors."""
    N = NearestNeighbors(n_neighbors=k + 1).fit(standardize(X)).kneighbors(standardize(X), return_distance=False)[:, 1:]
    u = y.astype(float).copy()
    q = np.zeros(len(y))
    done = np.zeros(len(y), bool)
    for i in np.random.default_rng(seed).permutation(len(y)):
        q[i] = u[i] > 0.5
        e = u[i] - q[i]
        done[i] = True
        j = N[i][~done[N[i]]]
        if len(j):
            u[j] += e / len(j)
    return q


def row_local_pivotal(X, y, seed):
    """Local pivotal method (Grafstrom et al. 2012)."""
    rng = np.random.default_rng(seed)
    Z = standardize(X)
    p = np.clip(y.astype(float).copy(), 0, 1)
    N = NearestNeighbors(n_neighbors=min(60, len(y) - 1) + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    al = (p > 1e-9) & (p < 1 - 1e-9)
    o = list(rng.permutation(len(y)))
    while o:
        i = o.pop()
        if not al[i]:
            continue
        c = N[i][al[N[i]]]
        if len(c) == 0:
            p[i] = float(rng.random() < p[i])
            al[i] = False
            continue
        j = c[0]
        s = p[i] + p[j]
        if s < 1:
            a, b = (0.0, s) if rng.random() < p[j] / s else (s, 0.0)
        else:
            a, b = (1.0, s - 1) if rng.random() < (1 - p[j]) / (2 - s) else (s - 1, 1.0)
        p[i], p[j] = a, b
        for k in (i, j):
            if p[k] < 1e-9 or p[k] > 1 - 1e-9:
                p[k] = round(p[k])
                al[k] = False
        if al[i]:
            o.append(i)
    return np.round(p)


def row_gsw(X, y, seed, D=150, phi=0.01, block=500):
    """Gram-Schmidt walk (Bansal et al. 2018; Harshaw et al. 2024) on random cosine functions, within blocks ordered by the first principal component."""
    rng = np.random.default_rng(seed)
    B = np.c_[random_cosines(X, D, rng), np.full(len(y), 0.5)]
    xi2 = (B**2).sum(1).max()
    lam = phi * xi2 / (1 - phi) if phi < 1 else 1e9
    Z = standardize(X)
    order = np.argsort(Z @ np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0])
    out = np.zeros(len(y))
    for a in range(0, len(y), block):
        j = order[a : a + block]
        b = B[j]
        z = 2 * y[j] - 1
        alive = np.abs(z) < 1 - 1e-9
        z[~alive] = np.sign(z[~alive])
        M = b[alive].T @ b[alive] + lam * np.eye(b.shape[1])
        piv = -1
        while alive.any():
            idx = np.flatnonzero(alive)
            if piv < 0 or not alive[piv]:
                piv = rng.choice(idx)
                M -= np.outer(b[piv], b[piv])
            oth = idx[idx != piv]
            u = np.zeros(len(j))
            u[piv] = 1
            if len(oth):
                u[oth] = -b[oth] @ np.linalg.solve(M, b[piv])
            with np.errstate(divide="ignore", invalid="ignore"):
                up = np.where(u > 1e-12, (1 - z) / u, np.where(u < -1e-12, (-1 - z) / u, np.inf))
                dn = np.where(u > 1e-12, (1 + z) / u, np.where(u < -1e-12, (z - 1) / u, np.inf))
            up[~alive] = np.inf
            dn[~alive] = np.inf
            p, q = up.min(), dn.min()
            z[idx] += (p if rng.random() * (p + q) < q else -q) * u[idx]
            new = idx[np.abs(z[idx]) > 1 - 1e-9]
            z[new] = np.sign(z[new])
            alive[new] = False
            gone = new[new != piv]
            if len(gone):
                M -= b[gone].T @ b[gone]
        out[j] = (z + 1) / 2
    return np.round(out)


def row_ssns(X, y, seed, r=200):
    """Single-shot noise shaping (Maly and Veselovska 2026) on the r patterns of lowest frequency."""
    U = low_frequency_patterns(X, r)[1]
    z = np.ascontiguousarray(2 * y - 1, np.float64).copy()
    A = np.ascontiguousarray(U, np.float64)
    o = np.random.default_rng(seed).permutation(len(y)).astype(np.int32)
    _L.null_space_rounding(len(y), A.shape[1], A, z, o)
    return (z > 0) * 1.0


# ---------- compressed labels with the same number of bits ----------
def joint_subset(X, y, seed, bits=8):
    """Subset of labels: n/bits random examples with `bits` bits each. NaN marks an omitted example."""
    n = len(y)
    k = n // bits
    keep = np.random.default_rng(seed).choice(n, k, replace=False)
    q = np.full(n, np.nan)
    L = 2**bits - 1
    q[keep] = np.round(y[keep] * L) / L
    return q


def joint_cluster_means(X, y, seed, bits=5):
    """Cluster means: one mean label with `bits` bits for each of n/bits clusters."""
    k = max(2, len(y) // bits)
    g = KMeans(k, n_init=1, random_state=seed).fit_predict(standardize(X))
    m = np.bincount(g, y, k) / np.maximum(np.bincount(g, minlength=k), 1)
    L = 2**bits - 1
    return (np.round(m * L) / L)[g]


def joint_small_tree_model(X, y, seed):
    """Small tree model: boosted trees of at most n bits. The number of leaves and the learning rate come from three-fold cross-validation."""
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    n, p = X.shape
    best = None
    for leaves in (4, 8, 16, 32):
        cost = (leaves - 1) * (np.log2(p) + 8 + 2) + leaves * 8
        T = int((n - 40) // cost)
        if T < 1:
            continue
        for lr in (0.1, 0.3, 0.6):
            mk = lambda: lgb.LGBMRegressor(
                n_estimators=T,
                num_leaves=leaves,
                learning_rate=lr,
                min_child_samples=10,
                max_bin=255,
                verbose=-1,
                n_jobs=1,
                random_state=seed,
            )
            e = np.mean(
                [
                    ((mk().fit(X[a], y[a]).predict(X[b]) - y[b]) ** 2).mean()
                    for a, b in KFold(3, shuffle=True, random_state=seed).split(X)
                ]
            )
            if best is None or e < best[0]:
                best = (e, mk)
    return best[1]().fit(X, y).predict(X)


ROW = {
    "threshold rounding": row_threshold,
    "coin flips": row_coin,
    "value-based rounding": row_value,
    "cluster-based rounding": row_cluster,
    "component-based rounding": row_component,
    "path-based rounding": row_path,
    "error diffusion": row_error_diffusion,
    "local pivotal method": row_local_pivotal,
    "Gram-Schmidt walk": row_gsw,
    "single-shot noise shaping": row_ssns,
    "subtractive dither": row_dither,
}
JOINT = {
    "subset of labels": joint_subset,
    "cluster means": joint_cluster_means,
    "small tree model": joint_small_tree_model,
}
