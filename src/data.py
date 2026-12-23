"""Public data sets from the Penn Machine Learning Benchmarks. Files are downloaded once into ../data."""

import os, numpy as np, pandas as pd, requests
from sklearn.ensemble import RandomForestClassifier

ROOT = os.environ.get("SHAPED_LABELS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
os.makedirs(ROOT, exist_ok=True)


def fetch(url, name):
    f = os.path.join(ROOT, name)
    if not os.path.exists(f):
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        with open(f + ".part", "wb") as h:
            h.write(r.content)
        os.replace(f + ".part", f)
    return f


def pmlb(name):
    f = fetch(
        f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{name}/{name}.tsv.gz",
        f"{name}.tsv.gz",
    )
    d = pd.read_csv(f, sep="\t")
    return d.drop(columns="target").values.astype(np.float64), d["target"].values


def unit_labels(y, n):
    """Scale to [0,1] with the 1st and 99th percentiles of the n training values."""
    lo, hi = np.quantile(y[:n], [0.01, 0.99])
    return np.clip((y - lo) / (hi - lo), 0, 1)


def regression_task(name, seed, n=4000, nt=2000):
    X, y = pmlb(name)
    p = np.random.default_rng(seed).permutation(len(y))
    X, y = X[p][: n + nt], y[p][: n + nt].astype(float)
    a = len(y) - min(nt, len(y) // 3)
    y = unit_labels(y, a)
    return X[:a], y[:a], X[a:], y[a:]


# ---------- the 24 data sets ----------
DEVELOPMENT_VALUES = [
    "537_houses",
    "564_fried",
    "344_mv",
    "218_house_8L",
    "197_cpu_act",
    "201_pol",
    "215_2dplanes",
    "503_wind",
]
DEVELOPMENT_CLASSES = ["magic", "phoneme", "spambase", "ring"]
EVALUATION_VALUES = [
    "574_house_16H",
    "225_puma8NH",
    "1193_BNG_lowbwt",
    "1199_BNG_echoMonths",
    "1201_BNG_breastTumor",
    "1203_BNG_pwLinear",
    "294_satellite_image",
]
EVALUATION_CLASSES = ["adult", "connect_4", "letter", "twonorm", "sleep"]


def _binary(name, y):
    """Class (or group of classes) whose probability serves as the continuous label."""
    k = np.unique(y)
    if name == "letter":
        return np.isin(y, k[:13]).astype(int)  # first half of the alphabet
    if len(k) == 2:
        return (y == k[1]).astype(int)
    v, c = np.unique(y, return_counts=True)
    return (y == v[c.argmax()]).astype(int)  # most frequent class against the rest


def scalar_task(name, seed, n=8000, nt=4000, trees=200):
    """Training inputs, continuous labels in [0,1], test inputs and test labels. In classification data sets, the continuous label is the class
    probability of a random forest fitted to separate examples (a quarter of the data, at most 10,000 examples)."""
    if name in DEVELOPMENT_VALUES + EVALUATION_VALUES:
        return regression_task(name, seed, n, nt)
    X, y = pmlb(name)
    y = _binary(name, y)
    p = np.random.default_rng(seed).permutation(len(y))
    X, y = X[p], y[p]
    k = min(len(y) // 4, 10000)
    T = RandomForestClassifier(trees, min_samples_leaf=3, random_state=seed, n_jobs=1).fit(X[:k], y[:k])
    X = X[k:][: n + nt]
    P = T.predict_proba(X)[:, 1]
    a = len(P) - min(nt, len(P) // 3)
    return X[:a], P[:a], X[a:], P[a:]
