"""The six learners of the main comparison."""

import warnings
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
import lightgbm as lgb

warnings.filterwarnings("ignore")


def _krr(s, m=400):
    return make_pipeline(StandardScaler(), Nystroem(gamma=None, n_components=m, random_state=s), Ridge(alpha=1.0))


LEARNERS = {
    "kernel ridge": lambda s, j=1: _krr(s),
    "nearest neighbors": lambda s, j=1: make_pipeline(
        StandardScaler(), KNeighborsRegressor(30, weights="distance", n_jobs=j)
    ),
    "random forest": lambda s, j=1: RandomForestRegressor(
        60, min_samples_leaf=8, max_features=0.5, random_state=s, n_jobs=j
    ),
    "extra trees": lambda s, j=1: ExtraTreesRegressor(
        60, min_samples_leaf=8, max_features=0.7, random_state=s, n_jobs=j
    ),
    "gradient boosting": lambda s, j=1: lgb.LGBMRegressor(
        n_estimators=120, learning_rate=0.06, num_leaves=24, min_child_samples=40, verbose=-1, n_jobs=j, random_state=s
    ),
    "neural network": lambda s, j=1: make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 64),
            max_iter=25,
            batch_size=128,
            learning_rate_init=2e-3,
            alpha=1e-3,
            random_state=s,
        ),
    ),
}


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
