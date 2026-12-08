"""Данные, разбиение и модели лабораторной №2."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "lab02"
CONFIG = json.loads((ROOT / "configs/lab02.json").read_text(encoding="utf-8"))
SOURCE = "https://github.com/esharma3/fish_weight_prediction_machine_learning"
MEASUREMENTS = ["Length1", "Length2", "Length3", "Height", "Width"]
FEATURES = ["Species", *MEASUREMENTS]
SHORT = ["Species", "Length3", "Height", "Width"]


def load_data():
    OUT.mkdir(parents=True, exist_ok=True)
    file = ROOT / "fish_participant.csv"
    data = pd.read_csv(file).rename_axis("row_id")
    if set(data.columns) != set(FEATURES + ["Weight"]):
        raise ValueError("Неожиданные столбцы в исходном CSV")
    valid = np.isfinite(data.Weight) & (data.Weight > 0)
    # Некорректный отклик исключаем по фиксированному правилу до разбиения.
    clean = data.loc[valid].copy()
    return clean, data.index[~valid].tolist(), hashlib.sha256(file.read_bytes()).hexdigest()


def measurement_groups(data, tolerance):
    """Держим связанные замеры одного вида вместе, массу не учитываем."""
    parent = {i: i for i in data.index}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, fish in data.groupby("Species"):
        ids = fish.index.to_list()
        sizes = fish[MEASUREMENTS].to_numpy(float)
        for i, size in enumerate(sizes):
            for j in np.flatnonzero(np.all(np.abs(sizes[i + 1:] - size) <= tolerance + 1e-12, axis=1)):
                a, b = find(ids[i]), find(ids[i + 1 + j])
                parent[max(a, b)] = min(a, b)

    return pd.Series({i: find(i) for i in data.index}, name="group_id")


def split_data(data):
    groups = measurement_groups(data, CONFIG["group_tolerance_cm"])
    splitter = GroupShuffleSplit(n_splits=1, test_size=CONFIG["test_fraction"],
                                 random_state=CONFIG["seed"])
    development, test = next(splitter.split(data, groups=groups))
    train_groups = groups.iloc[development]
    folds = list(GroupKFold(n_splits=CONFIG["folds"]).split(development, groups=train_groups))
    return development, test, groups, folds


def add_volume(frame):
    result = frame.copy()
    result["Volume"] = result.Length3 * result.Height * result.Width
    return result


def make_model(estimator, features, *, volume=False, log_sizes=False, target="raw"):
    numeric = [f for f in features if f != "Species"]
    if volume:
        numeric.append("Volume")
    num_steps = [("fill", SimpleImputer(strategy="median"))]
    if log_sizes:
        num_steps.append(("log", FunctionTransformer(np.log)))
    num_steps.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", categorical, ["Species"]),
    ])
    if target == "log":
        estimator = TransformedTargetRegressor(regressor=estimator, func=np.log, inverse_func=np.exp)
    elif target == "log1p":
        estimator = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    steps = [("volume", FunctionTransformer(add_volume))] if volume else []
    return Pipeline([*steps, ("preprocess", preprocess), ("regressor", estimator)])


def upstream_linear():
    # Логарифмы размеров и цели как в исходном проекте. Масштабирование
    # не меняет прогнозы OLS. Строки с большой массой сохраняем.
    return make_model(LinearRegression(), SHORT, log_sizes=True, target="log")


def metrics(y, prediction):
    return {"mse": mean_squared_error(y, prediction), "mae": mean_absolute_error(y, prediction),
            "r2": r2_score(y, prediction)}


def bootstrap_mae(predictions):
    """95% интервал MAE на тесте, повторная выборка целых групп."""
    groups = predictions.groupby("group_id").absolute_error.agg(["sum", "count"])
    rng = np.random.default_rng(CONFIG["seed"])
    indices = rng.integers(len(groups), size=(CONFIG["bootstrap_repeats"], len(groups)))
    estimates = groups["sum"].to_numpy()[indices].sum(axis=1) / groups["count"].to_numpy()[indices].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()
