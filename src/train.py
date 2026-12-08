"""Запуск из корня: python -m src.train."""
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_validate, cross_val_predict

from .regression import CONFIG, FEATURES, MEASUREMENTS, OUT, ROOT, SHORT, load_data, make_model, metrics, split_data, upstream_linear
from .evaluate import plots, write_report

SCORING = {"mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error", "r2": "r2"}


def cv_metrics(model, X, y, folds):
    raw = cross_validate(model, X, y, cv=folds, scoring=SCORING, error_score="raise")
    values = {}
    for key in SCORING:
        scores = raw[f"test_{key}"] * (1 if key == "r2" else -1)
        values[f"cv_{key}"] = float(scores.mean())
        values[f"cv_{key}_std"] = float(scores.std(ddof=1))
    return values


def main():
    data, excluded, checksum = load_data()
    train, test, groups, folds = split_data(data)
    X, y = data[FEATURES], data.Weight
    Xtr, ytr = X.iloc[train], y.iloc[train]
    Xte, yte = X.iloc[test], y.iloc[test]
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    manifest = pd.DataFrame({"row_id": data.index, "group_id": groups.to_numpy(), "split": "train", "cv_fold": -1})
    manifest.loc[test, "split"] = "test"
    for index, (_, val) in enumerate(folds):
        manifest.loc[train[val], "cv_fold"] = index
    manifest.to_csv(OUT / "split.csv", index=False)

    candidates = []
    def add(name, model, features=FEATURES, **params):
        values = cv_metrics(model, Xtr, ytr, folds)
        candidates.append(dict(name=name, model=model, features=features, params=params, **values))
        return candidates[-1]

    e0 = add("E0", make_model(DummyRegressor(strategy="mean"), FEATURES), strategy="mean")
    add("E1-source", upstream_linear(), SHORT, target="log", log_sizes=True)
    add("E1-raw", make_model(LinearRegression(), FEATURES), target="raw")
    add("E1-log1p", make_model(LinearRegression(), FEATURES, target="log1p"), target="log1p")
    e1 = min(candidates[1:4], key=lambda c: c["cv_mae"])
    ridge = [add(f"E2-alpha-{a}", make_model(Ridge(alpha=a), FEATURES), alpha=a)
             for a in CONFIG["ridge_alphas"]]
    e2 = min(ridge, key=lambda c: c["cv_mae"])
    forest = [add(f"E3-depth-{depth}", make_model(RandomForestRegressor(
        max_depth=depth, n_estimators=CONFIG["forest_trees"], random_state=CONFIG["seed"], n_jobs=1),
        FEATURES), depth=depth, trees=CONFIG["forest_trees"]) for depth in CONFIG["forest_depths"]]
    e3 = min(forest, key=lambda c: c["cv_mae"])
    alpha = e2["params"]["alpha"]
    e4 = add("E4-volume", make_model(Ridge(alpha=alpha), FEATURES, volume=True),
             [*FEATURES, "Volume"], alpha=alpha, volume=True)
    selected = dict(E0=e0, E1=e1, E2=e2, E3=e3, E4=e4)
    winner = min(selected, key=lambda key: selected[key]["cv_mae"])
    # Решения зафиксированы до первой оценки на отложенных строках.
    (OUT / "selection.json").write_text(json.dumps({
        "rule": "minimum mean CV MAE", "selected": {k: v["name"] for k, v in selected.items()},
        "winner": winner, "sha256": checksum}, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri((OUT / "mlruns").resolve().as_uri())
    mlflow.set_experiment("FishGrow lab02")
    client = mlflow.tracking.MlflowClient()
    experiment_id = mlflow.get_experiment_by_name("FishGrow lab02").experiment_id
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    env = {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "mlflow-skinny", "joblib", "matplotlib")}
    identity = {"git_commit": commit, "python": platform.python_version(), "os": platform.platform(),
                "packages": json.dumps(env)}
    collected, predictions = [], {}
    labels = {id(v): k for k, v in selected.items()}
    for item in candidates:
        label = labels.get(id(item))
        with mlflow.start_run(run_name=f"{timestamp}-{item['name']}") as run:
            mlflow.set_tags(identity)
            mlflow.log_params({"seed": CONFIG["seed"], "folds": CONFIG["folds"],
                "test_fraction": CONFIG["test_fraction"], "group_tolerance_cm": CONFIG["group_tolerance_cm"],
                "data_sha256": checksum, "features": ",".join(item["features"]),
                "model": type(item["model"].named_steps["regressor"]).__name__, **item["params"]})
            scores = {k: v for k, v in item.items() if k.startswith("cv_")}
            row = {"experiment": label or "CV", "candidate": item["name"], "run_id": run.info.run_id, **scores}
            if label:
                fitted = clone(item["model"]).fit(Xtr, ytr)
                pred = fitted.predict(Xte)
                frame = Xte.copy()
                frame["group_id"] = groups.iloc[test].to_numpy()
                frame["actual_g"] = yte
                frame["predicted_g"] = pred
                frame["residual_g"] = yte - pred
                frame["absolute_error"] = frame.residual_g.abs()
                predictions[label] = frame
                frame.to_csv(OUT / f"predictions-{label}.csv")
                row.update({f"test_{k}": v for k, v in metrics(yte, pred).items()})
                scores.update({k:v for k,v in row.items() if k.startswith("test_")})
                mlflow.log_artifact(str(OUT / f"predictions-{label}.csv"))
                for figure in plots(frame, OUT, label):
                    mlflow.log_artifact(str(figure))
                if label == winner:
                    joblib.dump(fitted, OUT / "model.joblib")
                    assert np.allclose(joblib.load(OUT / "model.joblib").predict(Xte), pred, atol=1e-8, rtol=0)
                    mlflow.log_artifact(str(OUT / "model.joblib"))
            mlflow.log_metrics(scores)
            mlflow.log_artifact(str(OUT / "split.csv"))
            collected.append(row)

    # Диагностика E1 на прогнозах CV, без обучения на проверочных строках.
    e1_pred = cross_val_predict(e1["model"], Xtr, ytr, cv=folds)
    e1_analysis = pd.DataFrame({"actual_g": ytr, "predicted_g": e1_pred,
                                "residual_g": ytr - e1_pred})
    for figure in plots(e1_analysis, OUT, "E1-CV"):
        client.log_artifact(next(r["run_id"] for r in collected if r["experiment"] == "E1"), str(figure))
    table = pd.DataFrame(collected)
    table.to_csv(OUT / "metrics.csv", index=False)
    write_report(data, excluded, checksum, manifest, table, winner, predictions[winner], e1_analysis, folds, Xtr, ytr, commit)
    client.log_artifact(next(r["run_id"] for r in collected if r["experiment"] == winner),
                        str(ROOT / "models/model-card.md"))
    runs = [r for r in client.search_runs([experiment_id]) if r.info.run_name.startswith(timestamp)]
    export = [{"name": r.info.run_name, "run_id": r.info.run_id, "status": r.info.status,
               "parameters": r.data.params, "metrics": r.data.metrics,
               "environment": {k: r.data.tags[k] for k in identity},
               "artifacts": [a.path for a in client.list_artifacts(r.info.run_id)]} for r in runs]
    (ROOT / "reports/lab02-mlflow.json").write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(table.loc[table.experiment.ne("CV"), ["experiment", "candidate", "cv_mae", "test_mae", "test_mse", "test_r2"]].to_string(index=False))
    print("Selected by CV:", winner)


if __name__ == "__main__":
    main()
