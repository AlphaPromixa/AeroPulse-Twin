"""Compare the AeroPulse model with three alternatives on every C-MAPSS subset.

All models see the same regime-corrected training rows and the same capped RUL target,
and are scored like pipeline.py: final cycle of each test engine, uncapped NASA RUL.
Settings were fixed before the first run and never tuned on test engines. The networks
depend on their random start, so they are trained with three seeds and reported as mean
and standard deviation.

Run: uv run python compare_models.py   (writes model_comparison.json)
"""

from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pipeline as p

OUT_PATH: Final = Path(__file__).resolve().parent / "model_comparison.json"
WINDOW: Final = 30  # cycles of history given to the window network
SEEDS: Final[list[int]] = [42, 43, 44]
EPOCHS: Final = 30


def prepare(ds: p.Dataset) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The same steps as pipeline.run_dataset, up to the model."""
    p.check_data_files(ds)
    for warning in p.verify_checksums(ds):
        print(f"WARNING: {warning}")
    train_raw = p.read_cmapss(ds.path("train"))
    test_raw = p.read_cmapss(ds.path("test"))
    final_rul = p.read_final_rul(ds.path("RUL"))
    p.validate_counts(ds, train_raw, test_raw)
    regimes = p.fit_regimes(train_raw, ds.regimes)
    train_r = p.add_regimes(train_raw.drop(columns=p.DROPPED), regimes)
    test_r = p.add_regimes(test_raw.drop(columns=p.DROPPED), regimes)
    train_c, test_c = p.regime_correct(train_r, test_r, ds.regimes)
    train = p.add_features(p.add_train_targets(train_c))
    test = p.add_features(p.add_test_targets(test_c, final_rul))
    return train, test, final_rul


def windows(df: pd.DataFrame) -> p.FloatArray:
    """Last WINDOW cycles of the 14 sensors for each row, within one engine only.
    Early cycles repeat the engine's first reading."""
    blocks: list[p.FloatArray] = []
    for _, engine in df.groupby("unitId", sort=False):
        x = engine[p.SENSORS].to_numpy(dtype=np.float64)
        steps = np.arange(len(x))[:, None] - np.arange(WINDOW - 1, -1, -1)[None, :]
        blocks.append(x[np.maximum(steps, 0)].reshape(len(x), -1))
    return np.concatenate(blocks)


def network(seed: int) -> Any:
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=256, max_iter=EPOCHS,
            random_state=seed,
        ),
    )  # fmt: skip


def score(
    models: list[Any], data: tuple[p.FloatArray, p.FloatArray, p.FloatArray], final: pd.DataFrame,
    final_rul: pd.DataFrame,
) -> dict[str, float]:  # fmt: skip
    x_train, y_train, x_final = data
    runs = []
    for model in models:
        model.fit(x_train, y_train)
        pred = np.clip(np.asarray(model.predict(x_final), dtype=np.float64), 0.0, float(p.RUL_CAP))
        runs.append(p.evaluate(final.assign(predictedRul=pred), final_rul))
    arr = np.asarray(runs, dtype=np.float64)
    mean, std = arr.mean(axis=0), arr.std(axis=0)
    return {
        "rmse": round(float(mean[0]), 2), "rmseStd": round(float(std[0]), 2),
        "mae": round(float(mean[1]), 2), "nasaScore": round(float(mean[2]), 1),
        "runs": float(len(runs)),
    }  # fmt: skip


def compare(name: str) -> dict[str, dict[str, float]]:
    # The networks stop at a fixed number of epochs by design.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    ds = p.DATASETS[name]
    train, test, final_rul = prepare(ds)
    y = train["rulCapped"].to_numpy(dtype=np.float64)
    is_last = (test["cycle"] == test.groupby("unitId")["cycle"].transform("max")).to_numpy()
    final = test.loc[is_last]
    rows = (
        train[p.FEATURES].to_numpy(dtype=np.float64), y,
        final[p.FEATURES].to_numpy(dtype=np.float64),
    )  # fmt: skip
    history = (windows(train), y, windows(test)[is_last])

    boosted = p.predict_rul(p.train_model(train), final)
    rmse, mae, nasa = p.evaluate(final.assign(predictedRul=boosted), final_rul)
    return {
        "gradientBoosting": {
            "rmse": rmse, "rmseStd": 0.0, "mae": mae, "nasaScore": nasa, "runs": 1.0,
        },
        "ridge": score([make_pipeline(StandardScaler(), Ridge())], rows, final, final_rul),
        "network": score([network(s) for s in SEEDS], rows, final, final_rul),
        "windowNetwork": score([network(s) for s in SEEDS], history, final, final_rul),
    }  # fmt: skip


def main() -> None:
    names = list(p.DATASETS)
    with ProcessPoolExecutor() as pool:  # one process per subset
        results = dict(zip(names, pool.map(compare, names), strict=True))
    for name, models in results.items():
        for model, r in models.items():
            print(f"{name}  {model:<17} RMSE {r['rmse']:6.2f} ± {r['rmseStd']:.2f}  "
                  f"MAE {r['mae']:6.2f}  NASA {r['nasaScore']:.0f}")  # fmt: skip
    payload = {"windowCycles": WINDOW, "seeds": SEEDS, "epochs": EPOCHS, "datasets": results}
    OUT_PATH.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
