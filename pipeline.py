"""AeroPulse prognostics pipeline.

Reads one or more NASA C-MAPSS subsets (FD001-FD004), corrects sensors for the
operating regime where a subset has several, engineers features, trains one
gradient-boosted Remaining Useful Life (RUL) regressor per subset, and exports:

* ``aeropulse_FD00X.db``        - SQLite database with per-cycle trajectories and metrics
* ``aeropulse_data_FD00X.json`` - compact payload consumed by ``index.html``
* ``aeropulse_summary.json``    - one line of headline metrics per generated subset

Run with ``uv run python pipeline.py`` (FD001), ``--dataset FD002`` or ``--all``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

ROOT: Final = Path(__file__).resolve().parent
DATA_DIR: Final = ROOT / "data"
CHECKSUM_FILE: Final = ROOT / "checksums.sha256"
SUMMARY_PATH: Final = ROOT / "aeropulse_summary.json"

RANDOM_STATE: Final = 42
RUL_CAP: Final = 125
CRITICAL_THRESHOLD: Final = 25
ADVISORY_THRESHOLD: Final = 60
BASELINE_CYCLES: Final = 5
ROLLING_WINDOW: Final = 5
ENGINES_PER_STATE: Final = 5
MAX_JSON_BYTES: Final = 3 * 1024 * 1024
SEA_LEVEL_T2: Final = 518.67  # degR, ISA sea-level static temperature
# Fan-side degradation signature: P30 up and bypass ratio down between an engine's first
# and latest 5 cycles. No engine in FD001 or FD002 (HPC-only, 719 train + test engines)
# meets both thresholds; FD003 and FD004 (HPC + fan) show it in roughly 30-45 %.
FAN_SIG_P30_RISE: Final = 1.0  # psia
FAN_SIG_BPR_DROP: Final = -0.03  # ratio
SIGNATURE_WINDOW: Final = 5

REFERENCE_REGIME: Final = 1  # lowest altitude after renumbering: sea-level static
OP_SETTINGS: Final[list[str]] = ["opSetting1", "opSetting2", "opSetting3"]

COLUMNS: Final[list[str]] = [
    "unitId", "cycle", "opSetting1", "opSetting2", "opSetting3",
    "s1_T2", "s2_T24", "s3_T30", "s4_T50", "s5_P2", "s6_P15", "s7_P30", "s8_Nf",
    "s9_Nc", "s10_epr", "s11_Ps30", "s12_phi", "s13_NRf", "s14_NRc", "s15_BPR",
    "s16_farB", "s17_htBleed", "s18_Nf_dmd", "s19_PCNfR_dmd", "s20_W31", "s21_W32",
]  # fmt: skip

# Constant in FD001 and not used as features in any subset. Operating settings and
# s1_T2 are kept (not features) because the regime model and the twin need them.
DROPPED: Final[list[str]] = [
    "s5_P2", "s6_P15", "s10_epr", "s16_farB", "s18_Nf_dmd", "s19_PCNfR_dmd",
]  # fmt: skip

SENSORS: Final[list[str]] = [
    "s2_T24", "s3_T30", "s4_T50", "s7_P30", "s8_Nf", "s9_Nc", "s11_Ps30",
    "s12_phi", "s13_NRf", "s14_NRc", "s15_BPR", "s17_htBleed", "s20_W31", "s21_W32",
]  # fmt: skip

ENGINEERED_BASE: Final[list[str]] = ["s4_T50", "s11_Ps30"]
ENGINEERED: Final[list[str]] = [
    f"{s}_{suffix}" for s in ENGINEERED_BASE for suffix in ("ma5", "delta")
]
FEATURES: Final[list[str]] = SENSORS + ENGINEERED

# Units from Saxena et al. (2008), Table 2.
SENSOR_UNITS: Final[dict[str, str]] = {
    "s2_T24": "°R",
    "s3_T30": "°R",
    "s4_T50": "°R",
    "s7_P30": "psia",
    "s8_Nf": "rpm",
    "s9_Nc": "rpm",
    "s11_Ps30": "psia",
    "s12_phi": "pps/psi",
    "s13_NRf": "rpm",
    "s14_NRc": "rpm",
    "s15_BPR": "ratio",
    "s17_htBleed": "count",
    "s20_W31": "lbm/s",
    "s21_W32": "lbm/s",
}

TRAJECTORY_SERIES: Final[list[str]] = [
    "s4_T50", "s11_Ps30", "s3_T30", "s7_P30", "s8_Nf", "s9_Nc", "s12_phi",
    "s2_T24", "s15_BPR",
]  # fmt: skip
TRAJECTORY_BASELINES: Final[list[str]] = [
    "s4_T50", "s11_Ps30", "s3_T30", "s7_P30", "s2_T24", "s8_Nf", "s15_BPR",
]  # fmt: skip

NOMINAL: Final = "NOMINAL"
ADVISORY: Final = "ADVISORY_WEAR"
CRITICAL: Final = "CRITICAL_MAINTENANCE"
# Ordered from most to least severe; used for "next nearest state" back-filling.
STATE_ORDER: Final[list[str]] = [CRITICAL, ADVISORY, NOMINAL]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Dataset:
    """One C-MAPSS subset and the counts its files must contain."""

    name: str
    regimes: int
    fault_modes: tuple[str, ...]
    train_engines: int
    test_engines: int
    train_rows: int
    test_rows: int
    rmse_band: tuple[float, float]  # outside this band the run prints a warning

    def path(self, split: str) -> Path:
        return DATA_DIR / f"{split}_{self.name}.txt"

    @property
    def files(self) -> list[Path]:
        return [self.path("train"), self.path("test"), self.path("RUL")]

    @property
    def json_path(self) -> Path:
        return ROOT / f"aeropulse_data_{self.name}.json"

    @property
    def db_path(self) -> Path:
        return ROOT / f"aeropulse_{self.name}.db"


HPC: Final = "HPC degradation"
FAN: Final = "Fan degradation"

# Engine and row counts are what the files contain. The NASA readme swaps FD004's
# train and test engine counts (it says 248 / 249); the RUL file confirms 248 test engines.
DATASETS: Final[dict[str, Dataset]] = {
    "FD001": Dataset("FD001", 1, (HPC,), 100, 100, 20_631, 13_096, (10.0, 30.0)),
    "FD002": Dataset("FD002", 6, (HPC,), 260, 259, 53_759, 33_991, (15.0, 40.0)),
    "FD003": Dataset("FD003", 1, (HPC, FAN), 100, 100, 24_720, 16_596, (10.0, 30.0)),
    "FD004": Dataset("FD004", 6, (HPC, FAN), 249, 248, 61_249, 41_214, (15.0, 40.0)),
}


# --------------------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------------------


def check_data_files(ds: Dataset) -> None:
    """Exit with a helpful message if any raw data file is missing."""
    missing = [p for p in ds.files if not p.is_file()]
    if not missing:
        return
    for path in missing:
        print(
            f"ERROR: missing data file '{path.name}'. Place it in the data/ folder ({DATA_DIR}).",
            file=sys.stderr,
        )
    print(
        "The files come from the NASA Prognostics Data Repository (C-MAPSS turbofan "
        f"engine degradation simulation data set, {ds.name} subset). See README.md.",
        file=sys.stderr,
    )
    sys.exit(1)


def known_checksums() -> dict[str, str]:
    """File name -> SHA-256 recorded in checksums.sha256 (sha256sum format)."""
    if not CHECKSUM_FILE.is_file():
        return {}
    out: dict[str, str] = {}
    for line in CHECKSUM_FILE.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[Path(parts[1]).name] = parts[0].lower()
    return out


def verify_checksums(ds: Dataset) -> list[str]:
    """Warn (never fail) when a file differs from the published checksum."""
    expected = known_checksums()
    warnings: list[str] = []
    for path in ds.files:
        want = expected.get(path.name)
        if want is None:
            continue
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            warnings.append(
                f"{path.name} differs from the checksum in checksums.sha256 "
                f"(got {got[:12]}..., expected {want[:12]}...). Results may not match the README."
            )
    return warnings


def read_cmapss(path: Path) -> pd.DataFrame:
    """Parse a whitespace-separated C-MAPSS trajectory file into 26 named columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    assert df.shape[1] == len(COLUMNS), f"{path.name}: expected 26 columns, got {df.shape[1]}"
    df.columns = pd.Index(COLUMNS)
    df["unitId"] = df["unitId"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return df


def read_final_rul(path: Path) -> pd.DataFrame:
    """Parse RUL_FD00X.txt; row i belongs to test unit i (1-based)."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    assert df.shape[1] == 1, f"{path.name}: expected 1 column, got {df.shape[1]}"
    df.columns = pd.Index(["finalRul"])
    df["unitId"] = np.arange(1, len(df) + 1, dtype=np.int64)
    return df


def validate_counts(ds: Dataset, train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Stop early if a file is truncated or belongs to another subset."""
    found = (
        int(train["unitId"].nunique()),
        int(test["unitId"].nunique()),
        len(train),
        len(test),
    )
    want = (ds.train_engines, ds.test_engines, ds.train_rows, ds.test_rows)
    assert found == want, (
        f"{ds.name}: expected train/test engines and rows {want}, found {found}. "
        "A file may be truncated or from another subset."
    )


# --------------------------------------------------------------------------------------
# Operating regimes
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RegimeModel:
    """KMeans on standardised operating settings, with clusters renumbered 1..k
    in order of (altitude, Mach, throttle) so ids are stable and readable."""

    scaler: Any
    kmeans: Any
    rank: dict[int, int]

    def assign(self, df: pd.DataFrame) -> IntArray:
        ops = df[OP_SETTINGS].to_numpy(dtype=np.float64)
        labels = np.asarray(self.kmeans.predict(self.scaler.transform(ops)), dtype=np.int64)
        return np.array([self.rank[int(lab)] for lab in labels], dtype=np.int64)


def fit_regimes(train: pd.DataFrame, k: int) -> RegimeModel | None:
    if k == 1:
        return None
    ops = train[OP_SETTINGS].to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(ops)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaler.transform(ops))
    centres = np.round(np.asarray(scaler.inverse_transform(kmeans.cluster_centers_)), 2)
    order = np.lexsort((centres[:, 2], centres[:, 1], centres[:, 0]))
    rank = {int(label): pos + 1 for pos, label in enumerate(order)}
    return RegimeModel(scaler=scaler, kmeans=kmeans, rank=rank)


def add_regimes(df: pd.DataFrame, model: RegimeModel | None) -> pd.DataFrame:
    out = df.copy()
    out["regime"] = np.ones(len(out), dtype=np.int64) if model is None else model.assign(out)
    return out


def raw_column(df: pd.DataFrame, sensor: str) -> str:
    """Name of the uncorrected column for a sensor (identical when no correction ran)."""
    raw = f"raw_{sensor}"
    return raw if raw in df.columns else sensor


def regime_table(train: pd.DataFrame) -> list[dict[str, Any]]:
    """Centre of each regime in physical terms, its mean inlet temperature, and the raw
    training mean of each exported sensor. The page rebuilds a raw reading from a
    corrected one as corrected - referenceMeans[s] + sensorMeans[s]."""
    rows: list[dict[str, Any]] = []
    total = len(train)
    for regime, g in train.groupby("regime", sort=True):
        rows.append(
            {
                "id": int(str(regime)),
                "altitudeKft": r3(float(g["opSetting1"].mean())),
                "mach": r3(float(g["opSetting2"].mean())),
                "throttleResolverDeg": r3(float(g["opSetting3"].mean())),
                "inletT2": r3(float(g["s1_T2"].mean())),
                "shareOfTrainCycles": r3(len(g) / total),
                "sensorMeans": {
                    s: r3(float(g[raw_column(g, s)].mean())) for s in TRAJECTORY_SERIES
                },
            }
        )
    return rows


def regime_correct(
    train: pd.DataFrame, test: pd.DataFrame, k: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove the operating-point offset from every sensor.

    corrected = raw - mean(sensor | regime, train) + mean(sensor | sea-level regime, train)

    Values stay in physical units and read as if every cycle were flown at the
    sea-level static point (regime 1: 0 ft, Mach 0, full throttle), the same
    condition as FD001 and FD003, so all four subsets share one scale. Raw
    values are kept as ``raw_<sensor>`` for display. With one regime the data are
    returned unchanged, so FD001 and FD003 are bit-identical to a run without it.
    """
    if k == 1:
        return train, test
    regime_means = train.groupby("regime")[SENSORS].mean()
    reference = regime_means.loc[REFERENCE_REGIME].to_numpy(dtype=np.float64)
    out: list[pd.DataFrame] = []
    for df in (train, test):
        corrected = df.copy()
        for sensor in SENSORS:
            corrected[f"raw_{sensor}"] = df[sensor]
        shift = regime_means.reindex(df["regime"].to_numpy()).to_numpy(dtype=np.float64)
        values = df[SENSORS].to_numpy(dtype=np.float64) - shift + reference
        corrected[SENSORS] = values
        out.append(corrected)
    return out[0], out[1]


# --------------------------------------------------------------------------------------
# Targets and features
# --------------------------------------------------------------------------------------


def add_train_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    max_cycle = out.groupby("unitId")["cycle"].transform("max")
    out["trueRul"] = (max_cycle - out["cycle"]).astype("float64")
    out["rulCapped"] = out["trueRul"].clip(upper=RUL_CAP)
    return out


def add_test_targets(df: pd.DataFrame, final_rul: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(final_rul, on="unitId", how="left", validate="many_to_one")
    assert not out["finalRul"].isna().any(), "test units missing from RUL file"
    last_cycle = out.groupby("unitId")["cycle"].transform("max")
    uncapped = out["finalRul"] + (last_cycle - out["cycle"])
    out["trueRul"] = uncapped.clip(upper=RUL_CAP).astype("float64")
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-engine rolling means and baseline deltas. Never crosses unit boundaries."""
    out = df.sort_values(["unitId", "cycle"]).reset_index(drop=True)
    grouped = out.groupby("unitId", sort=True)
    for sensor in ENGINEERED_BASE:
        ma = grouped[sensor].transform(lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).mean())
        baseline = grouped[sensor].transform(lambda s: s.head(BASELINE_CYCLES).mean())
        out[f"{sensor}_ma5"] = ma
        out[f"{sensor}_delta"] = ma - baseline
    return out


def engine_baselines(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Mean of each engine's first BASELINE_CYCLES cycles (or all, if fewer)."""
    ordered = df.sort_values(["unitId", "cycle"])
    first = ordered.groupby("unitId").head(BASELINE_CYCLES)
    return first.groupby("unitId")[sensors].mean()


# --------------------------------------------------------------------------------------
# Model and health states
# --------------------------------------------------------------------------------------


def train_model(train: pd.DataFrame) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05, random_state=RANDOM_STATE
    )
    model.fit(train[FEATURES].to_numpy(), train["rulCapped"].to_numpy())
    return model


def predict_rul(model: GradientBoostingRegressor, df: pd.DataFrame) -> FloatArray:
    raw: FloatArray = np.asarray(model.predict(df[FEATURES].to_numpy()), dtype=np.float64)
    return np.clip(raw, 0.0, float(RUL_CAP))


def health_state(predicted_rul: float) -> str:
    """Shared classification rule; index.html mirrors these thresholds from meta."""
    if predicted_rul <= CRITICAL_THRESHOLD:
        return CRITICAL
    if predicted_rul <= ADVISORY_THRESHOLD:
        return ADVISORY
    return NOMINAL


def fault_signatures(test: pd.DataFrame) -> pd.DataFrame:
    """Per engine: change in P30 and BPR from its first to its latest cycles, and
    whether that change matches the fan-side signature. An indicator, not a label:
    C-MAPSS does not record which fault an engine has."""
    ordered = test.sort_values(["unitId", "cycle"])
    grouped = ordered.groupby("unitId")
    cols = ["s7_P30", "s15_BPR"]
    first = grouped.head(SIGNATURE_WINDOW).groupby("unitId")[cols].mean()
    latest = grouped.tail(SIGNATURE_WINDOW).groupby("unitId")[cols].mean()
    delta = latest - first
    out = pd.DataFrame(
        {
            "s7_P30_change": delta["s7_P30"],
            "s15_BPR_change": delta["s15_BPR"],
        }
    )
    out["fanSignature"] = (out["s7_P30_change"] > FAN_SIG_P30_RISE) & (
        out["s15_BPR_change"] < FAN_SIG_BPR_DROP
    )
    return out


def last_cycles(test: pd.DataFrame) -> pd.DataFrame:
    idx = test.groupby("unitId")["cycle"].idxmax()
    return test.loc[idx].sort_values("unitId").reset_index(drop=True)


def nasa_score(y_true: FloatArray, y_pred: FloatArray) -> float:
    """PHM08 asymmetric score: late predictions (d > 0) cost more than early ones."""
    d = y_pred - y_true
    per_engine = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(per_engine))


def evaluate(final_rows: pd.DataFrame, final_rul: pd.DataFrame) -> tuple[float, float, float]:
    """RMSE, MAE and NASA score on the final cycle of each test engine vs RUL_FD00X.txt."""
    merged = final_rows[["unitId", "predictedRul"]].merge(
        final_rul[["unitId", "finalRul"]], on="unitId", validate="one_to_one"
    )
    y_true = merged["finalRul"].to_numpy(dtype=np.float64)
    y_pred = merged["predictedRul"].to_numpy(dtype=np.float64)
    rmse = math.sqrt(float(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return round(rmse, 2), round(mae, 2), round(nasa_score(y_true, y_pred), 1)


def sanity_check_rmse(ds: Dataset, rmse: float) -> None:
    low, high = ds.rmse_band
    if rmse < low:
        print(
            f"WARNING: {ds.name} RMSE {rmse} is suspiciously low (< {low}). "
            "Check for leakage, e.g. rolling features computed across units."
        )
    elif rmse > high:
        print(
            f"WARNING: {ds.name} RMSE {rmse} is suspiciously high (> {high}). "
            "Check parsing, regime assignment and RUL alignment."
        )


# --------------------------------------------------------------------------------------
# Representative engine selection
# --------------------------------------------------------------------------------------


def select_representatives(final_rows: pd.DataFrame) -> tuple[list[int], list[str]]:
    """Pick 5 longest-history engines per final health state.

    If a state has fewer than 5 engines, the gap is filled from the nearest
    neighbouring state (by severity order), taking its longest unused engines.
    Returns the chosen unit ids and human-readable notes about any back-fill.
    """
    ranked = final_rows.sort_values(["cycle", "unitId"], ascending=[False, True])
    by_state: dict[str, list[int]] = {
        state: [int(u) for u in ranked.loc[ranked["healthState"] == state, "unitId"]]
        for state in STATE_ORDER
    }
    chosen: list[int] = []
    notes: list[str] = []
    for state in STATE_ORDER:
        picks = by_state[state][:ENGINES_PER_STATE]
        chosen.extend(picks)
    for i, state in enumerate(STATE_ORDER):
        shortfall = ENGINES_PER_STATE - min(len(by_state[state]), ENGINES_PER_STATE)
        if shortfall == 0:
            continue
        neighbours = sorted(
            (s for s in STATE_ORDER if s != state),
            key=lambda s: (abs(STATE_ORDER.index(s) - i), STATE_ORDER.index(s)),
        )
        for neighbour in neighbours:
            spare = [u for u in by_state[neighbour] if u not in chosen][:shortfall]
            chosen.extend(spare)
            shortfall -= len(spare)
            if spare:
                notes.append(
                    f"{state} had {len(by_state[state])} engines; filled {len(spare)} "
                    f"from {neighbour}: units {spare}"
                )
            if shortfall == 0:
                break
    return chosen, notes


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------


def r3(value: float) -> float:
    rounded = round(float(value), 3)
    return 0.0 if rounded == 0 else rounded  # normalise -0.0


def r3_list(values: pd.Series[Any] | FloatArray) -> list[float]:
    return [r3(v) for v in np.asarray(values, dtype=np.float64)]


def write_sqlite(
    path: Path, train: pd.DataFrame, test: pd.DataFrame, metrics: dict[str, float]
) -> None:
    if path.exists():
        path.unlink()
    value_cols = [*SENSORS, *ENGINEERED, "trueRul", "predictedRul", "healthState"]
    sensor_ddl = ", ".join(f"{c} REAL" for c in [*SENSORS, *ENGINEERED])
    ddl = (
        "CREATE TABLE trajectories (split TEXT NOT NULL, unitId INTEGER NOT NULL, "
        "cycle INTEGER NOT NULL, regime INTEGER NOT NULL, opSetting1 REAL, opSetting2 REAL, "
        f"opSetting3 REAL, {sensor_ddl}, trueRul REAL NOT NULL, "
        "predictedRul REAL NULL, healthState TEXT NULL, "
        "PRIMARY KEY (split, unitId, cycle))"
    )
    train_rows = train.assign(split="train", predictedRul=None, healthState=None)
    test_rows = test.assign(split="test")
    cols = ["split", "unitId", "cycle", "regime", *OP_SETTINGS, *value_cols]
    rows: list[tuple[Any, ...]] = []
    for frame in (train_rows, test_rows):
        sub = frame[cols].astype(object).where(frame[cols].notna(), None)
        rows.extend(tuple(r) for r in sub.itertuples(index=False, name=None))
    placeholders = ", ".join("?" for _ in cols)
    with sqlite3.connect(path) as conn:
        conn.execute(ddl)
        conn.execute("CREATE TABLE metrics (name TEXT PRIMARY KEY, value REAL)")
        conn.executemany(
            f"INSERT INTO trajectories ({', '.join(cols)}) VALUES ({placeholders})", rows
        )
        conn.executemany("INSERT INTO metrics (name, value) VALUES (?, ?)", sorted(metrics.items()))
    conn.close()


def build_payload(
    ds: Dataset,
    train: pd.DataFrame,
    test: pd.DataFrame,
    final_rows: pd.DataFrame,
    scores: tuple[float, float, float],
    chosen: list[int],
) -> dict[str, Any]:
    rmse, mae, score = scores
    multi = ds.regimes > 1
    total = len(final_rows)
    counts = final_rows["healthState"].value_counts()
    critical = int(counts.get(CRITICAL, 0))
    advisory = int(counts.get(ADVISORY, 0))
    nominal = int(counts.get(NOMINAL, 0))

    signatures = fault_signatures(test).to_dict(orient="index")
    snapshot_df = final_rows.sort_values(["predictedRul", "unitId"], kind="mergesort")
    fleet_snapshot: list[dict[str, Any]] = []
    for row in snapshot_df.to_dict(orient="records"):
        entry: dict[str, Any] = {
            "unitId": int(row["unitId"]),
            "lastCycle": int(row["cycle"]),
            "predictedRul": r3(row["predictedRul"]),
            "trueRul": r3(row["trueRul"]),
            "healthState": str(row["healthState"]),
            "s4_T50_delta": r3(row["s4_T50_delta"]),
            "s11_Ps30_delta": r3(row["s11_Ps30_delta"]),
            "regime": int(row["regime"]),
        }
        sig = signatures[int(row["unitId"])]
        entry["s7_P30_change"] = r3(sig["s7_P30_change"])
        entry["s15_BPR_change"] = r3(sig["s15_BPR_change"])
        entry["fanSignature"] = bool(sig["fanSignature"])
        fleet_snapshot.append(entry)

    baselines = engine_baselines(test, TRAJECTORY_BASELINES).to_dict(orient="index")
    state_of = dict(zip(final_rows["unitId"], final_rows["healthState"], strict=True))
    trajectories: list[dict[str, Any]] = []
    for unit in chosen:
        g = test[test["unitId"] == unit].sort_values("cycle")
        traj: dict[str, Any] = {
            "unitId": int(unit),
            "healthState": str(state_of[unit]),
            "cycles": [int(c) for c in g["cycle"]],
            "predictedRul": r3_list(g["predictedRul"]),
            "trueRul": r3_list(g["trueRul"]),
        }
        for sensor in TRAJECTORY_SERIES:
            traj[sensor] = r3_list(g[sensor])
        traj["baseline"] = {s: r3(baselines[unit][s]) for s in TRAJECTORY_BASELINES}
        if multi:
            traj["regime"] = [int(v) for v in g["regime"]]
        trajectories.append(traj)

    reference = {
        "T2": SEA_LEVEL_T2,
        "T24": r3(float(train["s2_T24"].mean())),
        "T30": r3(float(train["s3_T30"].mean())),
        "T50": r3(float(train["s4_T50"].mean())),
        "P30": r3(float(train["s7_P30"].mean())),
        "Ps30": r3(float(train["s11_Ps30"].mean())),
        "Nf": r3(float(train["s8_Nf"].mean())),
        "Nc": r3(float(train["s9_Nc"].mean())),
        "BPR": r3(float(train["s15_BPR"].mean())),
        "phi": r3(float(train["s12_phi"].mean())),
    }

    return {
        "meta": {
            "dataset": f"C-MAPSS {ds.name}",
            "datasetId": ds.name,
            "generatedAt": datetime.now(UTC).isoformat(timespec="seconds"),
            "rulCap": RUL_CAP,
            "thresholds": {"critical": CRITICAL_THRESHOLD, "advisory": ADVISORY_THRESHOLD},
            "sensorUnits": dict(SENSOR_UNITS),
            "faultModes": list(ds.fault_modes),
            "trainEngines": ds.train_engines,
            "regimeCorrection": "per-regime offset to sea-level static (regime 1)"
            if multi
            else "none",
            "operatingRegimes": regime_table(train),
            "referenceMeans": {s: r3(float(train[s].mean())) for s in TRAJECTORY_SERIES},
            "twinReference": reference,
            "fanSignatureRule": {
                "p30RisePsia": FAN_SIG_P30_RISE,
                "bprDrop": FAN_SIG_BPR_DROP,
                "windowCycles": SIGNATURE_WINDOW,
            },
        },
        "summaryKpis": {
            "totalTestEngines": total,
            "criticalCount": critical,
            "advisoryCount": advisory,
            "nominalCount": nominal,
            "fleetReadinessPct": r3(nominal / total * 100),
            "modelRmse": rmse,
            "modelMae": mae,
            "avgFleetRul": r3(float(final_rows["predictedRul"].mean())),
            "nasaScore": score,
            "fanSignatureCount": sum(1 for e in fleet_snapshot if e["fanSignature"]),
        },
        "fleetSnapshot": fleet_snapshot,
        "engineTrajectories": trajectories,
    }


def write_json(path: Path, payload: dict[str, Any]) -> int:
    text = json.dumps(payload, indent=None, ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    size = len(text.encode("utf-8"))
    assert size < MAX_JSON_BYTES, f"JSON is {size} bytes, limit is {MAX_JSON_BYTES}"
    return size


def update_summary(entry: dict[str, Any]) -> None:
    """Merge one subset's headline numbers into aeropulse_summary.json."""
    current: dict[str, Any] = {}
    if SUMMARY_PATH.is_file():
        try:
            current = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
    datasets: dict[str, Any] = dict(current.get("datasets", {}))
    datasets[str(entry["dataset"])] = entry
    ordered = {k: datasets[k] for k in sorted(datasets)}
    SUMMARY_PATH.write_text(
        json.dumps({"datasets": ordered}, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def run_dataset(ds: Dataset) -> None:
    check_data_files(ds)
    for warning in verify_checksums(ds):
        print(f"WARNING: {warning}")

    train_raw = read_cmapss(ds.path("train"))
    test_raw = read_cmapss(ds.path("test"))
    final_rul = read_final_rul(ds.path("RUL"))
    validate_counts(ds, train_raw, test_raw)
    assert final_rul["unitId"].tolist() == sorted(test_raw["unitId"].unique().tolist()), (
        f"RUL_{ds.name}.txt rows do not line up with test units"
    )

    regimes = fit_regimes(train_raw, ds.regimes)
    train_r = add_regimes(train_raw.drop(columns=DROPPED), regimes)
    test_r = add_regimes(test_raw.drop(columns=DROPPED), regimes)
    train_c, test_c = regime_correct(train_r, test_r, ds.regimes)

    train = add_features(add_train_targets(train_c))
    test = add_features(add_test_targets(test_c, final_rul))

    model = train_model(train)
    test["predictedRul"] = predict_rul(model, test)
    test["healthState"] = [health_state(v) for v in test["predictedRul"]]

    final_rows = last_cycles(test)
    scores = evaluate(final_rows, final_rul)
    rmse, mae, score = scores
    sanity_check_rmse(ds, rmse)

    chosen, notes = select_representatives(final_rows)
    payload = build_payload(ds, train, test, final_rows, scores, chosen)
    kpis = payload["summaryKpis"]

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "nasaScore": score,
        "trainRows": float(len(train)),
        "testRows": float(len(test)),
        "criticalCount": float(kpis["criticalCount"]),
        "advisoryCount": float(kpis["advisoryCount"]),
        "nominalCount": float(kpis["nominalCount"]),
        "fleetReadinessPct": float(kpis["fleetReadinessPct"]),
        "avgFleetRul": float(kpis["avgFleetRul"]),
    }
    write_sqlite(ds.db_path, train, test, metrics)
    size = write_json(ds.json_path, payload)
    update_summary(
        {
            "dataset": ds.name,
            "generatedAt": payload["meta"]["generatedAt"],
            "regimes": ds.regimes,
            "faultModes": list(ds.fault_modes),
            "trainEngines": ds.train_engines,
            "testEngines": ds.test_engines,
            "trainRows": len(train),
            "testRows": len(test),
            "rmse": rmse,
            "mae": mae,
            "nasaScore": score,
            "criticalCount": kpis["criticalCount"],
            "advisoryCount": kpis["advisoryCount"],
            "nominalCount": kpis["nominalCount"],
            "fleetReadinessPct": kpis["fleetReadinessPct"],
            "fanSignatureCount": kpis["fanSignatureCount"],
        }
    )

    print(f"AeroPulse pipeline complete: {ds.name}")
    print(f"  Train rows: {len(train):,}   Test rows: {len(test):,}   Regimes: {ds.regimes}")
    print(
        f"  Test-set RMSE: {rmse:.2f}   MAE: {mae:.2f}   NASA score: {score:.1f}   "
        f"(final cycle, {len(final_rows)} engines)"
    )
    print(
        f"  Health states: {CRITICAL}={kpis['criticalCount']}  "
        f"{ADVISORY}={kpis['advisoryCount']}  {NOMINAL}={kpis['nominalCount']}"
    )
    print(f"  Representative engines: {chosen}")
    print(f"  Fan-side signature: {kpis['fanSignatureCount']} of {len(final_rows)} test engines")
    for note in notes:
        print(f"  Note: {note}")
    print(f"  Wrote {ds.db_path}")
    print(f"  Wrote {ds.json_path} ({size / 1024:.1f} KiB)")


def parse_args(argv: list[str] | None = None) -> list[Dataset]:
    parser = argparse.ArgumentParser(description="AeroPulse C-MAPSS prognostics pipeline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        default="FD001",
        help="subset to process (default: FD001)",
    )
    group.add_argument("--all", action="store_true", help="process FD001 to FD004 in turn")
    args = parser.parse_args(argv)
    if args.all:
        return [DATASETS[name] for name in sorted(DATASETS)]
    return [DATASETS[str(args.dataset)]]


def main(argv: list[str] | None = None) -> None:
    datasets = parse_args(argv)
    for ds in datasets:
        check_data_files(ds)  # fail fast before any training starts
    for ds in datasets:
        run_dataset(ds)
    if SUMMARY_PATH.is_file():
        print(f"Updated {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
