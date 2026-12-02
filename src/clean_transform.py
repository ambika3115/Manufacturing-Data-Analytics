"""Cleaning, feature engineering and EDA with Pandas."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import PLOTS_DIR

VALID_RANGES = {            # physically plausible ranges
    "air_temp_k": (280, 330),
    "process_temp_k": (285, 345),
    "rot_speed_rpm": (500, 4000),
    "torque_nm": (0, 100),
    "tool_wear_min": (0, 400),
}


def clean_sensor(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "machine_id"])
    df = df.drop_duplicates(subset=["timestamp", "machine_id"], keep="first")
    df["machine_id"] = df["machine_id"].str.strip().str.upper()
    df["product_type"] = df["product_type"].str.strip().str.upper()

    # invalid values -> NaN, then impute per machine (time-ordered interpolation)
    for col, (lo, hi) in VALID_RANGES.items():
        df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    cols = list(VALID_RANGES)
    for c in cols:
        df[c] = df.groupby("machine_id")[c].transform(lambda s: s.interpolate(limit_direction="both"))
    df[cols] = df[cols].fillna(df[cols].median())
    df["machine_failure"] = df["machine_failure"].fillna(0).astype(int)
    print(f"[clean_sensor] {n0:,} -> {len(df):,} rows")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
    df["power_w"] = df["torque_nm"] * df["rot_speed_rpm"] * 2 * np.pi / 60
    df["wear_torque_index"] = df["tool_wear_min"] * df["torque_nm"]
    df["hour"] = df["timestamp"].dt.hour
    df["shift"] = pd.cut(df["hour"], [-1, 7, 15, 23], labels=["A", "B", "C"]).astype(str)
    g = df.groupby("machine_id")
    df["torque_roll_mean_6h"] = g["torque_nm"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    df["rpm_roll_std_6h"] = g["rot_speed_rpm"].transform(lambda s: s.rolling(6, min_periods=2).std()).fillna(0)
    return df


def clean_production(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n0 = len(df)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["machine_id"] = df["machine_id"].str.strip().str.upper()
    df = df.drop_duplicates(["date", "shift", "machine_id"])
    # impute missing units with the machine's median
    df["units_produced"] = df["units_produced"].fillna(
        df.groupby("machine_id")["units_produced"].transform("median")).round().astype(int)
    # defects cannot exceed units produced
    bad = df["defective_units"] > df["units_produced"]
    df.loc[bad, "defective_units"] = (df.loc[bad, "units_produced"] * 0.03).round()
    df["defective_units"] = df["defective_units"].astype(int)
    df["downtime_minutes"] = df["downtime_minutes"].clip(0, df["planned_minutes"])
    # KPIs
    df["good_units"] = df["units_produced"] - df["defective_units"]
    df["defect_rate_pct"] = 100 * df["defective_units"] / df["units_produced"].replace(0, np.nan)
    df["yield_pct"] = 100 * df["good_units"] / df["units_produced"].replace(0, np.nan)
    df["availability_pct"] = 100 * (1 - df["downtime_minutes"] / df["planned_minutes"])
    print(f"[clean_production] {n0:,} -> {len(df):,} rows")
    return df


def run_eda(sensor: pd.DataFrame, prod: pd.DataFrame):
    """Print summary stats and save EDA plots."""
    PLOTS_DIR.mkdir(exist_ok=True)
    num = list(VALID_RANGES) + ["temp_diff_k", "power_w"]
    print("\n--- Sensor summary ---")
    print(sensor[num].describe().round(2))
    print("\n--- Failure rate by machine (%) ---")
    print((sensor.groupby("machine_id")["machine_failure"].mean() * 100).round(2))
    print("\n--- Production KPIs by machine ---")
    print(prod.groupby("machine_id")[["defect_rate_pct", "yield_pct", "downtime_minutes"]].mean().round(2))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    sensor["torque_nm"].hist(bins=50, ax=ax[0]); ax[0].set_title("Torque distribution")
    sensor.plot.scatter("rot_speed_rpm", "torque_nm", s=2, alpha=0.3, ax=ax[1]); ax[1].set_title("Speed vs Torque")
    sensor.groupby(sensor["tool_wear_min"].round())["machine_failure"].mean().rolling(10).mean().plot(ax=ax[2])
    ax[2].set_title("Failure rate vs tool wear")
    plt.tight_layout(); plt.savefig(PLOTS_DIR / "eda_overview.png", dpi=120); plt.close()

    corr = sensor[num + ["machine_failure"]].corr()
    plt.figure(figsize=(7, 6)); plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=90); plt.yticks(range(len(corr)), corr.columns)
    plt.title("Correlation matrix"); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation.png", dpi=120); plt.close()
    print(f"\nEDA plots saved to {PLOTS_DIR}")
