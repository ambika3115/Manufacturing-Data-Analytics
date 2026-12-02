"""
Generate CLEARLY-IDENTIFIED SYNTHETIC manufacturing data, modelled on the
public AI4I 2020 Predictive Maintenance dataset (UCI). Deliberately "dirty"
(missing values, duplicates, sensor glitches, inconsistent labels) so the
cleaning step has real work to do.

Outputs:
  data/raw_sensor_data.csv      - hourly sensor readings per machine
  data/raw_production_data.csv  - per-shift production records per machine
"""
import numpy as np
import pandas as pd
from src.config import RAW_SENSOR_CSV, RAW_PRODUCTION_CSV, DATA_DIR, RANDOM_STATE

N_MACHINES = 10
DAYS = 90
START = "2024-01-01"


# Per-machine realistic operating profiles (clearly synthetic, modelled on AI4I 2020)
MACHINE_PROFILES = {
    "M01": {"ptype": "M", "temp_offset": 0.0, "rpm_offset": 0,   "torque_offset": 0.0, "wear_mult": 1.00, "anom_rate": 0.015, "base_defect": 0.018, "base_dt": 10.0},
    "M02": {"ptype": "L", "temp_offset": -0.8,"rpm_offset": 30,  "torque_offset": -2.5,"wear_mult": 0.85, "anom_rate": 0.008, "base_defect": 0.011, "base_dt": 7.0},
    "M03": {"ptype": "H", "temp_offset": 2.4, "rpm_offset": -45, "torque_offset": 5.5, "wear_mult": 1.28, "anom_rate": 0.045, "base_defect": 0.042, "base_dt": 24.0},
    "M04": {"ptype": "M", "temp_offset": 0.5, "rpm_offset": -10, "torque_offset": 1.5, "wear_mult": 1.05, "anom_rate": 0.018, "base_defect": 0.021, "base_dt": 13.0},
    "M05": {"ptype": "L", "temp_offset": -1.0,"rpm_offset": 40,  "torque_offset": -3.0,"wear_mult": 0.80, "anom_rate": 0.007, "base_defect": 0.010, "base_dt": 6.5},
    "M06": {"ptype": "H", "temp_offset": 1.8, "rpm_offset": 15,  "torque_offset": 2.5, "wear_mult": 1.12, "anom_rate": 0.028, "base_defect": 0.029, "base_dt": 17.0},
    "M07": {"ptype": "M", "temp_offset": -0.5,"rpm_offset": 20,  "torque_offset": -1.5,"wear_mult": 0.90, "anom_rate": 0.010, "base_defect": 0.013, "base_dt": 8.0},
    "M08": {"ptype": "M", "temp_offset": 0.8, "rpm_offset": -20, "torque_offset": 2.0, "wear_mult": 1.10, "anom_rate": 0.024, "base_defect": 0.026, "base_dt": 16.0},
    "M09": {"ptype": "L", "temp_offset": 1.5, "rpm_offset": -35, "torque_offset": 4.0, "wear_mult": 1.22, "anom_rate": 0.036, "base_defect": 0.035, "base_dt": 21.0},
    "M10": {"ptype": "L", "temp_offset": 0.2, "rpm_offset": 5,   "torque_offset": 0.5, "wear_mult": 0.98, "anom_rate": 0.016, "base_defect": 0.019, "base_dt": 11.5},
}


def generate_sensor_data(rng):
    machines = [f"M{str(i).zfill(2)}" for i in range(1, N_MACHINES + 1)]
    ts = pd.date_range(START, periods=DAYS * 24, freq="h")
    day_idx = np.arange(len(ts)) / 24.0
    frames = []
    for m in machines:
        prof = MACHINE_PROFILES[m]
        n = len(ts)
        # Diurnal ambient cycle + subtle seasonal drift
        diurnal = 1.4 * np.sin(2 * np.pi * (np.arange(n) % 24) / 24.0)
        air = rng.normal(300.0 + 0.015 * day_idx, 1.6, n) + diurnal
        proc = air + 10.0 + prof["temp_offset"] + rng.normal(0, 0.9, n)
        rpm = rng.normal(1540 + prof["rpm_offset"], 85, n)
        torque = rng.normal(40 + prof["torque_offset"], 7.0, n)
        # Tool wear grows then resets when the tool is replaced (every ~200 h)
        wear = (np.arange(n) % 200) * rng.uniform(0.92, 1.08, n) * 1.05 * prof["wear_mult"]

        # Realistic operational episodes:
        # M03 progressive thermal + wear drift from day 40 onward
        if m == "M03":
            drift = np.clip((day_idx - 35) / 55.0, 0, 1)
            proc += drift * 3.8
            torque += drift * 6.5
        # M08 mid-February bearing degradation episode (days 35..52) before maintenance
        if m == "M08":
            ep = (day_idx >= 35) & (day_idx <= 52)
            torque[ep] += 9.0
            rpm[ep] -= 110.0
            proc[ep] += 2.5

        df = pd.DataFrame({
            "timestamp": ts, "machine_id": m, "product_type": prof["ptype"],
            "air_temp_k": air, "process_temp_k": proc,
            "rot_speed_rpm": rpm, "torque_nm": torque, "tool_wear_min": wear,
        })

        # Inject machine-specific realistic anomalies
        anom_mask = np.zeros(n, dtype=int)
        n_anom = max(5, int(n * prof["anom_rate"]))
        # Weight anomalies toward higher tool wear & episodic windows
        weights = 1.0 + 2.0 * (wear > 175)
        if m == "M08":
            weights[(day_idx >= 35) & (day_idx <= 52)] *= 4.0
        if m == "M03":
            weights[day_idx >= 40] *= 2.5
        weights = weights / weights.sum()
        idx = rng.choice(n, n_anom, replace=False, p=weights)
        # Machine-biased anomaly modes (M06: overheating, M03/M09: wear/overload)
        if m == "M06":
            kind = rng.choice([0, 1, 2], size=len(idx), p=[0.65, 0.20, 0.15])
        elif m in ("M03", "M09"):
            kind = rng.choice([0, 1, 2], size=len(idx), p=[0.25, 0.40, 0.35])
        else:
            kind = rng.integers(0, 3, len(idx))
        for i, k in zip(idx, kind):
            if k == 0:    # overheating
                df.loc[i, ["air_temp_k", "process_temp_k"]] += [7.5, 16.0]
            elif k == 1:  # overload: low speed, high torque
                df.loc[i, "rot_speed_rpm"] = rng.uniform(1080, 1260)
                df.loc[i, "torque_nm"] = rng.uniform(66, 82)
            else:         # worn tool + speed spike
                df.loc[i, "tool_wear_min"] = rng.uniform(240, 290)
                df.loc[i, "rot_speed_rpm"] = rng.uniform(2320, 2820)
        anom_mask[idx] = 1
        df["_injected"] = anom_mask
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # Failure label: driven by injected anomalies + extreme wear/thermal/torque conditions
    high_risk = (
        (df["tool_wear_min"] > 215)
        | ((df["process_temp_k"] - df["air_temp_k"]) > 14.5)
        | (df["torque_nm"] > 62)
    )
    p = np.where(df["_injected"] == 1, 0.55, np.where(high_risk, 0.08, 0.0015))
    df["machine_failure"] = (rng.random(len(df)) < p).astype(int)
    df = df.drop(columns="_injected")

    # ---- make the data dirty ----
    n = len(df)
    for col in ["air_temp_k", "torque_nm", "rot_speed_rpm"]:
        df.loc[rng.choice(n, int(n * 0.01), replace=False), col] = np.nan
    df.loc[rng.choice(n, 30, replace=False), "process_temp_k"] = -999   # sensor error code
    df.loc[rng.choice(n, 20, replace=False), "torque_nm"] = -5          # impossible value
    df["product_type"] = df["product_type"].astype(object)
    low = rng.choice(n, 100, replace=False)
    df.loc[low, "product_type"] = df.loc[low, "product_type"].str.lower()   # inconsistent labels
    df = pd.concat([df, df.sample(150, random_state=1)], ignore_index=True)  # duplicates
    df["timestamp"] = df["timestamp"].astype(str)
    return df.sample(frac=1, random_state=3).reset_index(drop=True)


def generate_production_data(sensor_df, rng):
    s = sensor_df.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"])
    s["date"] = s["timestamp"].dt.date
    s["shift"] = pd.cut(s["timestamp"].dt.hour, [-1, 7, 15, 23], labels=["A", "B", "C"]).astype(str)
    g = s.drop_duplicates(["timestamp", "machine_id"]).groupby(["date", "shift", "machine_id"])
    rows = g.agg(
        failures=("machine_failure", "sum"),
        mean_wear=("tool_wear_min", "mean"),
    ).reset_index()
    n = len(rows)

    dt_series = pd.to_datetime(rows["date"])
    is_weekend = dt_series.dt.dayofweek >= 5
    day_num = (dt_series - dt_series.min()).dt.days

    # Shift A (00:00-07:59 night) has higher downtime/defects; Shift B (08:00-15:59 day) is optimal
    shift_dt_mult = rows["shift"].map({"A": 1.35, "B": 0.80, "C": 1.05}).values
    shift_def_add = rows["shift"].map({"A": 0.008, "B": -0.003, "C": 0.002}).values

    base_dt = rows["machine_id"].map(lambda m: MACHINE_PROFILES[m]["base_dt"]).values
    base_def = rows["machine_id"].map(lambda m: MACHINE_PROFILES[m]["base_defect"]).values

    # Weekend scheduled maintenance / lighter staffing reduces planned output slightly
    rows["planned_minutes"] = np.where(is_weekend, 420, 480)
    # Scheduled PM spike on M08 around day 53 after its mid-Feb degradation
    pm_spike = np.where((rows["machine_id"] == "M08") & (day_num == 53) & (rows["shift"] == "B"), 140.0, 0.0)

    raw_dt = (
        rng.exponential(base_dt * shift_dt_mult)
        + rows["failures"].values * rng.uniform(30, 65, n)
        + pm_spike
    )
    rows["downtime_minutes"] = np.clip(raw_dt, 0, rows["planned_minutes"]).round(1)
    run = rows["planned_minutes"] - rows["downtime_minutes"]

    # Throughput slightly higher on day shift and dips during mid-quarter M03 wear
    rate = rng.uniform(1.90, 2.15, n) * np.where(rows["shift"] == "B", 1.06, np.where(rows["shift"] == "A", 0.94, 1.00))
    rows["units_produced"] = (run * rate).round().astype(float)

    # Defect rate driven by machine health, shift, tool wear, and failures
    wear_penalty = np.clip((rows["mean_wear"].values - 140) / 1000.0, 0, 0.025)
    m03_drift = np.where((rows["machine_id"] == "M03") & (day_num >= 38), 0.015, 0.0)
    defect_rate = base_def + shift_def_add + wear_penalty + m03_drift + rows["failures"].values * 0.032 + rng.normal(0, 0.0035, n)
    rows["defective_units"] = (rows["units_produced"] * np.clip(defect_rate, 0.002, 0.35)).round()
    rows = rows.drop(columns=["failures", "mean_wear"])

    # dirt
    rows.loc[rng.choice(n, 15, replace=False), "units_produced"] = np.nan
    rows.loc[rng.choice(n, 5, replace=False), "defective_units"] = 99999  # defects > produced
    return rows


def main():
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    sensor = generate_sensor_data(rng)
    prod = generate_production_data(sensor, rng)
    sensor.to_csv(RAW_SENSOR_CSV, index=False)
    prod.to_csv(RAW_PRODUCTION_CSV, index=False)
    print(f"[SYNTHETIC DATA] sensor rows: {len(sensor):,} | production rows: {len(prod):,}")


if __name__ == "__main__":
    main()
