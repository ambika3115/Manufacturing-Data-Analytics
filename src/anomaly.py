"""Isolation Forest anomaly detection on machine readings."""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from src.config import ANOMALY_FEATURES, CONTAMINATION, RANDOM_STATE


def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    X = StandardScaler().fit_transform(df[ANOMALY_FEATURES])
    model = IsolationForest(n_estimators=300, contamination=CONTAMINATION,
                            random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X)
    df["anomaly_score"] = -model.score_samples(X)           # higher = more abnormal
    df["is_anomaly"] = (model.predict(X) == -1).astype(int)
    print(f"[anomaly] flagged {df['is_anomaly'].sum():,} of {len(df):,} readings "
          f"({df['is_anomaly'].mean():.2%})")
    # sanity check against recorded failures (NOT used for training)
    print(classification_report(df["machine_failure"], df["is_anomaly"],
                                target_names=["normal", "failure"], zero_division=0))
    return df
