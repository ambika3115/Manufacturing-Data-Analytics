"""End-to-end pipeline: generate -> clean -> EDA -> anomaly detection -> SQL."""
import pandas as pd
from src import generate_data
from src.config import RAW_SENSOR_CSV, RAW_PRODUCTION_CSV
from src.clean_transform import clean_sensor, engineer_features, clean_production, run_eda
from src.anomaly import detect_anomalies
from src.database import load_to_sql


def main():
    if not RAW_SENSOR_CSV.exists():
        generate_data.main()          # synthetic data (clearly identified)
    raw_sensor = pd.read_csv(RAW_SENSOR_CSV)
    raw_prod = pd.read_csv(RAW_PRODUCTION_CSV)

    sensor = engineer_features(clean_sensor(raw_sensor))
    prod = clean_production(raw_prod)
    run_eda(sensor, prod)
    sensor = detect_anomalies(sensor)
    load_to_sql(sensor, prod)
    print("\nDone. Launch dashboard with:  streamlit run dashboard.py")


if __name__ == "__main__":
    main()
