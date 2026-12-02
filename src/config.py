"""Central configuration."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_SENSOR_CSV = DATA_DIR / "raw_sensor_data.csv"
RAW_PRODUCTION_CSV = DATA_DIR / "raw_production_data.csv"
PLOTS_DIR = BASE_DIR / "eda_plots"

# Falls back to SQLite so the project runs even without MySQL.
DB_URL = os.getenv("DB_URL", f"sqlite:///{BASE_DIR / 'manufacturing.db'}")

# Isolation Forest settings
ANOMALY_FEATURES = [
    "air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min",
]
CONTAMINATION = 0.02
RANDOM_STATE = 42
