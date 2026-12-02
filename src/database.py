"""SQL storage layer (MySQL via SQLAlchemy; SQLite fallback)."""
import pandas as pd
from sqlalchemy import (create_engine, MetaData, Table, Column, Integer, String,
                        Float, DateTime, Date, ForeignKey, Index)
from src.config import DB_URL

metadata = MetaData()

dim_machine = Table("dim_machine", metadata,
    Column("machine_id", String(10), primary_key=True),
    Column("product_type", String(1)))

sensor_readings = Table("sensor_readings", metadata,
    Column("reading_id", Integer, primary_key=True, autoincrement=True),
    Column("timestamp", DateTime, nullable=False),
    Column("machine_id", String(10), ForeignKey("dim_machine.machine_id"), nullable=False),
    Column("air_temp_k", Float), Column("process_temp_k", Float),
    Column("rot_speed_rpm", Float), Column("torque_nm", Float),
    Column("tool_wear_min", Float), Column("temp_diff_k", Float),
    Column("power_w", Float), Column("wear_torque_index", Float),
    Column("machine_failure", Integer),
    Column("anomaly_score", Float), Column("is_anomaly", Integer),
    Index("ix_sensor_ts", "timestamp"), Index("ix_sensor_machine", "machine_id"))

production_summary = Table("production_summary", metadata,
    Column("prod_id", Integer, primary_key=True, autoincrement=True),
    Column("date", Date, nullable=False),
    Column("shift", String(1)),
    Column("machine_id", String(10), ForeignKey("dim_machine.machine_id"), nullable=False),
    Column("planned_minutes", Integer), Column("downtime_minutes", Float),
    Column("units_produced", Integer), Column("defective_units", Integer),
    Column("good_units", Integer), Column("defect_rate_pct", Float),
    Column("yield_pct", Float), Column("availability_pct", Float),
    Index("ix_prod_date", "date"), Index("ix_prod_machine", "machine_id"))


def get_engine():
    return create_engine(DB_URL, pool_pre_ping=True)


def load_to_sql(sensor: pd.DataFrame, prod: pd.DataFrame):
    engine = get_engine()
    metadata.drop_all(engine)
    metadata.create_all(engine)

    machines = (sensor.groupby("machine_id")["product_type"]
                .agg(lambda s: s.mode().iat[0]).reset_index())
    s_cols = [c.name for c in sensor_readings.columns if c.name != "reading_id"]
    p_cols = [c.name for c in production_summary.columns if c.name != "prod_id"]

    machines.to_sql("dim_machine", engine, if_exists="append", index=False)
    sensor[s_cols].to_sql("sensor_readings", engine, if_exists="append",
                          index=False, chunksize=2000, method="multi")
    prod[p_cols].to_sql("production_summary", engine, if_exists="append",
                        index=False, chunksize=1000, method="multi")
    print(f"[database] loaded {len(machines)} machines, {len(sensor):,} readings, "
          f"{len(prod):,} production rows -> {engine.url.render_as_string(hide_password=True)}")
