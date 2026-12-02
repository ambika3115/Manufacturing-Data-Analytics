-- Reference MySQL schema (the pipeline creates these automatically via SQLAlchemy)
CREATE DATABASE IF NOT EXISTS manufacturing_db;
USE manufacturing_db;

CREATE TABLE dim_machine (
  machine_id   VARCHAR(10) PRIMARY KEY,
  product_type CHAR(1)
);

CREATE TABLE sensor_readings (
  reading_id        INT AUTO_INCREMENT PRIMARY KEY,
  timestamp         DATETIME NOT NULL,
  machine_id        VARCHAR(10) NOT NULL,
  air_temp_k        FLOAT, process_temp_k FLOAT,
  rot_speed_rpm     FLOAT, torque_nm FLOAT, tool_wear_min FLOAT,
  temp_diff_k       FLOAT, power_w FLOAT, wear_torque_index FLOAT,
  machine_failure   INT,
  anomaly_score     FLOAT, is_anomaly INT,
  FOREIGN KEY (machine_id) REFERENCES dim_machine(machine_id),
  INDEX ix_sensor_ts (timestamp), INDEX ix_sensor_machine (machine_id)
);

CREATE TABLE production_summary (
  prod_id INT AUTO_INCREMENT PRIMARY KEY,
  date DATE NOT NULL, shift CHAR(1), machine_id VARCHAR(10) NOT NULL,
  planned_minutes INT, downtime_minutes FLOAT,
  units_produced INT, defective_units INT, good_units INT,
  defect_rate_pct FLOAT, yield_pct FLOAT, availability_pct FLOAT,
  FOREIGN KEY (machine_id) REFERENCES dim_machine(machine_id),
  INDEX ix_prod_date (date), INDEX ix_prod_machine (machine_id)
);

-- Handy analysis queries
-- Defect rate & yield per machine
SELECT machine_id, ROUND(100*SUM(defective_units)/SUM(units_produced),2) AS defect_rate_pct,
       ROUND(100*SUM(good_units)/SUM(units_produced),2) AS yield_pct,
       ROUND(SUM(downtime_minutes)/60,1) AS downtime_hrs
FROM production_summary GROUP BY machine_id ORDER BY defect_rate_pct DESC;

-- Anomalies per machine
SELECT machine_id, SUM(is_anomaly) AS anomalies, COUNT(*) AS readings
FROM sensor_readings GROUP BY machine_id ORDER BY anomalies DESC;
