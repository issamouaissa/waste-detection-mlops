from datetime import datetime
import sqlite3
import random

from airflow import DAG
from airflow.operators.python import PythonOperator


DB_PATH = "/opt/airflow/data/drone_patrol.db"


def generate_drone_data():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS drone_detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            drone_id TEXT,
            latitude REAL,
            longitude REAL,
            confiance REAL,
            processed INTEGER DEFAULT 0
        )
    """)

    cursor.execute("""
        INSERT INTO drone_detections (
            timestamp, drone_id, latitude, longitude, confiance, processed
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(),
        "drone_001",
        48.8566 + random.uniform(-0.02, 0.02),
        2.3522 + random.uniform(-0.02, 0.02),
        round(random.uniform(0.50, 0.95), 2),
        0
    ))

    conn.commit()
    conn.close()


with DAG(
    dag_id="drone_mission_simulator",
    start_date=datetime(2026, 1, 1),
    schedule_interval="*/5 * * * *",
    catchup=False,
) as dag:

    generate_data = PythonOperator(
        task_id="generate_drone_data",
        python_callable=generate_drone_data,
    )