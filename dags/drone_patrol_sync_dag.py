from datetime import datetime
import sqlite3

from airflow import DAG
from airflow.operators.python import PythonOperator


DRONE_DB_PATH = "/opt/airflow/data/drone_patrol.db"
APP_DB_PATH = "/opt/airflow/data/app_detections.db"


def sync_drone_data():
    drone_conn = sqlite3.connect(DRONE_DB_PATH)
    drone_cursor = drone_conn.cursor()

    app_conn = sqlite3.connect(APP_DB_PATH)
    app_cursor = app_conn.cursor()

    app_cursor.execute("""
        CREATE TABLE IF NOT EXISTS app_detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            rubbish INTEGER NOT NULL,
            confiance REAL NOT NULL,
            model_name TEXT NOT NULL,
            source TEXT NOT NULL,
            drone_id TEXT
        )
    """)

    drone_cursor.execute("""
        SELECT id, timestamp, drone_id, latitude, longitude, confiance
        FROM drone_detections
        WHERE processed = 0 AND confiance >= 0.65
    """)

    rows = drone_cursor.fetchall()

    for row in rows:
        detection_id, timestamp, drone_id, latitude, longitude, confiance = row

        app_cursor.execute("""
            INSERT INTO app_detections (
                timestamp, latitude, longitude, rubbish, confiance,
                model_name, source, drone_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            latitude,
            longitude,
            1,
            confiance,
            "drone_model",
            "drone_patrol",
            drone_id
        ))

        drone_cursor.execute("""
            UPDATE drone_detections
            SET processed = 1
            WHERE id = ?
        """, (detection_id,))

    drone_conn.commit()
    app_conn.commit()

    drone_conn.close()
    app_conn.close()


with DAG(
    dag_id="drone_patrol_sync",
    start_date=datetime(2026, 1, 1),
    schedule_interval="*/5 * * * *",
    catchup=False,
) as dag:

    sync_data = PythonOperator(
        task_id="sync_drone_data",
        python_callable=sync_drone_data,
    )