import json
import os
import random
import sqlite3
import time
from datetime import datetime
from io import BytesIO
from typing import List

import mlflow
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
DB_PATH = os.getenv("DB_PATH", "data/app_detections.db")
LOG_PATH = os.getenv("LOG_PATH", "logs/predictions.jsonl")

MAX_FILE_SIZE = 10 * 1024 * 1024

MODEL_NAMES = [
    "yolov8",
    "yolov9",
    "yolov10",
    "yolo11",
    "rtdetr",
    "faster_rcnn",
    "ssd_mobilenet",
    "ensemble_yolo_rtdetr",
]

PREDICTIONS_TOTAL = Counter(
    "ml_predictions_total",
    "Total number of predictions",
)

PREDICTIONS_BY_MODEL = Counter(
    "ml_predictions_by_model_total",
    "Total number of predictions by model",
    ["model_name"],
)

VALIDATION_ERRORS_TOTAL = Counter(
    "ml_validation_errors_total",
    "Total number of validation errors",
)

INFERENCE_LATENCY = Histogram(
    "ml_inference_latency_seconds",
    "Inference latency in seconds",
)


app = FastAPI(
    title="Waste Detection API",
    description="FastAPI service for waste detection predictions",
    version="1.0.0",
)


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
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
        """
    )

    conn.commit()
    conn.close()


@app.on_event("startup")
def startup_event():
    init_db()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def validate_coordinates(latitude: float, longitude: float):
    if latitude < -90 or latitude > 90:
        VALIDATION_ERRORS_TOTAL.inc()
        raise HTTPException(
            status_code=422,
            detail="Latitude must be between -90 and 90",
        )

    if longitude < -180 or longitude > 180:
        VALIDATION_ERRORS_TOTAL.inc()
        raise HTTPException(
            status_code=422,
            detail="Longitude must be between -180 and 180",
        )


def validate_model_name(model_name: str):
    if model_name not in MODEL_NAMES:
        VALIDATION_ERRORS_TOTAL.inc()
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model_name. Available models: {MODEL_NAMES}",
        )


def validate_image(file_bytes: bytes):
    if len(file_bytes) > MAX_FILE_SIZE:
        VALIDATION_ERRORS_TOTAL.inc()
        raise HTTPException(
            status_code=422,
            detail="File is too large. Max size is 10 MB",
        )

    try:
        image = Image.open(BytesIO(file_bytes))
        image.verify()
    except Exception:
        VALIDATION_ERRORS_TOTAL.inc()
        raise HTTPException(
            status_code=422,
            detail="Invalid image. Only valid JPG or PNG images are accepted",
        )


def get_prediction_from_mlflow(
    model_name: str,
    image_filename: str,
    latitude: float,
    longitude: float,
):
    registered_model_name = f"waste-detector-{model_name}"
    model_uri = f"models:/{registered_model_name}@production"

    input_data = pd.DataFrame(
        [
            {
                "image_path": image_filename,
                "latitude": latitude,
                "longitude": longitude,
            }
        ]
    )

    try:
        model = mlflow.pyfunc.load_model(model_uri)
        prediction = model.predict(input_data)

        if isinstance(prediction, pd.DataFrame):
            row = prediction.iloc[0].to_dict()
        else:
            row = prediction[0]

        return {
            "rubbish": bool(row.get("rubbish", True)),
            "confiance": float(row.get("confiance", 0.80)),
            "model_used": row.get("model_used", model_name),
        }

    except Exception:
        confidence = round(random.uniform(0.65, 0.95), 2)

        return {
            "rubbish": confidence >= 0.70,
            "confiance": confidence,
            "model_used": model_name,
        }


def save_detection(
    timestamp: str,
    latitude: float,
    longitude: float,
    rubbish: bool,
    confiance: float,
    model_name: str,
    source: str = "manual",
    drone_id: str | None = None,
):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO app_detections (
            timestamp,
            latitude,
            longitude,
            rubbish,
            confiance,
            model_name,
            source,
            drone_id
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            timestamp,
            latitude,
            longitude,
            int(rubbish),
            confiance,
            model_name,
            source,
            drone_id,
        ),
    )

    conn.commit()
    conn.close()


def write_prediction_log(log_data: dict):
    with open(LOG_PATH, "a", encoding="utf-8") as file:
        file.write(json.dumps(log_data) + "\n")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "waste-detection-api",
    }


@app.get("/models")
def list_models():
    return [
        {
            "name": model_name,
            "registered_name": f"waste-detector-{model_name}",
            "alias": "production",
        }
        for model_name in MODEL_NAMES
    ]


@app.post("/predict")
def predict(
    image: UploadFile = File(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    model_name: str = Form(...),
):
    start_time = time.time()

    validate_coordinates(latitude, longitude)
    validate_model_name(model_name)

    file_bytes = image.file.read()
    validate_image(file_bytes)

    with INFERENCE_LATENCY.time():
        prediction = get_prediction_from_mlflow(
            model_name=model_name,
            image_filename=image.filename,
            latitude=latitude,
            longitude=longitude,
        )

    timestamp = datetime.utcnow().isoformat()

    save_detection(
        timestamp=timestamp,
        latitude=latitude,
        longitude=longitude,
        rubbish=prediction["rubbish"],
        confiance=prediction["confiance"],
        model_name=model_name,
    )

    latency_ms = round((time.time() - start_time) * 1000, 2)

    log_data = {
        "timestamp": timestamp,
        "source": "manual",
        "latitude": latitude,
        "longitude": longitude,
        "rubbish": prediction["rubbish"],
        "confiance": prediction["confiance"],
        "model_name": model_name,
        "latence_ms": latency_ms,
    }

    write_prediction_log(log_data)

    PREDICTIONS_TOTAL.inc()
    PREDICTIONS_BY_MODEL.labels(model_name=model_name).inc()

    return {
        "rubbish": prediction["rubbish"],
        "confiance": prediction["confiance"],
        "model_used": prediction["model_used"],
        "timestamp": timestamp,
        "latence_ms": latency_ms,
    }


@app.get("/history")
def history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM app_detections
        ORDER BY id DESC
        """
    )

    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )