import random
from datetime import datetime

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient


MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "waste-detection"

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


class DemoWasteDetector(mlflow.pyfunc.PythonModel):
    def __init__(self, model_name: str):
        self.model_name = model_name

    def predict(self, context, model_input):
        confidence = round(random.uniform(0.65, 0.95), 2)

        return pd.DataFrame(
            [
                {
                    "rubbish": confidence >= 0.70,
                    "confiance": confidence,
                    "model_used": self.model_name,
                    "timestamp": datetime.utcnow().isoformat(),
                }
            ]
        )


def register_model(model_name: str):
    registered_model_name = f"waste-detector-{model_name}"

    with mlflow.start_run(run_name=f"register-{model_name}"):
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("model_type", "demo_pyfunc")
        mlflow.log_metric("demo_confidence", 0.85)

        input_example = pd.DataFrame(
            [
                {
                    "image_path": "test_image.jpg",
                    "latitude": 48.8566,
                    "longitude": 2.3522,
                }
            ]
        )

        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=DemoWasteDetector(model_name),
            input_example=input_example,
            registered_model_name=registered_model_name,
        )

        print(f"Registered model: {registered_model_name}")


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    for model_name in MODEL_NAMES:
        register_model(model_name)

        registered_model_name = f"waste-detector-{model_name}"
        versions = client.search_model_versions(f"name='{registered_model_name}'")

        if versions:
            latest_version = max(int(v.version) for v in versions)

            client.set_registered_model_alias(
                name=registered_model_name,
                alias="production",
                version=latest_version,
            )

            client.set_model_version_tag(
                name=registered_model_name,
                version=latest_version,
                key="project",
                value="waste-detection-mlops",
            )

            print(
                f"Alias production added to {registered_model_name} version {latest_version}"
            )

    print("All 8 models have been registered successfully.")


if __name__ == "__main__":
    main()