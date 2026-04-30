# Waste Detection MLOps

Projet MLOps pour la détection de déchets à partir d'images de drones.

## Étape 1

Initialisation de la structure du projet et création du fichier docker-compose.yml de base.

## Structure du projet

```txt
api/
app/
dags/
models/
logs/
monitoring/
scripts/
.github/workflows/
docker-compose.yml
requirements.txt
README.md

```

## Étape 2 — MLflow

MLflow est utilisé pour enregistrer et versionner les modèles de détection de déchets.

### Démarrer MLflow

```bash
docker compose up -d mlflow
```

Interface MLflow :

```txt
http://127.0.0.1:5000
```

### Enregistrer les modèles

```bash
docker cp scripts/register_models.py waste_mlflow:/tmp/register_models.py
MSYS_NO_PATHCONV=1 docker exec waste_mlflow python /tmp/register_models.py
```

Le script enregistre 8 modèles de démonstration :

- waste-detector-yolov8
- waste-detector-yolov9
- waste-detector-yolov10
- waste-detector-yolo11
- waste-detector-rtdetr
- waste-detector-faster_rcnn
- waste-detector-ssd_mobilenet
- waste-detector-ensemble_yolo_rtdetr

Les modèles sont enregistrés avec l’alias `production`.

Pour cette étape, les modèles sont des modèles de démonstration MLflow PyFunc. Ils seront remplacés ensuite par les vrais modèles fournis dans le dossier `models/`.