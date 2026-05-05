# Waste Detection MLOps

Projet MLOps pour la détection de déchets à partir d'images de drones.

---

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

---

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

Le script enregistre plusieurs modèles de démonstration avec l’alias `production`.

---

## Étape 3 — API FastAPI

Création d’une API REST pour servir les modèles de détection.

### Lancer l’API

```bash
docker compose up -d api
```

Documentation Swagger :

```txt
http://127.0.0.1:8001/docs
```

### Endpoints

- `/health` → Vérification du service  
- `/models` → Liste des modèles  
- `/predict` → Prédiction à partir d’une image  
- `/history` → Historique des détections  
- `/metrics` → Monitoring  

---

## Étape 4 — Tests

Mise en place des tests avec pytest.

### Lancer les tests

```bash
docker exec waste_api python -m pytest
```

Les tests permettent de vérifier le bon fonctionnement de l’API.

---

## Étape 5 — Airflow

Mise en place d’un système d’orchestration avec Airflow.

### Lancer Airflow

```bash
docker compose up -d airflow
```

Interface :

```txt
http://127.0.0.1:8080
```

Login :

```txt
admin / admin
```

### DAGs disponibles

- drone_mission_simulator  
- drone_patrol_sync  
- test_dag  

Ces DAGs simulent des pipelines automatisés de collecte et traitement de données.

---

## Étape 6 — Streamlit

Création d’une interface utilisateur pour interagir avec le système.

### Lancer Streamlit

```bash
docker compose up -d streamlit
```

Interface :

```txt
http://127.0.0.1:8501
```

### Fonctionnalités

- Upload d’image  
- Sélection du modèle  
- Prédiction en temps réel  
- Stockage des résultats  
- Visualisation sur carte  
- Historique des détections  
"# waste-detection-mlops" 
