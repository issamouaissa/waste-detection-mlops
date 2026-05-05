# Waste Detection MLOps Platform

Ce projet présente une plateforme MLOps dédiée à la détection de déchets à partir d’images capturées par drone.  
L’objectif est de mettre en place une chaîne complète allant de la gestion des modèles jusqu’à l’exposition d’une API, l’orchestration des traitements et la visualisation des résultats.

---

## Présentation générale

La solution repose sur plusieurs composants intégrés dans un environnement Docker :

- une API REST pour effectuer les prédictions ;
- MLflow pour le suivi et le versioning des modèles ;
- Airflow pour l’orchestration des workflows ;
- Streamlit pour l’interface utilisateur ;
- des tests automatisés pour vérifier le bon fonctionnement des services ;
- un espace de monitoring et d’historique des détections.

---

## Organisation du projet

```txt
api/                    # Code de l'API FastAPI
app/                    # Interface utilisateur Streamlit
dags/                   # Workflows Airflow
models/                 # Modèles de détection
logs/                   # Journaux d'exécution
monitoring/             # Fichiers liés au suivi et aux métriques
scripts/                # Scripts utilitaires
.github/workflows/      # Configuration CI/CD
docker-compose.yml      # Définition des services Docker
requirements.txt        # Dépendances Python
README.md               # Documentation du projet"# waste-detection-mlops" 
