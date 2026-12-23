# Plateforme BI et prédiction des dépassements de SLA

Projet décisionnel de bout en bout sur la gestion des incidents informatiques : alimentation d'un data warehouse SQL Server avec Talend, tableau de bord Power BI et modèle de machine learning qui estime le risque de dépassement du SLA de chaque incident. Les prédictions sont automatisées avec Airflow et Docker.

> Les données utilisées dans ce projet sont **fictives**.

## Objectifs

- Centraliser les incidents dans un data warehouse
- Suivre les incidents et le respect des SLA dans un tableau de bord
- Repérer les incidents qui risquent de dépasser leur SLA

## Architecture

```mermaid
flowchart LR
    A[Données sources] -->|Talend| B[(Staging<br/>sa_BTL)]
    B -->|Talend| C[(Data warehouse<br/>DW_BTL)]
    C --> D[Power BI]
    C --> E[Modèle ML<br/>scikit-learn]
    E -->|Prédictions| C
    F[Airflow + Docker] -.->|Exécution quotidienne| E
```

## Technologies

| Domaine | Outil |
|---|---|
| Base de données | SQL Server |
| ETL | Talend |
| Visualisation | Power BI |
| Machine learning | Python, pandas, scikit-learn |
| Orchestration | Apache Airflow 2.11 |
| Conteneurs | Docker Compose |

## Modèle de données

| Table | Contenu |
|---|---|
| `fact_incidents` | Incidents : dates, statut, durée de résolution, dépassement du SLA |
| `dim_application` | Applications, domaine de service, criticité, canal |
| `dim_agency` | Agences, ville, région, zone |
| `dim_priority_sla` | Priorités, sévérité et délais SLA |
| `dim_cause` | Causes des incidents |
| `dim_technician` | Techniciens et niveau de support |
| `dim_team` | Équipes et départements, reliées aux techniciens |
| `ml_sla_predictions` | Prédictions du modèle |

## Tableau de bord

Le fichier `.pbix` s'ouvre avec Power BI Desktop.

## Machine learning

- **Cible :** `SLABreachedFlag` (0 = SLA respecté, 1 = hors SLA)
- **Modèle :** Gradient Boosting (150 arbres, profondeur 3, taux d'apprentissage 0,05)
- **Préparation :** imputation des valeurs manquantes et encodage one-hot, dans un pipeline scikit-learn
- **Évaluation :** 20 % des données réservées au test, avec stratification
- **Fuite de données :** les variables connues seulement après la résolution, comme la durée de résolution ou le retard, sont exclues

Chaque incident reçoit une probabilité de dépassement et un niveau de risque :

| Probabilité | Niveau |
|---|---|
| Jusqu'à 30 % | Risque faible |
| De 30 % à 70 % | Risque moyen |
| Plus de 70 % | Risque élevé |

## Installation

### Prérequis

- SQL Server, accessible en TCP sur le port 1433, avec l'authentification SQL activée
- Talend Studio
- Docker Desktop
- Power BI Desktop

### 1. Data warehouse

1. Exécuter les scripts SQL de création des bases et des tables.
2. Créer un compte SQL Server pour Airflow, avec un accès en lecture à `DW_BTL` et en écriture à `ml_sla_predictions`.
3. Ouvrir le projet Talend, renseigner les mots de passe des connexions, puis lancer les jobs.

### 2. Airflow

Dans le dossier `airflow`, copier `.env.example` vers `.env` et y mettre ses propres identifiants SQL Server. Puis :

```bash
docker compose up -d
```

### 3. Modèle

Entraîner le modèle une première fois :

```bash
docker compose exec airflow-worker python /opt/airflow/scripts/train_sla_model.py
```

Ouvrir ensuite Airflow sur http://localhost:8081 (identifiants locaux par défaut : `airflow` / `airflow`) et activer le DAG `btl_ml_sla_prediction`. Il met à jour les prédictions chaque jour.

## Auteure

**Yosra Abdelwahed** · [GitHub](https://github.com/Yosra-Abdelwahed)
