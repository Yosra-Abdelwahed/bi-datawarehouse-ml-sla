import os
import pandas as pd
import joblib

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report


# =========================
# 1. Paramètres
# =========================

SERVER = os.getenv("SQLSERVER_HOST", "host.docker.internal")
PORT = int(os.getenv("SQLSERVER_PORT", "1433"))
DATABASE = os.getenv("SQLSERVER_DATABASE", "DW_BTL")
USERNAME = os.getenv("SQLSERVER_USER", "airflow_user")
PASSWORD = os.environ["SQLSERVER_PASSWORD"]

BASE_DIR = "/opt/airflow"
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "gradient_boosting_sla_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


# =========================
# 2. Connexion SQL Server
# =========================

connection_url = URL.create(
    "mssql+pymssql",
    username=USERNAME,
    password=PASSWORD,
    host=SERVER,
    port=PORT,
    database=DATABASE
)

engine = create_engine(connection_url)


# =========================
# 3. Requête SQL
# =========================

query = """
SELECT
    f.IncidentKey,
    f.IncidentID_Business,
    f.OpenedAt,
    f.ClosedAt,
    f.Status,

    a.ApplicationName,
    a.ServiceDomain,
    a.CriticalityLevel,
    a.Channel,

    ag.AgencyName,
    ag.City,
    ag.Region,
    ag.Zone,

    p.PriorityName,
    p.PriorityLabel,
    p.SeverityLevel,
    p.SLATargetH AS Priority_SLATargetH,

    c.CauseName,
    c.RootCategory,

    t.TeamName,
    t.Department,

    tech.TechnicianName,
    tech.SupportLevel,

    f.IncidentType,

    CASE
        WHEN f.ChangeRequestID IS NULL OR LTRIM(RTRIM(f.ChangeRequestID)) = '' 
            THEN 'Sans changement'
        WHEN f.CauseKey = 'CAUSE001' 
            THEN 'Changement de configuration'
        WHEN f.CauseKey = 'CAUSE002' 
            THEN 'Patch / mise à jour'
        WHEN f.CauseKey = 'CAUSE003' 
            THEN 'Changement capacité / performance'
        WHEN f.CauseKey = 'CAUSE004' 
            THEN 'Changement réseau'
        WHEN f.CauseKey = 'CAUSE005' 
            THEN 'Changement fournisseur / dépendance externe'
        WHEN f.CauseKey = 'CAUSE006' 
            THEN 'Non lié à un changement technique'
        WHEN f.CauseKey = 'CAUSE007' 
            THEN 'Changement base de données'
        WHEN f.CauseKey = 'CAUSE008' 
            THEN 'Renouvellement certificat / sécurité'
        WHEN f.CauseKey = 'CAUSE009' 
            THEN 'Intervention infrastructure'
        WHEN f.CauseKey = 'CAUSE010' 
            THEN 'Changement non identifié'
        ELSE 'Changement non catégorisé'
    END AS TypeChangement,

    f.SLATargetH,
    f.ResolutionHours,
    f.SLABreachedFlag,
    f.DelayHours,
    f.UsersImpacted,
    f.EscalationLevel,
    f.Reopened,
    f.ReminderCount,
    f.ChangeRequestID

FROM dbo.fact_incidents f

LEFT JOIN dbo.dim_application a
    ON f.ApplicationKey = a.ApplicationKey

LEFT JOIN dbo.dim_agency ag
    ON f.AgencyKey = ag.AgencyKey

LEFT JOIN dbo.dim_priority_sla p
    ON f.PrioritySLAKey = p.PrioritySLAKey

LEFT JOIN dbo.dim_cause c
    ON f.CauseKey = c.CauseKey

LEFT JOIN dbo.dim_technician tech
    ON f.TechnicianKey = tech.TechnicianKey

LEFT JOIN dbo.dim_team t
    ON tech.TeamKey = t.TeamKey;
"""


# =========================
# 4. Préparation des données
# =========================

def prepare_training_data(df):
    df_ml = df.copy()

    df_ml["SLABreachedFlag"] = df_ml["SLABreachedFlag"].astype(int)

    columns_to_drop = [
        "IncidentKey",
        "IncidentID_Business",
        "OpenedAt",
        "ClosedAt",
        "Status",
        "ResolutionHours",
        "DelayHours",
        "CauseName",
        "RootCategory",
        "EscalationLevel",
        "Reopened",
        "ReminderCount",
        "ChangeRequestID",
        "TypeChangement",
        "TechnicianName"
    ]

    df_ml = df_ml.drop(columns=columns_to_drop, errors="ignore")

    X = df_ml.drop(columns=["SLABreachedFlag"])
    y = df_ml["SLABreachedFlag"]

    return X, y


# =========================
# 5. Entraînement du modèle
# =========================

def main():
    print("Connexion à SQL Server...")

    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)

    print("Données extraites :", df.shape)

    X, y = prepare_training_data(df)

    print("X :", X.shape)
    print("y :", y.shape)

    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_features = X.select_dtypes(include=["int64", "float64", "bool"]).columns.tolist()

    print("Variables catégorielles :", categorical_features)
    print("Variables numériques :", numeric_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Inconnu")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    gb_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ])

    print("Entraînement du modèle Gradient Boosting...")
    gb_model.fit(X_train, y_train)

    y_pred = gb_model.predict(X_test)
    y_proba = gb_model.predict_proba(X_test)[:, 1]

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision :", precision_score(y_test, y_pred))
    print("Recall :", recall_score(y_test, y_pred))
    print("F1-score :", f1_score(y_test, y_pred))
    print("ROC-AUC :", roc_auc_score(y_test, y_proba))

    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))

    print("Sauvegarde du modèle...")
    joblib.dump(gb_model, MODEL_PATH)

    print("Modèle sauvegardé avec succès :")
    print(MODEL_PATH)


if __name__ == "__main__":
    main()