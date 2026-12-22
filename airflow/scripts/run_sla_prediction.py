import os
import pandas as pd
import joblib
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# =========================
# 1. Paramètres
# =========================

SERVER = os.getenv("SQLSERVER_HOST", "host.docker.internal")
PORT = int(os.getenv("SQLSERVER_PORT", "1433"))
DATABASE = os.getenv("SQLSERVER_DATABASE", "DW_BTL")
USERNAME = os.getenv("SQLSERVER_USER", "airflow_user")
PASSWORD = os.environ["SQLSERVER_PASSWORD"]

BASE_DIR = "/opt/airflow"
MODEL_PATH = os.path.join(BASE_DIR, "models", "gradient_boosting_sla_model.pkl")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "sla_predictions_full.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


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
# 3. Requête d'extraction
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

def prepare_features(df):
    df_ml = df.copy()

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
        "TechnicianName",
        "SLABreachedFlag"
    ]

    X = df_ml.drop(columns=columns_to_drop, errors="ignore")

    return X


# =========================
# 5. Exécution principale
# =========================

def main():
    print("Connexion à SQL Server...")

    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)

    print("Données extraites :", df.shape)

    print("Chargement du modèle...")
    model = joblib.load(MODEL_PATH)

    print("Préparation des variables...")
    X = prepare_features(df)

    print("Génération des prédictions...")
    probabilities = model.predict_proba(X)[:, 1]
    predictions = model.predict(X)

    results = df[[
        "IncidentKey",
        "IncidentID_Business",
        "ApplicationName",
        "ServiceDomain",
        "CriticalityLevel",
        "AgencyName",
        "Region",
        "PriorityLabel",
        "SeverityLevel",
        "IncidentType",
        "SLATargetH",
        "UsersImpacted"
    ]].copy()

    results["SLA_Breach_Probability"] = probabilities
    results["Predicted_SLABreachedFlag"] = predictions
    results["Predicted_Label"] = results["Predicted_SLABreachedFlag"].map({
        0: "SLA respecté",
        1: "Hors SLA"
    })

    results["RiskLevel"] = pd.cut(
        results["SLA_Breach_Probability"],
        bins=[0, 0.30, 0.70, 1],
        labels=["Risque faible", "Risque moyen", "Risque élevé"],
        include_lowest=True
    )

    results["ModelName"] = "Gradient Boosting"

    # Sauvegarde CSV
    results.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("Prédictions générées avec succès.")
    print("Fichier créé :", OUTPUT_FILE)

    # =========================
    # Insertion SQL Server
    # =========================

    print("Insertion des prédictions dans SQL Server...")

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM dbo.ml_sla_predictions"))

    results.to_sql(
        name="ml_sla_predictions",
        con=engine,
        schema="dbo",
        if_exists="append",
        index=False
    )

    print("Prédictions insérées dans dbo.ml_sla_predictions")
    print(results.head())


if __name__ == "__main__":
    main()