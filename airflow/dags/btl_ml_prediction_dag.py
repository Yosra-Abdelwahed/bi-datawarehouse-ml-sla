from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


default_args = {
    "owner": "btl",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


with DAG(
    dag_id="btl_ml_sla_prediction",
    default_args=default_args,
    description="Pipeline ML de prédiction du risque de dépassement SLA",
    start_date=datetime(2026, 9, 1),
    schedule_interval="@daily",
    catchup=False,
    tags=["btl", "machine-learning", "sla"],
) as dag:

    run_sla_prediction = BashOperator(
        task_id="run_sla_prediction",
        bash_command="python /opt/airflow/scripts/run_sla_prediction.py",
    )

    run_sla_prediction