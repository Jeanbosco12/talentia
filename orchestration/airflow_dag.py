"""DAG Airflow (optionnel) : collecte quotidienne, ETL, chargement, ré-entraînement hebdomadaire.

À copier dans le dossier `dags/` d'un Airflow ayant accès à l'image ou à l'environnement talentia.
Sans Airflow, un cron équivalent suffit :
    15 2 * * *  talentia collect --days 1 && talentia etl --source france_travail && talentia load-db
    30 3 * * 1  talentia train && talentia report
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {"owner": "talentia", "retries": 2, "retry_delay": timedelta(minutes=10)}

with DAG(
    dag_id="talentia_daily_ingestion",
    start_date=datetime(2026, 1, 1),
    schedule="15 2 * * *",
    catchup=False,
    default_args=default_args,
    tags=["talentia", "data"],
) as daily:
    collect = BashOperator(task_id="collect_france_travail", bash_command="talentia collect --days 1")
    etl = BashOperator(task_id="etl", bash_command="talentia etl --source france_travail")
    load = BashOperator(task_id="load_db", bash_command="talentia load-db")
    collect >> etl >> load

with DAG(
    dag_id="talentia_weekly_training",
    start_date=datetime(2026, 1, 5),
    schedule="30 3 * * 1",
    catchup=False,
    default_args=default_args,
    tags=["talentia", "ml"],
) as weekly:
    train = BashOperator(task_id="train_and_evaluate", bash_command="talentia train")
    report = BashOperator(task_id="report", bash_command="talentia report")
    train >> report
