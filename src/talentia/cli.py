"""Interface en ligne de commande : `talentia --help`."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Annotated

import typer

app = typer.Typer(help="TALENTIA AI — pipeline de données et de modèles du marché de l'emploi.", no_args_is_help=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")


@app.command()
def synth(n_offers: int = 30_000, n_cvs: int = 2_000, seed: int = 42):
    """Génère des offres et CV synthétiques (format API France Travail) dans data/raw."""
    from talentia.config import get_settings
    from talentia.data.synthetic import write_synthetic

    paths = write_synthetic(get_settings().raw_dir, n_offers, n_cvs, seed)
    typer.echo(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))


@app.command()
def collect(days: Annotated[int, typer.Option(help="Nombre de jours à collecter")] = 1, keywords: str | None = None):
    """Collecte les offres France Travail des N derniers jours (FT_CLIENT_ID / FT_CLIENT_SECRET requis)."""
    from talentia.config import get_settings
    from talentia.data.france_travail import collect_to_jsonl

    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    out = get_settings().raw_dir / f"france_travail_{end:%Y%m%d_%H}.jsonl"
    n = collect_to_jsonl(end - timedelta(days=days), end, out, keywords)
    typer.echo(f"{n} offres écrites dans {out}")


@app.command()
def etl(source: Annotated[str, typer.Option(help="auto | synthetic | france_travail")] = "auto"):
    """Nettoie, dédoublonne, extrait les compétences et contrôle la qualité."""
    from talentia.data.etl import run_etl

    typer.echo(json.dumps(run_etl(source=source), indent=2, ensure_ascii=False, default=str))


@app.command("init-db")
def init_db():
    """Crée la base PostgreSQL si besoin, puis les tables et les vues SQL."""
    from talentia.data.database import DatabaseUnavailable, ensure_database

    try:
        typer.echo(ensure_database())
    except DatabaseUnavailable as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e


@app.command("load-db")
def load_db():
    """Charge les tables traitées dans PostgreSQL (DATABASE_URL)."""
    from talentia.data.database import load_to_db
    from talentia.data.etl import load_processed

    load_to_db(*load_processed())
    typer.echo("Base chargée.")


@app.command()
def train(steps: Annotated[str, typer.Option(help="Étapes séparées par des virgules, ou 'all'")] = "all"):
    """Entraîne et évalue les modèles (classifier, skills, salary, forecast, clustering, matching, assistant)."""
    from talentia.pipeline import STEPS
    from talentia.pipeline import train as _train
    from talentia.reporting import build_report

    chosen = STEPS if steps == "all" else [x.strip() for x in steps.split(",")]
    unknown = set(chosen) - set(STEPS)
    if unknown:
        raise typer.BadParameter(f"Étapes inconnues : {unknown}. Valides : {STEPS}")
    typer.echo(json.dumps(_train(chosen), indent=2))
    typer.echo(f"Rapport : {build_report()}")


@app.command()
def report():
    """Régénère reports/RESULTS.md."""
    from talentia.reporting import build_report

    typer.echo(str(build_report()))


@app.command("run-all")
def run_all(source: str = "synthetic", n_offers: int = 30_000, n_cvs: int = 2_000, days: int = 30):
    """Chaîne complète : données -> ETL -> base -> modèles -> rapport."""
    from talentia.pipeline import run_all as _run

    typer.echo(json.dumps(_run(source, n_offers, n_cvs, days), indent=2, ensure_ascii=False, default=str))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, workers: int = 1):
    """Lance le dashboard (/) et l'API (/docs)."""
    import uvicorn

    uvicorn.run("talentia.api.main:app", host=host, port=port, workers=workers)


if __name__ == "__main__":
    app()
