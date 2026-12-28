"""Fixtures : un mini-jeu de données synthétique et des modèles entraînés dans un dossier temporaire."""

from __future__ import annotations

import os

import pytest

# Base dédiée, recréée à vide : la base de travail n'est jamais touchée par les tests.
TEST_DB = os.getenv("TEST_DATABASE_URL", "postgresql+psycopg2://talentia:talentia@localhost:5432/talentia_test")


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    """Isole données, modèles et rapports dans un répertoire temporaire."""
    if not TEST_DB.rsplit("/", 1)[-1].split("?")[0].endswith("_test"):
        pytest.exit("TEST_DATABASE_URL doit désigner une base dont le nom finit par _test.")
    root = tmp_path_factory.mktemp("talentia")
    os.environ.update({
        "DATA_DIR": str(root / "data"), "ARTIFACTS_DIR": str(root / "artifacts"), "REPORTS_DIR": str(root / "reports"),
        "DATABASE_URL": TEST_DB, "FORECAST_TOP_SKILLS": "8", "ANTHROPIC_API_KEY": "",
    })
    from talentia.config import get_settings

    get_settings.cache_clear()
    s = get_settings()
    yield s
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def trained(env):
    """Chaîne complète sur 4 000 offres synthétiques (≈ 1 min)."""
    from talentia.data.database import DatabaseUnavailable, ensure_database, load_to_db
    from talentia.data.etl import load_processed, run_etl
    from talentia.data.synthetic import write_synthetic
    from talentia.pipeline import train

    try:
        ensure_database(env)
    except DatabaseUnavailable as e:
        pytest.skip(str(e))
    write_synthetic(env.raw_dir, n_offers=4000, n_cvs=150, seed=7)
    report = run_etl(settings=env, source="synthetic")
    load_to_db(*load_processed(env), settings=env)
    timings = train()
    import talentia.services.registry as reg

    reg._registry = None
    return {"settings": env, "etl": report, "timings": timings}
