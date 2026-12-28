"""PostgreSQL : schéma, vues analytiques, chargement et lecture.

La base est la source unique de l'API et de l'entraînement. Les fichiers Parquet de `data/processed`
ne sont que la sortie intermédiaire de l'ETL.
"""

from __future__ import annotations

import csv
import io
import logging
from importlib import resources

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import OperationalError, ProgrammingError

from talentia.config import Settings, get_settings
from talentia.nlp.skills import load_taxonomy

log = logging.getLogger(__name__)

metadata = MetaData()

skills_table = Table(
    "skills", metadata,
    Column("skill_id", String(64), primary_key=True),
    Column("label", String(128), nullable=False),
    Column("category", String(64), nullable=False),
)

offers_table = Table(
    "offers", metadata,
    Column("offer_id", String(32), primary_key=True),
    Column("title", Text), Column("title_norm", Text), Column("appellation", Text),
    Column("rome_code", String(16), index=True), Column("rome_libelle", Text), Column("metier", Text, index=True),
    Column("description", Text), Column("extra_skills_text", Text),
    Column("created_at", DateTime, index=True), Column("week", DateTime, index=True),
    Column("company", Text), Column("contract_type", String(8)),
    Column("experience_years", Float), Column("experience_required", Boolean),
    Column("education_level", Text), Column("qualification", Text), Column("sector", Text),
    Column("location", Text), Column("dept", String(4), index=True), Column("region", Text, index=True),
    Column("lat", Float), Column("lon", Float),
    Column("salary_min", Float), Column("salary_max", Float), Column("salary_annual", Float),
    Column("salary_period", String(16)), Column("n_positions", Integer), Column("source", String(32)),
)

offer_skills_table = Table(
    "offer_skills", metadata,
    Column("offer_id", String(32), ForeignKey("offers.offer_id", ondelete="CASCADE"), primary_key=True),
    Column("skill_id", String(64), ForeignKey("skills.skill_id"), primary_key=True, index=True),
)

OFFER_COLUMNS = [c.name for c in offers_table.columns]



class DatabaseUnavailable(RuntimeError):
    """PostgreSQL injoignable ou vide, avec un message qui dit quoi faire."""


_ENGINES: dict[str, Engine] = {}


def get_engine(settings: Settings | None = None) -> Engine:
    url = (settings or get_settings()).database_url
    if url not in _ENGINES:
        _ENGINES[url] = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 5})
    return _ENGINES[url]


def _unavailable(settings: Settings, err: Exception) -> DatabaseUnavailable:
    url = make_url(settings.database_url)
    # psycopg2 renvoie parfois un message mal encodé sous Windows : on ne garde que la première ligne
    detail = str(getattr(err, "orig", None) or err).strip().splitlines()[0] if str(err) else type(err).__name__
    return DatabaseUnavailable(
        f"PostgreSQL injoignable ({url.username}@{url.host}:{url.port or 5432}/{url.database}). "
        "Démarrez-le avec `docker compose up -d db` ou vérifiez DATABASE_URL dans .env. "
        f"Détail : {detail}")


def _create_if_missing(settings: Settings) -> bool:
    """Crée la base cible si elle n'existe pas (le rôle doit avoir le droit CREATEDB)."""
    url = make_url(settings.database_url)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 5})
    try:
        with admin.connect() as c:
            if c.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": url.database}).scalar():
                return False
            c.exec_driver_sql(f'CREATE DATABASE "{url.database}" ENCODING \'UTF8\' TEMPLATE template0')
            return True
    finally:
        admin.dispose()


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)
    views = resources.files("talentia.resources").joinpath("views.sql").read_text("utf-8")
    with engine.begin() as c:
        c.execute(text("ALTER TABLE offers ADD COLUMN IF NOT EXISTS extra_skills_text TEXT"))  # bases créées avant la 0.2
        c.exec_driver_sql(views.replace("%", "%%"))


def ensure_database(settings: Settings | None = None) -> str:
    """Vérifie la connexion, crée la base au besoin, puis les tables et les vues."""
    s = settings or get_settings()
    created = False
    try:
        try:
            with get_engine(s).connect():
                pass
        except (OperationalError, UnicodeDecodeError):  # base absente ou serveur arrêté : la suite tranche
            created = _create_if_missing(s)
        init_db(get_engine(s))
    except (OperationalError, ProgrammingError, UnicodeDecodeError) as e:
        raise _unavailable(s, e) from e
    url = make_url(s.database_url)
    return f"Base {url.database} {'créée' if created else 'prête'} sur {url.host}:{url.port or 5432} (tables et vues à jour)."


def _copy(conn, table: str, df: pd.DataFrame) -> None:
    """Chargement par COPY : nettement plus rapide que des INSERT."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="\\N", quoting=csv.QUOTE_MINIMAL)
    buf.seek(0)
    cols = ", ".join(f'"{c}"' for c in df.columns)
    with conn.connection.cursor() as cur:
        cur.copy_expert(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')", buf)


def load_to_db(offers: pd.DataFrame, offer_skills: pd.DataFrame, settings: Settings | None = None) -> None:
    """Recharge complète et atomique : en cas d'erreur, les anciennes données restent en place."""
    s = settings or get_settings()
    ensure_database(s)
    skills = pd.DataFrame([{"skill_id": k, "label": v.label, "category": v.category} for k, v in load_taxonomy().items()])
    o = offers[OFFER_COLUMNS].copy()
    o["n_positions"] = o["n_positions"].astype("Int64")
    with get_engine(s).begin() as conn:
        conn.execute(text("TRUNCATE offer_skills, offers, skills"))
        _copy(conn, "skills", skills)
        _copy(conn, "offers", o)
        _copy(conn, "offer_skills", offer_skills[["offer_id", "skill_id"]])
        for t in ("offers", "offer_skills", "skills"):
            conn.execute(text(f"ANALYZE {t}"))
    log.info("PostgreSQL chargé : %d offres, %d liens offre-compétence", len(offers), len(offer_skills))


def load_from_db(settings: Settings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Offres et compétences par offre, dans un ordre stable (reproductibilité des entraînements)."""
    s = settings or get_settings()
    try:
        with get_engine(s).connect() as c:
            offers = pd.read_sql(text(f"SELECT {', '.join(OFFER_COLUMNS)} FROM offers ORDER BY created_at, offer_id"), c)
            skills = pd.read_sql(text("SELECT os.offer_id, os.skill_id, s.category FROM offer_skills os JOIN skills s USING (skill_id) "
                                      "ORDER BY os.offer_id, os.skill_id"), c)
    except (OperationalError, UnicodeDecodeError) as e:
        raise _unavailable(s, e) from e
    except ProgrammingError as e:
        raise DatabaseUnavailable("Les tables n'existent pas encore : lancez `talentia run-all`.") from e
    if offers.empty:
        raise DatabaseUnavailable("La base est vide : lancez `talentia run-all` (ou `talentia etl` puis `talentia load-db`).")
    for col in ("experience_years", "lat", "lon", "salary_min", "salary_max", "salary_annual"):
        offers[col] = offers[col].astype(float)
    return offers, skills


def database_status(settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    try:
        with get_engine(s).connect() as c:
            n = c.execute(text("SELECT count(*) FROM offers")).scalar()
        return {"ok": n > 0, "engine": "postgresql", "n_offers": n, "message": None if n else "Base vide : lancez `talentia run-all`."}
    except (OperationalError, UnicodeDecodeError) as e:
        return {"ok": False, "engine": "postgresql", "n_offers": 0, "message": str(_unavailable(s, e))}
    except ProgrammingError:
        return {"ok": False, "engine": "postgresql", "n_offers": 0, "message": "Tables absentes : lancez `talentia run-all`."}
