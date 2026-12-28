"""Configuration centralisée (variables d'environnement ou fichier .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(PROJECT_ROOT / ".env", ".env"), env_file_encoding="utf-8", extra="ignore")

    # --- Chemins ---------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")
    reports_dir: Path = Field(default=PROJECT_ROOT / "reports")

    # --- Base de données -------------------------------------------------
    # PostgreSQL partout (local, tests, production) : l'API et les modèles lisent leurs données dans la base.
    database_url: str = "postgresql+psycopg2://talentia:talentia@localhost:5432/talentia"

    # --- API France Travail (https://francetravail.io) -------------------
    ft_client_id: str | None = None
    ft_client_secret: str | None = None
    ft_token_url: str = (
        "https://entreprise.francetravail.fr/connexion/oauth2/access_token?realm=%2Fpartenaire"
    )
    ft_search_url: str = "https://api.francetravail.io/partenaire/offresdemploi/v2/offres/search"
    ft_scope: str = "api_offresdemploiv2 o2dsoffre"
    ft_max_requests_per_second: float = 8.0

    # --- LLM (assistant RAG, optionnel) -----------------------------------
    anthropic_api_key: str | None = None
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 900

    # --- Reproductibilité ------------------------------------------------
    random_seed: int = 42

    # --- Paramètres de modélisation --------------------------------------
    forecast_horizons_weeks: list[int] = Field(default=[4, 13, 26, 52])
    forecast_top_skills: int = 60
    test_period_weeks: int = 26  # derniers N semaines réservées au test (split temporel)
    salary_min_annual: float = 15_000.0
    salary_max_annual: float = 250_000.0

    # --- API -------------------------------------------------------------
    api_url: str = "http://localhost:8000"
    max_upload_mb: int = 5
    cors_origins: list[str] = Field(default=[])  # le dashboard est servi par l'API : rien à ouvrir par défaut

    @field_validator("database_url")
    @classmethod
    def _postgres_only(cls, v: str) -> str:
        for prefix in ("postgres://", "postgresql://"):  # formats fournis par Neon, Supabase, Render...
            if v.startswith(prefix):
                v = "postgresql+psycopg2://" + v[len(prefix):]
        if not v.startswith("postgresql+"):
            raise ValueError("DATABASE_URL doit pointer vers PostgreSQL : postgresql+psycopg2://user:motdepasse@hote:5432/talentia")
        return v

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def experiments_dir(self) -> Path:
        return self.reports_dir / "experiments"

    def ensure_dirs(self) -> None:
        for p in (self.raw_dir, self.processed_dir, self.artifacts_dir, self.experiments_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
