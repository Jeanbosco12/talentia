"""Chargement paresseux des données et modèles pour l'API (une instance par processus)."""

from __future__ import annotations

import json
import logging
from functools import cached_property

import pandas as pd

from talentia.config import Settings, get_settings
from talentia.data.database import load_from_db
from talentia.models.common import load_artifact
from talentia.nlp.titles import TitleMatcher
from talentia.services.market import MarketAnalytics

log = logging.getLogger(__name__)


class Registry:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()

    def _artifact(self, name: str):
        p = self.s.artifacts_dir / f"{name}.joblib"
        if not p.exists():
            log.warning("Artefact absent : %s (lancez `talentia train`)", name)
            return None
        return load_artifact(name, self.s)

    @cached_property
    def data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return load_from_db(self.s)

    @cached_property
    def market(self) -> MarketAnalytics:
        return MarketAnalytics(*self.data)

    @cached_property
    def matcher(self):
        return self._artifact("matcher")

    @cached_property
    def salary_model(self):
        return self._artifact("salary_model")

    @cached_property
    def job_classifier(self):
        return self._artifact("job_classifier")

    @cached_property
    def assistant(self):
        return self._artifact("assistant_index")

    @cached_property
    def clusters(self):
        return self._artifact("job_clusters")

    @cached_property
    def skill_forecast(self) -> pd.DataFrame | None:
        a = self._artifact("forecast_skill")
        return None if a is None else a["forecast"]

    @cached_property
    def skill_history(self) -> pd.DataFrame | None:
        a = self._artifact("forecast_skill")
        return None if a is None else a["history"]

    @cached_property
    def metier_forecast(self) -> dict | None:
        return self._artifact("forecast_metier")

    @cached_property
    def titles(self) -> TitleMatcher:
        return TitleMatcher.from_offers(self.market.offers)

    def experiments(self) -> dict:
        """Résultats complets des expériences (comparaison des modèles, protocole, limites)."""
        return {p.stem: json.loads(p.read_text("utf-8")) for p in sorted(self.s.experiments_dir.glob("*.json"))}

    def model_cards(self) -> dict:
        out = {}
        for p in sorted(self.s.artifacts_dir.glob("*.meta.json")):
            out[p.name.replace(".meta.json", "")] = json.loads(p.read_text("utf-8"))
        return out

    def status(self) -> dict:
        names = ["matcher", "salary_model", "job_classifier", "assistant_index", "job_clusters", "forecast_skill", "forecast_metier"]
        return {n: (self.s.artifacts_dir / f"{n}.joblib").exists() for n in names}


_registry: Registry | None = None


def get_registry() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry()
    return _registry
