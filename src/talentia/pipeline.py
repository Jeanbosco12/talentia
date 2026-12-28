"""Orchestration de bout en bout : données -> ETL -> base -> entraînement -> rapport."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

from talentia.config import get_settings
from talentia.data.database import ensure_database, load_from_db, load_to_db
from talentia.data.etl import load_processed, run_etl

log = logging.getLogger(__name__)

STEPS = ["classifier", "skills", "salary", "forecast", "clustering", "matching", "assistant"]


def train(steps: list[str] | None = None) -> dict:
    from talentia.models import clustering, forecasting, job_classifier, matching, salary, skill_extraction
    from talentia.services import assistant

    s = get_settings()
    offers, skills = load_from_db(s)
    synthetic = bool((offers["source"] == "synthetic").all()) and (s.raw_dir / "synthetic_offers_truth.jsonl").exists()
    has_gold = synthetic or (s.data_dir / "external" / "annotations.csv").exists()
    runners = {
        "classifier": lambda: job_classifier.run(offers, s),
        "skills": (lambda: skill_extraction.run(offers, s)) if has_gold else None,
        "salary": lambda: salary.run(offers, skills, s),
        "forecast": lambda: forecasting.run(offers, skills, s),
        "clustering": lambda: clustering.run(offers, skills, s),
        "matching": (lambda: matching.run(offers, skills, s)) if synthetic else None,
        "assistant": lambda: assistant.build_and_save(offers, skills, s),
    }
    done = {}
    for name in steps or STEPS:
        fn = runners[name]
        if fn is None:
            log.warning("Étape %s ignorée : vérité terrain manquante (voir docs/donnees.md)", name)
            continue
        t = time.time()
        fn()
        done[name] = round(time.time() - t, 1)
        log.info("Étape terminée : %s (%.1fs)", name, done[name])
    if not synthetic and "matching" in (steps or STEPS):
        _matching_without_labels(offers, skills, s)
    return done


def _matching_without_labels(offers, skills, s) -> None:
    """Sans jugements de pertinence : index de production + score hybride (pas de LTR)."""
    from talentia.models.common import save_artifact
    from talentia.models.matching import JobMatcher, OfferIndex

    save_artifact("matcher", JobMatcher(OfferIndex.build(offers, skills, s.random_seed), ranker=None),
                  {"ranker": None, "scoring": "hybride heuristique (aucun jugement de pertinence disponible)"}, s)


def run_all(source: str = "synthetic", n_offers: int = 30_000, n_cvs: int = 2_000, days: int = 30) -> dict:
    from talentia.reporting import build_report

    s = get_settings()
    ensure_database(s)  # échoue tout de suite si PostgreSQL est injoignable
    if source == "synthetic":
        from talentia.data.synthetic import write_synthetic

        write_synthetic(s.raw_dir, n_offers, n_cvs, s.random_seed)
    elif source == "france_travail":
        from talentia.data.france_travail import collect_to_jsonl

        end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        collect_to_jsonl(end - timedelta(days=days), end, s.raw_dir / f"france_travail_{end:%Y%m%d}.jsonl", settings=s)
    else:
        raise ValueError("source doit valoir 'synthetic' ou 'france_travail'")
    report = run_etl(settings=s, source=source)
    load_to_db(*load_processed(s), settings=s)
    timings = train()
    path = build_report(s)
    return {"data": report, "timings_s": timings, "report": str(path)}
