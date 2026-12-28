import pandas as pd
import pytest

from talentia.config import Settings
from talentia.data.etl import deduplicate, flatten_offer, parse_experience, parse_salary, validate
from talentia.data.geo import dept_from_libelle, region_from_dept
from talentia.data.synthetic import SyntheticGenerator


@pytest.mark.parametrize(("libelle", "expected"), [
    ("Annuel de 35000.00 Euros à 45000.00 Euros sur 12 mois", (35000.0, 45000.0, "annuel")),
    ("Mensuel de 2000.00 Euros sur 13 mois", (26000.0, 26000.0, "mensuel")),
    ("Mensuel de 1 800,50 Euros", (None, None, None)),  # séparateur de milliers non standard : ignoré plutôt que mal lu
    ("Horaire de 12.00 Euros", (19284.0, 19284.0, "horaire")),
    ("Selon profil", (None, None, None)),
    (None, (None, None, None)),
])
def test_parse_salary(libelle, expected):
    assert parse_salary(libelle) == expected


def test_parse_experience():
    assert parse_experience("Débutant accepté") == 0.0
    assert parse_experience("3 An(s)") == 3.0
    assert parse_experience("6 Mois") == 0.5
    assert parse_experience(None, "D") == 0.0
    assert parse_experience(None, "E") is None


def test_geo():
    assert dept_from_libelle("75 - Paris 15e Arrondissement") == "75"
    assert dept_from_libelle("2A - Ajaccio") == "2A"
    assert dept_from_libelle("974 - Saint-Denis") == "974"
    assert region_from_dept("69") == "Auvergne-Rhône-Alpes"
    assert region_from_dept("99") is None


@pytest.fixture(scope="module")
def sample():
    gen = SyntheticGenerator(seed=1)
    offers, truth = gen.generate_offers(1500, dup_rate=0.1)
    return offers, truth


def test_synthetic_matches_api_format(sample):
    offers, _ = sample
    keys = {"id", "intitule", "description", "dateCreation", "lieuTravail", "romeCode", "entreprise", "typeContrat", "salaire"}
    assert keys <= set(offers[0])


def test_deduplication_recovers_reposts(sample):
    offers, truth = sample
    df = pd.DataFrame(flatten_offer(o) for o in offers)
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.tz_localize(None)
    out, n = deduplicate(df)
    dups = {t["id"] for t in truth if "duplicate_of" in t}
    removed = set(df["offer_id"]) - set(out["offer_id"])
    assert n == len(removed)
    precision = len(dups & removed) / max(1, len(removed))
    recall = len(dups & removed) / max(1, len(dups))
    assert precision > 0.95 and recall > 0.95


def test_validate_rejects_duplicate_ids():
    df = pd.DataFrame({"offer_id": ["a", "a"], "created_at": pd.to_datetime(["2025-01-01"] * 2), "salary_annual": [30000, None],
                       "company": ["x", "y"], "region": [None, None], "experience_years": [1, 2], "rome_libelle": ["m", "m"], "lat": [1, 1]})
    skills = pd.DataFrame({"offer_id": ["a"], "skill_id": ["python"]})
    with pytest.raises(ValueError, match="dupliqués"):
        validate(df, skills)


def test_settings_paths(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert s.raw_dir == tmp_path / "raw"
