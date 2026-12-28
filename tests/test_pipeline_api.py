"""Tests d'intégration : pipeline complet sur un petit jeu synthétique puis appels API."""

import pytest
from fastapi.testclient import TestClient

CV = """Data Engineer
Profil : Data Engineer avec 4 ans d'expérience. jean.dupont@example.com 06 12 34 56 78
Compétences : Python, SQL, Spark, Airflow, Docker, AWS.
Langues : Anglais courant. Qualités : rigueur, autonomie."""


@pytest.fixture(scope="module")
def client(trained):
    from talentia.api.main import app

    return TestClient(app)


def test_pipeline_produces_all_artifacts(trained):
    s = trained["settings"]
    for name in ["job_classifier", "salary_model", "forecast_skill", "job_clusters", "matcher", "assistant_index"]:
        assert (s.artifacts_dir / f"{name}.joblib").exists(), name
        assert (s.artifacts_dir / f"{name}.meta.json").exists(), name
    for exp in ["exp1_skill_extraction", "exp2_salary", "exp3_forecasting", "exp4_clustering", "exp5_6_matching_shap"]:
        assert (s.experiments_dir / f"{exp}.json").exists(), exp
    assert trained["etl"]["errors"] == []


def test_report_is_generated(trained):
    from talentia.reporting import build_report

    text = build_report(trained["settings"]).read_text("utf-8")
    assert "Expérience 2" in text and "Expérience 5" in text


def test_database_loaded(trained):
    from sqlalchemy import text

    from talentia.data.database import get_engine

    with get_engine(trained["settings"]).connect() as c:
        assert c.execute(text("select count(*) from offers")).scalar() == trained["etl"]["n_offers"]


def test_database_roundtrip(trained):
    """Ce que lit l'API est identique à ce que l'ETL a produit."""
    from talentia.data.database import OFFER_COLUMNS, load_from_db
    from talentia.data.etl import load_processed

    a, sa = load_processed(trained["settings"])
    b, sb = load_from_db(trained["settings"])
    a = a.set_index("offer_id").sort_index()
    b = b.set_index("offer_id").sort_index()
    for c in OFFER_COLUMNS[1:]:
        assert (a[c].isna().to_numpy() == b[c].isna().to_numpy()).all(), c
        assert (a[c].dropna().to_numpy() == b[c].dropna().to_numpy()).all(), c
    assert set(zip(sa.offer_id, sa.skill_id, strict=True)) == set(zip(sb.offer_id, sb.skill_id, strict=True))


def test_sql_views_match_api(client, trained):
    from sqlalchemy import text

    from talentia.data.database import get_engine

    api = client.get("/market/top-skills", params={"metier": "Comptable", "n": 100}).json()
    with get_engine(trained["settings"]).connect() as c:
        sql = dict(c.execute(text("select skill_id, n_offres from v_competences_par_metier where metier = 'Comptable'")).all())
    assert {x["skill_id"]: x["n_offers"] for x in api} == sql


def test_only_postgresql_is_accepted():
    from talentia.config import Settings

    with pytest.raises(ValueError, match="PostgreSQL"):
        Settings(database_url="sqlite:///x.db")
    assert Settings(database_url="postgres://u:p@h/db").database_url == "postgresql+psycopg2://u:p@h/db"


def test_unreachable_database_has_a_clear_message():
    from talentia.config import Settings
    from talentia.data.database import DatabaseUnavailable, load_from_db

    with pytest.raises(DatabaseUnavailable, match="docker compose up -d db"):
        load_from_db(Settings(database_url="postgresql://u:p@localhost:1/absente"))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and all(r.json()["models"].values())
    assert r.json()["database"]["ok"] and r.json()["database"]["engine"] == "postgresql"


def test_dashboard_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "TALENTIA" in r.text


def test_market_filters(client):
    p = {"metier": "Data Analyst", "region": "Île-de-France"}
    n = client.get("/market/overview", params=p).json()["n_offers"]
    assert 0 < n < client.get("/market/overview", params={"metier": "Data Analyst"}).json()["n_offers"]
    for path in ("trends", "salaries", "emerging-skills", "top-skills"):
        assert client.get(f"/market/{path}", params=p).status_code == 200


def test_metier_forecast(client):
    items = client.get("/forecast/metiers", params={"horizon_weeks": 13}).json()["items"]
    assert client.get(f"/forecast/metiers/{items[0]['series_id']}").json()["history"]


def test_market_endpoints(client):
    assert client.get("/market/overview").json()["n_offers"] > 0
    top = client.get("/market/top-skills", params={"metier": "Data Analyst", "n": 5}).json()
    assert top and top[0]["skill_id"] in {"sql", "excel", "power_bi", "python"}
    assert client.get("/market/regions").status_code == 200
    assert client.get("/market/trends", params={"skill_id": "python"}).status_code == 200


def test_forecast_endpoint(client):
    r = client.get("/forecast/skills", params={"horizon_weeks": 13, "n": 5}).json()
    assert all(i["p10"] <= i["p50"] <= i["p90"] for i in r["items"])
    assert client.get("/forecast/skills", params={"horizon_weeks": 7}).status_code == 400


def test_candidate_analysis(client):
    r = client.post("/candidate/analyze", json={"text": CV, "top_k": 5})
    assert r.status_code == 200
    j = r.json()
    assert {"python", "spark", "airflow"} <= {s["skill_id"] for s in j["skills"]}
    assert j["experience_years_detected"] == 4
    assert j["metier_predictions"][0]["metier"] == "Data Engineer"
    assert len(j["matches"]) == 5 and "explanation" in j["matches"][0]
    scores = [m["score"] for m in j["matches"]]
    assert scores == sorted(scores, reverse=True) and all(0 <= x <= 100 for x in scores)
    assert [s["step"] for s in j["skills_gap"]["learning_path"]] == ["Socle attendu", "Compétences fréquemment demandées", "Différenciation"]
    assert j["skills_gap"]["weighted_coverage"] > 0
    assert j["salary_estimate"]["p10"] <= j["salary_estimate"]["p50"] <= j["salary_estimate"]["p90"]


def test_candidate_file_upload(client):
    r = client.post("/candidate/analyze-file", files={"file": ("cv.txt", CV.encode())})
    assert r.status_code == 200
    r = client.post("/candidate/analyze-file", files={"file": ("cv.txt", CV.encode())}, data={"experience_years": "7", "target_metier": "Data Analyst"})
    assert r.json()["experience"]["years"] == 7 and r.json()["target_metier"] == "Data Analyst"
    assert "example.com" not in client.post("/candidate/extract-text", files={"file": ("cv.txt", CV.encode())}).json()["text"]
    assert client.post("/candidate/analyze-file", files={"file": ("cv.docx", b"x" * 50)}).status_code == 415


def test_salary_prediction(client):
    r = client.post("/salary/predict", json={"metier": "Data Scientist", "experience_years": 5, "skills": ["python", "machine_learning"]}).json()
    assert 20_000 < r["p50"] < 150_000 and r["p10"] <= r["p50"] <= r["p90"]


def test_company_endpoints(client):
    assert client.get("/company/needs", params={"metier": "Comptable"}).json()["top_skills"]
    r = client.post("/company/compare-profiles", json={"metier": "Data Engineer", "profiles": {"A": CV, "B": "Excel, Word, accueil client"}}).json()
    assert r["ranking"][0]["profile"] == "A"


def test_assistant_extractive_mode(client):
    r = client.post("/assistant/ask", json={"question": "Quelles compétences pour un Data Analyst ?"}).json()
    assert r["mode"] == "extractif" and r["sources"] and "Data Analyst" in r["answer"]


def test_input_validation(client):
    assert client.post("/candidate/analyze", json={"text": "trop court"}).status_code == 422
