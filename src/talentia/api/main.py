"""API REST TALENTIA AI (FastAPI). Documentation interactive : /docs"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from talentia import __version__
from talentia.api.schemas import CompareProfiles, CVText, Question, SalaryRequest
from talentia.config import get_settings
from talentia.data.database import DatabaseUnavailable, database_status
from talentia.nlp.skills import default_extractor, implied_skills, load_taxonomy
from talentia.services.candidate import analyze_cv, anonymize, pdf_to_text
from talentia.services.gap import skills_gap
from talentia.services.registry import Registry, get_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("talentia.api")

app = FastAPI(
    title="TALENTIA AI",
    version=__version__,
    description="Intelligence du marché de l'emploi en France : tendances, compétences, matching CV-offres, prévisions et salaires.",
)
if get_settings().cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    # le corps des requêtes (CV) n'est jamais journalisé
    log.info("%s %s %s %.0fms", request.method, request.url.path, response.status_code, 1000 * (time.perf_counter() - t))
    return response


def reg() -> Registry:
    return get_registry()


def _require(obj, name: str):
    if obj is None:
        raise HTTPException(503, f"Modèle « {name} » indisponible : lancez `talentia train`.")
    return obj


# --------------------------------------------------------------------------------------
# Santé / métadonnées
# --------------------------------------------------------------------------------------


@app.get("/health", tags=["système"])
def health(r: Registry = Depends(reg)):
    return {"status": "ok", "version": __version__, "database": database_status(r.s), "models": r.status(),
            "llm": bool(r.s.anthropic_api_key)}


@app.get("/models", tags=["système"])
def models(r: Registry = Depends(reg)):
    """Fiches des modèles (version, date, données, métriques de test)."""
    return r.model_cards()


@app.get("/experiments", tags=["système"])
def experiments(r: Registry = Depends(reg)):
    """Comparaison des modèles : protocole, métriques, limites."""
    return r.experiments()


@app.get("/skills", tags=["référentiels"])
def skills():
    return [{"skill_id": k, "label": v.label, "category": v.category} for k, v in load_taxonomy().items()]


# --------------------------------------------------------------------------------------
# Marché
# --------------------------------------------------------------------------------------


@app.get("/market/overview", tags=["marché"])
def market_overview(months: int = Query(12, ge=1, le=60), metier: str | None = None, region: str | None = None, r: Registry = Depends(reg)):
    return r.market.overview(months, metier, region)


@app.get("/market/metiers", tags=["marché"])
def market_metiers(months: int = Query(12, ge=1, le=60), region: str | None = None, r: Registry = Depends(reg)):
    return r.market.metiers(months, region)


@app.get("/market/top-skills", tags=["marché"])
def market_top_skills(metier: str | None = None, region: str | None = None, months: int = Query(12, ge=1, le=60),
                      n: int = Query(20, ge=1, le=100), include_soft: bool = True, r: Registry = Depends(reg)):
    return r.market.top_skills(metier, region, months, n, include_soft)


@app.get("/market/trends", tags=["marché"])
def market_trends(skill_id: str | None = None, metier: str | None = None, region: str | None = None, r: Registry = Depends(reg)):
    return r.market.trends(skill_id, metier, region=region)


@app.get("/market/regions", tags=["marché"])
def market_regions(metier: str | None = None, months: int = Query(12, ge=1, le=60), r: Registry = Depends(reg)):
    return r.market.regions(metier, months)


@app.get("/market/salaries", tags=["marché"])
def market_salaries(metier: str | None = None, region: str | None = None, months: int = Query(12, ge=1, le=60), r: Registry = Depends(reg)):
    return r.market.salaries(metier, months, region)


@app.get("/market/emerging-skills", tags=["marché"])
def market_emerging(metier: str | None = None, region: str | None = None, n: int = Query(15, ge=1, le=50), r: Registry = Depends(reg)):
    """Progression observée de la part des offres (6 derniers mois vs même période un an plus tôt)."""
    return r.market.emerging_skills(metier=metier, region=region, n=n, min_offers=10 if metier or region else 20)


@app.get("/market/clusters", tags=["marché"])
def market_clusters(r: Registry = Depends(reg)):
    c = _require(r.clusters, "job_clusters")
    return {"clusters": c["clusters"], "projection": c["projection"].to_dict("records")}


# --------------------------------------------------------------------------------------
# Prévisions
# --------------------------------------------------------------------------------------


def _forecast_level(r: Registry, level: str) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    """(prévisions, historique, fonction identifiant -> libellé) pour « skills » ou « metiers »."""
    if level == "skills":
        return _require(r.skill_forecast, "forecast_skill"), r.skill_history, default_extractor().label
    a = _require(r.metier_forecast, "forecast_metier")
    return a["forecast"], a["history"], str


def _forecast_list(r: Registry, level: str, horizon_weeks: int, n: int) -> dict:
    fc, _, label = _forecast_level(r, level)
    f = fc[fc["horizon_weeks"] == horizon_weeks]
    if f.empty:
        raise HTTPException(400, f"Horizons disponibles : {sorted(fc['horizon_weeks'].unique().tolist())}")
    f = f.sort_values("growth_vs_current", ascending=False).head(n).copy()
    f["label"] = f["series_id"].map(label)
    f["target_week"] = pd.to_datetime(f["target_week"]).dt.date.astype(str)
    return {"unit": "offres par semaine", "horizon_weeks": horizon_weeks,
            "warning": "Prévisions indicatives : lire p50 avec l'intervalle p10-p90.", "items": f.to_dict("records")}


def _forecast_detail(r: Registry, level: str, series_id: str) -> dict:
    fc, hist, label = _forecast_level(r, level)
    if series_id not in hist.columns:
        raise HTTPException(404, "Série non suivie par le modèle de prévision (volume trop faible).")
    f = fc[fc["series_id"] == series_id].sort_values("horizon_weeks").copy()
    f["target_week"] = pd.to_datetime(f["target_week"]).dt.date.astype(str)
    return {"series_id": series_id, "label": label(series_id),
            "history": [{"week": str(k.date()), "n_offers": float(v)} for k, v in hist[series_id].tail(104).items()], "forecast": f.to_dict("records")}


@app.get("/forecast/skills", tags=["prévisions"])
def forecast_skills(horizon_weeks: int = Query(52), n: int = Query(20, ge=1, le=100), r: Registry = Depends(reg)):
    return _forecast_list(r, "skills", horizon_weeks, n)


@app.get("/forecast/skills/{skill_id}", tags=["prévisions"])
def forecast_skill(skill_id: str, r: Registry = Depends(reg)):
    return _forecast_detail(r, "skills", skill_id)


@app.get("/forecast/metiers", tags=["prévisions"])
def forecast_metiers(horizon_weeks: int = Query(52), n: int = Query(20, ge=1, le=100), r: Registry = Depends(reg)):
    return _forecast_list(r, "metiers", horizon_weeks, n)


@app.get("/forecast/metiers/{metier:path}", tags=["prévisions"])
def forecast_metier(metier: str, r: Registry = Depends(reg)):
    return _forecast_detail(r, "metiers", metier)


# --------------------------------------------------------------------------------------
# Candidat
# --------------------------------------------------------------------------------------


@app.post("/candidate/analyze", tags=["candidat"])
def candidate_analyze(body: CVText, r: Registry = Depends(reg)):
    return analyze_cv(r, body.text, body.target_metier or None, body.region or None, body.top_k, body.experience_years)


def _read_cv(file: UploadFile) -> str:
    s = get_settings()
    content = file.file.read(s.max_upload_mb * 1024 * 1024 + 1)
    if len(content) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Fichier trop volumineux (max {s.max_upload_mb} Mo).")
    name = (file.filename or "").lower()
    if name.endswith(".pdf"):
        try:
            text = pdf_to_text(content)
        except Exception as e:
            raise HTTPException(400, "PDF illisible.") from e
    elif name.endswith((".txt", ".md")):
        text = content.decode("utf-8", errors="ignore")
    else:
        raise HTTPException(415, "Formats acceptés : PDF, TXT.")
    if len(text.strip()) < 30:
        raise HTTPException(422, "Aucun texte exploitable (PDF scanné ? l'OCR n'est pas activé).")
    return text


@app.post("/candidate/analyze-file", tags=["candidat"])
def candidate_analyze_file(file: UploadFile = File(...), target_metier: str | None = Form(None), region: str | None = Form(None),
                           experience_years: float | None = Form(None, ge=0, le=50), r: Registry = Depends(reg)):
    # fonction synchrone : FastAPI l'exécute dans un thread, l'analyse ne bloque pas les autres requêtes
    return analyze_cv(r, _read_cv(file), target_metier or None, region or None, experience_years=experience_years)


@app.post("/candidate/extract-text", tags=["candidat"])
def candidate_extract_text(file: UploadFile = File(...)):
    """Texte d'un CV (PDF ou TXT), sans e-mail, téléphone ni lien. Rien n'est conservé."""
    return {"text": anonymize(_read_cv(file)).strip()}


@app.get("/candidate/gap", tags=["candidat"])
def candidate_gap(metier: str, skills: list[str] = Query(default=[]), r: Registry = Depends(reg)):
    return skills_gap(set(skills), metier, r.market, r.skill_forecast)


# --------------------------------------------------------------------------------------
# Salaires
# --------------------------------------------------------------------------------------


@app.post("/salary/predict", tags=["salaires"])
def salary_predict(body: SalaryRequest, r: Registry = Depends(reg)):
    m = _require(r.salary_model, "salary_model")
    row = pd.DataFrame([{**body.model_dump(exclude={"skills"}), "created_at": r.market.last_date, "skills": set(body.skills)}])
    p = m.predict(row).iloc[0]
    return {"p10": round(p["p10"], -2), "p50": round(p["p50"], -2), "p90": round(p["p90"], -2), "unit": "EUR brut annuel",
            "model": m.name, "warning": "Estimation fondée sur les seules offres affichant un salaire."}


# --------------------------------------------------------------------------------------
# Entreprise
# --------------------------------------------------------------------------------------


@app.get("/company/needs", tags=["entreprise"])
def company_needs(metier: str, r: Registry = Depends(reg)):
    """Besoins d'un métier : compétences attendues, en progression, salaires et zones de concurrence."""
    return {"metier": metier, "top_skills": r.market.top_skills(metier, n=15), "emerging_skills": r.market.emerging_skills(metier=metier, n=8, min_offers=10),
            "salaries": r.market.salaries(metier), "regions": r.market.regions(metier)[:8]}


@app.post("/company/compare-profiles", tags=["entreprise"])
def company_compare(body: CompareProfiles, r: Registry = Depends(reg)):
    ex = default_extractor()
    rows = []
    for name, text in body.profiles.items():
        sk = set(ex.extract(anonymize(text)))
        sk |= implied_skills(sk)
        g = skills_gap(sk, body.metier, r.market, r.skill_forecast)
        if "error" in g:
            raise HTTPException(404, g["error"])
        rows.append({"profile": name, "weighted_coverage": g["weighted_coverage"], "n_skills": len(sk),
                     "missing_priority": [m["label"] for m in g["missing"] if m["priority"] in ("essentielle", "importante") and m["category"] != "savoir_etre"],
                     "covered": [c["label"] for c in g["covered"] if c["category"] != "savoir_etre"]})
    rows.sort(key=lambda x: -(x["weighted_coverage"] or 0))
    return {"metier": body.metier, "ranking": rows}


# --------------------------------------------------------------------------------------
# Assistant
# --------------------------------------------------------------------------------------


@app.post("/assistant/ask", tags=["assistant"])
def assistant_ask(body: Question, r: Registry = Depends(reg)):
    a = _require(r.assistant, "assistant_index")
    return a.ask(body.question)


@app.exception_handler(ValueError)
async def value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(DatabaseUnavailable)
async def database_unavailable(_: Request, exc: DatabaseUnavailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# --------------------------------------------------------------------------------------
# Dashboard (React + Tailwind CSS compilé dans talentia/web, sources dans frontend/)
# --------------------------------------------------------------------------------------

WEB = Path(__file__).resolve().parents[1] / "web"
if (WEB / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon():
        return FileResponse(WEB / "favicon.svg")


