"""Analyse d'un CV : compétences, métier probable, offres compatibles, écarts, estimation salariale.

Confidentialité : le texte du CV n'est ni stocké ni journalisé (traitement en mémoire).
"""

from __future__ import annotations

import io
import re

import pandas as pd

from talentia.models.matching import Candidate
from talentia.nlp.experience import estimate_experience
from talentia.nlp.skills import default_extractor, implied_skills
from talentia.services.gap import skills_gap
from talentia.services.registry import Registry

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE_RE = re.compile(r"(?<![\w/])(?:\+|00)\d{1,3}(?:[\s.()-]*\d){7,12}|(?<!\d)0\s?[1-9](?:[\s.-]?\d{2}){4}(?!\d)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")

TITLE_WEIGHT = 0.5  # poids des intitulés cités dans le CV face au classifieur


def pdf_to_text(content: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    return re.sub(r"[\ue000-\uf8ff]", "•", text)  # puces Wingdings de Word


def anonymize(text: str) -> str:
    """Retire e-mails, téléphones (tous indicatifs) et liens avant tout traitement (minimisation RGPD)."""
    for pattern in (_URL_RE, _EMAIL_RE, _PHONE_RE):
        text = pattern.sub(" ", text)
    return text


def predict_metier(reg: Registry, text: str, top: int = 3) -> list[dict]:
    """Métiers probables : classifieur (tout le texte) combiné aux intitulés écrits dans le CV."""
    clf = reg.job_classifier
    model = dict(zip(clf.classes_, clf.predict_proba([text])[0], strict=True)) if clf is not None else {}
    titles = reg.titles.scores(text)
    w = 0.0 if not titles else 1.0 if not model else TITLE_WEIGHT
    score = {m: (1 - w) * float(model.get(m, 0)) + w * titles.get(m, 0) for m in {*model, *titles}}
    best = sorted(score, key=lambda m: -score[m])[:top]
    return [{"metier": m, "probability": round(score[m], 4), "from_classifier": round(float(model.get(m, 0)), 4),
             "from_titles": round(titles.get(m, 0), 4)} for m in best]


def analyze_cv(reg: Registry, text: str, target_metier: str | None = None, region: str | None = None, top_k: int = 10,
               experience_years: float | None = None) -> dict:
    text = anonymize(text)
    ex = default_extractor()
    cited = set(ex.extract(text))
    inferred = implied_skills(cited)
    skills = cited | inferred
    exp = estimate_experience(text, experience_years)
    metiers = predict_metier(reg, text)
    metier = target_metier or (metiers[0]["metier"] if metiers else None)

    matches = None  # None = modèle absent ; [] = aucune offre compatible
    if reg.matcher is not None:
        matches = reg.matcher.match(Candidate(text, skills, exp.years, region), top_k=top_k)
    gap = skills_gap(skills, metier, reg.market, reg.skill_forecast) if metier else None

    salary = None
    if reg.salary_model is not None and metier:
        row = pd.DataFrame([{"metier": metier, "region": region or "Île-de-France", "contract_type": "CDI", "qualification": None,
                             "education_level": None, "experience_years": exp.years, "created_at": reg.market.last_date,
                             "skills": skills}])
        p = reg.salary_model.predict(row).iloc[0]
        salary = {"p10": round(p["p10"], -2), "p50": round(p["p50"], -2), "p90": round(p["p90"], -2), "model": reg.salary_model.name,
                  "hypotheses": {"region": region or "Île-de-France", "contrat": "CDI", "experience_years": exp.years}}
    return {
        "skills": [{"skill_id": s, "label": ex.label(s), "category": ex.category(s), "inferred": s in inferred}
                   for s in sorted(skills, key=lambda k: ex.label(k).lower())],
        "experience": exp.to_dict(),
        "experience_years_detected": exp.years,
        "metier_predictions": metiers,
        "target_metier": metier,
        "matches": matches or [],
        "matching_available": matches is not None,
        "skills_gap": gap,
        "salary_estimate": salary,
        "privacy": "CV traité en mémoire, non conservé ; e-mails, téléphones et liens retirés avant analyse.",
    }
