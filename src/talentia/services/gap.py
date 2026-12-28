"""Analyse des écarts de compétences (skills gap) et parcours de montée en compétences."""

from __future__ import annotations

import pandas as pd

from talentia.nlp.skills import load_taxonomy
from talentia.services.market import MarketAnalytics

ESSENTIAL, IMPORTANT = 0.40, 0.15


def skills_gap(candidate_skills: set[str], metier: str, market: MarketAnalytics,
               forecast: pd.DataFrame | None = None, months: int = 12, min_share: float = 0.05) -> dict:
    """Compare le profil au marché d'un métier.

    - demande = part des offres du métier (12 derniers mois) qui citent la compétence ;
    - tendance = évolution prévue à 12 mois (si la compétence fait partie des séries prévues) ;
    - couverture pondérée = somme des demandes couvertes / somme des demandes (compétences >= min_share),
      calculée sur les compétences techniques ; le savoir-être a sa propre couverture.
    """
    tax = load_taxonomy()
    share = market.skill_share(metier, months)
    share = share[share >= min_share]
    if share.empty:
        return {"metier": metier, "error": "pas assez d'offres pour ce métier"}
    growth = {}
    if forecast is not None and not forecast.empty:
        f = forecast[(forecast["horizon_weeks"] == forecast["horizon_weeks"].max())]
        growth = dict(zip(f["series_id"], f["growth_vs_current"], strict=True))

    covered, missing = [], []
    for sid, sh in share.items():
        cat = tax[sid].category if sid in tax else "autre"
        item = {"skill_id": sid, "label": tax[sid].label if sid in tax else sid, "category": cat, "demand_share": round(float(sh), 4),
                "forecast_growth_12m": None if sid not in growth else round(float(growth[sid]), 3),
                "priority": "essentielle" if sh >= ESSENTIAL else "importante" if sh >= IMPORTANT else "différenciante"}
        (covered if sid in candidate_skills else missing).append(item)
    def coverage(ids) -> float | None:
        d = share[share.index.isin(ids)]
        return round(float(d[d.index.isin(candidate_skills)].sum() / d.sum()), 4) if len(d) else None

    soft_ids = [k for k in share.index if k in tax and tax[k].category == "savoir_etre"]
    hard_ids = [k for k in share.index if k not in soft_ids]

    def score(m):  # priorité : demande actuelle, bonus si croissance prévue
        g = m["forecast_growth_12m"] or 0.0
        return m["demand_share"] * (1 + max(-0.5, min(1.0, g)))

    missing.sort(key=score, reverse=True)
    steps = []
    for name, priority in (("Socle attendu", "essentielle"), ("Compétences fréquemment demandées", "importante"), ("Différenciation", "différenciante")):
        todo = [m for m in missing if m["category"] != "savoir_etre" and m["priority"] == priority][:6]
        done = [c for c in covered if c["category"] != "savoir_etre" and c["priority"] == priority]
        why = None
        if todo:
            lo, hi = (f"{f(i['demand_share'] for i in todo):.0%}" for f in (min, max))
            why = f"Citées dans {lo} à {hi} des offres du métier" if lo != hi else f"Citée dans {hi} des offres du métier"
        # une étape sans rien à apprendre est renvoyée quand même : « acquise » est une information
        steps.append({"step": name, "status": "a_acquerir" if todo else "acquise" if done else "sans_objet",
                      "skills": [m["label"] for m in todo], "acquired": [c["label"] for c in done], "why": why})
    return {
        "metier": metier, "weighted_coverage": coverage(hard_ids), "soft_coverage": coverage(soft_ids),
        "covered": covered, "missing": missing, "learning_path": steps,
        "soft_skills_to_highlight": [m["label"] for m in missing if m["category"] == "savoir_etre"][:5],
        "method": "Part des offres du métier sur 12 mois. Le savoir-être est compté à part : son absence d'un CV ne prouve rien.",
    }
