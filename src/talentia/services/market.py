"""Indicateurs descriptifs du marché (dashboard, API, fiches de l'assistant)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from talentia.nlp.skills import load_taxonomy


def eur(v: float) -> str:
    """Format monétaire français : 45 000 €."""
    return f"{v:,.0f}".replace(",", "\u202f") + " €"


class MarketAnalytics:
    def __init__(self, offers: pd.DataFrame, offer_skills: pd.DataFrame):
        self.offers = offers
        self.skills = offer_skills
        self.tax = load_taxonomy()
        self.last_date = offers["created_at"].max()

    # ---- filtres -----------------------------------------------------------------
    def _filter(self, metier: str | None = None, region: str | None = None, months: int | None = None) -> pd.DataFrame:
        o = self.offers
        if metier:
            o = o[o["metier"] == metier]
        if region:
            o = o[o["region"] == region]
        if months:
            o = o[o["created_at"] >= self.last_date - pd.DateOffset(months=months)]
        return o

    def _label(self, sid: str) -> str:
        return self.tax[sid].label if sid in self.tax else sid

    # ---- indicateurs ---------------------------------------------------------------
    def overview(self, months: int = 12, metier: str | None = None, region: str | None = None) -> dict:
        base = self._filter(metier, region)
        start, before = self.last_date - pd.DateOffset(months=months), self.last_date - pd.DateOffset(months=2 * months)
        o = base[base["created_at"] >= start]
        prev = base[(base["created_at"] < start) & (base["created_at"] >= before)]
        if self.offers["created_at"].min() > before + pd.Timedelta(days=7):
            prev = prev.iloc[0:0]  # historique trop court : pas de taux de croissance trompeur
        return {
            "period_months": months, "last_offer_date": str(self.last_date.date()),
            "source": "synthetic" if (self.offers["source"] == "synthetic").all() else "france_travail",
            "n_offers": int(len(o)), "n_offers_previous_period": int(len(prev)),
            "growth": round(len(o) / len(prev) - 1, 4) if len(prev) else None,
            "n_companies": int(o["company"].nunique()), "n_metiers": int(o["metier"].nunique()),
            "share_cdi": round(float((o["contract_type"] == "CDI").mean()), 4) if len(o) else None,
            "salary_coverage": round(float(o["salary_annual"].notna().mean()), 4) if len(o) else None,
            "median_salary": None if o["salary_annual"].notna().sum() == 0 else round(float(o["salary_annual"].median())),
        }

    def metiers(self, months: int = 12, region: str | None = None) -> list[dict]:
        o = self._filter(region=region, months=months)
        g = o.groupby("metier").agg(n_offers=("offer_id", "size"), median_salary=("salary_annual", "median"))
        g = g.sort_values("n_offers", ascending=False).reset_index()
        g["median_salary"] = g["median_salary"].round()
        return g.replace({np.nan: None}).to_dict("records")

    def top_skills(self, metier: str | None = None, region: str | None = None, months: int = 12, n: int = 20,
                   include_soft: bool = True) -> list[dict]:
        o = self._filter(metier, region, months)
        if o.empty:
            return []
        sk = self.skills[self.skills["offer_id"].isin(o["offer_id"])]
        if not include_soft:
            sk = sk[sk["category"] != "savoir_etre"]
        vc = sk["skill_id"].value_counts().head(n)
        return [{"skill_id": k, "label": self._label(k), "category": self.tax[k].category if k in self.tax else "autre",
                 "n_offers": int(v), "share": round(v / len(o), 4)} for k, v in vc.items()]

    def skill_share(self, metier: str | None = None, months: int = 12) -> pd.Series:
        """Part des offres (d'un métier) mentionnant chaque compétence."""
        o = self._filter(metier, None, months)
        if o.empty:
            return pd.Series(dtype=float)
        sk = self.skills[self.skills["offer_id"].isin(o["offer_id"])]
        return (sk["skill_id"].value_counts() / len(o)).sort_values(ascending=False)

    def trends(self, skill_id: str | None = None, metier: str | None = None, freq: str = "MS", region: str | None = None) -> list[dict]:
        o = self._filter(metier, region)
        if skill_id:
            o = o[o["offer_id"].isin(self.skills.loc[self.skills["skill_id"] == skill_id, "offer_id"])]
        if o.empty:
            return []
        s = o.set_index("created_at").resample(freq)["offer_id"].size()
        s = s[s.index <= self.last_date.to_period("M").start_time - pd.Timedelta(days=1)] if freq == "MS" else s  # mois complets
        return [{"period": str(k.date()), "n_offers": int(v)} for k, v in s.items()]

    def emerging_skills(self, weeks: int = 26, min_offers: int = 20, n: int = 15, metier: str | None = None,
                        region: str | None = None) -> list[dict]:
        """Évolution observée de la part des offres mentionnant une compétence :
        les `weeks` dernières semaines vs la même période un an plus tôt (neutralise la saisonnalité)."""
        o = self._filter(metier, region)
        end = self.last_date
        cur = o[o["created_at"] > end - pd.Timedelta(weeks=weeks)]
        prev = o[(o["created_at"] > end - pd.Timedelta(weeks=52 + weeks)) & (o["created_at"] <= end - pd.Timedelta(weeks=52))]
        if cur.empty or prev.empty:
            return []

        def share(x):
            return self.skills[self.skills["offer_id"].isin(x["offer_id"])]["skill_id"].value_counts() / len(x)

        sc, sp = share(cur), share(prev)
        df = pd.DataFrame({"share_now": sc, "share_year_before": sp}).fillna(0)
        counts = self.skills[self.skills["offer_id"].isin(cur["offer_id"])]["skill_id"].value_counts()
        df = df[df.index.isin(counts[counts >= min_offers].index)]
        df["delta_points"] = (df["share_now"] - df["share_year_before"]) * 100
        df["relative_change"] = (df["share_now"] + 1e-4) / (df["share_year_before"] + 1e-4) - 1
        df = df.sort_values("delta_points", ascending=False).head(n)  # progression en points de part des offres
        return [{"skill_id": k, "label": self._label(k), "share_now": round(r.share_now, 4), "share_year_before": round(r.share_year_before, 4),
                 "delta_points": round(r.delta_points, 2), "relative_change": round(r.relative_change, 4)} for k, r in df.iterrows()]

    def regions(self, metier: str | None = None, months: int = 12) -> list[dict]:
        o = self._filter(metier, None, months).dropna(subset=["region"])
        g = o.groupby("region").agg(n_offers=("offer_id", "size"), lat=("lat", "median"), lon=("lon", "median"),
                                    median_salary=("salary_annual", "median")).sort_values("n_offers", ascending=False)
        g["share"] = (g["n_offers"] / g["n_offers"].sum()).round(4)
        return g.reset_index().round({"lat": 4, "lon": 4, "median_salary": 0}).replace({np.nan: None}).to_dict("records")

    def salaries(self, metier: str | None = None, months: int = 12, region: str | None = None) -> dict:
        o = self._filter(metier, region, months).dropna(subset=["salary_annual"])
        if o.empty:
            return {"n": 0}
        q = o["salary_annual"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round()
        by_exp = o.groupby(pd.cut(o["experience_years"].fillna(0), [-1, 0, 2, 5, 100], labels=["débutant", "1-2 ans", "3-5 ans", "6 ans et +"]),
                           observed=True)["salary_annual"].median().round()
        return {"n": int(len(o)), "p10": q[0.1], "p25": q[0.25], "median": q[0.5], "p75": q[0.75], "p90": q[0.9],
                "median_by_experience": {str(k): float(v) for k, v in by_exp.items()}}

    def metier_sheet(self, metier: str, months: int = 12) -> str:
        """Fiche texte d'un métier (indexée par l'assistant RAG)."""
        o = self._filter(metier, None, months)
        if o.empty:
            return ""
        skills = self.top_skills(metier, months=months, n=15)
        sal = self.salaries(metier, months)
        regs = self.regions(metier, months)[:5]
        prev = self.offers[(self.offers["metier"] == metier) & (self.offers["created_at"] < self.last_date - pd.DateOffset(months=months))
                           & (self.offers["created_at"] >= self.last_date - pd.DateOffset(months=2 * months))]
        growth = f"{len(o) / len(prev) - 1:+.0%}" if len(prev) else "n.d."
        emerg = self.emerging_skills(metier=metier, min_offers=10, n=5)
        lines = [
            f"Fiche marché — {metier} (France, {months} derniers mois jusqu'au {self.last_date.date()})",
            f"Volume : {len(o)} offres ({growth} vs les 12 mois précédents) ; {o['company'].nunique()} entreprises ; CDI : {(o['contract_type'] == 'CDI').mean():.0%}.",
            "Compétences les plus demandées (part des offres) : " + ", ".join(f"{s['label']} {s['share']:.0%}" for s in skills) + ".",
        ]
        if emerg:
            lines.append("Compétences en plus forte progression (part des offres, sur 1 an) : "
                         + ", ".join(f"{e['label']} ({e['share_year_before']:.0%} → {e['share_now']:.0%})" for e in emerg) + ".")
        if sal.get("n"):
            lines.append(f"Salaires affichés ({sal['n']} offres, {o['salary_annual'].notna().mean():.0%} des offres) : médiane {eur(sal['median'])} brut/an, "
                         f"P25-P75 {eur(sal['p25'])} - {eur(sal['p75'])}. Par expérience : "
                         + ", ".join(f"{k} {eur(v)}" for k, v in sal["median_by_experience"].items()) + ".")
        lines.append("Régions principales : " + ", ".join(f"{r['region']} ({r['share']:.0%})" for r in regs) + ".")
        exp = o["experience_years"].fillna(0)
        lines.append(f"Expérience demandée : débutants acceptés dans {(exp == 0).mean():.0%} des offres, médiane {exp.median():.0f} an(s).")
        return "\n".join(lines)

    def skill_sheet(self, skill_id: str, months: int = 12) -> str:
        o = self._filter(months=months)
        ids = set(self.skills.loc[self.skills["skill_id"] == skill_id, "offer_id"])
        oo = o[o["offer_id"].isin(ids)]
        if oo.empty:
            return ""
        by_m = oo["metier"].value_counts().head(6)
        sal_with = oo["salary_annual"].median()
        return (f"Fiche compétence — {self._label(skill_id)} ({self.tax[skill_id].category}) : citée dans {len(oo)} offres sur {months} mois "
                f"({len(oo) / len(o):.1%} du marché). Principaux métiers : " + ", ".join(f"{k} ({v})" for k, v in by_m.items())
                + (f". Salaire médian affiché des offres qui la citent : {eur(sal_with)}." if pd.notna(sal_with) else "."))
