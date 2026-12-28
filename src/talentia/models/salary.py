"""Expérience 2 — Prédiction salariale : quel modèle généralise le mieux sur des offres jamais vues ?

Deux tests de généralisation :
  - temporel : entraînement sur le passé, test sur les `test_period_weeks` dernières semaines ;
  - entreprises inconnues : 15 % des entreprises sont exclues de l'entraînement, on mesure
    l'erreur sur leurs offres de la période de test.

Modèles : baseline (médiane métier × tranche d'expérience), Ridge, Random Forest, LightGBM,
XGBoost et CatBoost (si installés). Cible : log(salaire annuel brut). Métriques : MAE, RMSE, R²
en euros, avec intervalle de confiance bootstrap de la MAE.
Production : meilleur modèle + intervalle conforme (quantiles des résidus sur données non vues).

Biais de sélection : seules les offres affichant un salaire sont utilisées (couverture affichée
dans le rapport). Les prédictions ne valent que pour ce type d'offres.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from talentia.config import Settings, get_settings
from talentia.models.common import (
    bootstrap_ci,
    mae,
    r2,
    rmse,
    save_artifact,
    temporal_split,
    write_experiment,
)

log = logging.getLogger(__name__)

CAT = ["metier", "region", "contract_type", "qualification", "education_level"]
NUM = ["experience_years", "n_skills", "t_years"]


@dataclass
class SalaryFeaturizer:
    skill_vocab: list[str]
    t0: pd.Timestamp

    def transform(self, df: pd.DataFrame, skills_by_offer: dict[str, set[str]] | None = None) -> pd.DataFrame:
        X = df[CAT].astype(object).where(df[CAT].notna(), "inconnu").astype(str).copy()
        X["experience_years"] = df["experience_years"].fillna(0).astype(float)
        X["t_years"] = ((pd.to_datetime(df["created_at"]) - self.t0).dt.days / 365.25).astype(float)
        sk = [skills_by_offer.get(o, set()) if skills_by_offer else set() for o in df["offer_id"]] if "offer_id" in df else list(df["skills"])
        X["n_skills"] = [len(s) for s in sk]
        mh = np.array([[1.0 if v in s else 0.0 for v in self.skill_vocab] for s in sk]).reshape(len(df), len(self.skill_vocab))
        return pd.concat([X.reset_index(drop=True), pd.DataFrame(mh, columns=[f"sk_{v}" for v in self.skill_vocab])], axis=1)


def _candidates(skill_cols: list[str], seed: int) -> dict:
    ohe = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT),
                             ("num", StandardScaler(), NUM)], remainder="passthrough")
    ordc = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)], remainder="passthrough")
    models = {
        "ridge": Pipeline([("prep", ohe), ("m", Ridge(alpha=3.0))]),
        "random_forest": Pipeline([("prep", ordc), ("m", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=seed))]),
        "lightgbm": Pipeline([("prep", ordc), ("m", lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                                                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1))]),
    }
    try:
        from xgboost import XGBRegressor

        models["xgboost"] = Pipeline([("prep", ordc), ("m", XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8,
                                                                         colsample_bytree=0.8, random_state=seed, n_jobs=2))])
    except ImportError:
        log.info("xgboost non installé : ignoré")
    try:
        from catboost import CatBoostRegressor

        models["catboost"] = CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, random_seed=seed, verbose=0, cat_features=CAT, allow_writing_files=False,
                                               thread_count=2)
    except ImportError:
        log.info("catboost non installé : ignoré")
    return models


class SalaryModel:
    """Modèle de production : estimation ponctuelle + intervalle conforme (quantiles des résidus).

    L'intervalle [p10, p90] applique au point prédit les quantiles 10 % / 90 % des résidus
    log(y) - log(ŷ) mesurés sur des offres non vues à l'entraînement (calibration « split conformal »).
    Les attributs manquants d'une requête sont complétés par la modalité la plus fréquente du métier.
    """

    def __init__(self, featurizer: SalaryFeaturizer, point_model, resid_q: tuple[float, float], defaults: dict, name: str):
        self.featurizer, self.point_model, self.resid_q, self.defaults, self.name = featurizer, point_model, resid_q, defaults, name

    def _fill(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in ("qualification", "education_level", "contract_type"):
            if col not in df:
                df[col] = None
            df[col] = [v if isinstance(v, str) and v else self.defaults.get(m, {}).get(col) for v, m in zip(df[col], df["metier"], strict=True)]
        return df

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.featurizer.transform(self._fill(df))
        p = np.exp(self.point_model.predict(X))
        return pd.DataFrame({"p50": p, "p10": p * np.exp(self.resid_q[0]), "p90": p * np.exp(self.resid_q[1])})


def run(offers: pd.DataFrame, offer_skills: pd.DataFrame, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    rng = np.random.default_rng(s.random_seed)
    coverage = float(offers["salary_annual"].notna().mean())
    df = offers.dropna(subset=["salary_annual"]).reset_index(drop=True)
    sk = offer_skills.groupby("offer_id")["skill_id"].apply(set).to_dict()
    vocab = offer_skills[offer_skills["offer_id"].isin(df["offer_id"])]["skill_id"].value_counts().head(80).index.tolist()
    feat = SalaryFeaturizer(vocab, pd.Timestamp("2020-01-01"))

    train, test, cutoff = temporal_split(df, "created_at", s.test_period_weeks)
    companies = train["company"].dropna().unique()
    held = set(rng.choice(companies, size=int(0.15 * len(companies)), replace=False))
    train = train[~train["company"].isin(held)]
    test_unseen = test[test["company"].isin(held)]

    Xtr, ytr = feat.transform(train, sk), np.log(train["salary_annual"].to_numpy())
    Xte, Xun = feat.transform(test, sk), feat.transform(test_unseen, sk)
    yte, yun = test["salary_annual"].to_numpy(), test_unseen["salary_annual"].to_numpy()

    # baseline : médiane métier × tranche d'expérience
    def bucket(d):
        return d["metier"].astype(str) + "|" + pd.cut(d["experience_years"].fillna(0), [-1, 0, 2, 5, 100]).astype(str)

    med = train.assign(b=bucket(train)).groupby("b")["salary_annual"].median()
    glob = train["salary_annual"].median()

    def base_pred(d):
        return bucket(d).map(med).fillna(glob).to_numpy()

    results, fitted = {}, {}

    def score(name, p_te, p_un):
        err = np.abs(yte - p_te)
        lo, hi = bootstrap_ci(err, seed=s.random_seed)
        results[name] = {"test_temporel": {"MAE": round(mae(yte, p_te)), "MAE_ic95": [round(lo), round(hi)], "RMSE": round(rmse(yte, p_te)),
                                           "R2": round(r2(yte, p_te), 4)},
                         "entreprises_inconnues": {"MAE": round(mae(yun, p_un)), "RMSE": round(rmse(yun, p_un)), "R2": round(r2(yun, p_un), 4)}}
        log.info("salaire %s : %s", name, results[name])

    score("baseline_mediane_metier_experience", base_pred(test), base_pred(test_unseen))
    for name, model in _candidates(vocab, s.random_seed).items():
        model.fit(Xtr, ytr)
        fitted[name] = model
        score(name, np.exp(model.predict(Xte)), np.exp(model.predict(Xun)))

    best = min(fitted, key=lambda k: results[k]["entreprises_inconnues"]["MAE"])
    # intervalle conforme : calibration sur le test temporel (entreprises connues),
    # vérification de la couverture sur les entreprises inconnues (ensembles disjoints)
    cal = ~test["company"].isin(held).to_numpy()
    resid = np.log(yte[cal]) - fitted[best].predict(Xte[cal])
    q = (float(np.quantile(resid, 0.1)), float(np.quantile(resid, 0.9)))
    p_un = np.exp(fitted[best].predict(Xun))
    inside = (yun >= p_un * np.exp(q[0])) & (yun <= p_un * np.exp(q[1]))

    # ré-entraînement sur toutes les offres avec salaire
    Xall, yall = feat.transform(df, sk), np.log(df["salary_annual"].to_numpy())
    final = _candidates(vocab, s.random_seed)[best].fit(Xall, yall)
    defaults = {m: {c: g[c].mode().iat[0] if g[c].notna().any() else None for c in ("qualification", "education_level", "contract_type")}
                for m, g in df.groupby("metier")}
    model = SalaryModel(feat, final, q, defaults, best)
    save_artifact("salary_model", model, {"model": best, "test_metrics": results[best], "n_train": len(df), "salary_coverage": coverage,
                                          "interval_coverage_10_90": float(inside.mean())}, s)

    imp = None
    if best in ("lightgbm", "random_forest", "xgboost"):
        m = final.named_steps["m"]
        cols = CAT + [c for c in Xall.columns if c not in CAT]
        imp = dict(sorted(zip(cols, map(float, m.feature_importances_), strict=True), key=lambda t: -t[1])[:15])
    elif best == "catboost":
        imp = dict(sorted(zip(Xall.columns, map(float, final.get_feature_importance()), strict=True), key=lambda t: -t[1])[:15])

    payload = {
        "question": "Quel modèle prédit le mieux le salaire d'offres jamais vues ?",
        "data": {"offres_avec_salaire": len(df), "couverture_salaire": round(coverage, 4)},
        "split": {"cutoff": cutoff, "n_train": len(train), "n_test_temporel": len(test), "n_test_entreprises_inconnues": len(test_unseen),
                  "entreprises_exclues_du_train": len(held)},
        "results": results, "best_model_unseen_companies": best,
        "interval_10_90_coverage": round(float(inside.mean()), 4),
        "interval_method": "split conformal : quantiles 10/90 % des résidus log sur le test temporel (entreprises connues), couverture mesurée sur les entreprises inconnues",
        "feature_importance_best": imp,
        "limits": [
            f"Seules {coverage:.0%} des offres affichent un salaire : biais de sélection probable (offres peu qualifiées sur-représentées en France).",
            "Les salaires affichés ne sont pas les salaires signés ; les fourchettes sont ramenées à leur milieu.",
            "Un écart de MAE dont les intervalles bootstrap se chevauchent n'est pas une différence établie.",
        ],
    }
    write_experiment("exp2_salary", payload, s)
    return payload
