"""Expérience 3 — Prévision de la demande de compétences (et de métiers).

Séries : nombre hebdomadaire d'offres mentionnant chaque compétence (top N).
Horizons : 4, 13, 26, 52 semaines (≈ 1, 3, 6, 12 mois).

Protocole anti-fuite : backtest à origines glissantes. Pour une origine o et un horizon h,
le modèle n'est entraîné qu'avec des couples (t, t+h) tels que t+h <= o, puis prédit y(o+h).

Modèles : naïf, naïf saisonnier (52 sem.), moyenne mobile 13 sem., Holt-Winters (statsmodels,
si installé), LightGBM global « direct » (une régression par horizon, cible log1p).
Production : LightGBM quantile (10 %, 50 %, 90 %) → prévision + intervalle.
Métriques : MAE, MAPE, WAPE.
"""

from __future__ import annotations

import logging
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from talentia.config import Settings, get_settings
from talentia.models.common import mae, mape, save_artifact, wape, write_experiment

log = logging.getLogger(__name__)
FEATS = ["y0", "y1", "y2", "y3", "m4", "m13", "m52", "s13", "ly", "woy", "level", "h"]


def build_series(offers: pd.DataFrame, offer_skills: pd.DataFrame, top_n: int = 40, level: str = "skill") -> pd.DataFrame:
    """Matrice (semaines × séries) de comptages hebdomadaires, semaines complètes uniquement."""
    if level == "skill":
        d = offer_skills.merge(offers[["offer_id", "week"]], on="offer_id")
        key = "skill_id"
    else:
        d = offers[["offer_id", "week", "metier"]]
        key = "metier"
    # semaines complètes uniquement (la dernière semaine partielle biaiserait la prévision)
    d = d[d["week"] + pd.Timedelta(days=6) <= offers["created_at"].max().normalize()]
    recent = d[d["week"] > d["week"].max() - pd.Timedelta(weeks=52)]
    top = recent[key].value_counts().head(top_n).index  # séries les plus présentes sur la dernière année
    m = d[d[key].isin(top)].groupby(["week", key]).size().unstack(fill_value=0)
    full = pd.date_range(m.index.min(), m.index.max(), freq="7D")
    return m.reindex(full, fill_value=0).astype(float)


def _features_at(Y: np.ndarray, t: int, h: int, week_of_year: np.ndarray) -> np.ndarray:
    """Variables pour toutes les séries à l'origine t (index de semaine), horizon h."""
    L = np.log1p(Y)
    y = L[: t + 1]
    lag_ly = t + h - 52
    ly = L[lag_ly] if 0 <= lag_ly <= t else y[-1]
    n = Y.shape[1]
    return np.column_stack([
        y[-1], y[-2], y[-3], y[-4], y[-4:].mean(0), y[-13:].mean(0), y[-52:].mean(0), y[-13:].std(0), ly,
        np.full(n, week_of_year[min(t + h, len(week_of_year) - 1)] if t + h < len(week_of_year) else (week_of_year[t] + h - 1) % 52 + 1),
        L[: t + 1].mean(0), np.full(n, h),
    ])


def _training_set(Y: np.ndarray, woy: np.ndarray, h: int, last_target: int, min_hist: int = 56):
    Xs, ys = [], []
    for t in range(min_hist, last_target - h + 1):
        Xs.append(_features_at(Y, t, h, woy))
        ys.append(np.log1p(Y[t + h]))
    return np.vstack(Xs), np.concatenate(ys)


def _lgb(objective: str = "regression", alpha: float | None = None, seed: int = 42) -> lgb.LGBMRegressor:
    kw = {"objective": objective, "n_estimators": 400, "learning_rate": 0.03, "num_leaves": 15,
          "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.9,
          "random_state": seed, "verbose": -1}
    if alpha is not None:
        kw["alpha"] = alpha
    return lgb.LGBMRegressor(**kw)


def _holt_winters(series: np.ndarray, h: int) -> float:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(series) >= 104:
            m = ExponentialSmoothing(series + 1, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=52).fit()
        else:
            m = ExponentialSmoothing(series + 1, trend="add", damped_trend=True).fit()
    return float(max(0.0, m.forecast(h)[-1] - 1))


def backtest(M: pd.DataFrame, horizons: list[int], n_origins: int = 6, step: int = 4, seed: int = 42,
             use_hw: bool = True) -> dict:
    Y = M.to_numpy()
    woy = np.array([d.isocalendar()[1] for d in M.index])
    T = len(Y) - 1
    try:
        import statsmodels  # noqa: F401
    except ImportError:
        use_hw = False
    results = {}
    for h in horizons:
        preds = {k: [] for k in ["naif", "naif_saisonnier", "moyenne_13s", "lightgbm"] + (["holt_winters"] if use_hw else [])}
        truth = []
        for k in range(n_origins):
            o = T - h - k * step
            if o < 60:
                continue
            Xtr, ytr = _training_set(Y, woy, h, last_target=o)
            model = _lgb(seed=seed).fit(Xtr, ytr)
            Xo = _features_at(Y, o, h, woy)
            preds["lightgbm"].append(np.expm1(model.predict(Xo)).clip(0))
            preds["naif"].append(Y[o])
            preds["naif_saisonnier"].append(Y[o + h - 52] if o + h - 52 >= 0 else Y[o])
            preds["moyenne_13s"].append(Y[o - 12: o + 1].mean(0))
            if use_hw:
                preds["holt_winters"].append(np.array([_holt_winters(Y[: o + 1, j], h) for j in range(Y.shape[1])]))
            truth.append(Y[o + h])
        y = np.concatenate(truth)
        results[f"h{h}"] = {name: {"MAE": round(mae(y, np.concatenate(p)), 3), "MAPE": round(mape(y, np.concatenate(p)), 4),
                                   "WAPE": round(wape(y, np.concatenate(p)), 4)} for name, p in preds.items()}
        results[f"h{h}"]["n_points"] = int(len(y))
        log.info("prévision h=%d : %s", h, {k: v["WAPE"] for k, v in results[f"h{h}"].items() if isinstance(v, dict)})
    return results


def fit_production(M: pd.DataFrame, horizons: list[int], seed: int = 42) -> pd.DataFrame:
    """Prévisions à partir de la dernière semaine observée, avec intervalle 10-90 %."""
    Y = M.to_numpy()
    woy = np.array([d.isocalendar()[1] for d in M.index])
    T = len(Y) - 1
    rows = []
    for h in horizons:
        Xtr, ytr = _training_set(Y, woy, h, last_target=T)
        Xo = _features_at(Y, T, h, woy)
        q = {}
        for name, alpha in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            q[name] = np.expm1(_lgb("quantile", alpha, seed).fit(Xtr, ytr).predict(Xo)).clip(0)
        lo, mid, hi = np.minimum(q["p10"], q["p50"]), q["p50"], np.maximum(q["p90"], q["p50"])
        for j, sid in enumerate(M.columns):
            rows.append({"series_id": sid, "horizon_weeks": h, "target_week": M.index[T] + pd.Timedelta(weeks=h),
                         "p10": round(float(lo[j]), 2), "p50": round(float(mid[j]), 2), "p90": round(float(hi[j]), 2),
                         "current_13w_mean": round(float(Y[T - 12: T + 1, j].mean()), 2)})
    fc = pd.DataFrame(rows)
    # évolution attendue : niveau prévu vs moyenne des 13 dernières semaines (à lire avec l'intervalle p10-p90)
    fc["growth_vs_current"] = ((fc["p50"] + 1) / (fc["current_13w_mean"] + 1) - 1).round(4)
    return fc


def run(offers: pd.DataFrame, offer_skills: pd.DataFrame, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    out = {}
    for level, top_n in (("skill", s.forecast_top_skills), ("metier", 30)):
        M = build_series(offers, offer_skills, top_n=top_n, level=level)
        if len(M) < 120:
            log.warning("Historique insuffisant (%d semaines) pour %s : prévision ignorée", len(M), level)
            continue
        bt = backtest(M, s.forecast_horizons_weeks, seed=s.random_seed)
        fc = fit_production(M, s.forecast_horizons_weeks, seed=s.random_seed)
        fc["level"] = level
        save_artifact(f"forecast_{level}", {"history": M, "forecast": fc},
                      {"horizons": s.forecast_horizons_weeks, "n_series": M.shape[1], "last_week": M.index[-1],
                       "n_weeks_history": len(M)}, s)
        best = {h: min((k for k, v in r.items() if isinstance(v, dict)), key=lambda k: r[k]["WAPE"]) for h, r in bt.items()}
        out[level] = {"n_series": int(M.shape[1]), "n_weeks": int(len(M)), "period": [M.index[0], M.index[-1]],
                      "backtest": bt, "best_by_horizon": best}
    payload = {
        "question": "Peut-on prévoir la demande des compétences à 1, 3, 6 et 12 mois ?",
        "protocol": "backtest à 6 origines glissantes (pas de 4 semaines), entraînement strictement antérieur à chaque origine",
        "horizons_weeks": s.forecast_horizons_weeks, "results": out,
        "limits": [
            "Il faut au moins 2 ans d'historique pour capter la saisonnalité annuelle ; la collecte doit démarrer au plus tôt.",
            "Les prévisions à 12 mois sont fragiles face aux ruptures (réglementation, crise, nouvelle technologie).",
            "Les intervalles 10-90 % des modèles quantiles doivent être recalibrés sur données réelles.",
        ],
    }
    write_experiment("exp3_forecasting", payload, s)
    return payload
