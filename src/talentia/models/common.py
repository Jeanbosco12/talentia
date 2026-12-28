"""Outils partagés : métriques, découpages temporels, sauvegarde versionnée des modèles."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from talentia import __version__
from talentia.config import Settings, get_settings

# --------------------------------------------------------------------------------------
# Métriques
# --------------------------------------------------------------------------------------


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def mape(y, p) -> float:
    """MAPE calculé sur les observations non nulles (indéfini sinon)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y != 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m]))) if m.any() else float("nan")


def wape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = np.abs(y).sum()
    return float(np.abs(y - p).sum() / d) if d > 0 else float("nan")


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def set_prf(gold: list[set], pred: list[set]) -> dict[str, float]:
    tp = sum(len(g & p) for g, p in zip(gold, pred, strict=True))
    fp = sum(len(p - g) for g, p in zip(gold, pred, strict=True))
    fn = sum(len(g - p) for g, p in zip(gold, pred, strict=True))
    return precision_recall_f1(tp, fp, fn)


def precision_at_k(rels: np.ndarray, k: int) -> float:
    return float(np.mean(np.asarray(rels[:k]) > 0))


def recall_at_k(rels: np.ndarray, k: int, n_relevant: int) -> float:
    return float(np.sum(np.asarray(rels[:k]) > 0) / n_relevant) if n_relevant else float("nan")


def ndcg_at_k(rels: np.ndarray, k: int) -> float:
    rels = np.asarray(rels, float)
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = np.sum((2 ** rels[:k] - 1) * disc[: len(rels[:k])])
    ideal = np.sort(rels)[::-1][:k]
    idcg = np.sum((2 ** ideal - 1) * disc[: len(ideal)])
    return float(dcg / idcg) if idcg > 0 else 0.0


def bootstrap_ci(values: np.ndarray, n: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Intervalle de confiance bootstrap de la moyenne."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


# --------------------------------------------------------------------------------------
# Découpages
# --------------------------------------------------------------------------------------


def temporal_split(df: pd.DataFrame, date_col: str, test_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Train = tout ce qui précède la coupure ; test = les `test_weeks` dernières semaines.
    Garantit l'absence de fuite temporelle (aucune donnée future dans l'entraînement)."""
    cutoff = df[date_col].max() - pd.Timedelta(weeks=test_weeks)
    train, test = df[df[date_col] <= cutoff], df[df[date_col] > cutoff]
    assert train[date_col].max() < test[date_col].min(), "fuite temporelle détectée"
    return train, test, cutoff


# --------------------------------------------------------------------------------------
# Persistance versionnée
# --------------------------------------------------------------------------------------


def data_fingerprint(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    sub = df[cols] if cols else df
    h = hashlib.sha256(pd.util.hash_pandas_object(sub, index=False).values.tobytes()).hexdigest()
    return h[:16]


def save_artifact(name: str, obj: Any, metadata: dict, settings: Settings | None = None) -> Path:
    s = settings or get_settings()
    path = s.artifacts_dir / f"{name}.joblib"
    joblib.dump(obj, path)
    meta = {
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "talentia_version": __version__,
        "python": platform.python_version(),
        **metadata,
    }
    (s.artifacts_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), "utf-8")
    return path


def load_artifact(name: str, settings: Settings | None = None) -> Any:
    s = settings or get_settings()
    return joblib.load(s.artifacts_dir / f"{name}.joblib")


def write_experiment(name: str, payload: dict, settings: Settings | None = None) -> Path:
    s = settings or get_settings()
    path = s.experiments_dir / f"{name}.json"
    payload = {"experiment": name, "run_at": datetime.now(timezone.utc).isoformat(), **payload}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), "utf-8")
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)
