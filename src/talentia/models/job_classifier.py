"""Classification des offres dans un métier (référentiel ROME).

Utile pour les offres mal codées et pour rattacher un CV à un métier.
Modèles comparés : régression logistique, SVM linéaire, Random Forest (TF-IDF).
Split temporel ; métriques : F1 macro, précision, rappel, exactitude.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from talentia.config import Settings, get_settings
from talentia.models.common import data_fingerprint, save_artifact, temporal_split, write_experiment

log = logging.getLogger(__name__)


def _text(df: pd.DataFrame) -> pd.Series:
    return df["title"] + " " + df["title"] + " " + df["description"]


def run(offers: pd.DataFrame, settings: Settings | None = None, min_per_class: int = 30) -> dict:
    s = settings or get_settings()
    df = offers.dropna(subset=["metier"])
    vc = df["metier"].value_counts()
    df = df[df["metier"].isin(vc[vc >= min_per_class].index)]
    train, test, cutoff = temporal_split(df, "created_at", s.test_period_weeks)

    candidates = {
        "logreg": LogisticRegression(C=5.0, max_iter=2000),
        "linear_svm": CalibratedClassifierCV(LinearSVC(C=0.5), cv=3),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=s.random_seed),
    }
    results, fitted = {}, {}
    for name, est in candidates.items():
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000 if name == "random_forest" else 60000,
                              sublinear_tf=True, strip_accents="unicode")
        pipe = Pipeline([("tfidf", vec), ("clf", est)]).fit(_text(train), train["metier"])
        pred = pipe.predict(_text(test))
        p, r, f, _ = precision_recall_fscore_support(test["metier"], pred, average="macro", zero_division=0)
        results[name] = {"f1_macro": round(f, 4), "precision_macro": round(p, 4), "recall_macro": round(r, 4),
                         "accuracy": round(accuracy_score(test["metier"], pred), 4)}
        fitted[name] = pipe
        log.info("classifieur %s : %s", name, results[name])

    best = max(results, key=lambda k: results[k]["f1_macro"])
    report = classification_report(test["metier"], fitted[best].predict(_text(test)), output_dict=True, zero_division=0)
    worst = sorted(((k, v["f1-score"]) for k, v in report.items() if isinstance(v, dict) and "support" in v and k not in ("macro avg", "weighted avg")),
                   key=lambda x: x[1])[:5]
    final = Pipeline(fitted[best].steps).fit(_text(df), df["metier"])  # ré-entraînement sur toutes les données
    save_artifact("job_classifier", final, {"model": best, "classes": sorted(df["metier"].unique()), "test_metrics": results[best],
                                            "data_fingerprint": data_fingerprint(df, ["offer_id"]), "trained_until": df["created_at"].max()}, s)
    payload = {"question": "Peut-on rattacher automatiquement une offre à son métier ?",
               "split": {"type": "temporel", "cutoff": cutoff, "n_train": len(train), "n_test": len(test), "n_classes": int(df["metier"].nunique())},
               "results": results, "best_model": best, "hardest_classes": dict(worst)}
    write_experiment("job_classification", payload, s)
    return payload
