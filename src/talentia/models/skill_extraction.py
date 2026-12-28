"""Expérience 1 — Comparaison des méthodes d'extraction de compétences.

Méthodes comparées (évaluation sur la période de test, split temporel) :
  1. libellés exacts seuls (baseline naïve) ;
  2. dictionnaire + synonymes ;
  3. dictionnaire + synonymes + gestion de la négation (méthode de production) ;
  4. TF-IDF + régression logistique one-vs-rest (multi-label, supervisé) ;
  5. CamemBERT token-classification — via `scripts/train_camembert_ner.py` (GPU recommandé),
     ses résultats sont fusionnés s'ils existent.

Vérité terrain : `data/external/annotations.csv` (offer_id;skills séparées par « | »)
si elle existe (annotation humaine), sinon la vérité du générateur synthétique.
Métriques : précision, rappel, F1 micro au niveau des compétences normalisées
(une compétence = une entité canonique par offre) et F1 macro par compétence.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from talentia.config import Settings, get_settings
from talentia.models.common import set_prf, temporal_split, write_experiment
from talentia.nlp.skills import SkillExtractor, load_taxonomy

log = logging.getLogger(__name__)


def load_gold(offers: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, str]:
    ann = settings.data_dir / "external" / "annotations.csv"
    if ann.exists():
        g = pd.read_csv(ann, sep=";", dtype=str)
        g["gold"] = g["skills"].fillna("").map(lambda s: set(x for x in s.split("|") if x))
        source = "annotation humaine"
    else:
        truth = settings.raw_dir / "synthetic_offers_truth.jsonl"
        if not truth.exists():
            raise FileNotFoundError("Aucune vérité terrain : annotez des offres dans data/external/annotations.csv")
        g = pd.read_json(truth, lines=True).rename(columns={"id": "offer_id"})
        g["gold"] = g["skills"].map(set)
        source = "vérité synthétique (générateur)"
    g = g[["offer_id", "gold"]].merge(offers[["offer_id", "title", "description", "extra_skills_text", "created_at"]], on="offer_id")
    return g, source


def _text(df: pd.DataFrame) -> list[str]:
    return (df["title"] + ". " + df["description"] + ". " + df["extra_skills_text"].fillna("")).tolist()


def macro_f1(gold: list[set], pred: list[set], labels: list[str]) -> float:
    f1s = []
    for lab in labels:
        tp = sum(lab in g and lab in p for g, p in zip(gold, pred, strict=True))
        fp = sum(lab not in g and lab in p for g, p in zip(gold, pred, strict=True))
        fn = sum(lab in g and lab not in p for g, p in zip(gold, pred, strict=True))
        if tp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return round(float(np.mean(f1s)), 4) if f1s else float("nan")


def run(offers: pd.DataFrame, settings: Settings | None = None, max_test: int = 5000, max_train: int = 12000) -> dict:
    s = settings or get_settings()
    gold_df, source = load_gold(offers, s)
    train, test, cutoff = temporal_split(gold_df, "created_at", s.test_period_weeks)
    test = test.sample(min(max_test, len(test)), random_state=s.random_seed)
    train = train.sample(min(max_train, len(train)), random_state=s.random_seed)
    gold = test["gold"].tolist()
    texts = _text(test)
    labels = sorted(set().union(*gold))

    results = {}
    variants = {
        "libelles_exacts": SkillExtractor(use_aliases=False, handle_negation=False),
        "dictionnaire_synonymes": SkillExtractor(use_aliases=True, handle_negation=False),
        "dictionnaire_synonymes_negation": SkillExtractor(use_aliases=True, handle_negation=True),
    }
    for name, ex in variants.items():
        pred = [set(ex.extract(t)) for t in texts]
        results[name] = {**set_prf(gold, pred), "macro_f1": macro_f1(gold, pred, labels)}
        log.info("%s : %s", name, results[name])

    # --- TF-IDF + régression logistique (multi-label) ---
    counts = pd.Series([x for g in train["gold"] for x in g]).value_counts()
    keep = sorted(counts[counts >= 20].index)
    mlb = MultiLabelBinarizer(classes=keep)
    y = mlb.fit_transform(train["gold"].map(lambda g: [x for x in g if x in keep]))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True, strip_accents="unicode")
    Xtr = vec.fit_transform(_text(train))
    Xtr.sort_indices()
    clf = OneVsRestClassifier(LogisticRegression(C=8.0, solver="liblinear", max_iter=300), n_jobs=1).fit(Xtr, y)
    proba = clf.predict_proba(vec.transform(texts))
    pred_ml = [set(np.array(keep)[row >= 0.5]) for row in proba]
    results["tfidf_logreg"] = {**set_prf(gold, pred_ml), "macro_f1": macro_f1(gold, pred_ml, labels),
                               "note": f"{len(keep)} compétences avec >= 20 exemples d'entraînement"}

    cam = s.experiments_dir / "camembert_ner.json"
    if cam.exists():
        results["camembert_token_classification"] = json.loads(cam.read_text())["metrics"]

    # --- analyse d'erreurs de la méthode de production ---
    prod = variants["dictionnaire_synonymes_negation"]
    tax = load_taxonomy()
    pred = [set(prod.extract(t)) for t in texts]
    by_cat: dict[str, dict] = {}
    for cat in sorted({sk.category for sk in tax.values()}):
        ids = {k for k, v in tax.items() if v.category == cat}
        g2 = [g & ids for g in gold]
        p2 = [p & ids for p in pred]
        if sum(map(len, g2)):
            by_cat[cat] = set_prf(g2, p2)
    fn_counts = pd.Series([x for g, p in zip(gold, pred, strict=True) for x in g - p]).value_counts().head(10)
    fp_counts = pd.Series([x for g, p in zip(gold, pred, strict=True) for x in p - g]).value_counts().head(10)

    best = max(results, key=lambda k: results[k]["f1"])
    payload = {
        "question": "Quelle méthode extrait le mieux les compétences des offres ?",
        "gold_source": source,
        "split": {"type": "temporel", "cutoff": cutoff, "n_train": len(train), "n_test": len(test)},
        "results": results,
        "best_method": best,
        "production_method": "dictionnaire_synonymes_negation",
        "production_by_category": by_cat,
        "top_false_negatives": fn_counts.to_dict(),
        "top_false_positives": fp_counts.to_dict(),
        "limits": [
            "Sur données synthétiques, les textes sont générés à partir de la même taxonomie : les scores du dictionnaire sont optimistes.",
            "Sur données réelles, annoter au moins 500 offres (Label Studio / Doccano) avant de conclure.",
            "Le dictionnaire ne détecte pas les compétences absentes de la taxonomie ; le modèle supervisé ne couvre que les compétences fréquentes.",
        ],
    }
    write_experiment("exp1_skill_extraction", payload, s)
    return payload
