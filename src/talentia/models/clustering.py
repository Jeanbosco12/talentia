"""Expérience 4 — Découvrir des familles de métiers à partir des compétences partagées.

Unité : intitulé de poste normalisé (>= `min_offers` offres). Représentation : profil de
compétences = part des offres de l'intitulé qui mentionnent chaque compétence technique.
Algorithmes : K-Means (k choisi par silhouette, distance cosinus via normalisation L2) et HDBSCAN.
Validation interne : silhouette. Validation externe : ARI vs le métier ROME majoritaire.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from talentia.config import Settings, get_settings
from talentia.models.common import save_artifact, write_experiment
from talentia.nlp.skills import load_taxonomy

log = logging.getLogger(__name__)


def title_skill_profiles(offers: pd.DataFrame, offer_skills: pd.DataFrame, min_offers: int = 15) -> tuple[pd.DataFrame, pd.Series]:
    tax = load_taxonomy()
    hard = offer_skills[offer_skills["skill_id"].map(lambda x: tax[x].category not in ("savoir_etre", "langue"))]
    d = hard.merge(offers[["offer_id", "title_norm"]], on="offer_id")
    n = offers.groupby("title_norm").size()
    keep = n[n >= min_offers].index
    prof = d[d["title_norm"].isin(keep)].groupby(["title_norm", "skill_id"]).size().unstack(fill_value=0)
    prof = prof.div(n.loc[prof.index], axis=0)
    major = offers[offers["title_norm"].isin(prof.index)].groupby("title_norm")["metier"].agg(lambda s: s.value_counts().index[0])
    return prof, major.loc[prof.index]


def run(offers: pd.DataFrame, offer_skills: pd.DataFrame, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    prof, major = title_skill_profiles(offers, offer_skills)
    X = normalize(prof.to_numpy())
    ks = range(3, min(25, len(prof) - 1))
    sil = {}
    models = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=s.random_seed).fit(X)
        sil[k] = float(silhouette_score(X, km.labels_, metric="cosine"))
        models[k] = km
    k_best = max(sil, key=sil.get)
    km = models[k_best]
    hdb = HDBSCAN(min_cluster_size=3, metric="euclidean", copy=True).fit(X)
    mask = hdb.labels_ >= 0
    hdb_sil = float(silhouette_score(X[mask], hdb.labels_[mask], metric="cosine")) if len(set(hdb.labels_[mask])) > 1 else float("nan")

    results = {
        "kmeans": {"k": int(k_best), "silhouette": round(sil[k_best], 4), "ARI_vs_metier": round(adjusted_rand_score(major, km.labels_), 4)},
        "hdbscan": {"n_clusters": int(len(set(hdb.labels_[mask]))), "noise_share": round(float(1 - mask.mean()), 4),
                    "silhouette_hors_bruit": round(hdb_sil, 4),
                    "ARI_vs_metier": round(adjusted_rand_score(major[mask], hdb.labels_[mask]), 4) if mask.any() else None},
    }
    tax = load_taxonomy()
    clusters = []
    for c in range(k_best):
        members = prof.index[km.labels_ == c]
        top = prof.loc[members].mean().sort_values(ascending=False).head(8)
        clusters.append({"cluster": c, "n_titles": int(len(members)), "titles": sorted(members.tolist())[:15],
                         "metiers_rome": major.loc[members].value_counts().to_dict(),
                         "top_skills": {tax[k].label: round(float(v), 3) for k, v in top.items()}})
    xy = PCA(n_components=2, random_state=s.random_seed).fit_transform(X)
    projection = pd.DataFrame({"title": prof.index, "x": xy[:, 0], "y": xy[:, 1], "cluster": km.labels_, "metier": major.values})
    save_artifact("job_clusters", {"assignments": dict(zip(prof.index, km.labels_.tolist(), strict=True)), "clusters": clusters,
                                   "projection": projection}, {"k": k_best, "silhouette": sil[k_best]}, s)
    payload = {"question": "Quelles familles de métiers émergent des compétences partagées ?",
               "n_titles": int(len(prof)), "silhouette_by_k": {int(k): round(v, 4) for k, v in sil.items()},
               "results": results, "clusters": clusters,
               "limits": ["La silhouette mesure la séparation géométrique, pas l'utilité métier : relire les familles avec des experts.",
                          "Les intitulés rares (< 15 offres) sont exclus ; les métiers hybrides restent difficiles à classer."]}
    write_experiment("exp4_clustering", payload, s)
    return payload
