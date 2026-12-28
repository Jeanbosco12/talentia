"""Matching CV ↔ offres : recherche en deux étages + Learning to Rank + explications SHAP.

Étage 1 (rappel) : similarité lexicale (TF-IDF) et sémantique (embeddings Sentence-Transformers
si installés, sinon LSA = TF-IDF + SVD) sur les offres récentes.
Étage 2 (précision) : LightGBM LambdaRank sur des variables interprétables
(similarités, couverture des compétences, écart d'expérience, région).

Expérience 5 : lexical vs sémantique vs compétences vs hybride vs LTR (Precision@K, Recall@K, NDCG@K).
Expérience 6 : explicabilité du score de compatibilité avec SHAP.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import normalize

from talentia.config import Settings, get_settings
from talentia.models.common import (
    bootstrap_ci,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    save_artifact,
    write_experiment,
)
from talentia.nlp.skills import default_extractor, load_taxonomy

log = logging.getLogger(__name__)

FEATURES = ["tfidf_cos", "semantic_cos", "skill_coverage", "skill_jaccard", "n_matched", "n_missing",
            "exp_gap", "exp_over", "same_region"]
FEATURE_LABELS = {
    "tfidf_cos": "Similarité lexicale CV/offre", "semantic_cos": "Similarité sémantique CV/offre",
    "skill_coverage": "Part des compétences de l'offre couvertes", "skill_jaccard": "Recouvrement des compétences",
    "n_matched": "Nombre de compétences en commun", "n_missing": "Nombre de compétences manquantes",
    "exp_gap": "Expérience manquante (années)", "exp_over": "Expérience au-delà du requis (années)",
    "same_region": "Même région",
}
_SOFT = {k for k, v in load_taxonomy().items() if v.category in ("savoir_etre",)}


def _hard(skills) -> set[str]:
    return {s for s in skills if s not in _SOFT}


class SemanticEncoder:
    """Embeddings Sentence-Transformers si disponibles, sinon LSA (proxy sémantique)."""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", n_components: int = 150, seed: int = 42):
        self.model_name = model_name
        self.kind = "lsa"
        self._st = None
        try:  # pragma: no cover - dépend d'une installation lourde
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(model_name)
            self.kind = "sentence_transformers"
        except Exception:
            self.svd = TruncatedSVD(n_components=n_components, random_state=seed)

    def fit(self, tfidf_matrix):
        if self.kind == "lsa":
            self.svd.fit(tfidf_matrix)
        return self

    def encode(self, texts: list[str], tfidf_matrix=None) -> np.ndarray:
        if self.kind == "sentence_transformers":  # pragma: no cover
            return self._st.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return normalize(self.svd.transform(tfidf_matrix))

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_st"] = None  # le modèle ST est rechargé à la volée
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        if self.kind == "sentence_transformers":  # pragma: no cover
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(self.model_name)


@dataclass
class Candidate:
    text: str
    skills: set[str]
    years: float = 0.0
    region: str | None = None


@dataclass
class OfferIndex:
    """Index des offres : matrices TF-IDF / sémantiques + métadonnées."""

    offers: pd.DataFrame
    vectorizer: TfidfVectorizer
    encoder: SemanticEncoder
    X_tfidf: object = None
    X_sem: np.ndarray | None = None
    skills: list[set[str]] = field(default_factory=list)

    @classmethod
    def build(cls, offers: pd.DataFrame, offer_skills: pd.DataFrame, seed: int = 42) -> OfferIndex:
        offers = offers.reset_index(drop=True)
        texts = (offers["title"] + ". " + offers["description"]).tolist()
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True, strip_accents="unicode")
        X = vec.fit_transform(texts)
        enc = SemanticEncoder(seed=seed).fit(X)
        X_sem = enc.encode(texts, X)
        sk = offer_skills.groupby("offer_id")["skill_id"].apply(set)
        skills = [_hard(sk.get(o, set())) for o in offers["offer_id"]]
        cols = ["offer_id", "title", "metier", "company", "location", "region", "experience_years", "created_at", "salary_annual", "contract_type"]
        return cls(offers[cols].copy(), vec, enc, X, X_sem, skills)

    def encode_candidate(self, c: Candidate):
        x = self.vectorizer.transform([c.text])
        return x, self.encoder.encode([c.text], x)

    def features(self, c: Candidate, idx: np.ndarray, cand_vecs=None) -> pd.DataFrame:
        x, e = cand_vecs if cand_vecs is not None else self.encode_candidate(c)
        tf = (self.X_tfidf[idx] @ x.T).toarray().ravel()
        sem = self.X_sem[idx] @ e.ravel()
        cs = _hard(c.skills)
        rows = []
        oy = self.offers["experience_years"].to_numpy()
        reg = self.offers["region"].to_numpy()
        for k, i in enumerate(idx):
            osk = self.skills[i]
            inter = len(cs & osk)
            union = len(cs | osk)
            req = oy[i] if not np.isnan(oy[i]) else 0.0
            rows.append((tf[k], sem[k], inter / len(osk) if osk else 0.0, inter / union if union else 0.0,
                         inter, len(osk - cs), max(0.0, req - c.years), max(0.0, c.years - req),
                         float(c.region is not None and c.region == reg[i])))
        return pd.DataFrame(rows, columns=FEATURES)

    def retrieve(self, c: Candidate, k: int = 300, recent_days: int | None = 90) -> tuple[np.ndarray, tuple]:
        vecs = self.encode_candidate(c)
        x, e = vecs
        score = 0.5 * (self.X_tfidf @ x.T).toarray().ravel() + 0.5 * (self.X_sem @ e.ravel())
        if recent_days:
            recent = self.offers["created_at"] >= self.offers["created_at"].max() - pd.Timedelta(days=recent_days)
            score = np.where(recent.to_numpy(), score, -np.inf)
        k = min(k, int(np.isfinite(score).sum()))
        idx = np.argpartition(-score, k - 1)[:k]
        return idx[np.argsort(-score[idx])], vecs


def hybrid_score(F: pd.DataFrame) -> np.ndarray:
    """Score heuristique (utilisé si aucun ranker n'a pu être entraîné)."""
    return (0.3 * F["tfidf_cos"] + 0.3 * F["semantic_cos"] + 0.4 * F["skill_coverage"] - 0.05 * F["exp_gap"]).to_numpy()


HYBRID_MAX = 0.7  # valeur atteinte en pratique par une offre parfaitement couverte


class JobMatcher:
    """`calibrator` : régression logistique qui convertit le score du ranker en probabilité que l'offre
    soit « très pertinente ». Le score affiché est donc absolu : 60 veut dire la même chose pour deux CV."""

    def __init__(self, index: OfferIndex, ranker=None, calibrator: LogisticRegression | None = None):
        self.index = index
        self.ranker = ranker
        self.calibrator = calibrator
        self._explainer = None

    def _score_100(self, raw: np.ndarray) -> np.ndarray:
        if self.ranker is not None and self.calibrator is not None:
            return 100 * self.calibrator.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]
        return 100 * np.clip(raw / HYBRID_MAX, 0, 1)

    def _explainer_get(self):
        if self._explainer is None and self.ranker is not None:
            import shap

            self._explainer = shap.TreeExplainer(self.ranker.booster_)
        return self._explainer

    def match(self, c: Candidate, top_k: int = 10, recent_days: int | None = 90, explain: bool = True) -> list[dict]:
        idx, vecs = self.index.retrieve(c, k=300, recent_days=recent_days)
        F = self.index.features(c, idx, vecs)
        raw = self.ranker.predict(F[FEATURES]) if self.ranker is not None else hybrid_score(F)
        order = np.argsort(-raw)[:top_k]
        scores = self._score_100(raw)
        ex = default_extractor()
        mine = _hard(c.skills)
        out = []
        shap_vals = None
        if explain and self.ranker is not None:
            shap_vals = self._explainer_get().shap_values(F.iloc[order][FEATURES])
        for rank, j in enumerate(order):
            i = idx[j]
            o = self.index.offers.iloc[i]
            osk = self.index.skills[i]
            item = {
                "offer_id": o["offer_id"], "title": o["title"], "metier": o["metier"], "company": o["company"],
                "location": o["location"], "contract_type": o["contract_type"],
                "created_at": str(o["created_at"].date()),
                "salary_annual": None if pd.isna(o["salary_annual"]) else round(float(o["salary_annual"])),
                "experience_years": None if pd.isna(o["experience_years"]) else float(o["experience_years"]),
                "score": round(float(scores[j]), 1),
                "skill_coverage": round(float(F.iloc[j]["skill_coverage"]), 3),
                "matched_skills": sorted((ex.label(k) for k in mine & osk), key=str.lower),
                "missing_skills": sorted((ex.label(k) for k in osk - mine), key=str.lower),
            }
            if shap_vals is not None:
                contrib = sorted(zip(FEATURES, shap_vals[rank], F.iloc[j][FEATURES], strict=True), key=lambda t: -abs(t[1]))
                item["explanation"] = [{"feature": f, "label": FEATURE_LABELS[f], "value": round(float(v), 3),
                                        "contribution": round(float(s), 4)} for f, s, v in contrib[:5]]
            out.append(item)
        return out


# --------------------------------------------------------------------------------------
# Expérience 5 & 6
# --------------------------------------------------------------------------------------


def _load_cvs(settings: Settings) -> pd.DataFrame:
    p = settings.raw_dir / "synthetic_cvs.jsonl"
    if not p.exists():
        raise FileNotFoundError("Aucun CV d'évaluation (data/raw/synthetic_cvs.jsonl). Lancez `talentia synth`.")
    return pd.read_json(p, lines=True)


def _gold_relevance(cv: pd.Series, offers: pd.DataFrame, gold_sk: list[set[str]], gold_family: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Pertinence de référence (0/1/2) définie sur la vérité terrain du générateur.
    2 = même métier, >= 50 % des compétences techniques de l'offre couvertes, expérience suffisante (tolérance 1 an)
    1 = même métier ; 0 = autre métier.
    Sur données réelles : remplacer par des jugements humains (data/external/matching_judgments.csv)."""
    cs = _hard(cv["skills"])
    rel = np.zeros(len(offers), dtype=int)
    same = gold_family == cv["family"]
    for i in np.where(same)[0]:
        osk = gold_sk[i]
        cov = len(cs & osk) / len(osk) if osk else 1.0
        rel[i] = 2 if (cov >= 0.5 and years[i] <= cv["years"] + 1) else 1
    return rel


def run(offers: pd.DataFrame, offer_skills: pd.DataFrame, settings: Settings | None = None,
        pool_size: int = 200, n_same: int = 25, k: int = 10) -> dict:
    import lightgbm as lgb
    import shap

    s = settings or get_settings()
    rng = np.random.default_rng(s.random_seed)
    cvs = _load_cvs(s)
    truth = pd.read_json(s.raw_dir / "synthetic_offers_truth.jsonl", lines=True).set_index("id")

    # pool d'évaluation = offres de la période de test (jamais vues à la construction de l'index d'évaluation)
    cutoff = offers["created_at"].max() - pd.Timedelta(weeks=s.test_period_weeks)
    hist, recent = offers[offers["created_at"] <= cutoff], offers[offers["created_at"] > cutoff].reset_index(drop=True)
    idx_eval = OfferIndex.build(pd.concat([hist.tail(15000), recent], ignore_index=True), offer_skills, s.random_seed)
    off = idx_eval.offers
    pos_recent = np.where(off["created_at"] > cutoff)[0]
    gold_family = truth.loc[off["offer_id"], "family"].to_numpy()
    gold_sk = [_hard(x) for x in truth.loc[off["offer_id"], "skills"]]
    years = off["experience_years"].fillna(0).to_numpy()

    ex = default_extractor()
    cvs = cvs.sample(frac=1, random_state=s.random_seed).reset_index(drop=True)
    n_train, n_cal = int(0.6 * len(cvs)), int(0.15 * len(cvs))  # train / calibration du score / test
    rows = []
    for ci, cv in cvs.iterrows():
        cand = Candidate(cv["text"], set(ex.extract(cv["text"])), float(cv["years"]), None)
        same = pos_recent[gold_family[pos_recent] == cv["family"]]
        other = pos_recent[gold_family[pos_recent] != cv["family"]]
        pool = np.concatenate([rng.choice(same, min(n_same, len(same)), replace=False),
                               rng.choice(other, pool_size - min(n_same, len(same)), replace=False)])
        F = idx_eval.features(cand, pool)
        F["rel"] = _gold_relevance(cv, off.iloc[pool], [gold_sk[i] for i in pool], gold_family[pool], years[pool])
        F["qid"] = ci
        F["split"] = "train" if ci < n_train else "calib" if ci < n_train + n_cal else "test"
        rows.append(F)
    D = pd.concat(rows, ignore_index=True)
    tr, te = D[D["split"] == "train"], D[D["split"] == "test"]

    ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31,
                            min_child_samples=50, random_state=s.random_seed, verbose=-1)
    ranker.fit(tr[FEATURES], tr["rel"], group=tr.groupby("qid", sort=False).size().to_numpy())
    te = te.copy()
    te["ltr"] = ranker.predict(te[FEATURES])
    te["hybrid"] = hybrid_score(te)
    ca = D[D["split"] == "calib"]
    calibrator = LogisticRegression(C=1e6).fit(ranker.predict(ca[FEATURES]).reshape(-1, 1), (ca["rel"] == 2).astype(int))
    prob, strong = calibrator.predict_proba(te[["ltr"]].to_numpy())[:, 1], (te["rel"] == 2).astype(int).to_numpy()
    bins = np.clip((prob * 10).astype(int), 0, 9)
    calibration = {"brier": round(float(brier_score_loss(strong, prob)), 4),
                   "brier_taux_de_base": round(float(brier_score_loss(strong, np.full(len(strong), strong.mean()))), 4),
                   "bins": [{"score_moyen": round(float(prob[bins == b].mean()), 3), "taux_observe": round(float(strong[bins == b].mean()), 3),
                             "n": int((bins == b).sum())} for b in range(10) if (bins == b).any()]}

    methods = {"lexical_tfidf": "tfidf_cos", f"semantique_{idx_eval.encoder.kind}": "semantic_cos",
               "competences_couverture": "skill_coverage", "hybride_heuristique": "hybrid", "learning_to_rank": "ltr"}
    results = {}
    for name, col in methods.items():
        p, r, n = [], [], []
        for _, g in te.groupby("qid"):
            rel = g.sort_values(col, ascending=False)["rel"].to_numpy()
            n_rel = int((g["rel"] > 0).sum())
            p.append(precision_at_k(rel, k))
            r.append(recall_at_k(rel, k, n_rel))
            n.append(ndcg_at_k(rel, k))
        lo, hi = bootstrap_ci(np.array(n), seed=s.random_seed)
        results[name] = {f"precision@{k}": round(float(np.mean(p)), 4), f"recall@{k}": round(float(np.nanmean(r)), 4),
                         f"ndcg@{k}": round(float(np.mean(n)), 4), f"ndcg@{k}_ic95": [round(lo, 4), round(hi, 4)]}
        log.info("matching %s : %s", name, results[name])

    # --- Expérience 6 : SHAP ---
    explainer = shap.TreeExplainer(ranker.booster_)
    sample = te.sample(min(5000, len(te)), random_state=s.random_seed)
    sv = explainer.shap_values(sample[FEATURES])
    global_imp = dict(sorted(((f, round(float(np.abs(sv[:, i]).mean()), 4)) for i, f in enumerate(FEATURES)), key=lambda t: -t[1]))
    q = te["qid"].iloc[0]
    g = te[te["qid"] == q].sort_values("ltr", ascending=False).head(3)
    ex_sv = explainer.shap_values(g[FEATURES])
    examples = [{"rank": int(i + 1), "relevance_gold": int(g.iloc[i]["rel"]),
                 "contributions": {f: round(float(ex_sv[i, j]), 4) for j, f in enumerate(FEATURES)}} for i in range(len(g))]

    # --- modèle de production : index sur toutes les offres + ranker ---
    full_index = OfferIndex.build(offers, offer_skills, s.random_seed)
    matcher = JobMatcher(full_index, ranker, calibrator)
    save_artifact("matcher", matcher, {"ranker": "LGBMRanker(lambdarank)", "semantic_encoder": full_index.encoder.kind,
                                       "features": FEATURES, "test_metrics": results["learning_to_rank"],
                                       "label_source": "pertinence synthétique (règle documentée)"}, s)
    payload = {
        "question": "Le matching sémantique et le Learning to Rank font-ils mieux que le matching lexical ?",
        "protocol": {"n_cv_train": int(n_train), "n_cv_calibration": int(n_cal), "n_cv_test": int(len(cvs) - n_train - n_cal), "pool_par_cv": pool_size,
                     "offres_meme_metier_par_pool": n_same, "pool": "offres de la période de test", "k": k,
                     "pertinence": "2 = même métier + couverture >= 50 % + expérience suffisante ; 1 = même métier ; 0 sinon"},
        "results": results, "calibration": calibration,
        "best_method": max(results, key=lambda m: results[m][f"ndcg@{k}"]),
        "exp6_shap": {"global_mean_abs_shap": global_imp, "feature_labels": FEATURE_LABELS, "example_top3": examples},
        "limits": [
            "La pertinence de référence est une règle définie sur les données synthétiques : le LTR peut l'apprendre plus facilement qu'un jugement humain.",
            "Sur données réelles, collecter des jugements de pertinence (recruteurs) ou des signaux implicites (candidatures) avant de conclure.",
            "Les explications SHAP décrivent le modèle, pas la causalité ; elles ne garantissent pas l'absence de biais.",
        ],
    }
    write_experiment("exp5_6_matching_shap", payload, s)
    return payload


def load_judgments(settings: Settings) -> pd.DataFrame | None:
    p = settings.data_dir / "external" / "matching_judgments.csv"
    return pd.read_csv(p, sep=";") if p.exists() else None


__all__ = ["Candidate", "JobMatcher", "OfferIndex", "run", "FEATURE_LABELS", "load_judgments"]
