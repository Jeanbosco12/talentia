"""AI Market Analyst : assistant RAG sur les données collectées.

Corpus indexé :
  - fiches statistiques par métier et par compétence (calculées, donc chiffrées et à jour) ;
  - offres récentes (titre, entreprise, lieu, date, extrait).
Récupération : TF-IDF (mots + n-grammes) avec bonus pour les entités détectées dans la
question (métiers, compétences). Génération : LLM Anthropic si ANTHROPIC_API_KEY est défini,
sinon réponse extractive (fiches pertinentes) — l'assistant fonctionne donc sans LLM.
Chaque réponse renvoie ses sources ; le LLM a pour consigne de ne rien affirmer hors sources.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from talentia.config import Settings, get_settings
from talentia.models.common import save_artifact
from talentia.nlp.skills import default_extractor
from talentia.nlp.text import normalize_text
from talentia.services.market import MarketAnalytics

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """Tu es TALENTIA, analyste du marché de l'emploi en France.
Réponds en français, de façon concise et structurée, UNIQUEMENT à partir des sources fournies.
Cite chaque chiffre avec sa source entre crochets, par exemple [S2]. Indique la période couverte.
Si les sources ne permettent pas de répondre, dis-le clairement et propose une question plus précise.
Ne présente jamais une tendance ou une prévision comme une certitude."""


@dataclass
class Doc:
    doc_id: str
    kind: str  # fiche_metier | fiche_competence | offre
    title: str
    text: str
    ref: str  # métier / compétence / identifiant d'offre


class MarketAssistant:
    def __init__(self, docs: list[Doc], metiers: list[str]):
        self.docs = docs
        self.metiers = metiers
        self._metier_norm = {normalize_text(m): m for m in metiers}
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, strip_accents="unicode", max_features=150000)
        self.X = self.vectorizer.fit_transform([d.title + " " + d.text for d in docs])
        self.kind = np.array([d.kind for d in docs])
        self.ref = np.array([d.ref for d in docs])

    @classmethod
    def build(cls, market: MarketAnalytics, n_offers: int = 20000) -> MarketAssistant:
        docs: list[Doc] = []
        metiers = market.offers["metier"].value_counts()
        metiers = metiers[metiers >= 20].index.tolist()
        for m in metiers:
            t = market.metier_sheet(m)
            if t:
                docs.append(Doc(f"metier:{m}", "fiche_metier", f"Fiche métier {m}", t, m))
        for sid in market.skills["skill_id"].value_counts().head(120).index:
            t = market.skill_sheet(sid)
            if t:
                docs.append(Doc(f"skill:{sid}", "fiche_competence", f"Fiche compétence {market._label(sid)}", t, sid))
        recent = market.offers.sort_values("created_at", ascending=False).head(n_offers)
        for r in recent.itertuples():
            docs.append(Doc(f"offre:{r.offer_id}", "offre", r.title,
                            f"{r.title} — {r.company or 'entreprise non précisée'} — {r.location} — publiée le {r.created_at.date()}. {r.description[:600]}",
                            r.offer_id))
        return cls(docs, metiers)

    # ---- récupération --------------------------------------------------------------
    def detect(self, question: str) -> tuple[list[str], list[str]]:
        q = normalize_text(question)
        metiers = [m for n, m in self._metier_norm.items() if n and n in q]
        skills = default_extractor().extract(question)
        return metiers, skills

    def retrieve(self, question: str, k: int = 6) -> list[Doc]:
        metiers, skills = self.detect(question)
        sims = (self.X @ self.vectorizer.transform([question]).T).toarray().ravel()
        sims = sims + np.where(self.kind == "fiche_metier", 0.15, 0) + np.where(self.kind == "fiche_competence", 0.05, 0)
        sims = sims + np.isin(self.ref, metiers) * 1.0 + np.isin(self.ref, skills) * 0.6
        order = np.argsort(-sims)
        out, n_offers = [], 0
        for i in order:
            if self.docs[i].kind == "offre":
                if n_offers >= 2:
                    continue
                n_offers += 1
            out.append(self.docs[i])
            if len(out) >= k:
                break
        return out

    # ---- génération ----------------------------------------------------------------
    def ask(self, question: str, settings: Settings | None = None, k: int = 6) -> dict:
        s = settings or get_settings()
        docs = self.retrieve(question, k)
        sources = [{"id": f"S{i + 1}", "doc_id": d.doc_id, "kind": d.kind, "title": d.title} for i, d in enumerate(docs)]
        context = "\n\n".join(f"[S{i + 1}] {d.title}\n{d.text}" for i, d in enumerate(docs))
        if s.anthropic_api_key:
            try:
                answer = self._llm(question, context, s)
                return {"answer": answer, "mode": "llm", "model": s.llm_model, "sources": sources}
            except Exception as e:  # repli extractif si l'API échoue
                log.warning("Appel LLM en échec (%s) : réponse extractive", e)
        asked = {x for found in self.detect(question) for x in found}
        sheets = [d for d in docs if d.kind != "offre" and (not asked or d.ref in asked)][:2] or docs[:2]
        answer = "Voici les éléments trouvés dans les données (mode sans LLM) :\n\n" + "\n\n".join(
            f"[S{docs.index(d) + 1}] {d.text}" for d in sheets)
        return {"answer": answer, "mode": "extractif", "model": None, "sources": sources}

    @staticmethod
    def _llm(question: str, context: str, s: Settings) -> str:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": s.anthropic_api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": s.llm_model, "max_tokens": s.llm_max_tokens, "system": SYSTEM_PROMPT,
                  "messages": [{"role": "user", "content": f"Sources :\n{context}\n\nQuestion : {question}"}]},
            timeout=60.0,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")


def build_and_save(offers: pd.DataFrame, offer_skills: pd.DataFrame, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    assistant = MarketAssistant.build(MarketAnalytics(offers, offer_skills))
    counts = pd.Series([d.kind for d in assistant.docs]).value_counts().to_dict()
    save_artifact("assistant_index", assistant, {"n_docs": len(assistant.docs), "by_kind": counts}, s)
    return {"n_docs": len(assistant.docs), "by_kind": counts}
