"""Repérage des intitulés de poste cités dans un CV.

Le classifieur de métier est entraîné sur des offres : appliqué à un CV, il se laisse guider par la
liste de compétences. Or un candidat écrit presque toujours son métier (« Développeur Full-Stack »).
On cherche donc dans le CV les intitulés observés dans les offres, avec un poids plus fort pour
l'accroche, et on combine ce signal au classifieur (voir `services/candidate.py`).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import pandas as pd

from talentia.nlp.text import clean_raw, normalize_text, normalize_title

HEADLINE_WEIGHT = 3.0  # ligne courte sans date : accroche du CV
_DATE_HINT = re.compile(r"(19|20)\d{2}|\|")


def _canon(text: str) -> str:
    t = normalize_text(text)
    t = re.sub(r"\bfullstack\b", "full stack", t)
    t = re.sub(r"\bbackend\b", "back end", t)
    t = re.sub(r"\bfrontend\b", "front end", t)
    return re.sub(r"\bdeveloppeuse\b", "developpeur", t)


class TitleMatcher:
    def __init__(self, title_to_metier: dict[str, str]):
        self.title_to_metier = title_to_metier
        alt = "|".join(re.escape(t) for t in sorted(title_to_metier, key=len, reverse=True))
        self._re = re.compile(rf"(?<![a-z0-9])({alt})(?![a-z0-9])") if alt else None

    @classmethod
    def from_offers(cls, offers: pd.DataFrame, min_count: int = 3, purity: float = 0.6) -> TitleMatcher:
        """Garde les intitulés d'au moins deux mots, fréquents et rattachés à un métier dominant."""
        counts: dict[str, Counter] = defaultdict(Counter)
        pairs = [((m, m), n) for m, n in offers["metier"].value_counts().items()]
        for col in ("title_norm", "appellation"):
            pairs += list(offers.groupby([col, "metier"]).size().items())
        for (title, metier), n in pairs:
            for part in str(title).split(" / "):
                counts[_canon(normalize_title(part))][metier] += int(n)
        out = {}
        for t, c in counts.items():
            m, n = c.most_common(1)[0]
            total = sum(c.values())
            if len(t.split()) >= 2 and total >= min_count and n / total >= purity:
                out[t] = m
        return cls(out)

    def scores(self, text: str) -> dict[str, float]:
        """Poids relatif de chaque métier d'après les intitulés cités (somme = 1, vide si aucun)."""
        if self._re is None:
            return {}
        w: Counter = Counter()
        for line in clean_raw(text).split("\n"):
            weight = HEADLINE_WEIGHT if len(line.split()) <= 8 and not _DATE_HINT.search(line) else 1.0
            for m in self._re.findall(_canon(line)):
                w[self.title_to_metier[m]] += weight
        total = sum(w.values())
        return {k: v / total for k, v in w.most_common()} if total else {}
