"""Extraction de compétences par dictionnaire (taxonomie + alias) avec gestion de la négation.

C'est la méthode de production par défaut : rapide, explicable et sans annotation.
L'expérience 1 la compare à des variantes (libellés exacts, sans négation) et à un
classifieur TF-IDF multi-label ; le script `scripts/train_camembert_ner.py` permet
d'ajouter un modèle CamemBERT dès qu'un corpus annoté existe.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from talentia.nlp.text import normalize_text, split_sentences

# Indices de négation (forme normalisée), avant et après la mention
_NEG_BEFORE = re.compile(
    r"(pas besoin d(e)?|pas necessaire|n est pas (requis|requise|necessaire|obligatoire|exige|exigee)"
    r"|aucune (connaissance|experience)|sans (connaissance|experience)|non requis|non requise)"
    r"[a-z0-9 ]{0,40}$"
)
_NEG_AFTER = re.compile(
    r"^[a-z0-9 ]{0,25}(n est pas (requis|requise|necessaire|obligatoire|exige|exigee)"
    r"|non (requis|requise|exige|exigee|obligatoire)|pas obligatoire|pas necessaire)"
)


# Expressions neutralisées avant le matching (faux positifs fréquents)
_BLOCK_CONTEXT = re.compile(
    r"\b(processus|cabinet|agence|entretiens?) de recrutement\b|\brecrutement en cours\b"
    r"|\btableaux? de bord\b|\bplanning de (la )?formation\b"
)


@dataclass(frozen=True)
class Skill:
    id: str
    label: str
    category: str
    aliases: tuple[str, ...]
    match_label: bool = True
    implies: tuple[str, ...] = ()  # compétences nécessairement acquises (Next.js -> React)


@dataclass(frozen=True)
class SkillMention:
    skill_id: str
    sentence_idx: int
    start: int
    end: int
    surface: str
    negated: bool


@lru_cache
def load_taxonomy() -> dict[str, Skill]:
    raw = json.loads(resources.files("talentia.resources").joinpath("skills_fr.json").read_text("utf-8"))
    return {
        e["id"]: Skill(
            id=e["id"],
            label=e["label"],
            category=e["category"],
            aliases=tuple(e.get("aliases", [])),
            match_label=e.get("match_label", True),
            implies=tuple(e.get("implies", [])),
        )
        for e in raw
    }


def implied_skills(skills: set[str]) -> set[str]:
    """Compétences déduites d'un profil (fermeture transitive de `implies`), hors compétences déjà citées.

    Utilisé pour les CV seulement : une offre qui cite Next.js n'exige pas explicitement JavaScript.
    """
    tax = load_taxonomy()
    seen, stack = set(skills), list(skills)
    while stack:
        sk = tax.get(stack.pop())
        for s in sk.implies if sk else ():
            if s not in seen:
                seen.add(s)
                stack.append(s)
    return seen - set(skills)


class SkillExtractor:
    """Extracteur de compétences.

    Paramètres
    ----------
    use_aliases : utilise les synonymes de la taxonomie (sinon libellés seuls).
    handle_negation : ignore les mentions niées (« X n'est pas requis »).
    """

    def __init__(self, use_aliases: bool = True, handle_negation: bool = True):
        self.taxonomy = load_taxonomy()
        self.use_aliases = use_aliases
        self.handle_negation = handle_negation
        term_to_id: dict[str, str] = {}
        for sk in self.taxonomy.values():
            terms = [sk.label] if sk.match_label else []
            if use_aliases:
                terms += list(sk.aliases)
            for t in terms:
                nt = normalize_text(t)
                if nt and nt not in term_to_id:
                    term_to_id[nt] = sk.id
        self.term_to_id = term_to_id
        alternation = "|".join(re.escape(t) for t in sorted(term_to_id, key=len, reverse=True))
        self._pattern = re.compile(rf"(?<![a-z0-9])({alternation})(?![a-z0-9])")

    def mentions(self, text: str | None) -> list[SkillMention]:
        out: list[SkillMention] = []
        for i, sent in enumerate(split_sentences(text)):
            ns = _BLOCK_CONTEXT.sub(lambda m: " " * len(m.group(0)), normalize_text(sent))
            for m in self._pattern.finditer(ns):
                negated = False
                if self.handle_negation:
                    negated = bool(_NEG_BEFORE.search(ns[: m.start()]) or _NEG_AFTER.search(ns[m.end():]))
                out.append(
                    SkillMention(self.term_to_id[m.group(1)], i, m.start(), m.end(), m.group(1), negated)
                )
        return out

    def extract(self, text: str | None) -> list[str]:
        """Identifiants des compétences affirmées (non niées), triés."""
        return sorted({m.skill_id for m in self.mentions(text) if not m.negated})

    def label(self, skill_id: str) -> str:
        sk = self.taxonomy.get(skill_id)
        return sk.label if sk else skill_id

    def category(self, skill_id: str) -> str:
        sk = self.taxonomy.get(skill_id)
        return sk.category if sk else "autre"


@lru_cache
def default_extractor() -> SkillExtractor:
    return SkillExtractor()
