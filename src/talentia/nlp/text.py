"""Normalisation de texte français (offres, CV, intitulés)."""

from __future__ import annotations

import html
import re
import unicodedata

_TAG_RE = re.compile(r"<[^>]+>")
_SPECIAL = [
    (re.compile(r"c\+\+", re.I), " cplusplus "),
    (re.compile(r"c#", re.I), " csharp "),
    (re.compile(r"\.net\b", re.I), " dotnet "),
    (re.compile(r"\bf#", re.I), " fsharp "),
]
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?;:\n•])\s+|\n+|\s[-–•]\s")

# Mentions de genre et suffixes contractuels fréquents dans les intitulés
_TITLE_NOISE = re.compile(
    r"\(?\b(h\s*/\s*f|f\s*/\s*h|h\s*-\s*f|f\s*-\s*h|homme\s*/\s*femme|e\s*s)\b\)?"
    r"|\b(cdi|cdd|interim|alternance|stage|temps plein|temps partiel)\b",
    re.I,
)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def clean_raw(text: str | None) -> str:
    """Nettoyage léger qui conserve la ponctuation (pour l'affichage et le découpage en phrases)."""
    if not text:
        return ""
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = text.replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def normalize_text(text: str | None) -> str:
    """Minuscules, sans accents ni ponctuation : forme canonique pour le matching."""
    if not text:
        return ""
    text = clean_raw(text)
    for pattern, repl in _SPECIAL:
        text = pattern.sub(repl, text)
    text = strip_accents(text.lower()).replace("'", " ").replace("’", " ")
    text = _NON_ALNUM.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str | None) -> list[str]:
    text = clean_raw(text)
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def normalize_title(title: str | None) -> str:
    """Intitulé de poste normalisé : sans mention H/F, contrat, ponctuation."""
    if not title:
        return ""
    t = strip_accents(clean_raw(title).lower())
    t = _TITLE_NOISE.sub(" ", t)
    t = re.sub(r"[^a-z0-9+#]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()
