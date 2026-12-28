"""Durée d'expérience professionnelle à partir du texte d'un CV français.

Deux lectures, toutes deux renvoyées à l'utilisateur :
- calculée : mois distincts couverts par les périodes de la rubrique « Expériences »
  (« Mars 2024 – Mai 2024 », « 03/2024 - 05/2024 », « 2019 - 2022 », « depuis ... à ce jour »),
  les chevauchements n'étant comptés qu'une fois et les études étant exclues ;
- déclarée : « 4 ans d'expérience », « près de trois ans d'expérience ».
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date

MOIS = {
    "janvier": 1, "janv": 1, "jan": 1, "fevrier": 2, "fevr": 2, "fev": 2, "mars": 3, "avril": 4, "avr": 4,
    "mai": 5, "juin": 6, "juillet": 7, "juil": 7, "aout": 8, "septembre": 9, "sept": 9, "sep": 9,
    "octobre": 10, "oct": 10, "novembre": 11, "nov": 11, "decembre": 12, "dec": 12,
}
NOMBRES = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8,
           "neuf": 9, "dix": 10, "douze": 12, "quinze": 15, "vingt": 20}

_MOIS = "|".join(sorted(MOIS, key=len, reverse=True))
_AN = r"(?:19|20)\d{2}"
_DATE = rf"(?:(?:\b(?:{_MOIS})\.?\s+|\b\d{{1,2}}\s*/\s*)?\b{_AN})\b"
_NOW = r"(?:present|aujourd'?\s?hui|ce jour|en cours|maintenant|actuel\w*|now|today)"
_PERIODE = re.compile(rf"({_DATE})(?:\s*(?:-|a|au|to|jusqu'a|jusqu'en)\s*(?:l')?({_DATE}|{_NOW}))?")
_DEPUIS = re.compile(rf"\bdepuis\s+(?:le\s+)?({_DATE})")
_DECLAREE = re.compile(rf"\b(\d{{1,2}}|{'|'.join(NOMBRES)})\s*\+?\s*(?:ans?|annees?)\s+d'\s?experiences?")

_TITRE_EXP = re.compile(r"^(?:mes |parcours et )?(?:experiences?|parcours)(?: professionnel(?:le)?s?)?$|^stages? et experiences?$")
_TITRE_AUTRE = re.compile(
    r"^(?:formations?|diplomes?|etudes|education|cursus|certifications?|competences?|langues?|loisirs|centres? d'interets?"
    r"|projets?(?: personnels?| academiques?)?|references?|je parle|qualites|profil|contact)\b")


@dataclass
class Experience:
    years: float  # valeur retenue par les modèles
    source: str  # dates | declaration | saisie | aucune
    months_from_dates: int
    declared_years: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def _norm(s: str) -> str:
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s.replace("\u2019", "'").lower())
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"[ \t\xa0]+", " ", s)


def _experience_lines(text: str) -> list[str]:
    """Lignes de la rubrique Expériences. Sans rubrique identifiable : tout sauf les autres rubriques."""
    kept: dict[str, list[str]] = {"exp": [], "none": []}
    section, found = "none", False
    for raw in text.split("\n"):
        line = _norm(raw).strip()
        title = line.strip(" :-•*#|")
        # un titre commence par une majuscule et n'est pas la fin d'une phrase coupée par le PDF (« projet. »)
        first = next((ch for ch in raw if ch.isalpha()), "")
        if 0 < len(title.split()) <= 5 and first.isupper() and not line.endswith(".") and not re.search(_AN, title):
            if _TITRE_EXP.match(title):
                # « Parcours professionnel » sert parfois de résumé : la vraie rubrique peut suivre
                section, found = "exp", True
                continue
            if _TITRE_AUTRE.match(title):
                section = "other"
                continue
        if section in kept:
            kept[section].append(line)
    return kept["exp"] if found else kept["none"]


def _month_index(token: str, end: bool, today: int) -> int:
    y = re.search(_AN, token)
    if not y:
        return today
    year, head = int(y.group()), token[: y.start()].strip(" ./")
    if head.isdigit():
        month = min(12, max(1, int(head)))
    else:
        month = MOIS.get(head, 12 if end else 1)
    return year * 12 + month - 1


def months_worked(text: str, today: date | None = None) -> int:
    ref = today or date.today()
    now = ref.year * 12 + ref.month - 1
    months: set[int] = set()
    for line in _experience_lines(text):
        for start in _DEPUIS.findall(line):
            months.update(range(_month_index(start, False, now), now + 1))
        for start, end in _PERIODE.findall(line):
            has_month = not re.fullmatch(_AN, start.strip())
            if not end and not has_month:
                continue  # année isolée : trop ambiguë pour être comptée
            a = _month_index(start, False, now)
            b = _month_index(end, True, now) if end else a
            if a <= b and b - a < 50 * 12:
                months.update(range(a, min(b, now) + 1))
    return len(months)


def declared_years(text: str) -> int | None:
    found = [int(x) if x.isdigit() else NOMBRES[x] for x in _DECLAREE.findall(_norm(text).replace("\n", " "))]
    return max(found) if found else None


def estimate_experience(text: str, override: float | None = None, today: date | None = None) -> Experience:
    """Priorité : valeur saisie, puis dates, puis durée déclarée."""
    months, declared = months_worked(text, today), declared_years(text)
    if override is not None:
        return Experience(float(override), "saisie", months, declared)
    if months:
        return Experience(round(months / 12, 1), "dates", months, declared)
    if declared is not None:
        return Experience(float(declared), "declaration", months, declared)
    return Experience(0.0, "aucune", 0, None)
