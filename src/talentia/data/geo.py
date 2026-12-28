"""Référentiel géographique : département -> région (découpage 2016)."""

from __future__ import annotations

import re

_REGIONS: dict[str, list[str]] = {
    "Auvergne-Rhône-Alpes": ["01", "03", "07", "15", "26", "38", "42", "43", "63", "69", "73", "74"],
    "Bourgogne-Franche-Comté": ["21", "25", "39", "58", "70", "71", "89", "90"],
    "Bretagne": ["22", "29", "35", "56"],
    "Centre-Val de Loire": ["18", "28", "36", "37", "41", "45"],
    "Corse": ["2A", "2B"],
    "Grand Est": ["08", "10", "51", "52", "54", "55", "57", "67", "68", "88"],
    "Hauts-de-France": ["02", "59", "60", "62", "80"],
    "Île-de-France": ["75", "77", "78", "91", "92", "93", "94", "95"],
    "Normandie": ["14", "27", "50", "61", "76"],
    "Nouvelle-Aquitaine": ["16", "17", "19", "23", "24", "33", "40", "47", "64", "79", "86", "87"],
    "Occitanie": ["09", "11", "12", "30", "31", "32", "34", "46", "48", "65", "66", "81", "82"],
    "Pays de la Loire": ["44", "49", "53", "72", "85"],
    "Provence-Alpes-Côte d'Azur": ["04", "05", "06", "13", "83", "84"],
    "Guadeloupe": ["971"],
    "Martinique": ["972"],
    "Guyane": ["973"],
    "La Réunion": ["974"],
    "Mayotte": ["976"],
}

DEPT_TO_REGION: dict[str, str] = {d: r for r, depts in _REGIONS.items() for d in depts}
REGIONS: list[str] = list(_REGIONS)

_DEPT_RE = re.compile(r"^\s*(97[1-6]|2[AB]|\d{2})\b", re.IGNORECASE)


def dept_from_libelle(libelle: str | None) -> str | None:
    """Extrait le code département d'un libellé France Travail du type « 75 - Paris 15e »."""
    if not libelle:
        return None
    m = _DEPT_RE.match(libelle)
    return m.group(1).upper() if m else None


def region_from_dept(dept: str | None) -> str | None:
    if not dept:
        return None
    return DEPT_TO_REGION.get(dept.upper())
