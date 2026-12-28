"""Lecture d'un CV : expérience, compétences, intitulés, anonymisation."""

from datetime import date

import pandas as pd
import pytest

from talentia.nlp.experience import estimate_experience, months_worked
from talentia.nlp.skills import default_extractor, implied_skills
from talentia.nlp.titles import TitleMatcher
from talentia.services.candidate import anonymize

TODAY = date(2026, 12, 23)
CV = """Développeur Full-Stack avec près de trois ans d'expérience, supervision de 34 stagiaires.
EXPÉRIENCES PROFESSIONNELLES
Développeur | Octobre 2026 – Présent
Superviseur | Mai 2026 – Septembre 2026
Suivi de l'avancement du
projet.
Développeur | Janvier 2026 – Mars 2026
Développeur | Juillet 2025 – Janvier 2026
Développeur | Juillet 2024 – Septembre 2024
Développeur | Mars 2024 – Mai 2024
FORMATIONS
Master | Octobre 2024 – Juin 2026
CERTIFICATIONS
Codingame | 2022 - 2025"""


def test_experience_from_dates_counts_overlaps_once_and_skips_studies():
    e = estimate_experience(CV, today=TODAY)
    assert (e.months_from_dates, e.declared_years, e.source, e.years) == (23, 3, "dates", 1.9)


@pytest.mark.parametrize(("text", "months"), [
    ("Analyste 03/2024 - 05/2024", 3),
    ("Analyste depuis mars 2026", 10),
    ("Expériences\nAnalyste 2019 - 2021\nFormation\nMaster 2015 - 2017", 36),
    ("Diplômée en 2024", 0),
    ("Analyste, janv. 2025 à févr. 2025", 2),
])
def test_date_formats(text, months):
    assert months_worked(text, TODAY) == months


def test_declared_and_override():
    assert estimate_experience("Profil avec 4 ans d'expérience").years == 4
    assert estimate_experience(CV, override=5).source == "saisie"
    assert estimate_experience("Aucune date").source == "aucune"


def test_no_false_positive_on_people_supervision_nor_nosql():
    sk = default_extractor().extract("Supervision de 34 stagiaires. Bases NoSQL.")
    assert "monitoring" not in sk and "mongodb" not in sk and "nosql" in sk
    assert "monitoring" in default_extractor().extract("Monitoring Prometheus")


def test_modern_web_stack_and_implied_skills():
    sk = set(default_extractor().extract("Next.js, Nest.js, GraphQL, TailwindCSS, PostgreSQL, n8n"))
    assert {"nextjs", "nestjs", "graphql", "tailwind", "postgresql", "automatisation"} <= sk
    assert {"react", "javascript", "nodejs", "sql", "html_css"} <= implied_skills(sk)


def test_title_matcher_prefers_written_job_title():
    offers = pd.DataFrame({"title_norm": ["developpeur full stack"] * 5 + ["data scientist"] * 5,
                           "appellation": ["Développeur Full Stack"] * 5 + ["Data Scientist"] * 5,
                           "metier": ["Développeur Full-Stack"] * 5 + ["Data Scientist"] * 5})
    s = TitleMatcher.from_offers(offers).scores("Développeur FullStack\nData Scientist | Octobre 2026")
    assert s["Développeur Full-Stack"] == pytest.approx(0.75)


@pytest.mark.parametrize("secret", ["+261 38 56 690 95", "06 12 34 56 78", "+33 6 12 34 56 78", "a.b@example.com", "https://github.com/quelquun"])
def test_anonymize(secret):
    assert secret not in anonymize(f"Contact : {secret} (WhatsApp)") and "2024" in anonymize("Mars 2024 - Mai 2024")
