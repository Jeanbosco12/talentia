"""Générateur de données synthétiques réalistes (offres + CV).

Objectifs :
- faire tourner toute la chaîne sans identifiants API ni données personnelles ;
- fournir une *vérité terrain connue* (compétences réellement insérées, famille métier,
  salaire latent) pour tester les pipelines et les métriques.

Les offres sont produites au **même format JSON que l'API Offres d'emploi v2 de
France Travail**, si bien que l'ETL est identique pour les données réelles et synthétiques.

ATTENTION : les résultats obtenus sur ces données valident le code et le protocole,
pas des conclusions sur le marché réel. Les codes ROME sont préfixés « SYN- » pour
éviter toute confusion avec le référentiel officiel.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from talentia.nlp.skills import load_taxonomy

# --------------------------------------------------------------------------------------
# Paramètres métiers
# --------------------------------------------------------------------------------------


@dataclass
class Family:
    name: str
    rome: str
    titles: list[str]
    core: dict[str, float]  # compétence -> probabilité d'apparition
    optional: list[str]
    salary_base: float  # salaire annuel brut débutant (EUR)
    salary_per_year: float
    salary_cap: float
    weight: float  # volume relatif d'offres
    growth: float  # croissance annuelle du volume
    tech: bool = True
    season: str = "standard"
    qualification: str = "Cadre"
    education: list[str] = field(default_factory=lambda: ["Bac+5 et plus ou équivalents", "Bac+3, Bac+4 ou équivalents"])
    english_p: float = 0.4
    sectors: list[str] = field(default_factory=lambda: ["Conseil en systèmes et logiciels informatiques", "Programmation informatique", "Activités des sièges sociaux", "Banque", "Assurance"])


FAMILIES: list[Family] = [
    Family("Data Analyst", "SYN-01", ["Data Analyst", "Analyste de données", "Data Analyst BI", "Chargé d'études statistiques", "Business Data Analyst"],
           {"sql": .85, "excel": .6, "power_bi": .55, "python": .5, "statistiques": .45, "tableau": .25, "data_viz": .35, "looker": .1, "sas": .15},
           ["dbt", "etl", "data_quality", "google_analytics", "r_lang", "vba", "snowflake", "gcp"], 32000, 2300, 62000, 1.0, 0.10),
    Family("Data Scientist", "SYN-02", ["Data Scientist", "Data Scientist Senior", "Scientifique des données", "Data Scientist NLP", "Data Scientist Machine Learning"],
           {"python": .9, "machine_learning": .8, "sql": .6, "statistiques": .55, "scikit_learn": .45, "deep_learning": .3, "pandas": .35, "xgboost": .2, "time_series": .15, "nlp": .2, "llm": .1},
           ["pytorch", "tensorflow", "spark", "mlops", "docker", "aws", "gcp", "git", "computer_vision", "r_lang"], 40000, 2800, 80000, 0.75, 0.12),
    Family("Data Engineer", "SYN-03", ["Data Engineer", "Ingénieur Data", "Ingénieur Big Data", "Data Engineer Cloud", "Analytics Engineer"],
           {"python": .8, "sql": .8, "spark": .5, "airflow": .4, "etl": .45, "aws": .3, "gcp": .25, "azure": .25, "docker": .35, "hadoop": .25, "kafka": .25, "dbt": .2, "data_modeling": .3},
           ["kubernetes", "terraform", "scala", "snowflake", "ci_cd", "git", "postgresql", "data_quality"], 40000, 2700, 78000, 0.7, 0.14),
    Family("Ingénieur IA", "SYN-04", ["Ingénieur IA", "Machine Learning Engineer", "ML Engineer", "Ingénieur en intelligence artificielle", "AI Engineer"],
           {"python": .9, "machine_learning": .7, "deep_learning": .5, "pytorch": .4, "mlops": .4, "docker": .45, "llm": .3, "nlp": .3, "rag": .1, "kubernetes": .25, "api_rest": .3},
           ["tensorflow", "aws", "gcp", "azure", "fastapi", "langchain", "vector_db", "git", "ci_cd", "computer_vision", "prompt_engineering"], 42000, 3000, 85000, 0.45, 0.25),
    Family("Développeur Back-end", "SYN-05", ["Développeur Back-end", "Développeur Python", "Développeur Java", "Développeur API", "Ingénieur logiciel"],
           {"git": .6, "api_rest": .55, "sql": .45, "python": .35, "java": .35, "docker": .35, "tests_auto": .3, "spring": .2, "django": .15, "nodejs": .2, "postgresql": .3, "agile_scrum": .35},
           ["javascript", "typescript", "nestjs", "graphql", "microservices", "kubernetes", "ci_cd", "linux", "php", "csharp", "golang", "mongodb", "aws"], 35000, 2500, 70000, 1.1, 0.04),
    Family("Développeur Front-end", "SYN-06", ["Développeur Front-end", "Développeur React", "Développeur Web", "Intégrateur Web", "Développeur JavaScript"],
           {"javascript": .8, "html_css": .7, "react": .45, "typescript": .4, "angular": .2, "vue": .15, "nextjs": .15, "tailwind": .2, "git": .5, "api_rest": .3, "agile_scrum": .3},
           ["nodejs", "tests_auto", "graphql", "canva_figma", "seo", "php", "docker"], 32000, 2200, 60000, 0.9, 0.02),
    Family("DevOps / Cloud", "SYN-07", ["Ingénieur DevOps", "DevOps", "Ingénieur Cloud", "Administrateur systèmes Linux", "SRE"],
           {"linux": .7, "docker": .65, "kubernetes": .55, "ci_cd": .6, "terraform": .4, "aws": .4, "azure": .35, "ansible": .3, "monitoring": .35, "bash": .35, "git": .45},
           ["gcp", "python", "golang", "reseaux", "cybersecurite", "agile_scrum"], 38000, 2700, 75000, 0.8, 0.08),
    Family("Cybersécurité", "SYN-08", ["Analyste SOC", "Ingénieur Cybersécurité", "Consultant Cybersécurité", "Pentester", "RSSI"],
           {"cybersecurite": .85, "soc_siem": .4, "reseaux": .45, "linux": .4, "pentest": .25, "iso27001": .3, "iam": .3, "rgpd": .2},
           ["python", "azure", "aws", "bash", "gestion_projet", "anglais"], 38000, 3000, 85000, 0.5, 0.12, english_p=0.55),
    Family("Chef de projet IT", "SYN-09", ["Chef de projet informatique", "Chef de projet SI", "Product Owner", "Scrum Master", "Chef de projet digital"],
           {"gestion_projet": .8, "agile_scrum": .6, "recueil_besoins": .45, "jira": .35, "leadership": .3, "communication": .5, "conduite_changement": .2},
           ["sql", "sap", "pack_office", "anglais", "rgpd"], 38000, 2600, 75000, 0.7, 0.03),
    Family("Comptable", "SYN-10", ["Comptable", "Comptable général", "Assistant comptable", "Comptable unique", "Collaborateur comptable"],
           {"comptabilite_generale": .9, "bilan": .5, "fiscalite": .45, "sage": .4, "excel": .6, "rigueur": .5, "sap": .15, "paie": .15},
           ["controle_gestion", "pack_office", "vba", "power_bi"], 24000, 1100, 45000, 1.1, 0.00, tech=False,
           qualification="Technicien", education=["Bac+2 ou équivalents", "Bac+3, Bac+4 ou équivalents"], english_p=0.1,
           sectors=["Activités comptables", "Commerce de gros", "Industrie manufacturière", "Activités des sièges sociaux"]),
    Family("Infirmier", "SYN-11", ["Infirmier", "Infirmière", "Infirmier diplômé d'État", "IDE", "Infirmier de nuit"],
           {"soins_infirmiers": .95, "administration_medicaments": .6, "dossier_patient": .45, "hygiene": .5, "esprit_equipe": .5, "gerontologie": .3, "urgences": .25, "gestion_stress": .25},
           ["communication", "rigueur", "adaptabilite"], 26000, 900, 42000, 1.3, 0.02, tech=False,
           qualification="Technicien", education=["Bac+3, Bac+4 ou équivalents"], english_p=0.0,
           sectors=["Activités hospitalières", "Hébergement médicalisé pour personnes âgées", "Soins infirmiers à domicile"]),
    Family("Commercial B2B", "SYN-12", ["Commercial B2B", "Business Developer", "Ingénieur commercial", "Chargé d'affaires", "Commercial terrain"],
           {"prospection": .8, "negociation": .6, "crm": .45, "relation_client": .45, "vente": .4, "communication": .4, "autonomie": .4},
           ["anglais", "pack_office", "reseaux_sociaux", "gestion_projet"], 28000, 2000, 60000, 1.2, 0.01, tech=False,
           qualification="Agent de maîtrise", education=["Bac+2 ou équivalents", "Bac+3, Bac+4 ou équivalents"], english_p=0.3,
           sectors=["Commerce de gros", "Programmation informatique", "Industrie manufacturière", "Télécommunications"]),
    Family("Chargé RH", "SYN-13", ["Chargé de recrutement", "Chargé RH", "Gestionnaire RH", "Talent Acquisition", "Responsable RH"],
           {"recrutement": .6, "droit_travail": .45, "sirh": .3, "paie": .3, "formation_dev": .3, "communication": .5, "pack_office": .35},
           ["excel", "reseaux_sociaux", "rgpd", "conduite_changement"], 28000, 1700, 55000, 0.6, 0.01, tech=False,
           education=["Bac+3, Bac+4 ou équivalents", "Bac+5 et plus ou équivalents"], english_p=0.2,
           sectors=["Activités des agences de travail temporaire", "Conseil pour les affaires et autres conseils de gestion", "Activités des sièges sociaux"]),
    Family("Marketing digital", "SYN-14", ["Chargé de marketing digital", "Traffic Manager", "Community Manager", "Growth Marketer", "Chef de projet marketing"],
           {"seo": .5, "google_analytics": .45, "reseaux_sociaux": .55, "content_marketing": .45, "emailing": .35, "canva_figma": .3, "crm": .2},
           ["data_viz", "excel", "html_css", "anglais", "llm", "prompt_engineering"], 28000, 1800, 55000, 0.7, 0.03, tech=False,
           education=["Bac+3, Bac+4 ou équivalents", "Bac+5 et plus ou équivalents"], english_p=0.35,
           sectors=["Agences de publicité", "Commerce de détail", "Édition de logiciels"]),
    Family("Préparateur de commandes", "SYN-15", ["Préparateur de commandes", "Cariste", "Agent logistique", "Magasinier", "Opérateur logistique"],
           {"preparation_commandes": .8, "caces": .5, "wms": .3, "gestion_stocks": .4, "esprit_equipe": .3, "rigueur": .3},
           ["autonomie", "adaptabilite"], 21500, 400, 27000, 1.5, 0.02, tech=False, season="logistique",
           qualification="Ouvrier qualifié", education=["CAP, BEP et équivalents", "Bac ou équivalent"], english_p=0.0,
           sectors=["Entreposage et stockage", "Activités des agences de travail temporaire", "Commerce de gros"]),
    Family("Cuisinier", "SYN-16", ["Cuisinier", "Commis de cuisine", "Chef de partie", "Second de cuisine", "Cuisinier en restauration collective"],
           {"cuisine": .85, "hygiene": .55, "esprit_equipe": .35, "gestion_stress": .3, "gestion_stocks": .2},
           ["service_salle", "rigueur", "adaptabilite"], 21500, 600, 32000, 1.1, 0.01, tech=False, season="restauration",
           qualification="Employé qualifié", education=["CAP, BEP et équivalents", "Bac ou équivalent"], english_p=0.05,
           sectors=["Restauration traditionnelle", "Restauration collective", "Hôtels et hébergement similaire"]),
    Family("Développeur Full-Stack", "SYN-17", ["Développeur Full Stack", "Développeur Full Stack JavaScript", "Ingénieur Full Stack", "Développeur Web Full Stack", "Concepteur développeur Full Stack"],
           {"javascript": .65, "typescript": .5, "react": .5, "nodejs": .45, "nextjs": .25, "nestjs": .15, "angular": .15, "html_css": .4, "api_rest": .5, "sql": .35,
            "postgresql": .35, "git": .55, "docker": .35, "java": .2, "spring": .15, "agile_scrum": .35, "tests_auto": .3},
           ["vue", "php", "python", "mongodb", "graphql", "tailwind", "firebase", "microservices", "ci_cd", "aws", "swagger", "websocket"], 34500, 2500, 68000, 0.9, 0.06),
]

FAMILY_BY_NAME = {f.name: f for f in FAMILIES}

# Compétences explicitement contenues dans certains intitulés (font partie de la vérité terrain)
TITLE_SKILLS = {
    "Développeur Python": ["python"], "Développeur Java": ["java"], "Développeur React": ["react"],
    "Développeur JavaScript": ["javascript"], "Développeur Full Stack JavaScript": ["javascript"], "Data Scientist NLP": ["nlp"], "Data Scientist Machine Learning": ["machine_learning"],
    "Machine Learning Engineer": ["machine_learning"], "ML Engineer": ["machine_learning"],
    "Administrateur systèmes Linux": ["linux"], "Ingénieur Cybersécurité": ["cybersecurite"],
    "Consultant Cybersécurité": ["cybersecurite"], "Analyste SOC": ["soc_siem"], "Scrum Master": ["agile_scrum"],
    "Talent Acquisition": ["recrutement"], "Chargé de recrutement": ["recrutement"], "Chargé d'études statistiques": ["statistiques"],
}

SOFT_SKILLS = ["communication", "esprit_equipe", "autonomie", "rigueur", "esprit_analyse", "adaptabilite", "resolution_problemes", "gestion_stress"]

# Tendances de compétences (multiplicateur de probabilité en fonction du temps t en années depuis 2023)
SKILL_TRENDS = {
    "nextjs": lambda t: 0.6 + 0.25 * t,
    "nestjs": lambda t: 0.7 + 0.18 * t,
    "llm": lambda t: 0.4 + 0.55 * t,
    "rag": lambda t: 0.2 + 0.6 * t,
    "langchain": lambda t: 0.2 + 0.5 * t,
    "vector_db": lambda t: 0.2 + 0.5 * t,
    "prompt_engineering": lambda t: 0.3 + 0.45 * t,
    "mlops": lambda t: 0.8 + 0.15 * t,
    "hadoop": lambda t: max(0.15, 1.0 - 0.25 * t),
    "sas": lambda t: max(0.15, 1.0 - 0.22 * t),
    "power_bi": lambda t: 0.85 + 0.12 * t,
    "dbt": lambda t: 0.7 + 0.2 * t,
    "kubernetes": lambda t: 0.85 + 0.1 * t,
    "terraform": lambda t: 0.85 + 0.1 * t,
    "cybersecurite": lambda t: 0.9 + 0.08 * t,
    "angular": lambda t: max(0.4, 1.0 - 0.12 * t),
    "php": lambda t: max(0.4, 1.0 - 0.1 * t),
}

SKILL_SALARY_PREMIUM = {"llm": 0.07, "rag": 0.05, "kubernetes": 0.04, "mlops": 0.04, "spark": 0.03, "terraform": 0.03,
                        "pentest": 0.05, "anglais": 0.03, "leadership": 0.06, "sap": 0.04, "deep_learning": 0.03}

CITIES = [
    # commune, code dept, code postal, lat, lon, poids tech, poids autres, prime salariale
    ("Paris", "75", "75008", 48.8566, 2.3522, 30, 14, 0.12),
    ("Nanterre", "92", "92000", 48.8924, 2.2071, 7, 3, 0.10),
    ("Saint-Denis", "93", "93200", 48.9362, 2.3574, 3, 3, 0.06),
    ("Lyon", "69", "69003", 45.7640, 4.8357, 10, 7, 0.04),
    ("Toulouse", "31", "31000", 43.6047, 1.4442, 7, 5, 0.02),
    ("Nantes", "44", "44000", 47.2184, -1.5536, 6, 5, 0.01),
    ("Bordeaux", "33", "33000", 44.8378, -0.5792, 5, 5, 0.01),
    ("Lille", "59", "59000", 50.6292, 3.0573, 5, 6, 0.0),
    ("Marseille", "13", "13001", 43.2965, 5.3698, 4, 7, 0.0),
    ("Rennes", "35", "35000", 48.1173, -1.6778, 4, 4, 0.0),
    ("Montpellier", "34", "34000", 43.6108, 3.8767, 3, 4, -0.01),
    ("Strasbourg", "67", "67000", 48.5734, 7.7521, 3, 4, 0.0),
    ("Grenoble", "38", "38000", 45.1885, 5.7245, 3, 3, 0.02),
    ("Nice", "06", "06000", 43.7102, 7.2620, 2, 4, 0.0),
    ("Rouen", "76", "76000", 49.4432, 1.0999, 1, 3, -0.02),
    ("Le Havre", "76", "76600", 49.4944, 0.1079, 0.5, 3, -0.03),
    ("Dijon", "21", "21000", 47.3220, 5.0415, 1, 3, -0.03),
    ("Orléans", "45", "45000", 47.9029, 1.9093, 1, 3, -0.03),
    ("Tours", "37", "37000", 47.3941, 0.6848, 1, 3, -0.03),
    ("Clermont-Ferrand", "63", "63000", 45.7772, 3.0870, 1, 3, -0.03),
    ("Metz", "57", "57000", 49.1193, 6.1757, 1, 3, -0.03),
    ("Brest", "29", "29200", 48.3904, -4.4861, 1, 2, -0.04),
    ("Limoges", "87", "87000", 45.8336, 1.2611, 0.5, 2, -0.05),
    ("Ajaccio", "2A", "20000", 41.9192, 8.7386, 0.3, 1.5, -0.04),
    ("Saint-Denis (Réunion)", "974", "97400", -20.8823, 55.4504, 0.5, 2, -0.02),
]

CONTRACTS = [("CDI", "Contrat à durée indéterminée"), ("CDD", "Contrat à durée déterminée - 6 Mois"),
             ("MIS", "Mission intérimaire - 3 Mois"), ("SAI", "Contrat travail saisonnier - 4 Mois")]

# --------------------------------------------------------------------------------------
# Gabarits de texte
# --------------------------------------------------------------------------------------

INTROS = [
    "Nous recherchons un(e) {title} pour renforcer notre équipe à {city}.",
    "Dans le cadre de notre croissance, nous recrutons un(e) {title}.",
    "Rejoignez une entreprise du secteur {sector} en tant que {title}.",
    "Notre client, acteur reconnu du secteur {sector}, recherche son/sa futur(e) {title}.",
    "Poste de {title} à pourvoir rapidement au sein d'une structure à taille humaine.",
]
MISSIONS = {
    True: ["Vous participerez à la conception et à l'évolution des solutions.", "Vous travaillerez en lien étroit avec les équipes métier.",
           "Vous serez force de proposition sur les choix techniques.", "Vous contribuerez à l'amélioration continue des process.",
           "Vous assurerez la documentation et le suivi de vos livrables."],
    False: ["Vous serez rattaché(e) au responsable de service.", "Vous assurerez le suivi quotidien de l'activité.",
            "Vous travaillerez au sein d'une équipe dynamique.", "Vous veillerez au respect des procédures internes.",
            "Des horaires adaptés sont proposés selon le planning."],
}
SKILL_SENTENCES = [
    "Vous maîtrisez {a} et {b}.",
    "Compétences attendues : {a}, {b}.",
    "Une bonne connaissance de {a} est indispensable.",
    "Une expérience avec {a} serait un plus.",
    "Environnement technique : {a}, {b}.",
    "Vous avez déjà pratiqué {a}.",
    "La maîtrise de {a} est demandée.",
]
SOFT_SENTENCES = ["Qualités attendues : {a}.", "Nous recherchons une personne avec {a}.", "Savoir-être : {a}."]
NEG_SENTENCES = ["La connaissance de {a} n'est pas requise.", "Pas besoin de maîtriser {a}, vous serez formé(e).",
                 "Aucune expérience en {a} n'est exigée."]
OUTROS = ["Rémunération selon profil et expérience.", "Télétravail partiel possible.", "Tickets restaurant et mutuelle d'entreprise.",
          "Poste basé sur site.", "Processus de recrutement en deux entretiens."]

SOFT_FORMS = {"communication": ["un bon relationnel", "des qualités relationnelles"], "esprit_equipe": ["un esprit d'équipe", "le goût du travail en équipe"],
              "autonomie": ["de l'autonomie", "le sens de la prise d'initiative"], "rigueur": ["de la rigueur", "le sens du détail"],
              "esprit_analyse": ["un esprit d'analyse", "un esprit de synthèse"], "adaptabilite": ["une capacité d'adaptation", "de la polyvalence"],
              "resolution_problemes": ["le goût de la résolution de problèmes"], "gestion_stress": ["une bonne résistance au stress", "du sang-froid"],
              "leadership": ["une expérience en management d'équipe"]}

_SYLLABLES = ["nova", "data", "tek", "lia", "sol", "vert", "ix", "cap", "neo", "log", "med", "atlas", "pro", "ser", "via", "kor", "lum", "terra", "flux", "axe"]
_SUFFIXES = ["", " SAS", " Group", " Conseil", " Services", " France", " Solutions", " & Co"]


# --------------------------------------------------------------------------------------
# Générateur
# --------------------------------------------------------------------------------------


class SyntheticGenerator:
    def __init__(self, seed: int = 42, start: date = date(2023, 1, 2), end: date = date(2026, 11, 29), n_companies: int = 900):
        self.rng = np.random.default_rng(seed)
        self.start, self.end = start, end
        self.tax = load_taxonomy()
        self.companies = self._make_companies(n_companies)
        self.company_effect = self.rng.normal(0, 0.08, size=n_companies)
        self._id = 0

    # ---- utilitaires -------------------------------------------------------------
    def _make_companies(self, n: int) -> list[str]:
        names: set[str] = set()
        while len(names) < n:
            k = self.rng.integers(2, 4)
            base = "".join(self.rng.choice(_SYLLABLES, size=k)).capitalize()
            names.add(base + str(self.rng.choice(_SUFFIXES)))
        return sorted(names)

    def _t(self, d: date) -> float:
        return (d - date(2023, 1, 1)).days / 365.25

    def _surface(self, skill_id: str) -> str:
        sk = self.tax[skill_id]
        forms = ([sk.label] if sk.match_label else []) + list(sk.aliases)
        # forme canonique privilégiée, alias dans ~45 % des cas (variabilité réaliste)
        if sk.match_label and (not sk.aliases or self.rng.random() < 0.55):
            s = sk.label
        else:
            s = str(self.rng.choice(sk.aliases if sk.aliases else forms))
        r = self.rng.random()
        if r < 0.15:
            s = s.lower()
        elif r < 0.25:
            s = s[:1].upper() + s[1:]
        return s

    @staticmethod
    def _season(week: int, kind: str) -> float:
        s = 1.0 - 0.35 * math.exp(-(((week - 32) / 2.5) ** 2)) - 0.30 * math.exp(-(((week - 52) / 1.2) ** 2))
        if kind == "logistique":
            s += 0.5 * math.exp(-(((week - 46) / 4) ** 2))
        elif kind == "restauration":
            s += 0.35 * math.exp(-(((week - 21) / 5) ** 2))
        return s

    def _skill_prob(self, skill: str, base: float, t: float) -> float:
        f = SKILL_TRENDS.get(skill)
        return float(np.clip(base * (f(t) if f else 1.0), 0.0, 0.97))

    # ---- offres ------------------------------------------------------------------
    def _offer(self, fam: Family, d: date) -> tuple[dict, dict]:
        rng, t = self.rng, self._t(d)
        self._id += 1
        offer_id = f"SYN{self._id:07d}"
        city = CITIES[rng.choice(len(CITIES), p=self._city_p(fam.tech))]
        company_idx = int(rng.integers(len(self.companies)))
        company = self.companies[company_idx]
        title = str(rng.choice(fam.titles))
        title_disp = title + str(rng.choice(["", " (H/F)", " H/F", " - CDI", " F/H"]))
        sector = str(rng.choice(fam.sectors))

        years = int(rng.choice([0, 1, 2, 3, 5, 8], p=[0.22, 0.18, 0.2, 0.2, 0.13, 0.07]))
        contract = CONTRACTS[rng.choice(4, p=self._contract_p(fam))]

        skills = [s for s, p in fam.core.items() if rng.random() < self._skill_prob(s, p, t)]
        n_opt = int(rng.integers(0, 4))
        if n_opt:
            opts = [s for s in fam.optional if s in self.tax]
            for s in rng.choice(opts, size=min(n_opt, len(opts)), replace=False):
                if rng.random() < self._skill_prob(s, 0.6, t):
                    skills.append(str(s))
        if rng.random() < fam.english_p:
            skills.append("anglais")
        softs = list(rng.choice(SOFT_SKILLS, size=int(rng.integers(1, 3)), replace=False))
        if years >= 5 and rng.random() < 0.3:
            softs.append("leadership")
        skills = list(dict.fromkeys(skills + TITLE_SKILLS.get(title, [])))
        # les savoir-être « métier » sont rendus dans la phrase dédiée aux qualités
        softs = list(dict.fromkeys(softs + [s for s in skills if self.tax[s].category == "savoir_etre"]))
        skills = [s for s in skills if self.tax[s].category != "savoir_etre"]

        # ---- texte ----
        sents = [str(rng.choice(INTROS)).format(title=title, city=city[0], sector=sector.lower())]
        sents += list(rng.choice(MISSIONS[fam.tech], size=2, replace=False))
        tech_sk = [s for s in skills if self.tax[s].category not in ("savoir_etre", "langue")]
        rng.shuffle(tech_sk)
        i = 0
        while i < len(tech_sk):
            tpl = str(rng.choice(SKILL_SENTENCES))
            a = self._surface(tech_sk[i])
            if "{b}" in tpl and i + 1 < len(tech_sk):
                sents.append(tpl.format(a=a, b=self._surface(tech_sk[i + 1])))
                i += 2
            else:
                sents.append(tpl.replace(", {b}", "").replace(" et {b}", "").format(a=a))
                i += 1
        if "anglais" in skills:
            sents.append(str(rng.choice(["Anglais professionnel requis.", "Un niveau d'anglais courant est attendu.", "English: niveau B2 minimum."])))
        soft_forms = [str(rng.choice(SOFT_FORMS[s])) for s in softs if s in SOFT_FORMS]
        if soft_forms:
            sents.append(str(rng.choice(SOFT_SENTENCES)).format(a=", ".join(soft_forms)))
        # distracteur nié : compétence citée mais NON requise (piège pour l'extraction naïve)
        if rng.random() < 0.15:
            other = [s for s in self.tax if s not in skills and self.tax[s].category not in ("savoir_etre", "langue")]
            sents.append(str(rng.choice(NEG_SENTENCES)).format(a=self._surface(str(rng.choice(other)))))
        sents.append(str(rng.choice(OUTROS)))
        description = " ".join(sents)

        # ---- salaire ----
        latent = min(fam.salary_base + fam.salary_per_year * years, fam.salary_cap)
        latent *= 1 + city[7]
        latent *= 1 + sum(SKILL_SALARY_PREMIUM.get(s, 0) for s in skills + softs)
        latent *= 1.025 ** t  # inflation salariale
        latent *= math.exp(self.company_effect[company_idx] + rng.normal(0, 0.07))
        if contract[0] in ("MIS", "SAI"):
            latent *= 0.97
        salaire = {}
        if rng.random() < (0.38 if fam.tech else 0.55):
            r = rng.random()
            if r < 0.5:
                salaire["libelle"] = f"Annuel de {latent * 0.94:.2f} Euros à {latent * 1.06:.2f} Euros sur 12 mois"
            elif r < 0.75:
                salaire["libelle"] = f"Mensuel de {latent / 12:.2f} Euros sur 12 mois"
            elif r < 0.85:
                salaire["libelle"] = f"Mensuel de {latent / 13:.2f} Euros sur 13 mois"
            elif not fam.tech:
                salaire["libelle"] = f"Horaire de {latent / 1607:.2f} Euros"
            else:
                salaire["libelle"] = f"Annuel de {latent:.2f} Euros sur 12 mois"
        elif rng.random() < 0.3:
            salaire["commentaire"] = "Selon profil"

        created = datetime.combine(d, datetime.min.time()) + timedelta(hours=int(rng.integers(7, 19)), minutes=int(rng.integers(0, 60)))
        offer = {
            "id": offer_id,
            "intitule": title_disp,
            "description": description,
            "dateCreation": created.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "dateActualisation": created.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "lieuTravail": {"libelle": f"{city[1]} - {city[0]}", "latitude": city[3], "longitude": city[4], "codePostal": city[2]},
            "romeCode": fam.rome,
            "romeLibelle": fam.name,
            "appellationlibelle": title,
            "entreprise": {"nom": company},
            "typeContrat": contract[0],
            "typeContratLibelle": contract[1],
            "natureContrat": "Contrat travail",
            "experienceExige": "D" if years == 0 else "E",
            "experienceLibelle": "Débutant accepté" if years == 0 else f"{years} An(s)",
            "formations": [{"niveauLibelle": str(rng.choice(fam.education)), "exigence": "S"}],
            "langues": [{"libelle": "Anglais", "exigence": "S"}] if "anglais" in skills else [],
            "competences": [],
            "salaire": salaire,
            "dureeTravailLibelle": "35H Travail en journée",
            "alternance": False,
            "nombrePostes": int(rng.choice([1, 1, 1, 2, 3])),
            "secteurActiviteLibelle": sector,
            "qualificationLibelle": fam.qualification,
            "origineOffre": {"origine": "1"},
        }
        truth = {"id": offer_id, "family": fam.name, "skills": sorted(set(skills + softs)), "latent_salary": round(latent, 2), "years": years}
        return offer, truth

    def _city_p(self, tech: bool) -> np.ndarray:
        w = np.array([c[5] if tech else c[6] for c in CITIES], dtype=float)
        return w / w.sum()

    @staticmethod
    def _contract_p(fam: Family) -> list[float]:
        if fam.season == "logistique":
            return [0.30, 0.20, 0.45, 0.05]
        if fam.season == "restauration":
            return [0.45, 0.20, 0.10, 0.25]
        if fam.tech:
            return [0.85, 0.10, 0.05, 0.0]
        return [0.62, 0.28, 0.10, 0.0]

    def generate_offers(self, n_offers: int = 30_000, dup_rate: float = 0.04) -> tuple[list[dict], list[dict]]:
        weeks = []
        d = self.start
        while d <= self.end:
            weeks.append(d)
            d += timedelta(days=7)
        lam = np.array([[f.weight * (1 + f.growth) ** self._t(w) * self._season(w.isocalendar()[1], f.season) for f in FAMILIES] for w in weeks])
        lam *= n_offers / lam.sum()
        counts = self.rng.poisson(lam)
        offers, truths = [], []
        for wi, w in enumerate(weeks):
            for fi, fam in enumerate(FAMILIES):
                for _ in range(counts[wi, fi]):
                    day = w + timedelta(days=int(self.rng.integers(0, 7)))
                    if day > self.end:
                        day = self.end
                    o, tr = self._offer(fam, day)
                    offers.append(o)
                    truths.append(tr)
                    if self.rng.random() < dup_rate:  # republication (doublon à détecter)
                        self._id += 1
                        dup = json.loads(json.dumps(o))
                        dup["id"] = f"SYN{self._id:07d}"
                        shift = timedelta(days=int(self.rng.integers(1, 10)))
                        dt = datetime.strptime(o["dateCreation"], "%Y-%m-%dT%H:%M:%S.000Z") + shift
                        dup["dateCreation"] = dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
                        dup["intitule"] = o["intitule"].upper() if self.rng.random() < 0.5 else o["intitule"] + " "
                        dup["description"] = o["description"].replace(". ", ".  ", 1)
                        offers.append(dup)
                        truths.append({**tr, "id": dup["id"], "duplicate_of": o["id"]})
        return offers, truths

    # ---- CV ----------------------------------------------------------------------
    def generate_cvs(self, n_cvs: int = 2_000) -> list[dict]:
        rng, t = self.rng, self._t(self.end)
        cvs = []
        for i in range(n_cvs):
            fam = FAMILIES[rng.choice(len(FAMILIES), p=self._fam_p())]
            years = int(rng.choice([0, 1, 2, 3, 4, 6, 9, 12], p=[0.15, 0.15, 0.15, 0.15, 0.1, 0.12, 0.1, 0.08]))
            level = 0.45 + 0.05 * min(years, 8)  # couverture des compétences croissante avec l'expérience
            skills = [s for s, p in fam.core.items() if rng.random() < min(0.95, self._skill_prob(s, p, t) * level * 1.4)]
            for s in fam.optional:
                if s in self.tax and rng.random() < 0.15:
                    skills.append(s)
            if rng.random() < 0.12:  # reconversion : quelques compétences d'une autre famille
                other = FAMILIES[rng.integers(len(FAMILIES))]
                skills += [s for s in list(other.core)[:3] if rng.random() < 0.6]
            if rng.random() < max(fam.english_p, 0.2):
                skills.append("anglais")
            softs = list(rng.choice(SOFT_SKILLS, size=2, replace=False))
            title = str(rng.choice(fam.titles))
            skills = list(dict.fromkeys(skills + TITLE_SKILLS.get(title, [])))
            softs = list(dict.fromkeys(softs + [s for s in skills if self.tax[s].category == "savoir_etre"]))
            skills = [s for s in skills if self.tax[s].category != "savoir_etre"]
            tech = [self._surface(s) for s in skills if self.tax[s].category not in ("savoir_etre", "langue")]
            text = (
                f"{title}\n"
                f"Profil : {title} avec {years} ans d'expérience" + (" (jeune diplômé)" if years == 0 else "") + ".\n"
                f"Compétences : {', '.join(tech)}.\n"
                + ("Langues : Anglais courant.\n" if "anglais" in skills else "Langues : Français.\n")
                + f"Qualités : {', '.join(str(rng.choice(SOFT_FORMS[s])) for s in softs)}.\n"
                f"Formation : {rng.choice(fam.education)}.\n"
            )
            cvs.append({"cv_id": f"CV{i:05d}", "text": text, "family": fam.name, "years": years,
                        "skills": sorted(set(skills + softs)), "city": str(CITIES[rng.choice(len(CITIES), p=self._city_p(fam.tech))][0])})
        return cvs

    def _fam_p(self) -> np.ndarray:
        w = np.array([f.weight for f in FAMILIES])
        return w / w.sum()


def write_synthetic(out_dir: Path, n_offers: int = 30_000, n_cvs: int = 2_000, seed: int = 42) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = SyntheticGenerator(seed=seed)
    offers, truths = gen.generate_offers(n_offers)
    cvs = gen.generate_cvs(n_cvs)
    paths = {
        "offers": out_dir / "synthetic_offers.jsonl",
        "truth": out_dir / "synthetic_offers_truth.jsonl",
        "cvs": out_dir / "synthetic_cvs.jsonl",
    }
    for key, rows in (("offers", offers), ("truth", truths), ("cvs", cvs)):
        with paths[key].open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return paths
