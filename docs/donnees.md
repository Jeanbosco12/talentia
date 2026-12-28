# Données : fiche descriptive, qualité et RGPD

## Sources

| Source | Contenu | Accès | Statut dans le projet |
|---|---|---|---|
| France Travail — API Offres d'emploi v2 | Offres actives publiées en France | Gratuit, inscription sur francetravail.io | Client complet (`data/france_travail.py`) |
| Référentiel ROME (France Travail) | Codes et libellés métiers | Inclus dans chaque offre (`romeCode`, `romeLibelle`) | Utilisé comme étiquette métier |
| Taxonomie TALENTIA | 146 compétences, 417 synonymes, 18 catégories | `resources/skills_fr.json` | À enrichir (voir `unmapped_spans.csv` après annotation) |
| Jeu synthétique | Offres et CV fictifs avec vérité terrain | `talentia synth` | Développement, tests, validation des métriques |

Extensions possibles : ESCO (taxonomie européenne, pour relier les compétences entre pays), Adzuna France (API, deuxième source pour mesurer la couverture), enquête BMO de France Travail (intentions d'embauche annuelles, utile comme variable externe des prévisions).

## Schéma analytique

- `offers` : une ligne par offre dédoublonnée. Champs principaux : intitulé brut et normalisé, métier ROME, date, semaine, entreprise, contrat, expérience (années), formation, région, coordonnées, salaire min/max/annuel.
- `skills` : la taxonomie.
- `offer_skills` : liens offre ↔ compétence (extraits du titre, de la description, des compétences et langues structurées de l'API).

## Règles de nettoyage

| Règle | Détail |
|---|---|
| Salaire | Le libellé « Annuel/Mensuel/Horaire de X Euros [à Y] [sur N mois] » est converti en brut annuel (horaire × 1 607 h, mensuel × N). Hors [15 k€ ; 250 k€] : mis à NaN. |
| Expérience | « Débutant accepté » = 0 ; « N An(s) » = N ; « N Mois » = N/12. |
| Géographie | Département extrait du libellé du lieu, puis région (découpage 2016, DOM inclus). |
| Doublons | Même intitulé normalisé + entreprise + département, descriptions à Jaccard ≥ 0,9, à moins de 60 jours d'écart. |
| Validation bloquante | Identifiants uniques, dates présentes, salaires > 0, moins de 50 % d'offres sans compétence. |

## Biais connus

- **Couverture** : les offres déposées chez France Travail ne représentent pas tout le marché. Les cadres et la tech sont sous-représentés (APEC, LinkedIn, sites carrières).
- **Salaires** : seule une partie des offres affiche un salaire, plus souvent pour les postes peu qualifiés. Les modèles salariaux ne valent que pour ce sous-ensemble.
- **Offres ≠ embauches** : une offre mesure une intention de recruter, pas un poste pourvu. Les multi-diffusions et les offres d'agences d'intérim gonflent certains métiers.
- **Langue** : la taxonomie est en français. Les offres rédigées en anglais sont moins bien couvertes.

## RGPD

| Principe | Mise en œuvre |
|---|---|
| Minimisation | Les offres ne contiennent pas de données de candidats. Les CV ne sont jamais écrits sur disque ni en base. |
| Pseudonymisation | E-mails, numéros de téléphone (tous indicatifs) et liens sont retirés du CV avant toute analyse (`services/candidate.py`). Le nom et l'adresse postale ne sont pas détectés. |
| Journalisation | Le middleware de l'API ne consigne que la méthode, le chemin, le statut et la durée, jamais le corps des requêtes. |
| Évaluation | Uniquement sur des CV synthétiques. Les CV réels doivent reposer sur une base légale (consentement explicite) et une durée de conservation définie. |
| Transparence | Score de compatibilité expliqué (SHAP). Aucune décision automatisée : l'outil aide le candidat ou le recruteur, il ne trie pas à sa place. |
| Sous-traitance | Si l'assistant LLM est activé, seules des fiches agrégées et des extraits d'offres publiques sont envoyés, jamais de CV. |

Avant une mise en production réelle : registre des traitements, analyse d'impact (le matching de candidats peut relever d'un traitement à risque) et audit de biais du score (écarts selon le genre implicite des intitulés, l'âge déduit de l'expérience, la région).
