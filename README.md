# TALENTIA AI — Intelligence du marché de l'emploi en France

> **Quelles compétences faut-il développer aujourd'hui pour répondre aux besoins réels des entreprises de demain ?**

TALENTIA AI collecte les offres d'emploi publiées en France (API officielle *Offres d'emploi v2* de France Travail), en extrait les compétences, mesure les tendances, prévoit la demande, estime les salaires et compare un CV au marché. Chaque modèle est **évalué contre une baseline, sur un découpage temporel, avec ses limites documentées**.

| Module | Ce qu'il fait | Méthodes | Évaluation |
|---|---|---|---|
| 1. Job Data Intelligence | Collecte, nettoyage, dédoublonnage, normalisation géographique et salariale | httpx (OAuth2, pagination, reprises), pandas, PostgreSQL | Contrôles qualité bloquants (`reports/data_quality.json`) |
| 2. Extraction des compétences | 146 compétences, 417 synonymes, gestion de la négation, compétences déduites (Next.js suppose React) | Dictionnaire, TF-IDF + régression logistique, CamemBERT (script) | Précision / rappel / F1 micro et macro |
| 3. Prévision de la demande | Offres hebdomadaires par compétence et par métier à 1, 3, 6 et 12 mois | Naïf, naïf saisonnier, Holt-Winters, LightGBM direct + quantiles | Backtest à origines glissantes, MAE / MAPE / WAPE |
| 4. Matching CV ↔ offres | Probabilité de pertinence calibrée (0-100), expliquée | TF-IDF, embeddings / LSA, Learning to Rank (LambdaRank), SHAP | Precision@10, Recall@10, NDCG@10 (IC bootstrap), courbe de calibration |
| 5. Analyse des compétences manquantes | Couverture pondérée par la demande et parcours en 3 étapes | Parts de marché + tendances prévues | — |
| 6. AI Market Analyst | Questions en langage naturel, réponses sourcées | RAG : fiches chiffrées + offres, LLM Anthropic optionnel | Sources renvoyées avec chaque réponse |
| + Salaires | Estimation avec intervalle à 80 % | Ridge, Random Forest, LightGBM, XGBoost, CatBoost | MAE / RMSE / R² sur le futur **et** sur des entreprises jamais vues |
| + Familles de métiers | Regroupement des intitulés par compétences partagées | K-Means (silhouette), HDBSCAN | Silhouette, ARI vs ROME |

## Démarrage

Il faut Python 3.10+ et PostgreSQL 14+ (ou Docker, qui le fournit). Node n'est pas nécessaire : le dashboard est livré compilé.

```bash
cp .env.example .env             # Windows : copy .env.example .env
docker compose up -d db          # ou votre propre PostgreSQL, voir ci-dessous
python -m venv .venv             # puis activez-le : source .venv/bin/activate  (Windows : .venv\Scripts\activate)
pip install -e ".[all]"
talentia run-all                 # données synthétiques, ETL, PostgreSQL, 7 étapes de modélisation, rapport (~7 min, 2 CPU)
talentia serve
```

- Dashboard : http://localhost:8000
- API et documentation interactive : http://localhost:8000/docs
- Résultats des expériences : `reports/RESULTS.md`

**Avec un PostgreSQL déjà installé**, créez le rôle une fois ; `talentia run-all` crée ensuite la base, les tables et les vues :

```bash
psql -U postgres -c "CREATE ROLE talentia LOGIN PASSWORD 'talentia' CREATEDB"
```

Si vous utilisez d'autres identifiants, modifiez `DATABASE_URL` dans `.env`. `talentia init-db` vérifie la connexion.

### Tout dans Docker

```bash
cp .env.example .env
docker compose --profile pipeline run --rm pipeline   # construit les données et les modèles
docker compose up -d --build app                      # http://localhost:8000
```

### Passer aux données réelles France Travail

1. Créez une application sur [francetravail.io](https://francetravail.io) et abonnez-la à l'API *Offres d'emploi v2*.
2. Renseignez `FT_CLIENT_ID` et `FT_CLIENT_SECRET` dans `.env`.
3. Lancez `talentia run-all --source france_travail --days 30`, puis planifiez la collecte quotidienne (`orchestration/airflow_dag.py` ou cron).

Les sources ne sont **jamais mélangées** : l'ETL traite soit les fichiers `france_travail_*.jsonl`, soit le jeu synthétique.

> L'API ne renvoie que les offres actives. **L'historique se construit en collectant chaque jour** : il faut environ 2 ans pour que les prévisions à 12 mois captent la saisonnalité. Démarrez la collecte dès maintenant.

## Dashboard

React, TypeScript et Tailwind CSS, icônes Lucide, servi par FastAPI (un seul processus, un seul port).

| Page | Contenu |
|---|---|
| Marché | Filtres métier, région et période appliqués à toute la page ; carte ; compétences en progression |
| Prévisions | Compétences et métiers à 1, 3, 6 et 12 mois, avec intervalle à 80 % |
| Espace candidat | CV PDF ou texte : métier, expérience lue dans les dates, salaire, écarts, parcours, offres expliquées |
| Espace entreprise | Attentes et salaires d'un métier, comparaison de 2 à 6 profils |
| Assistant | Questions en langage naturel, réponses sourcées |
| Modèles | Comparaison des modèles à leur référence, calibration du score, SHAP, limites |

Chaque graphique a une vue tableau et un export CSV. Pour modifier l'interface : `cd frontend && npm install && npm run dev` (l'API doit tourner), puis `npm run build`.

## PostgreSQL

L'API et l'entraînement lisent leurs données dans PostgreSQL ; Parquet n'est que la sortie intermédiaire de l'ETL. Le chargement utilise `COPY` dans une transaction : en cas d'échec, les données précédentes restent en place.

Tables : `offers`, `skills`, `offer_skills`. Vues prêtes pour Power BI, Metabase ou `psql` (`src/talentia/resources/views.sql`) :

| Vue | Usage |
|---|---|
| `v_offres_mensuelles` | Volume par métier et par mois, variation sur un an |
| `v_competences_par_metier` | Part des offres et rang de chaque compétence |
| `v_salaires_par_metier` | Quartiles par métier et niveau d'expérience |
| `v_offres_12m` | Offres des 12 derniers mois |

```sql
SELECT competence, part_offres FROM v_competences_par_metier WHERE metier = 'Data Analyst' AND rang <= 10 ORDER BY rang;
```

## Pourquoi des données synthétiques ?

Le générateur (`src/talentia/data/synthetic.py`) produit des offres **au format exact de l'API France Travail** et des CV fictifs, avec une **vérité terrain connue** : compétences réellement insérées (avec synonymes, fautes de casse, mentions niées), salaires latents, doublons, saisonnalité, tendances (montée de l'IA générative, déclin de Hadoop, etc.). Cela permet de :

- faire tourner et tester toute la chaîne sans identifiants ni donnée personnelle ;
- vérifier que les métriques mesurent bien ce qu'elles prétendent mesurer.

**Attention :** les scores obtenus dessus **valident le code et le protocole, pas des conclusions sur le marché**. Par construction, certains sont optimistes : classification à 100 %, clustering parfait, extraction par dictionnaire quasi parfaite. C'est écrit dans le rapport. Pour des résultats publiables, il faut des données réelles et une annotation humaine (voir plus bas).

## Résultats sur le jeu synthétique (30 000 offres, 2023-2026)

| Expérience | Résultat principal |
|---|---|
| 1. Extraction | Dictionnaire, synonymes et négation : F1 0,999 ; TF-IDF supervisé : 0,972 ; libellés exacts : 0,750 |
| 2. Salaires | CatBoost (MAE 3 824 € sur entreprises inconnues) et Ridge (3 839 €) au coude à coude, référence à 4 782 € ; l'intervalle à 80 % contient 81 % des cas |
| 3. Prévision | LightGBM en tête à 4, 13 et 26 semaines (WAPE 0,22 à 0,23 contre 0,27 pour le naïf saisonnier) ; à 52 semaines, Holt-Winters fait aussi bien (0,237 contre 0,240) |
| 4. Clustering | K-Means retrouve les 17 familles (silhouette 0,96) |
| 5. Matching | NDCG@10 : sémantique 0,70, lexical 0,71, compétences 0,80, hybride 0,86, Learning to Rank 0,93 |
| 6. Calibration | Score de Brier 0,011 contre 0,049 pour le taux de base |

À retenir : **un modèle linéaire (Ridge) fait jeu égal avec le meilleur boosting** sur les salaires, à 15 € près. Le générateur est log-linéaire, ce qui l'avantage : c'est un contrôle de cohérence, pas une découverte. Le 0,93 du Learning to Rank mesure sa capacité à retrouver une règle synthétique ; sans jugements humains, l'application utilise le score hybride sur données réelles.

## Règles de Data Science appliquées

- **Pas de fuite temporelle** : split temporel partout, origines glissantes pour les prévisions, test unitaire dédié (`tests/test_models.py`).
- **Généralisation réelle** : salaires évalués sur des entreprises absentes de l'entraînement ; matching évalué sur des CV et des offres jamais vus.
- **Baselines systématiques** : naïf saisonnier, médiane métier × expérience, matching lexical, libellés exacts.
- **Incertitude publiée** : intervalles de confiance bootstrap, prévisions p10 / p50 / p90, intervalle salarial conforme dont la couverture est mesurée.
- **Reproductibilité** : graine unique (`RANDOM_SEED`), empreinte des données et métadonnées dans chaque modèle (`artifacts/*.meta.json`), configuration par variables d'environnement.
- **Qualité des données** : validation bloquante (identifiants uniques, dates, salaires plausibles, taux d'offres sans compétence).
- **Explicabilité** : SHAP pour le matching, importances pour les salaires, extraction de compétences traçable.
- **RGPD** : CV traités en mémoire, jamais stockés ni journalisés, e-mails, téléphones et liens retirés avant analyse (voir `docs/donnees.md`).
- **Qualité logicielle** : 59 tests (unitaires, API, PostgreSQL), ruff, CI GitHub Actions, image Docker non root avec healthcheck.

## Passer à des résultats publiables

1. **Annoter des offres** : `python scripts/export_for_annotation.py --n 600` crée un fichier pour Label Studio avec pré-annotations. Après annotation, lancez `python scripts/labelstudio_to_csv.py export.json`. L'expérience 1 utilise alors automatiquement `data/external/annotations.csv`.
2. **Ajouter CamemBERT** : `pip install -e ".[nlp]"` puis `python scripts/train_camembert_ner.py export.json` (GPU recommandé). Ses résultats sont intégrés au rapport.
3. **Embeddings sémantiques** : une fois `sentence-transformers` installé, le matching l'utilise automatiquement à la place de LSA.
4. **Jugements de pertinence** : faire noter des paires CV–offre par des recruteurs (`data/external/matching_judgments.csv`) pour entraîner le Learning to Rank sur des données réelles. Sans ces jugements, la production utilise le score hybride.

## Structure

```
src/talentia/
  config.py              configuration (.env)
  data/                  france_travail.py · synthetic.py · etl.py · database.py · geo.py
  nlp/                   text.py · skills.py · experience.py · titles.py
  resources/             skills_fr.json (taxonomie) · views.sql (vues PostgreSQL)
  models/                skill_extraction · job_classifier · salary · forecasting · clustering · matching · common
  services/              market · gap · candidate · assistant (RAG) · registry
  api/                   FastAPI (main.py, schemas.py)
  pipeline.py · cli.py · reporting.py
  web/                   dashboard compilé, servi par l'API
frontend/                sources du dashboard (React, TypeScript, Tailwind CSS)
scripts/                 annotation, CamemBERT
orchestration/           DAG Airflow
tests/                   unitaires + intégration
docs/                    architecture, données & RGPD, fiches modèles, déploiement
```

## Commandes

| Commande | Rôle |
|---|---|
| `talentia synth` | Génère le jeu synthétique |
| `talentia collect --days 7` | Collecte France Travail |
| `talentia etl [--source …]` | Nettoyage, dédoublonnage, compétences, contrôles |
| `talentia init-db` | Vérifie PostgreSQL, crée la base, les tables et les vues |
| `talentia load-db` | Charge PostgreSQL |
| `talentia train [--steps salary,forecast]` | Entraînement et évaluation |
| `talentia report` | Régénère `reports/RESULTS.md` |
| `talentia run-all` | Tout enchaîner |
| `talentia serve` | Dashboard et API |

## Licence et données

Code sous licence MIT. Les données France Travail sont soumises aux conditions d'utilisation de francetravail.io. Respectez-les, ainsi que le RGPD, notamment pour toute donnée de candidat.
"# talentia" 
