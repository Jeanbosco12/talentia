# Architecture

```
            ┌────────────────────────┐      ┌──────────────────────────┐
 Sources    │ API France Travail v2  │      │ Générateur synthétique   │
            │ (OAuth2, quotidien)    │      │ (même format JSON)       │
            └───────────┬────────────┘      └────────────┬─────────────┘
                        ▼  data/raw/*.jsonl (immuable, append-only)
 Data       ┌──────────────────────────────────────────────────────────┐
 Engineering│ ETL : aplatissement → nettoyage → salaires/expérience/géo │
            │ → dédoublonnage → extraction compétences → validation     │
            └───────────┬──────────────────────────────────────────────┘
                        ▼  data/processed/*.parquet (intermédiaire)  →  PostgreSQL (tables + vues), source unique en aval
 Machine    ┌──────────────────────────────────────────────────────────┐
 Learning   │ classifieur métier · salaires · prévisions · clustering   │
            │ matching (index + LTR + SHAP) · index RAG                 │
            └───────────┬──────────────────────────────────────────────┘
                        ▼  artifacts/*.joblib + *.meta.json (version, données, métriques)
 Service    ┌──────────────────────────────────────────────────────────┐
            │ FastAPI (registre de modèles, lecture PostgreSQL)         │
            └───────────┬──────────────────────────────────────────────┘
                        ▼  HTTP/JSON
 Restitution  Dashboard React + Tailwind servi par FastAPI · Power BI ou Metabase sur les vues SQL
```

## Choix structurants

- **Moteur Data Science séparé de l'application** : la couche de modélisation ne dépend pas de l'API, et l'API ne connaît que des artefacts versionnés. Le dashboard est un simple client HTTP : on peut le remplacer sans toucher aux modèles.
- **Fichiers bruts immuables** : on rejoue l'ETL à volonté ; chaque artefact garde l'empreinte des données qui l'ont produit.
- **PostgreSQL, source unique** : l'ETL écrit du Parquet puis charge la base ; l'API, l'entraînement et les outils BI lisent la base. Schéma dans `data/database.py`, vues dans `resources/views.sql`.
- **Recherche en deux étages pour le matching** : un rappel rapide (TF-IDF + sémantique, offres des 90 derniers jours) puis un reranking LTR sur des variables interprétables. Cela permet de passer à 1 million d'offres en remplaçant l'index mémoire par pgvector, Qdrant ou FAISS, sans changer le ranker.
- **RAG ancré sur des chiffres calculés** : les fiches métier et compétence sont générées depuis les données, puis indexées avec les offres. Le LLM reformule, il ne calcule pas. Sans clé API, l'assistant renvoie les fiches (mode extractif).

## Montée en charge

| Volume | Ajustement |
|---|---|
| < 200 k offres | Configuration actuelle (pandas en mémoire, index TF-IDF/LSA) |
| 200 k – 2 M | Indicateurs de marché en SQL (vues matérialisées), index vectoriel pgvector, embeddings pré-calculés par lot |
| > 2 M | Spark / Polars pour l'ETL, stockage objet (S3) pour Parquet, service d'embeddings dédié |
