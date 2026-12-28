# TALENTIA AI — Résultats des expériences

> Données **synthétiques** : 29 965 offres après dédoublonnage (1 211 doublons retirés), période 2023-01-02 → 2026-11-29, salaire affiché dans 46% des offres, 6.54 compétences extraites par offre en moyenne.

> **Attention.** Ces chiffres valident le code et le protocole. Ils ne décrivent pas le marché réel : relancez `talentia run-all --source france_travail` avec vos identifiants API.

## Expérience 1 — Extraction des compétences
Vérité terrain : vérité synthétique (générateur) · test : 3967 offres (split temporel).

| Méthode | Précision | Rappel | F1 micro | F1 macro |
|---|---|---|---|---|
| libelles_exacts | 0.9691 | 0.6114 | 0.7497 | 0.7468 |
| dictionnaire_synonymes | 0.9766 | 0.9997 | 0.988 | 0.97 |
| dictionnaire_synonymes_negation | 0.9988 | 0.9997 | 0.9992 | 0.9985 |
| tfidf_logreg | 0.9955 | 0.9503 | 0.9723 | 0.8877 |

**Meilleure méthode : dictionnaire_synonymes_negation.** Méthode de production : dictionnaire_synonymes_negation.

## Classification des offres par métier
| Modèle | F1 macro | Précision | Rappel | Exactitude |
|---|---|---|---|---|
| logreg | 1.0 | 1.0 | 1.0 | 1.0 |
| linear_svm | 1.0 | 1.0 | 1.0 | 1.0 |
| random_forest | 0.9994 | 0.9995 | 0.9993 | 0.9995 |

## Expérience 2 — Prédiction salariale
13836 offres avec salaire (46% du total).

| Modèle | MAE (test temporel) | IC 95 % MAE | RMSE | R² | MAE (entreprises inconnues) | R² (inconnues) |
|---|---|---|---|---|---|---|
| baseline_mediane_metier_experience | 4 566 € | [4 384 € ; 4 769 €] | 6 311 € | 0.7997 | 4 782 € | 0.8034 |
| ridge | 3 731 € | [3 571 € ; 3 883 €] | 4 940 € | 0.8773 | 3 839 € | 0.8826 |
| random_forest | 3 895 € | [3 736 € ; 4 065 €] | 5 229 € | 0.8625 | 4 052 € | 0.873 |
| lightgbm | 3 799 € | [3 632 € ; 3 959 €] | 5 071 € | 0.8707 | 3 906 € | 0.8793 |
| xgboost | 3 838 € | [3 669 € ; 3 992 €] | 5 102 € | 0.8691 | 3 929 € | 0.8781 |
| catboost | 3 738 € | [3 585 € ; 3 888 €] | 4 978 € | 0.8754 | 3 824 € | 0.8798 |

**Meilleur sur entreprises jamais vues : catboost.** Couverture réelle de l'intervalle 10-90 % : 81% (cible 80 %).

## Expérience 3 — Prévision de la demande (WAPE, plus bas = mieux)
**Niveau skill** — 60 séries, 204 semaines.

| Modèle | 4 sem. | 13 sem. | 26 sem. | 52 sem. |
|---|---|---|---|---|
| naif | 0.3373 | 0.3826 | 0.3244 | 0.2678 |
| naif_saisonnier | 0.2678 | 0.2678 | 0.2678 | 0.2678 |
| moyenne_13s | 0.2853 | 0.2712 | 0.2523 | 0.2742 |
| lightgbm | 0.2202 | 0.225 | 0.2211 | 0.2401 |
| holt_winters | 0.2284 | 0.2299 | 0.231 | 0.2365 |

**Niveau metier** — 17 séries, 204 semaines.

| Modèle | 4 sem. | 13 sem. | 26 sem. | 52 sem. |
|---|---|---|---|---|
| naif | 0.3799 | 0.4224 | 0.3851 | 0.3509 |
| naif_saisonnier | 0.3509 | 0.3509 | 0.3509 | 0.3509 |
| moyenne_13s | 0.319 | 0.3053 | 0.2981 | 0.2932 |
| lightgbm | 0.2601 | 0.2585 | 0.2648 | 0.2844 |
| holt_winters | 0.2954 | 0.286 | 0.2858 | 0.2932 |

## Expérience 4 — Familles de métiers
| Algorithme | Clusters | Silhouette | ARI vs ROME |
|---|---|---|---|
| K-Means | 17 | 0.9555 | 1.0 |
| HDBSCAN | 17 | 0.9555 | 1.0 |

## Expérience 5 — Matching lexical vs sémantique vs Learning to Rank
500 CV de test, pool de 200 offres par CV. Pertinence : 2 = même métier + couverture >= 50 % + expérience suffisante ; 1 = même métier ; 0 sinon.

| Méthode | Precision@10 | Recall@10 | NDCG@10 | IC 95 % NDCG |
|---|---|---|---|---|
| lexical_tfidf | 0.87 | 0.348 | 0.713 | [0.698, 0.7275] |
| semantique_lsa | 0.8856 | 0.3542 | 0.6991 | [0.6834, 0.7154] |
| competences_couverture | 0.8418 | 0.3367 | 0.7997 | [0.7798, 0.8182] |
| hybride_heuristique | 0.8996 | 0.3598 | 0.8583 | [0.8464, 0.8706] |
| learning_to_rank | 0.923 | 0.3692 | 0.9332 | [0.9218, 0.9434] |

Le Recall@10 est plafonné à 10/25 = 0.40, puisque chaque pool contient 25 offres pertinentes.

## Expérience 6 — Explicabilité (SHAP, importance moyenne |valeur SHAP|)
| Variable | Importance |
|---|---|
| Similarité sémantique CV/offre | 1.2184 |
| Recouvrement des compétences | 0.9364 |
| Part des compétences de l'offre couvertes | 0.4999 |
| Nombre de compétences manquantes | 0.4776 |
| Similarité lexicale CV/offre | 0.3737 |
| Expérience manquante (années) | 0.0789 |
| Expérience au-delà du requis (années) | 0.0668 |
| Nombre de compétences en commun | 0.0177 |
| Même région | 0.0 |

## Limites communes
- Toute prédiction est indicative ; les incertitudes sont publiées avec les résultats.
- Les modèles doivent être réévalués à chaque nouvelle collecte (dérive du marché).
