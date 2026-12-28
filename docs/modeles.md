# Fiches modèles

Chaque artefact `artifacts/<nom>.joblib` est accompagné de `<nom>.meta.json` : date, version du code, version de Python, empreinte des données, métriques de test. L'endpoint `/models` les expose.

## job_classifier — rattachement d'un texte à un métier ROME
- **Entrée** : intitulé (pondéré ×2) + description. **Sortie** : métier et probabilités.
- **Modèles comparés** : régression logistique, SVM linéaire calibré, Random Forest (TF-IDF 1-2 grammes). Le meilleur F1 macro est retenu.
- **Évaluation** : split temporel ; F1 macro, précision, rappel, exactitude, classes les plus difficiles.
- **Usage** : métier probable d'un CV (combiné à parts égales aux intitulés de poste écrits dans le CV, `nlp/titles.py`), contrôle des offres mal codées.
- **Limites** : métiers hybrides, ROME trop fin ou trop large selon les cas.

## salary_model — salaire brut annuel affiché
- **Variables** : métier, région, contrat, qualification, formation, expérience, tendance temporelle, nombre de compétences, présence des 80 compétences les plus fréquentes.
- **Cible** : log(salaire). **Évaluation** : test temporel et entreprises jamais vues, IC bootstrap de la MAE.
- **Intervalle** : split conformal (quantiles 10/90 % des résidus sur données non vues). La couverture est vérifiée sur des entreprises inconnues.
- **Limites** : biais de sélection des offres affichant un salaire ; salaire affiché ≠ salaire signé.

## forecast_skill / forecast_metier — demande hebdomadaire
- **Séries** : top 60 compétences et top 30 métiers de la dernière année.
- **Modèle** : LightGBM global direct (un modèle par horizon). Variables : retards, moyennes mobiles 4/13/52 semaines, valeur un an plus tôt, semaine de l'année, niveau moyen. Quantiles 10/50/90 %.
- **Évaluation** : 6 origines glissantes, comparaison au naïf, au naïf saisonnier, à la moyenne 13 semaines et à Holt-Winters.
- **Limites** : ruptures (réglementation, crise), faibles volumes par série, historique de 2 ans minimum.

## matcher — compatibilité CV ↔ offre
- **Étage 1** : 300 offres candidates (TF-IDF + embeddings ou LSA, offres des 90 derniers jours).
- **Étage 2** : LightGBM LambdaRank sur 9 variables interprétables. Score 0-100 absolu : régression logistique calibrée sur 15 % des CV, qui estime la probabilité que l'offre soit très pertinente.
- **Explication** : 5 principales contributions SHAP par offre.
- **Évaluation** : Precision@10, Recall@10, NDCG@10 (IC bootstrap) sur des CV de test.
- **Limites** : pertinence de référence synthétique. Les jugements humains sont nécessaires avant tout usage réel. Sans jugements, la production bascule sur le score hybride.

## job_clusters — familles de métiers
- **Représentation** : profil de compétences par intitulé normalisé (au moins 15 offres).
- **K-Means** : k choisi par silhouette (cosinus) ; HDBSCAN en comparaison ; ARI vs ROME.

## assistant_index — AI Market Analyst
- **Corpus** : fiches métier et compétence chiffrées, et 20 000 offres récentes. Recherche TF-IDF avec bonus sur les entités détectées.
- **Génération** : LLM Anthropic (si clé) avec obligation de citer les sources ; sinon mode extractif.
- **Évaluation recommandée** : jeu de 50 questions de référence, en vérifiant la présence des bonnes sources et l'exactitude des chiffres cités.

## Politique de mise à jour
- Collecte et ETL quotidiens ; ré-entraînement hebdomadaire (`orchestration/airflow_dag.py`).
- Comparer les métriques du nouveau modèle aux précédentes (`reports/experiments/*.json`) avant de remplacer un artefact.
- Surveiller la dérive : part d'offres sans compétence, couverture salariale, erreur des prévisions à mesure que les semaines réelles arrivent.
