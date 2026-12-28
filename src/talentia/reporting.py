"""Génère reports/RESULTS.md à partir des résultats d'expériences (JSON)."""

from __future__ import annotations

import json
from pathlib import Path

from talentia.config import Settings, get_settings


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text("utf-8")) if p.exists() else None


def _table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _eur(v) -> str:
    return f"{v:,.0f} €".replace(",", " ") if isinstance(v, (int, float)) else str(v)


def build_report(settings: Settings | None = None) -> Path:
    s = settings or get_settings()
    e = s.experiments_dir
    dq = _load(s.reports_dir / "data_quality.json")
    parts = ["# TALENTIA AI — Résultats des expériences", ""]
    if dq:
        src = "synthétiques" if any("synthetic" in f for f in dq.get("raw_files", [])) else "réelles (France Travail)"
        n, d = f"{dq['n_offers']:,}".replace(",", " "), f"{dq['n_duplicates_removed']:,}".replace(",", " ")
        parts += [f"> Données **{src}** : {n} offres après dédoublonnage ({d} doublons retirés), "
                  f"période {dq['period'][0][:10]} → {dq['period'][1][:10]}, salaire affiché dans {dq['salary_coverage']:.0%} des offres, "
                  f"{dq['mean_skills_per_offer']} compétences extraites par offre en moyenne.", ""]
        if src == "synthétiques":
            parts += ["> **Attention.** Ces chiffres valident le code et le protocole. Ils ne décrivent pas le marché réel : relancez `talentia run-all --source france_travail` avec vos identifiants API.", ""]

    x = _load(e / "exp1_skill_extraction.json")
    if x:
        parts += ["## Expérience 1 — Extraction des compétences", f"Vérité terrain : {x['gold_source']} · test : {x['split']['n_test']} offres (split temporel).", "",
                  _table([[k, v["precision"], v["recall"], v["f1"], v["macro_f1"]] for k, v in x["results"].items()],
                         ["Méthode", "Précision", "Rappel", "F1 micro", "F1 macro"]), "",
                  f"**Meilleure méthode : {x['best_method']}.** Méthode de production : {x['production_method']}.", ""]
    x = _load(e / "job_classification.json")
    if x:
        parts += ["## Classification des offres par métier", _table([[k, v["f1_macro"], v["precision_macro"], v["recall_macro"], v["accuracy"]]
                                                                   for k, v in x["results"].items()], ["Modèle", "F1 macro", "Précision", "Rappel", "Exactitude"]), ""]
    x = _load(e / "exp2_salary.json")
    if x:
        rows = [[k, _eur(v["test_temporel"]["MAE"]), f"[{_eur(v['test_temporel']['MAE_ic95'][0])} ; {_eur(v['test_temporel']['MAE_ic95'][1])}]",
                 _eur(v["test_temporel"]["RMSE"]), v["test_temporel"]["R2"], _eur(v["entreprises_inconnues"]["MAE"]), v["entreprises_inconnues"]["R2"]]
                for k, v in x["results"].items()]
        parts += ["## Expérience 2 — Prédiction salariale",
                  f"{x['data']['offres_avec_salaire']} offres avec salaire ({x['data']['couverture_salaire']:.0%} du total).", "",
                  _table(rows, ["Modèle", "MAE (test temporel)", "IC 95 % MAE", "RMSE", "R²", "MAE (entreprises inconnues)", "R² (inconnues)"]), "",
                  f"**Meilleur sur entreprises jamais vues : {x['best_model_unseen_companies']}.** Couverture réelle de l'intervalle 10-90 % : "
                  f"{x['interval_10_90_coverage']:.0%} (cible 80 %).", ""]
    x = _load(e / "exp3_forecasting.json")
    if x:
        parts += ["## Expérience 3 — Prévision de la demande (WAPE, plus bas = mieux)"]
        for level, res in x["results"].items():
            bt = res["backtest"]
            models = [m for m in next(iter(bt.values())) if m != "n_points"]
            rows = [[m] + [bt[h][m]["WAPE"] for h in bt] for m in models]
            parts += [f"**Niveau {level}** — {res['n_series']} séries, {res['n_weeks']} semaines.", "",
                      _table(rows, ["Modèle"] + [f"{h[1:]} sem." for h in bt]), ""]
    x = _load(e / "exp4_clustering.json")
    if x:
        k, h = x["results"]["kmeans"], x["results"]["hdbscan"]
        parts += ["## Expérience 4 — Familles de métiers", _table([["K-Means", k["k"], k["silhouette"], k["ARI_vs_metier"]],
                                                                  ["HDBSCAN", h["n_clusters"], h["silhouette_hors_bruit"], h["ARI_vs_metier"]]],
                                                                 ["Algorithme", "Clusters", "Silhouette", "ARI vs ROME"]), ""]
    x = _load(e / "exp5_6_matching_shap.json")
    if x:
        k = x["protocol"]["k"]
        rows = [[m, v[f"precision@{k}"], v[f"recall@{k}"], v[f"ndcg@{k}"], v[f"ndcg@{k}_ic95"]] for m, v in x["results"].items()]
        parts += ["## Expérience 5 — Matching lexical vs sémantique vs Learning to Rank",
                  f"{x['protocol']['n_cv_test']} CV de test, pool de {x['protocol']['pool_par_cv']} offres par CV. Pertinence : {x['protocol']['pertinence']}.", "",
                  _table(rows, ["Méthode", f"Precision@{k}", f"Recall@{k}", f"NDCG@{k}", "IC 95 % NDCG"]), "",
                  f"Le Recall@{k} est plafonné à {k}/{x['protocol']['offres_meme_metier_par_pool']} = "
                  f"{k / x['protocol']['offres_meme_metier_par_pool']:.2f}, puisque chaque pool contient "
                  f"{x['protocol']['offres_meme_metier_par_pool']} offres pertinentes.", "",
                  "## Expérience 6 — Explicabilité (SHAP, importance moyenne |valeur SHAP|)",
                  _table([[x["exp6_shap"]["feature_labels"][f], v] for f, v in x["exp6_shap"]["global_mean_abs_shap"].items()], ["Variable", "Importance"]), ""]
    parts += ["## Limites communes", "- Toute prédiction est indicative ; les incertitudes sont publiées avec les résultats.",
              "- Les modèles doivent être réévalués à chaque nouvelle collecte (dérive du marché).", ""]
    out = s.reports_dir / "RESULTS.md"
    out.write_text("\n".join(parts), "utf-8")
    return out
