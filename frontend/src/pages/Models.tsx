import { useMemo, useState } from "react";
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import type { PageProps } from "../App";
import { dec, eur, num, pct, useApi } from "../api";
import { Bars, Tip } from "../charts";
import { Async, ChartPanel, Chip, PageHead, Panel, Select } from "../ui";

type Exps = Record<string, any>;
const NAMES: Record<string, string> = {
  libelles_exacts: "Libellés exacts", dictionnaire_synonymes: "Dictionnaire et synonymes", dictionnaire_synonymes_negation: "Dictionnaire, synonymes, négation", tfidf_logreg: "TF-IDF et régression", camembert_token_classification: "CamemBERT",
  baseline_mediane_metier_experience: "Médiane par métier (référence)", ridge: "Ridge", random_forest: "Random Forest", lightgbm: "LightGBM", xgboost: "XGBoost", catboost: "CatBoost",
  lexical_tfidf: "Lexical (TF-IDF)", semantique_lsa: "Sémantique (LSA)", semantique_sentence_transformers: "Sémantique (embeddings)", competences_couverture: "Couverture des compétences", hybride_heuristique: "Hybride", learning_to_rank: "Learning to Rank",
  naif: "Naïf", naif_saisonnier: "Naïf saisonnier (référence)", moyenne_13s: "Moyenne 13 semaines", holt_winters: "Holt-Winters",
};
const nice = (k: string) => NAMES[k] ?? k;

export function Models({ health }: PageProps) {
  const x = useApi<Exps>("/experiments");
  const e = x.data ?? {};
  const [h, setH] = useState("h52");
  const [level, setLevel] = useState("skill");
  const sk = e.exp1_skill_extraction, sal = e.exp2_salary, fc = e.exp3_forecasting?.results?.[level], ma = e.exp5_6_matching_shap;
  const bt = fc?.backtest?.[h];
  const limits: string[] = [sk, sal, e.exp3_forecasting, e.exp4_clustering, ma].flatMap((v) => v?.limits ?? []);
  const rank = (o: Record<string, any> | undefined, f: (v: any) => number, asc = false) => Object.entries(o ?? {}).filter(([, v]) => v && typeof v === "object").map(([k, v]) => ({ k, v: f(v), raw: v })).sort((a, b) => (asc ? a.v - b.v : b.v - a.v));
  const S = rank(sal?.results, (v) => v.entreprises_inconnues.MAE, true), F = rank(bt, (v) => v.WAPE, true), M = rank(ma?.results, (v) => v["ndcg@10"]), K = rank(sk?.results, (v) => v.f1);

  return (
    <>
      <PageHead title="Chaque modèle est comparé à une référence simple">Les tests portent sur des semaines postérieures à l'entraînement. La référence dit si un modèle complexe apporte vraiment quelque chose.</PageHead>
      <Async state={x} empty={!Object.keys(e).length} emptyText="Aucun résultat. Lancez « talentia train ».">
        <div className="grid items-start gap-5 lg:grid-cols-2">
          {sal && <ChartPanel title="Salaires" note={`Erreur moyenne sur des entreprises jamais vues, plus court = mieux. L'intervalle à 80 % contient ${pct(sal.interval_10_90_coverage)} des salaires réels.`} file="exp_salaires"
            rows={S.map(({ k, raw }) => ({ Modèle: nice(k), "Erreur, entreprises inconnues (€)": raw.entreprises_inconnues.MAE, "Erreur, semaines futures (€)": raw.test_temporel.MAE, "R²": raw.test_temporel.R2 }))}>
            <Bars items={S.map(({ k, v }) => ({ key: k, label: nice(k), value: v, display: eur(v) }))} />
          </ChartPanel>}
          {ma && <ChartPanel title="Matching CV et offres" note={`NDCG@10 sur ${num(ma.protocol.n_cv_test)} CV de test, plus long = mieux`} file="exp_matching"
            rows={M.map(({ k, raw }) => ({ Méthode: nice(k), "NDCG@10": raw["ndcg@10"], "IC 95 %": raw["ndcg@10_ic95"].map((v: number) => dec(v, 3)).join(" à "), "Précision@10": raw["precision@10"] }))}>
            <Bars max={1} items={M.map(({ k, v, raw }) => ({ key: k, label: nice(k), value: v, display: dec(v, 2), detail: `intervalle à 95 % : ${raw["ndcg@10_ic95"].map((z: number) => dec(z, 3)).join(" à ")}` }))} />
          </ChartPanel>}
          {fc && <ChartPanel title="Prévisions" note="Erreur relative (WAPE) en validation glissante, plus court = mieux" file="exp_previsions"
            rows={F.map(({ k, raw }) => ({ Modèle: nice(k), "WAPE (%)": +(100 * raw.WAPE).toFixed(1), "Erreur moyenne (offres)": raw.MAE }))}>
            <div className="mb-4 grid grid-cols-2 gap-3">
              <Select label="Horizon" value={h} onChange={setH} options={Object.keys(fc.backtest).map((k): [string, string] => [k, `${k.slice(1)} semaines`])} />
              <Select label="Série" value={level} onChange={setLevel} options={[["skill", "Compétences"], ["metier", "Métiers"]].filter(([k]) => e.exp3_forecasting.results[k]) as [string, string][]} />
            </div>
            <Bars items={F.map(({ k, v }) => ({ key: k, label: nice(k), value: v, display: pct(v, 1) }))} />
          </ChartPanel>}
          {sk && <ChartPanel title="Extraction des compétences" note={`F1 sur ${num(sk.split.n_test)} offres, plus long = mieux`} file="exp_competences"
            rows={K.map(({ k, raw }) => ({ Méthode: nice(k), Précision: raw.precision, Rappel: raw.recall, F1: raw.f1, "F1 macro": raw.macro_f1 }))}>
            <Bars max={1} items={K.map(({ k, v }) => ({ key: k, label: nice(k), value: v, display: dec(v, 3) }))} />
          </ChartPanel>}
          {ma?.calibration && <ChartPanel title="Le score de compatibilité est-il fiable ?" note="Pour chaque tranche de score, part des offres réellement très pertinentes. Un bon score suit la diagonale." file="calibration"
            rows={ma.calibration.bins.map((b: any) => ({ "Score moyen (%)": +(100 * b.score_moyen).toFixed(1), "Taux observé (%)": +(100 * b.taux_observe).toFixed(1), Couples: b.n }))}><Calibration bins={ma.calibration.bins} /></ChartPanel>}
          {ma?.exp6_shap && <ChartPanel title="Ce qui pèse dans le score de matching" note="Importance moyenne (valeurs SHAP)" file="shap" rows={Object.entries(ma.exp6_shap.global_mean_abs_shap).map(([k, v]) => ({ Variable: ma.exp6_shap.feature_labels[k], Importance: v as number }))}>
            <Bars items={Object.entries(ma.exp6_shap.global_mean_abs_shap as Record<string, number>).map(([k, v]) => ({ key: k, label: ma.exp6_shap.feature_labels[k], value: v, display: dec(v, 2) }))} />
          </ChartPanel>}
          {health.models.job_clusters && <Clusters />}
          {limits.length > 0 && <Panel title="Limites à garder en tête" className="lg:col-span-2"><ul className="grid list-disc gap-x-10 gap-y-2 pl-5 text-sm leading-relaxed md:grid-cols-2">{limits.map((l) => <li key={l}>{l}</li>)}</ul></Panel>}
        </div>
      </Async>
    </>
  );
}

const ax = { tick: { fill: "#56627f", fontSize: 12 }, tickLine: false, axisLine: { stroke: "#dbe1ec" } } as const;

function Calibration({ bins }: { bins: { score_moyen: number; taux_observe: number; n: number }[] }) {
  return (
    <ResponsiveContainer width="100%" height={300}>
      <ScatterChart margin={{ top: 8, right: 16, left: 0, bottom: 20 }}>
        <CartesianGrid stroke="#e8ecf4" />
        <XAxis type="number" dataKey="score_moyen" domain={[0, 1]} tickFormatter={(v) => pct(v)} {...ax} label={{ value: "Score affiché", position: "insideBottom", offset: -12, fill: "#56627f", fontSize: 12 }} />
        <YAxis type="number" dataKey="taux_observe" domain={[0, 1]} tickFormatter={(v) => pct(v)} width={52} {...ax} label={{ value: "Taux observé", angle: -90, position: "insideLeft", offset: 8, fill: "#56627f", fontSize: 12 }} />
        <Tooltip content={({ active, payload }) => { const b = active && payload?.[0]?.payload; return b?.n ? <Tip title={`Score ${pct(b.score_moyen)}`} lines={[`Observé : ${pct(b.taux_observe)}`, `${num(b.n)} couples CV et offre`]} /> : null; }} />
        <Scatter data={[{ score_moyen: 0, taux_observe: 0 }, { score_moyen: 1, taux_observe: 1 }]} line={{ stroke: "#56627f", strokeWidth: 1.5, strokeDasharray: "6 4" }} shape={() => <g />} isAnimationActive={false} />
        <Scatter data={bins} line={{ stroke: "#257de0", strokeWidth: 2 }} fill="#257de0" stroke="#fff" strokeWidth={2} shape={(p: any) => <circle cx={p.cx} cy={p.cy} r={6} fill="#257de0" stroke="#fff" strokeWidth={2} />} isAnimationActive={false} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

function Clusters() {
  const c = useApi<{ clusters: { cluster: number; metiers_rome: Record<string, number>; titles: string[]; top_skills: Record<string, number> }[]; projection: { title: string; x: number; y: number; cluster: number; metier: string }[] }>("/market/clusters");
  const names = useMemo(() => (c.data?.clusters ?? []).map((k): [string, string] => [String(k.cluster), Object.keys(k.metiers_rome).slice(0, 2).join(" et ")]).sort((a, b) => a[1].localeCompare(b[1], "fr")), [c.data]);
  const [pick, setPick] = useState("");
  const id = pick || names[0]?.[0] || "";
  const g = c.data?.clusters.find((k) => String(k.cluster) === id);
  const pts = c.data?.projection ?? [];
  const dot = (color: string, r: number) => (p: any) => <circle cx={p.cx} cy={p.cy} r={r} fill={color} stroke="#fff" strokeWidth={1.5} onClick={() => setPick(String(p.cluster))} className="cursor-pointer" />;
  return (
    <ChartPanel title="Familles de métiers" note="Chaque point est un intitulé de poste, placé selon ses compétences. Les familles sont trouvées sans connaître le métier." file="familles" state={c} className="lg:col-span-2"
      rows={pts.map((p) => ({ Intitulé: p.title, Métier: p.metier, Famille: p.cluster }))}>
      <div className="grid gap-6 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <ResponsiveContainer width="100%" height={340}>
          <ScatterChart margin={{ top: 8, right: 8, left: 8, bottom: 8 }}>
            <XAxis type="number" dataKey="x" hide domain={["dataMin - 0.05", "dataMax + 0.05"]} /><YAxis type="number" dataKey="y" hide domain={["dataMin - 0.05", "dataMax + 0.05"]} />
            <Tooltip content={({ active, payload }) => { const p = active && payload?.[0]?.payload; return p ? <Tip title={p.title} lines={[p.metier]} /> : null; }} />
            <Scatter data={pts.filter((p) => String(p.cluster) !== id)} shape={dot("#b7c0d1", 5)} isAnimationActive={false} />
            <Scatter data={pts.filter((p) => String(p.cluster) === id)} shape={dot("#257de0", 7)} isAnimationActive={false} />
          </ScatterChart>
        </ResponsiveContainer>
        <div className="space-y-4">
          <Select label="Famille mise en évidence" value={id} onChange={setPick} options={names} />
          {g && <><div><h3 className="mb-1 text-sm font-semibold">Compétences typiques</h3><div className="flex flex-wrap gap-1.5">{Object.entries(g.top_skills).map(([k, v]) => <Chip key={k}>{k} {pct(v)}</Chip>)}</div></div>
            <div><h3 className="mb-1 text-sm font-semibold">Intitulés</h3><p className="text-sm text-muted">{g.titles.join(", ")}</p></div></>}
        </div>
      </div>
    </ChartPanel>
  );
}
