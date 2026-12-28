import { RotateCcw } from "lucide-react";
import { useState } from "react";
import type { PageProps } from "../App";
import { category, day, eur, num, pct, signed, dec, month, useApi, type Emerging, type Metier, type Overview, type Region, type Salaries, type SkillShare } from "../api";
import { Bars, FranceMap, TrendChart } from "../charts";
import { ChartPanel, Figures, PageHead, Problem, Segmented, Select } from "../ui";

export function Market({ metiers, regions }: PageProps) {
  const [metier, setMetier] = useState("");
  const [region, setRegion] = useState("");
  const [months, setMonths] = useState(12);
  const f = { metier, region };
  const ov = useApi<Overview>("/market/overview", { ...f, months });
  const skills = useApi<SkillShare[]>("/market/top-skills", { ...f, months, n: 15, include_soft: false });
  const trend = useApi<{ period: string; n_offers: number }[]>("/market/trends", f);
  const byMetier = useApi<Metier[]>("/market/metiers", { region, months });
  const byRegion = useApi<Region[]>("/market/regions", { metier, months });
  const rising = useApi<Emerging[]>("/market/emerging-skills", { ...f, n: 10 });
  const sal = useApi<Salaries>("/market/salaries", { ...f, months });
  const o = ov.data;
  const top = skills.data?.find((s) => s.category !== "langue");
  const scope = `${metier || "tous métiers"}${region ? `, ${region}` : ""}`;
  const up = rising.data?.filter((e) => e.delta_points > 0) ?? [];

  return (
    <>
      <PageHead title={ov.loading ? (metier ? `Offres pour ${metier}` : "Offres d'emploi") : o && o.n_offers > 0 ? <>{num(o.n_offers)} offres {metier ? `pour ${metier}` : "d'emploi"}{o.growth != null && <>, {signed(o.growth)} {months === 12 ? "sur un an" : "sur la période"}</>}</> : "Aucune offre pour ces filtres"}>
        {top && o && !ov.loading && !skills.loading ? <>{top.label} est la compétence technique la plus citée ({pct(top.share)} des offres). Dernière offre collectée le {day(o.last_offer_date)}.</> : null}
      </PageHead>

      <div className="mb-6 grid items-end gap-4 sm:grid-cols-2 lg:grid-cols-[1fr_1fr_auto_auto]">
        <Select label="Métier" value={metier} onChange={setMetier} options={[["", "Tous les métiers"], ...metiers]} />
        <Select label="Région" value={region} onChange={setRegion} options={[["", "Toute la France"], ...regions]} />
        <Segmented label="Période" value={months} onChange={setMonths} options={[[3, "3 mois"], [6, "6 mois"], [12, "12 mois"], [24, "24 mois"]]} />
        {(metier || region || months !== 12) && <button type="button" className="btn btn-quiet justify-self-start" onClick={() => { setMetier(""); setRegion(""); setMonths(12); }}><RotateCcw size={16} />Réinitialiser</button>}
      </div>
      {ov.error && <div className="mb-6"><Problem text={ov.error} retry={ov.retry} /></div>}

      {o && o.n_offers > 0 && <Figures items={[
        { label: "Entreprises qui recrutent", value: num(o.n_companies) },
        { label: "Part de CDI", value: pct(o.share_cdi) },
        { label: "Salaire médian affiché", value: eur(o.median_salary), detail: "brut annuel" },
        { label: "Offres affichant un salaire", value: pct(o.salary_coverage) },
      ]} />}

      <div className="grid items-start gap-5 lg:grid-cols-2">
        <ChartPanel title="Offres publiées par mois" note={`Mois complets, ${scope}`} file="offres_par_mois" state={trend} className="lg:col-span-2"
          rows={(trend.data ?? []).map((t) => ({ Mois: month(t.period), Offres: t.n_offers }))}>
          <TrendChart data={trend.data ?? []} />
        </ChartPanel>
        <ChartPanel title="Compétences les plus demandées" note="Part des offres qui les citent, hors savoir-être" file="competences" state={skills}
          rows={(skills.data ?? []).map((s) => ({ Compétence: s.label, Catégorie: category(s.category), Offres: s.n_offers, "Part (%)": +(100 * s.share).toFixed(1) }))}>
          <Bars items={(skills.data ?? []).map((s) => ({ key: s.skill_id, label: s.label, value: s.share, display: pct(s.share), detail: `${num(s.n_offers)} offres, ${category(s.category)}` }))} />
        </ChartPanel>
        <ChartPanel title="Métiers les plus recherchés" note="Cliquez sur un métier pour filtrer la page" file="metiers" state={byMetier}
          rows={(byMetier.data ?? []).map((m) => ({ Métier: m.metier, Offres: m.n_offers, "Salaire médian (€)": m.median_salary }))}>
          <Bars picked={metier} onPick={(k) => setMetier(k === metier ? "" : k)}
            items={(byMetier.data ?? []).slice(0, 17).map((m) => ({ key: m.metier, label: m.metier, value: m.n_offers, display: num(m.n_offers), detail: `Salaire médian ${eur(m.median_salary)}` }))} />
        </ChartPanel>
        <ChartPanel title="Où sont les offres" note="Cliquez sur une région pour filtrer la page" file="regions" state={byRegion}
          rows={(byRegion.data ?? []).map((r) => ({ Région: r.region, Offres: r.n_offers, "Part (%)": +(100 * r.share).toFixed(1), "Salaire médian (€)": r.median_salary }))}>
          <FranceMap regions={byRegion.data ?? []} picked={region} onPick={setRegion} />
        </ChartPanel>
        <div className="grid content-start gap-5">
          <ChartPanel title="Compétences en progression" note="Gain en points de part des offres, 6 derniers mois face à la même période un an plus tôt" file="competences_en_progression" state={rising}
            empty="Pas assez d'historique ou d'offres pour mesurer une progression."
            rows={up.map((e) => ({ Compétence: e.label, "Il y a un an (%)": +(100 * e.share_year_before).toFixed(1), "Aujourd'hui (%)": +(100 * e.share_now).toFixed(1), "Gain (points)": e.delta_points }))}>
            <Bars items={up.map((e) => ({ key: e.skill_id, label: e.label, value: e.delta_points, display: `+${dec(e.delta_points)} pt`, detail: `${pct(e.share_year_before, 1)} il y a un an, ${pct(e.share_now, 1)} aujourd'hui` }))} />
          </ChartPanel>
          <ChartPanel title="Salaire médian selon l'expérience" note={sal.data?.n ? `Brut annuel, ${num(sal.data.n)} offres affichant un salaire` : undefined} file="salaires" state={sal}
            empty="Aucune offre de cette sélection n'affiche de salaire."
            rows={Object.entries(sal.data?.median_by_experience ?? {}).map(([k, v]) => ({ Expérience: k, "Salaire médian (€)": v }))}>
            <Bars items={Object.entries(sal.data?.median_by_experience ?? {}).map(([k, v]) => ({ key: k, label: k[0].toUpperCase() + k.slice(1), value: v, display: eur(v) }))} />
          </ChartPanel>
        </div>
      </div>
    </>
  );
}
