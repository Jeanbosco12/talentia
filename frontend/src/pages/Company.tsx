import { FileUp, Plus, Trash2, Users } from "lucide-react";
import { useState } from "react";
import type { PageProps } from "../App";
import { dec, eur, num, pct, postForm, postJson, useApi, type Emerging, type Region, type Salaries, type SkillShare } from "../api";
import { Bars } from "../charts";
import { ChartPanel, Chip, Figures, PageHead, Panel, Problem, Select } from "../ui";

type Needs = { top_skills: SkillShare[]; emerging_skills: Emerging[]; salaries: Salaries; regions: Region[] };
type Ranking = { profile: string; weighted_coverage: number | null; n_skills: number; missing_priority: string[]; covered: string[] }[];
type Profile = { id: number; name: string; text: string };
let next = 3;

export function Company({ metiers }: PageProps) {
  const [metier, setMetier] = useState(metiers.includes("Data Analyst") ? "Data Analyst" : metiers[0]);
  const needs = useApi<Needs>("/company/needs", { metier });
  const n = needs.data, s = n?.salaries;
  const hard = n?.top_skills.filter((x) => x.category !== "savoir_etre") ?? [];
  const up = n?.emerging_skills.filter((e) => e.delta_points > 0) ?? [];
  return (
    <>
      <PageHead title={s?.n && !needs.loading ? <>{metier}{"\u00a0"}: {eur(s.median)} de salaire médian affiché</> : <>{metier}</>}>Ce que demandent et proposent les entreprises qui recrutent sur ce métier, sur 12 mois.</PageHead>
      <div className="mb-6 max-w-sm"><Select label="Métier à recruter" value={metier} onChange={setMetier} options={metiers} /></div>
      {s?.n ? <Figures items={[
        { label: "La moitié des offres propose entre", value: `${num(s.p25)} et ${eur(s.p75)}`, detail: "brut annuel" },
        { label: "Offres affichant un salaire", value: num(s.n) },
        { label: "Première zone de concurrence", value: n!.regions[0]?.region ?? "n.d.", detail: n!.regions[0] ? `${pct(n!.regions[0].share)} des offres` : undefined },
      ]} /> : null}
      <div className="grid items-start gap-5 lg:grid-cols-2">
        <div className="grid min-w-0 gap-5">
        <ChartPanel title="Compétences attendues" note="Part des offres du métier" file="competences_attendues" state={needs} rows={hard.map((x) => ({ Compétence: x.label, "Part (%)": +(100 * x.share).toFixed(1) }))}>
          <Bars items={hard.map((x) => ({ key: x.skill_id, label: x.label, value: x.share, display: pct(x.share), detail: `${num(x.n_offers)} offres` }))} />
        </ChartPanel>
          <ChartPanel title="Où se trouve la concurrence" file="zones" state={needs} rows={(n?.regions ?? []).map((r) => ({ Région: r.region, Offres: r.n_offers, "Part (%)": +(100 * r.share).toFixed(1) }))}>
            <Bars items={(n?.regions ?? []).map((r) => ({ key: r.region, label: r.region, value: r.share, display: pct(r.share), detail: `${num(r.n_offers)} offres` }))} />
          </ChartPanel>
        </div>
        <div className="grid content-start gap-5">
          <ChartPanel title="Salaire médian selon l'expérience" file="salaire_experience" state={needs} empty="Aucune offre n'affiche de salaire pour ce métier." rows={Object.entries(s?.median_by_experience ?? {}).map(([k, v]) => ({ Expérience: k, "Salaire (€)": v }))}>
            <Bars items={Object.entries(s?.median_by_experience ?? {}).map(([k, v]) => ({ key: k, label: k[0].toUpperCase() + k.slice(1), value: v, display: eur(v) }))} />
          </ChartPanel>
          <ChartPanel title="Compétences en progression" note="Gain en points sur un an" file="progression" state={needs} empty="Aucune progression mesurable." rows={up.map((e) => ({ Compétence: e.label, "Gain (points)": e.delta_points }))}>
            <Bars items={up.map((e) => ({ key: e.skill_id, label: e.label, value: e.delta_points, display: `+${dec(e.delta_points)} pt` }))} />
          </ChartPanel>
        </div>
      </div>
      <Compare metier={metier} />
    </>
  );
}

function Compare({ metier }: { metier: string }) {
  const [list, setList] = useState<Profile[]>([{ id: 1, name: "Profil 1", text: "" }, { id: 2, name: "Profil 2", text: "" }]);
  const [res, setRes] = useState<{ metier: string; ranking: Ranking } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (id: number, p: Partial<Profile>) => setList((l) => l.map((x) => (x.id === id ? { ...x, ...p } : x)));
  const load = async (id: number, f?: File) => {
    if (!f) return;
    setError(null);
    try { const d = new FormData(); d.set("file", f); set(id, { text: (await postForm<{ text: string }>("/candidate/extract-text", d)).text }); }
    catch (e) { setError((e as Error).message); }
  };
  const names = list.map((p) => p.name.trim());
  const ready = list.every((p) => p.text.trim().length > 10) && names.every(Boolean) && new Set(names).size === names.length;
  const run = async () => {
    setBusy(true); setError(null);
    try { setRes(await postJson("/company/compare-profiles", { metier, profiles: Object.fromEntries(list.map((p) => [p.name.trim(), p.text])) })); }
    catch (e) { setError((e as Error).message); }
    setBusy(false);
  };
  return (
    <Panel className="mt-5" title="Comparer des profils" note={`Compétences techniques couvertes pour ${metier}. Ce classement aide à lire des CV, il ne remplace pas un entretien.`}>
      <div className="grid gap-4 md:grid-cols-2">
        {list.map((p) => (
          <div key={p.id}>
            <div className="mb-1.5 flex items-center gap-1">
              <input value={p.name} onChange={(e) => set(p.id, { name: e.target.value })} aria-label="Nom du profil" className="field font-medium" />
              <label title="Importer un CV" className="cursor-pointer rounded-md p-2 text-muted focus-within:outline-2 focus-within:outline-s1 hover:bg-ground hover:text-ink"><FileUp size={18} /><input type="file" accept=".pdf,.txt" aria-label={`Importer un CV pour ${p.name}`} className="sr-only" onChange={(e) => { load(p.id, e.target.files?.[0]); e.target.value = ""; }} /></label>
              {list.length > 2 && <button type="button" aria-label={`Supprimer ${p.name}`} title="Supprimer" onClick={() => setList((l) => l.filter((x) => x.id !== p.id))} className="rounded-md p-2 text-muted hover:bg-ground hover:text-ink"><Trash2 size={18} /></button>}
            </div>
            <textarea value={p.text} onChange={(e) => set(p.id, { text: e.target.value })} aria-label={`CV de ${p.name}`} placeholder="Collez le CV ou importez un fichier" className="field h-28" />
          </div>
        ))}
      </div>
      <div className="mt-4 flex flex-wrap gap-3">
        <button type="button" disabled={!ready || busy} onClick={run} className="btn btn-primary"><Users size={18} />Comparer</button>
        {list.length < 6 && <button type="button" onClick={() => { const id = next++; setList((l) => [...l, { id, name: `Profil ${id}`, text: "" }]); }} className="btn btn-quiet"><Plus size={18} />Ajouter un profil</button>}
      </div>
      {error && <div className="mt-4"><Problem text={error} /></div>}
      {res && (
        <div className="mt-6">
          {res.metier !== metier && <p className="mb-2 text-sm text-muted">Résultat calculé pour {res.metier}. Relancez la comparaison pour {metier}.</p>}
          <ol className="divide-y divide-line border-t border-line">
            {res.ranking.map((r) => (
              <li key={r.profile} className="grid gap-3 py-4 md:grid-cols-[12rem_1fr_1fr]">
                <div><p className="font-semibold">{r.profile}</p><p className="font-display text-2xl font-semibold">{pct(r.weighted_coverage)}</p></div>
                <div><p className="mb-1 text-sm text-muted">Couvertes</p><div className="flex flex-wrap gap-1.5">{r.covered.length ? r.covered.slice(0, 10).map((c) => <Chip key={c} tone="have">{c}</Chip>) : <span className="text-sm">Aucune</span>}</div></div>
                <div><p className="mb-1 text-sm text-muted">Manquantes, essentielles ou importantes</p><div className="flex flex-wrap gap-1.5">{r.missing_priority.length ? r.missing_priority.slice(0, 10).map((c) => <Chip key={c} tone="miss">{c}</Chip>) : <span className="text-sm">Aucune</span>}</div></div>
              </li>
            ))}
          </ol>
        </div>
      )}
    </Panel>
  );
}
