import { ArrowDownRight, ArrowUpRight, Briefcase, CalendarDays, CheckCheck, FileText, ListChecks, MapPin, ScanSearch, ShieldCheck, Upload, X } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import type { PageProps } from "../App";
import { category, contract, day, dec, eur, pct, postForm, postJson, years, type Analysis, type Match } from "../api";
import { Bars } from "../charts";
import { ChartPanel, Chip, Figures, Loading, PageHead, Panel, Problem, Select } from "../ui";

export function Candidate({ metiers, regions }: PageProps) {
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [metier, setMetier] = useState("");
  const [region, setRegion] = useState("");
  const [exp, setExp] = useState("");
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<Analysis | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const out = useRef<HTMLDivElement>(null);

  const pick = (f?: File | null) => {
    if (!f) return;
    if (!/\.(pdf|txt)$/i.test(f.name)) return setError("Ce format n'est pas lu. Choisissez un PDF ou un fichier TXT.");
    if (f.size > 5 * 1024 * 1024) return setError("Ce fichier dépasse 5 Mo.");
    setError(null); setFile(f);
  };

  const run = async (target = metier) => {
    setBusy(true); setError(null);
    try {
      let r: Analysis;
      const e = exp.trim() === "" ? null : Number(exp.replace(",", "."));
      if (e !== null && !(e >= 0 && e <= 50)) throw new Error("L'expérience doit être un nombre d'années entre 0 et 50.");
      if (file) {
        const f = new FormData();
        f.set("file", file); f.set("target_metier", target); f.set("region", region);
        if (e !== null) f.set("experience_years", String(e));
        r = await postForm("/candidate/analyze-file", f);
      } else r = await postJson("/candidate/analyze", { text, target_metier: target || null, region: region || null, experience_years: e });
      setRes(r);
      requestAnimationFrame(() => out.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch (x) { setError((x as Error).message); }
    setBusy(false);
  };

  return (
    <>
      <PageHead title="Comparez un CV aux offres du marché">Le CV est analysé en mémoire et n'est jamais enregistré. Les e-mails, téléphones et liens sont retirés avant l'analyse.</PageHead>
      <Panel>
        <form onSubmit={(e) => { e.preventDefault(); run(); }} className="grid gap-5 lg:grid-cols-2">
          <div>
            <p className="mb-1 text-sm font-medium">Fichier du CV</p>
            <input ref={input} type="file" accept=".pdf,.txt" className="sr-only" tabIndex={-1} aria-label="Fichier du CV" onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
            {file ? (
              <div className="flex h-40 items-center gap-3 rounded-md border border-line bg-ground px-4">
                <FileText size={28} className="shrink-0 text-brand" />
                <div className="min-w-0 flex-1"><p className="truncate font-medium">{file.name}</p><p className="text-sm text-muted">{dec(file.size / 1e6)} Mo</p></div>
                <button type="button" onClick={() => setFile(null)} aria-label="Retirer le fichier" title="Retirer le fichier" className="rounded-md p-2 text-muted hover:bg-white hover:text-ink"><X size={18} /></button>
              </div>
            ) : (
              <button type="button" onClick={() => input.current?.click()} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
                onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files[0]); }}
                className={`flex h-40 w-full flex-col items-center justify-center gap-2 rounded-md border-2 border-dashed text-sm ${over ? "border-s1 bg-brand-soft" : "border-line bg-ground hover:border-s1"}`}>
                <Upload size={24} className="text-brand" />
                <span><span className="font-semibold text-brand">Choisir un fichier</span> ou le déposer ici</span>
                <span className="text-muted">PDF ou TXT, 5 Mo maximum</span>
              </button>
            )}
          </div>
          <div>
            <label htmlFor="cv" className="mb-1 block text-sm font-medium">Ou texte du CV</label>
            <textarea id="cv" value={text} disabled={!!file} onChange={(e) => setText(e.target.value)} placeholder={file ? "Le fichier choisi sera utilisé." : "Collez ici le contenu du CV"} className="field h-40 resize-none disabled:bg-ground" />
          </div>
          <div className="grid gap-4 sm:grid-cols-3 lg:col-span-2">
            <Select label="Métier visé" value={metier} onChange={setMetier} options={[["", "Détection automatique"], ...metiers]} />
            <Select label="Région" value={region} onChange={setRegion} options={[["", "Sans préférence"], ...regions]} hint="Sans choix, le salaire est estimé en Île-de-France." />
            <div>
              <label htmlFor="exp" className="mb-1 block text-sm font-medium">Années d'expérience</label>
              <input id="exp" inputMode="decimal" value={exp} onChange={(e) => setExp(e.target.value)} placeholder="Lues dans le CV" className="field" />
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-4 lg:col-span-2">
            <button type="submit" disabled={busy || (!file && text.trim().length < 30)} className="btn btn-primary"><ScanSearch size={18} />{busy ? "Analyse en cours" : "Analyser le CV"}</button>
            <p className="flex items-center gap-1.5 text-sm text-muted"><ShieldCheck size={16} />Aucune donnée du CV n'est envoyée à un service extérieur.</p>
          </div>
        </form>
        {error && <div className="mt-4"><Problem text={error} /></div>}
      </Panel>
      <div ref={out} className="scroll-mt-24 pt-6 lg:scroll-mt-4">
        {busy && !res && <Loading text="Lecture du CV et comparaison aux offres" />}
        {res && <div className={busy ? "opacity-60" : undefined}><Result res={res} onMetier={(m) => { setMetier(m); run(m); }} /></div>}
      </div>
    </>
  );
}

function experienceNote(e: Analysis["experience"]) {
  if (e.source === "saisie") return "Valeur que vous avez saisie";
  if (e.source === "aucune") return "Aucune durée lue, indiquez-la ci-dessus";
  if (e.source === "declaration") return "Durée annoncée dans le CV";
  const gap = e.declared_years != null && Math.abs(e.declared_years - e.years) >= 1;
  return `${e.months_from_dates} mois datés${gap ? `, ${e.declared_years} ans annoncés` : ""}`;
}

function Result({ res, onMetier }: { res: Analysis; onMetier: (m: string) => void }) {
  const g = res.skills_gap && !res.skills_gap.error ? res.skills_gap : null;
  const se = res.salary_estimate;
  const groups = useMemo(() => {
    const m = new Map<string, Analysis["skills"]>();
    for (const s of res.skills) m.set(s.category, [...(m.get(s.category) ?? []), s]);
    return [...m].sort((a, b) => b[1].length - a[1].length);
  }, [res]);
  const profile = g ? [...g.covered.map((x) => ({ ...x, have: true })), ...g.missing.map((x) => ({ ...x, have: false }))].filter((x) => x.category !== "savoir_etre").sort((a, b) => b.demand_share - a.demand_share) : [];

  return (
    <>
      <h2 className="mb-1 text-2xl font-semibold sm:text-3xl">{res.target_metier ?? "Métier non déterminé"}</h2>
      {res.metier_predictions.length > 0 && (
        <div className="mb-5 flex flex-wrap items-center gap-2 text-sm">
          <span className="text-muted">Métiers proches de ce CV :</span>
          {res.metier_predictions.map((m) => (
            <button key={m.metier} type="button" onClick={() => onMetier(m.metier)} aria-pressed={m.metier === res.target_metier}
              title={`Contenu du CV : ${pct(m.from_classifier)}. Intitulés cités : ${pct(m.from_titles)}`}
              className={`rounded-md border px-2.5 py-1 ${m.metier === res.target_metier ? "border-brand bg-brand-soft font-semibold" : "border-line bg-white hover:border-s1"}`}>{m.metier} {pct(m.probability)}</button>
          ))}
        </div>
      )}
      <Figures items={[
        { label: "Compétences techniques couvertes", value: g ? pct(g.weighted_coverage) : "n.d.", detail: "pondéré par la demande" },
        { label: "Expérience", value: years(res.experience.years), detail: experienceNote(res.experience) },
        { label: "Salaire estimé", value: se ? eur(se.p50) : "n.d.", detail: se ? `80 % des cas entre ${eur(se.p10)} et ${eur(se.p90)}, ${se.hypotheses.region}` : undefined },
        { label: "Compétences reconnues", value: String(res.skills.length), detail: `dont ${res.skills.filter((s) => s.inferred).length} déduites` },
      ]} />
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <div className="grid min-w-0 gap-5">
        <ChartPanel title="Le profil face à la demande" note="Part des offres du métier qui citent chaque compétence technique" file="profil_et_marche" empty="Pas assez d'offres pour ce métier."
          rows={profile.map((x) => ({ Compétence: x.label, "Part des offres (%)": +(100 * x.demand_share).toFixed(1), Priorité: x.priority, "Dans le CV": x.have ? "oui" : "non" }))}>
          <ul className="mb-3 flex gap-5 text-sm text-muted">
            <li className="flex items-center gap-2"><span className="h-3 w-5 rounded-r bg-s1" />Dans le CV</li>
            <li className="flex items-center gap-2"><span className="h-3 w-5 rounded-r border-[1.5px] border-[#c9551a] bg-[#fdeee5]" />À acquérir</li>
          </ul>
          <Bars items={profile.slice(0, 20).map((x) => ({ key: x.skill_id, label: x.label, value: x.demand_share, display: pct(x.demand_share), hollow: !x.have, detail: x.have ? "dans le CV" : "absente du CV" }))} />
        </ChartPanel>
          <Panel title="Compétences lues dans le CV" note="En italique : déduites d'une autre (Next.js suppose React)">
            <dl className="grid gap-x-6 gap-y-3 sm:grid-cols-2">
              {groups.map(([c, list]) => (
                <div key={c}><dt className="mb-1 text-sm text-muted">{category(c)}</dt><dd className="flex flex-wrap gap-1.5">{list.map((s) => <Chip key={s.skill_id} title={s.inferred ? "Déduite d'une autre compétence" : undefined}>{s.inferred ? <em>{s.label}</em> : s.label}</Chip>)}</dd></div>
              ))}
            </dl>
          </Panel>
        </div>
        <div className="grid content-start gap-5">
          {g && <Panel title="Parcours recommandé">
            <ol className="space-y-5">
              {g.learning_path.map((s, i) => (
                <li key={s.step} className="grid grid-cols-[1.75rem_1fr] gap-3">
                  <span className={`flex size-7 items-center justify-center rounded-full text-sm font-semibold ${s.status === "a_acquerir" ? "bg-night text-white" : "bg-brand-soft text-brand"}`}>{s.status === "acquise" ? <CheckCheck size={16} aria-label="Acquise" /> : i + 1}</span>
                  <div className="min-w-0">
                    <h3 className="font-semibold">{s.step}</h3>
                    {s.status === "a_acquerir"
                      ? <><div className="mt-1.5 flex flex-wrap gap-1.5">{s.skills.map((x) => <Chip key={x} tone="miss">{x}</Chip>)}</div><p className="mt-1.5 text-sm text-muted">{s.why!.replace(/(\d+)%/g, "$1\u00a0%")}</p></>
                      : <p className="text-sm text-muted">{s.status === "acquise" ? `Rien à ajouter : ${s.acquired.slice(0, 6).join(", ")}` : "Aucune compétence à ce niveau pour ce métier."}</p>}
                  </div>
                </li>
              ))}
            </ol>
          </Panel>}
          {g && g.soft_skills_to_highlight.length > 0 && <Panel title="Savoir-être à illustrer" note="Souvent demandés et non lus dans le CV. Montrez-les par un exemple concret plutôt que par une liste."><div className="flex flex-wrap gap-1.5">{g.soft_skills_to_highlight.map((s) => <Chip key={s}>{s}</Chip>)}</div></Panel>}
        </div>
      </div>
      <section className="mt-8">
        <h2 className="text-2xl font-semibold">Offres compatibles</h2>
        <p className="mt-1 mb-4 max-w-[75ch] text-sm text-muted">Offres des 90 derniers jours. Le score estime la probabilité que l'offre corresponde vraiment au profil : même métier, compétences couvertes à 50 % ou plus, expérience suffisante. À score égal, comparez les compétences en commun et l'expérience demandée.</p>
        {!res.matching_available ? <Problem text="Le modèle de matching n'est pas entraîné. Lancez « talentia train --steps matching »." />
          : res.matches.length === 0 ? <p className="text-sm text-muted">Aucune offre récente ne correspond. Essayez sans région ou avec un autre métier.</p>
            : <ul className="divide-y divide-line overflow-hidden rounded-lg border border-line bg-white">{res.matches.map((m) => <Offer key={m.offer_id} m={m} />)}</ul>}
      </section>
    </>
  );
}

function Offer({ m }: { m: Match }) {
  return (
    <li>
      <details className="group">
        <summary className="grid list-none grid-cols-[3.5rem_minmax(0,1fr)] items-center gap-4 p-4 hover:bg-ground sm:grid-cols-[3.5rem_minmax(0,1fr)_auto] [&::-webkit-details-marker]:hidden">
          <span className="text-center font-display text-2xl leading-none font-semibold">{Math.floor(m.score)}<span className="block font-sans text-xs font-normal text-muted">sur 100</span></span>
          <span className="min-w-0">
            <span className="block truncate font-semibold">{m.title}</span>
            <span className="mt-0.5 flex flex-wrap gap-x-4 gap-y-0.5 text-sm text-muted">
              <span className="inline-flex items-center gap-1"><Briefcase size={14} />{m.company ?? "Entreprise non précisée"}{m.contract_type ? `, ${contract(m.contract_type)}` : ""}</span>
              <span className="inline-flex items-center gap-1"><MapPin size={14} />{m.location ?? "Lieu non précisé"}</span>
              <span className="inline-flex items-center gap-1"><ListChecks size={14} />{m.matched_skills.length} compétence{m.matched_skills.length > 1 ? "s" : ""} sur {m.matched_skills.length + m.missing_skills.length}</span>
              <span className="inline-flex items-center gap-1"><CalendarDays size={14} />{day(m.created_at)}</span>
            </span>
          </span>
          <span className="col-start-2 text-sm sm:col-start-3 sm:text-right"><span className="block font-semibold tabular-nums">{m.salary_annual ? eur(m.salary_annual) : "Salaire non affiché"}</span><span className="text-muted">{m.experience_years ? `${years(m.experience_years)} demandé${m.experience_years >= 2 ? "s" : ""}` : "Débutant accepté"}</span></span>
        </summary>
        <div className="grid gap-5 px-4 pb-5 sm:pl-[5.5rem] lg:grid-cols-2">
          <div className="space-y-3">
            <div><h4 className="mb-1 text-sm font-semibold">En commun</h4><div className="flex flex-wrap gap-1.5">{m.matched_skills.length ? m.matched_skills.map((s) => <Chip key={s} tone="have">{s}</Chip>) : <span className="text-sm text-muted">Aucune compétence technique</span>}</div></div>
            <div><h4 className="mb-1 text-sm font-semibold">À acquérir</h4><div className="flex flex-wrap gap-1.5">{m.missing_skills.length ? m.missing_skills.map((s) => <Chip key={s} tone="miss">{s}</Chip>) : <span className="text-sm text-muted">Toutes les compétences demandées sont couvertes</span>}</div></div>
          </div>
          {m.explanation && <div><h4 className="mb-1 text-sm font-semibold">Ce qui explique ce score</h4><ul className="space-y-1 text-sm">
            {m.explanation.map((e) => { const up = e.contribution >= 0; const I = up ? ArrowUpRight : ArrowDownRight; return (
              <li key={e.feature} className="flex items-center gap-2"><I size={16} className={up ? "text-brand" : "text-[#b92c2d]"} aria-label={up ? "Augmente le score" : "Baisse le score"} /><span className="flex-1">{e.label}</span><span className="text-muted tabular-nums">{up ? "+" : "−"}{dec(Math.abs(e.contribution), 2)}</span></li>); })}
          </ul></div>}
        </div>
      </details>
    </li>
  );
}
