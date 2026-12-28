import { geoConicConformal, geoPath } from "d3-geo";
import { useMemo, useState, type ReactNode } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { eur, month, num, pct, type ForecastItem, type Region } from "./api";
import france from "./data/france.json";

const axis = { tick: { fill: "#56627f", fontSize: 12 }, tickLine: false, axisLine: { stroke: "#dbe1ec" } } as const;

export function Tip({ title, lines }: { title: ReactNode; lines: ReactNode[] }) {
  return (
    <div className="pointer-events-none rounded-md bg-night px-3 py-2 text-sm text-white tabular-nums">
      <p className="font-semibold">{title}</p>
      {lines.map((l, i) => <p key={i} className="text-white/85">{l}</p>)}
    </div>
  );
}

export type Bar = { key: string; label: string; value: number; display: string; detail?: string; hollow?: boolean };

/** Barres horizontales ; `diverging` place le zéro au bon endroit quand il existe des valeurs négatives. */
export function Bars({ items, max, onPick, picked }: { items: Bar[]; max?: number; onPick?: (key: string) => void; picked?: string }) {
  const hi = Math.max(max ?? 0, ...items.map((i) => i.value), 0) || 1;
  const lo = Math.min(0, ...items.map((i) => i.value));
  const pos = (v: number) => (100 * (v - lo)) / (hi - lo);
  return (
    <ul className="space-y-0.5">
      {items.map((i) => {
        const body = (
          <>
            <span className={`text-left text-sm leading-tight [overflow-wrap:anywhere] ${picked === i.key ? "font-semibold" : ""}`}>{i.label}</span>
            <span className="relative h-4" aria-hidden>
              {lo < 0 && <span className="absolute inset-y-[-4px] w-px bg-rest" style={{ left: `${pos(0)}%` }} />}
              <span className={`absolute inset-y-0 min-w-[2px] ${i.value < 0 ? "rounded-l bg-[#ec4647]" : i.hollow ? "rounded-r border-[1.5px] border-[#c9551a] bg-[#fdeee5]" : "rounded-r bg-s1"}`}
                style={{ left: `${pos(Math.min(0, i.value))}%`, width: `${pos(Math.max(0, i.value)) - pos(Math.min(0, i.value))}%` }} />
            </span>
            <span className="text-right text-sm tabular-nums">{i.display}</span>
          </>
        );
        const grid = "group relative grid w-full grid-cols-[minmax(0,9.5rem)_minmax(0,1fr)_4.5rem] items-center gap-3 rounded px-1 py-1 sm:grid-cols-[minmax(0,12.5rem)_minmax(0,1fr)_5rem]";
        return (
          <li key={i.key} className="relative">
            {onPick
              ? <button type="button" title={i.detail} onClick={() => onPick(i.key)} aria-pressed={picked === i.key} className={`${grid} hover:bg-ground ${picked === i.key ? "bg-brand-soft" : ""}`}>{body}</button>
              : <div title={i.detail ? `${i.label} : ${i.detail}` : i.label} className={`${grid} hover:bg-ground`}>{body}</div>}
          </li>
        );
      })}
    </ul>
  );
}

export function TrendChart({ data }: { data: { period: string; n_offers: number }[] }) {
  return (
    <ResponsiveContainer width="100%" height={280}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke="#e8ecf4" />
        <XAxis dataKey="period" tickFormatter={month} minTickGap={36} {...axis} />
        <YAxis tickFormatter={num} width={52} {...axis} axisLine={false} />
        <Tooltip content={({ active, payload }) => active && payload?.[0] ? <Tip title={month(payload[0].payload.period)} lines={[`${num(payload[0].payload.n_offers)} offres`]} /> : null} />
        <Area dataKey="n_offers" stroke="none" fill="#257de0" fillOpacity={0.1} isAnimationActive={false} />
        <Line dataKey="n_offers" stroke="#257de0" strokeWidth={2} dot={false} activeDot={{ r: 5, stroke: "#fff", strokeWidth: 2 }} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function ForecastChart({ history, forecast }: { history: { week: string; n_offers: number }[]; forecast: ForecastItem[] }) {
  const data = useMemo(() => {
    const t = (s: string) => new Date(`${s}T12:00:00`).getTime();
    const h = history.map((x, i) => ({ t: t(x.week), n: x.n_offers, avg: i >= 12 ? history.slice(i - 12, i + 1).reduce((a, b) => a + b.n_offers, 0) / 13 : null }));
    const last = h[h.length - 1];
    return [...h, ...forecast.map((f) => ({ t: t(f.target_week), p50: f.p50, band: [f.p10, f.p90] as [number, number], horizon: f.horizon_weeks }))].map((d) => d === last ? d : d);
  }, [history, forecast]);
  const label = (v: number) => new Date(v).toLocaleDateString("fr-FR", { month: "short", year: "2-digit" });
  return (
    <>
      <ul className="mb-2 flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted">
        <li className="flex items-center gap-2"><span className="h-0.5 w-5 bg-rest" />Offres par semaine</li>
        <li className="flex items-center gap-2"><span className="h-0.5 w-5 bg-s1" />Moyenne sur 13 semaines</li>
        <li className="flex items-center gap-2"><span className="size-2.5 rounded-full bg-s2" />Prévision médiane</li>
        <li className="flex items-center gap-2"><span className="h-3 w-5 bg-s2/20" />Intervalle à 80 %</li>
      </ul>
      <ResponsiveContainer width="100%" height={320}>
        <ComposedChart data={data} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke="#e8ecf4" />
          <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={label} minTickGap={40} {...axis} />
          <YAxis width={52} domain={[0, "auto"]} {...axis} axisLine={false} />
          <Tooltip content={({ active, payload }) => {
            const d = active && payload?.[0]?.payload;
            if (!d) return null;
            const date = new Date(d.t).toLocaleDateString("fr-FR", { day: "numeric", month: "short", year: "numeric" });
            return d.band
              ? <Tip title={`Semaine du ${date}`} lines={[`Prévision : ${num(d.p50)} offres`, `Entre ${num(d.band[0])} et ${num(d.band[1])}`]} />
              : <Tip title={`Semaine du ${date}`} lines={[`${num(d.n)} offres`]} />;
          }} />
          <Area dataKey="band" stroke="none" fill="#f47230" fillOpacity={0.18} isAnimationActive={false} />
          <Line dataKey="n" stroke="#b7c0d1" strokeWidth={1.5} dot={false} isAnimationActive={false} />
          <Line dataKey="avg" stroke="#257de0" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="p50" stroke="#f47230" strokeWidth={2} dot={{ r: 5, fill: "#f47230", stroke: "#fff", strokeWidth: 2 }} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </>
  );
}

export function FranceMap({ regions, picked, onPick }: { regions: Region[]; picked: string; onPick: (r: string) => void }) {
  const [hover, setHover] = useState<Region | null>(null);
  const [W, H] = [440, 420];
  const { proj, d } = useMemo(() => {
    const proj = geoConicConformal().parallels([44, 49]).rotate([-3, 0]).fitExtent([[8, 8], [W - 8, H - 8]], france as any);
    return { proj, d: geoPath(proj)(france as any) ?? "" };
  }, []);
  const inland = regions.filter((r) => r.lat != null && r.lat > 41 && r.lat < 52);
  const overseas = regions.filter((r) => !inland.includes(r));
  const max = Math.max(...regions.map((r) => r.n_offers), 1);
  const radius = (n: number) => 5 + 33 * Math.sqrt(n / max);
  const shown = hover ?? regions.find((r) => r.region === picked) ?? regions[0];
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto block max-h-[380px] w-full" role="group" aria-label="Offres par région">
        <path d={d} fill="#eaeff7" stroke="#c9d2e2" strokeWidth={1} />
        {inland.map((r) => {
          const [x, y] = proj([r.lon!, r.lat!])!;
          const on = r.region === picked;
          return (
            <circle key={r.region} cx={x} cy={y} r={radius(r.n_offers)} fill={on ? "#1757ac" : "#257de0"} fillOpacity={on ? 0.95 : 0.7} stroke="#fff" strokeWidth={2}
              tabIndex={0} role="button" aria-pressed={on} aria-label={`${r.region}, ${num(r.n_offers)} offres`} className="cursor-pointer"
              onMouseEnter={() => setHover(r)} onMouseLeave={() => setHover(null)} onFocus={() => setHover(r)} onBlur={() => setHover(null)}
              onClick={() => onPick(on ? "" : r.region)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onPick(on ? "" : r.region))} />
          );
        })}
      </svg>
      {shown && <p className="mt-2 text-sm"><strong className="font-semibold">{shown.region}</strong> : {num(shown.n_offers)} offres ({pct(shown.share)}), salaire médian {eur(shown.median_salary)}</p>}
      {overseas.length > 0 && <p className="mt-1 text-sm text-muted">Outre-mer : {overseas.map((r) => `${r.region} ${num(r.n_offers)}`).join(", ")}</p>}
    </div>
  );
}
