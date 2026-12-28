import { useState } from "react";
import type { PageProps } from "../App";
import { dec, num, signed, useApi, type ForecastItem } from "../api";
import { Bars, ForecastChart } from "../charts";
import { ChartPanel, PageHead, Problem, Segmented, Select } from "../ui";

const HORIZONS: [number, string][] = [[4, "1 mois"], [13, "3 mois"], [26, "6 mois"], [52, "12 mois"]];

export function Forecast({ health }: PageProps) {
  const [level, setLevel] = useState<"skills" | "metiers">("skills");
  const [h, setH] = useState(52);
  const [picked, setPicked] = useState("");
  const ok = health.models[level === "skills" ? "forecast_skill" : "forecast_metier"];
  const list = useApi<{ items: ForecastItem[] }>(ok ? `/forecast/${level}` : null, { horizon_weeks: h, n: 100 });
  const items = list.data?.items ?? [];
  const id = items.some((i) => i.series_id === picked) ? picked : items[0]?.series_id;
  const detail = useApi<{ label: string; history: { week: string; n_offers: number }[]; forecast: ForecastItem[] }>(ok && id && !list.loading ? `/forecast/${level}/${encodeURIComponent(id)}` : null);
  const horizon = HORIZONS.find((x) => x[0] === h)![1];
  const what = level === "skills" ? "Compétence" : "Métier";
  const shown = items.length > 16 ? [...items.slice(0, 11), ...items.slice(-5)] : items;
  const best = items[0];
  const at = detail.data?.forecast.find((f) => f.horizon_weeks === h);

  return (
    <>
      <PageHead title={best && !list.loading ? <>{best.label}{"\u00a0"}: {signed(best.growth_vs_current)} d'offres attendues à {horizon}</> : "Prévision de la demande"}>
        Offres hebdomadaires prévues par LightGBM, comparées au niveau actuel. Une prévision se lit avec son intervalle : plus il est large, moins elle est sûre.
      </PageHead>
      <div className="mb-6 flex flex-wrap gap-x-6 gap-y-4">
        <Segmented label="Série" value={level} onChange={(v) => { setLevel(v); setPicked(""); }} options={[["skills", "Compétences"], ["metiers", "Métiers"]]} />
        <Segmented label="Horizon" value={h} onChange={setH} options={HORIZONS} />
      </div>
      {!ok ? <Problem text="Le modèle de prévision n'est pas entraîné. Lancez « talentia train --steps forecast » (il faut au moins 120 semaines d'historique)." /> : (
        <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <ChartPanel title={`Évolution prévue à ${horizon}`} note={items.length > 16 ? "Les 11 séries les plus dynamiques et les 5 qui le sont le moins" : "Médiane face au niveau actuel"} file={`previsions_${level}_${h}s`} state={list}
            rows={items.map((i) => ({ [what]: i.label, "Évolution (%)": +(100 * i.growth_vs_current).toFixed(1), "Médiane": +i.p50.toFixed(1), "Bas (p10)": +i.p10.toFixed(1), "Haut (p90)": +i.p90.toFixed(1) }))}>
            <Bars picked={id} onPick={setPicked} items={shown.map((i) => ({ key: i.series_id, label: i.label, value: i.growth_vs_current, display: signed(i.growth_vs_current), detail: `${dec(i.p50)} offres par semaine, entre ${dec(i.p10)} et ${dec(i.p90)}` }))} />
          </ChartPanel>
          <div className="min-w-0 space-y-4">
            <Select label={`${what} à détailler`} value={id ?? ""} onChange={setPicked} options={[...items].sort((a, b) => a.label.localeCompare(b.label, "fr")).map((i): [string, string] => [i.series_id, i.label])} />
            <ChartPanel title={detail.data?.label ?? "Détail"} file={`serie_${id}`} state={detail}
              note={at ? `À ${horizon} : environ ${num(at.p50)} offres par semaine, entre ${num(at.p10)} et ${num(at.p90)}` : undefined}
              rows={[...(detail.data?.history ?? []).map((x) => ({ Semaine: x.week, Offres: x.n_offers, "Bas (p10)": null, "Haut (p90)": null })),
                ...(detail.data?.forecast ?? []).map((x) => ({ Semaine: `${x.target_week} (prévision)`, Offres: +x.p50.toFixed(1), "Bas (p10)": +x.p10.toFixed(1), "Haut (p90)": +x.p90.toFixed(1) }))]}>
              {detail.data && <ForecastChart history={detail.data.history} forecast={detail.data.forecast} />}
            </ChartPanel>
          </div>
        </div>
      )}
    </>
  );
}
