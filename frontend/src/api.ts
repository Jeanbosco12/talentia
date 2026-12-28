import { useEffect, useState } from "react";

export type Params = Record<string, string | number | boolean | null | undefined>;

export type Overview = {
  period_months: number; last_offer_date: string; source: string; n_offers: number; growth: number | null;
  n_companies: number; share_cdi: number | null; salary_coverage: number | null; median_salary: number | null;
};
export type Metier = { metier: string; n_offers: number; median_salary: number | null };
export type SkillShare = { skill_id: string; label: string; category: string; n_offers: number; share: number };
export type Emerging = { skill_id: string; label: string; share_now: number; share_year_before: number; delta_points: number };
export type Region = { region: string; n_offers: number; lat: number | null; lon: number | null; median_salary: number | null; share: number };
export type Salaries = { n: number; p10?: number; p25?: number; median?: number; p75?: number; p90?: number; median_by_experience?: Record<string, number> };
export type Health = {
  version: string; llm: boolean; models: Record<string, boolean>;
  database: { ok: boolean; engine: string; n_offers: number; message: string | null };
};
export type ForecastItem = { series_id: string; label: string; p10: number; p50: number; p90: number; growth_vs_current: number; target_week: string; horizon_weeks: number };
export type GapItem = { skill_id: string; label: string; category: string; demand_share: number; forecast_growth_12m: number | null; priority: string };
export type Match = {
  offer_id: string; title: string; metier: string; company: string | null; location: string | null; contract_type: string | null; created_at: string;
  salary_annual: number | null; experience_years: number | null; score: number; skill_coverage: number; matched_skills: string[]; missing_skills: string[];
  explanation?: { feature: string; label: string; value: number; contribution: number }[];
};
export type Analysis = {
  skills: { skill_id: string; label: string; category: string; inferred: boolean }[];
  experience: { years: number; source: string; months_from_dates: number; declared_years: number | null };
  metier_predictions: { metier: string; probability: number; from_classifier: number; from_titles: number }[];
  target_metier: string | null; matches: Match[]; matching_available: boolean; privacy: string;
  skills_gap: null | {
    error?: string; weighted_coverage: number | null; soft_coverage: number | null; covered: GapItem[]; missing: GapItem[];
    learning_path: { step: string; status: string; skills: string[]; acquired: string[]; why: string | null }[]; soft_skills_to_highlight: string[];
  };
  salary_estimate: null | { p10: number; p50: number; p90: number; model: string; hypotheses: { region: string; contrat: string; experience_years: number } };
};

function url(path: string, params?: Params) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {})) if (v !== null && v !== undefined && v !== "") q.set(k, String(v));
  const s = q.toString();
  return s ? `${path}?${s}` : path;
}

async function read(r: Response) {
  const body = await r.json().catch(() => null);
  if (r.ok) return body;
  const d = body?.detail;
  throw new Error(typeof d === "string" ? d : Array.isArray(d) ? "Certains champs ne sont pas valides." : `Le serveur a répondu ${r.status}.`);
}

const request = (input: string, init?: RequestInit) =>
  fetch(input, init).catch((e) => {
    if (e?.name === "AbortError") throw e;
    throw new Error("Le serveur ne répond pas. Vérifiez que « talentia serve » est lancé.");
  }).then(read);

const cache = new Map<string, unknown>();
export const clearCache = () => cache.clear();

export async function get<T>(path: string, params?: Params, signal?: AbortSignal): Promise<T> {
  const key = url(path, params);
  if (!cache.has(key)) cache.set(key, await request(key, { signal }));
  return cache.get(key) as T;
}
export const postJson = <T,>(path: string, body: unknown): Promise<T> =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
export const postForm = <T,>(path: string, form: FormData): Promise<T> => request(path, { method: "POST", body: form });

/** Lecture avec cache. `path` à null : rien n'est demandé. Les données précédentes restent affichées pendant le rechargement. */
export function useApi<T>(path: string | null, params?: Params) {
  const key = path ? url(path, params) : null;
  const [state, set] = useState<{ data: T | null; error: string | null; loading: boolean; key: string | null }>({ data: null, error: null, loading: !!key, key });
  const [n, retry] = useState(0);
  useEffect(() => {
    if (!key) return;
    const c = new AbortController();
    set((s) => ({ ...s, loading: true, error: null, key }));
    get<T>(key, undefined, c.signal)
      .then((data) => !c.signal.aborted && set({ data, error: null, loading: false, key }))
      .catch((e) => !c.signal.aborted && set({ data: null, error: e.message, loading: false, key }));
    return () => c.abort();
  }, [key, n]);
  // dès le premier rendu après un changement de filtre, `loading` signale que `data` est encore l'ancienne réponse
  return { ...state, loading: state.loading || (!!key && state.key !== key), retry: () => retry((x) => x + 1) };
}

const nf = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
export const num = (v: number | null | undefined) => (v == null ? "n.d." : nf.format(v));
export const dec = (v: number, d = 1) => new Intl.NumberFormat("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d }).format(v);
export const eur = (v: number | null | undefined) => (v == null ? "n.d." : `${nf.format(v)}\u00a0€`);
export const pct = (v: number | null | undefined, d = 0) => (v == null ? "n.d." : `${dec(100 * v, d)}\u00a0%`);
export const signed = (v: number, d = 0) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${dec(Math.abs(100 * v), d)}\u00a0%`;
export const day = (s: string) => new Date(`${s}T12:00:00`).toLocaleDateString("fr-FR", { day: "numeric", month: "long", year: "numeric" });
export const month = (s: string) => new Date(`${s}T12:00:00`).toLocaleDateString("fr-FR", { month: "short", year: "2-digit" });
export const years = (v: number) => `${dec(v, Number.isInteger(v) ? 0 : 1)} an${v >= 2 ? "s" : ""}`;

export const CATEGORIES: Record<string, string> = {
  langage: "Langages", base_de_donnees: "Bases de données", data_bi: "Data et BI", ml_ia: "Machine learning et IA", cloud_devops: "Cloud et DevOps", web: "Web",
  securite: "Sécurité", gestion_projet: "Gestion de projet", bureautique: "Bureautique", langue: "Langues", savoir_etre: "Savoir-être", marketing: "Marketing",
  metier_finance: "Finance", metier_rh: "Ressources humaines", metier_sante: "Santé", metier_commerce: "Commerce", logistique: "Logistique", restauration: "Restauration",
};
const CONTRACTS: Record<string, string> = { MIS: "Intérim", SAI: "Saisonnier" };
export const contract = (c: string) => CONTRACTS[c] ?? c;
export const category = (c: string) => CATEGORIES[c] ?? c;
