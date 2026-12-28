import { Building2, ChartColumnBig, Database, FlaskConical, MessageSquareText, TrendingUp, UserRound, type LucideIcon } from "lucide-react";
import { useEffect, useState, type ComponentType } from "react";
import { clearCache, num, useApi, type Health, type Metier, type Overview, type Region } from "./api";
import { Loading, Problem } from "./ui";
import { Assistant } from "./pages/Assistant";
import { Candidate } from "./pages/Candidate";
import { Company } from "./pages/Company";
import { Forecast } from "./pages/Forecast";
import { Market } from "./pages/Market";
import { Models } from "./pages/Models";

export type PageProps = { metiers: string[]; regions: string[]; health: Health; active: boolean };

const PAGES: { id: string; label: string; icon: LucideIcon; page: ComponentType<PageProps> }[] = [
  { id: "marche", label: "Marché", icon: ChartColumnBig, page: Market },
  { id: "previsions", label: "Prévisions", icon: TrendingUp, page: Forecast },
  { id: "candidat", label: "Espace candidat", icon: UserRound, page: Candidate },
  { id: "entreprise", label: "Espace entreprise", icon: Building2, page: Company },
  { id: "assistant", label: "Assistant", icon: MessageSquareText, page: Assistant },
  { id: "modeles", label: "Modèles", icon: FlaskConical, page: Models },
];

const current = () => PAGES.find((p) => p.id === location.hash.slice(1))?.id ?? "marche";

export function App() {
  const [page, setPage] = useState(current);
  const [seen, setSeen] = useState<string[]>([current()]);
  useEffect(() => {
    const f = () => { const p = current(); setPage(p); setSeen((s) => (s.includes(p) ? s : [...s, p])); scrollTo(0, 0); };
    addEventListener("hashchange", f);
    return () => removeEventListener("hashchange", f);
  }, []);
  useEffect(() => { document.title = `${PAGES.find((p) => p.id === page)!.label}, TALENTIA AI`; }, [page]);

  const health = useApi<Health>("/health");
  const ready = health.data?.database.ok ?? false;
  const overview = useApi<Overview>(ready ? "/market/overview" : null);
  const metiers = useApi<Metier[]>(ready ? "/market/metiers" : null);
  const regions = useApi<Region[]>(ready ? "/market/regions" : null);
  const error = health.error ?? health.data?.database.message ?? metiers.error ?? regions.error;
  const retry = () => { clearCache(); health.retry(); metiers.retry(); regions.retry(); };

  return (
    <div className="lg:grid lg:min-h-screen lg:grid-cols-[15rem_minmax(0,1fr)]">
      <aside className="sticky top-0 z-20 bg-night text-white lg:flex lg:h-screen lg:flex-col">
        <a href="#marche" className="flex items-center gap-2.5 px-4 pt-4 pb-2 lg:px-5 lg:pt-6 lg:pb-6">
          <img src="/favicon.svg" alt="" className="size-7 rounded ring-1 ring-white/20" />
          <span className="font-display text-lg font-semibold tracking-tight">Talentia AI</span>
        </a>
        <nav aria-label="Pages" className="flex gap-1 overflow-x-auto px-2 pb-2 lg:flex-col lg:px-3">
          {PAGES.map(({ id, label, icon: Icon }) => (
            <a key={id} href={`#${id}`} aria-current={id === page ? "page" : undefined}
              className={`flex shrink-0 items-center gap-2.5 rounded-md px-3 py-2 text-sm ${id === page ? "bg-white font-semibold text-night" : "text-white/80 hover:bg-white/10 hover:text-white"}`}>
              <Icon size={18} aria-hidden />{label}
            </a>
          ))}
        </nav>
        {overview.data && (
          <p className="mt-auto hidden items-start gap-2 border-t border-white/15 p-5 text-sm text-white/75 lg:flex">
            <Database size={16} className="mt-0.5 shrink-0" />
            <span>{num(health.data!.database.n_offers)} offres dans PostgreSQL, {overview.data.source === "synthetic" ? "jeu synthétique" : "données France Travail"}</span>
          </p>
        )}
      </aside>
      <main className="min-w-0 px-4 py-6 sm:px-8 lg:py-9">
        <div className="mx-auto max-w-6xl">
          {error ? <div className="max-w-2xl"><h1 className="mb-4 text-2xl font-semibold">Le dashboard ne peut pas lire les données</h1><Problem text={error} retry={retry} /></div>
            : !metiers.data || !regions.data || !health.data ? <Loading text="Lecture de la base de données" />
              : <>
                {overview.data?.source === "synthetic" && (
                  <p className="mb-6 rounded-md border border-[#ecd292] bg-[#fdf6e3] px-3 py-2 text-sm">Données de démonstration : ces offres sont générées et ne décrivent pas le marché réel.</p>
                )}
                {PAGES.filter((p) => seen.includes(p.id)).map(({ id, page: Page }) => (
                  <div key={id} hidden={id !== page}>
                    <Page metiers={metiers.data!.map((m) => m.metier)} regions={regions.data!.map((r) => r.region).sort((a, b) => a.localeCompare(b, "fr"))} health={health.data!} active={id === page} />
                  </div>
                ))}
              </>}
        </div>
      </main>
    </div>
  );
}
