import { BookOpenText, SendHorizontal } from "lucide-react";
import { useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { PageProps } from "../App";
import { postJson } from "../api";
import { Loading, PageHead, Panel, Problem } from "../ui";

type Answer = { question: string; answer: string; mode: string; model: string | null; sources: { id: string; kind: string; title: string }[] };
const KIND: Record<string, string> = { fiche_metier: "Fiche métier", fiche_competence: "Fiche compétence", offre: "Offre" };
const IDEAS = ["Quelles compétences sont les plus recherchées pour un Data Analyst ?", "Quel salaire pour un Data Scientist ?", "Dans quelles régions recrute-t-on des Data Engineer ?", "Quels métiers demandent SQL ?"];

export function Assistant({ health }: PageProps) {
  const [q, setQ] = useState("");
  const [log, setLog] = useState<Answer[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ask = async (question: string) => {
    if (busy || question.trim().length < 5) return;
    setBusy(true); setError(null);
    try { const a = await postJson<Answer>("/assistant/ask", { question }); setLog((l) => [{ ...a, question }, ...l]); setQ(""); }
    catch (e) { setError((e as Error).message); }
    setBusy(false);
  };
  return (
    <>
      <PageHead title="Posez une question sur le marché de l'emploi">{health.llm ? "Les réponses sont rédigées par un modèle de langage à partir des seules données collectées, avec leurs sources." : "Les réponses reprennent les fiches chiffrées calculées sur vos données. Pour des réponses rédigées, ajoutez ANTHROPIC_API_KEY dans le fichier .env."}</PageHead>
      <form onSubmit={(e) => { e.preventDefault(); ask(q); }} className="flex max-w-3xl gap-2">
        <input value={q} onChange={(e) => setQ(e.target.value)} aria-label="Votre question" placeholder="Votre question" maxLength={1000} className="field py-3 text-base" />
        <button type="submit" disabled={busy || q.trim().length < 5} className="btn btn-primary"><SendHorizontal size={18} /><span className="max-sm:sr-only">Demander</span></button>
      </form>
      <div className="mt-3 mb-6 flex max-w-3xl flex-wrap gap-2">{IDEAS.map((i) => <button key={i} type="button" disabled={busy} onClick={() => ask(i)} className="rounded-md border border-line bg-white px-3 py-1.5 text-left text-sm hover:border-s1">{i}</button>)}</div>
      {error && <div className="mb-4 max-w-3xl"><Problem text={error} /></div>}
      {busy && <Loading text="Recherche dans les données" />}
      <div className="max-w-4xl space-y-5" aria-live="polite">
        {log.map((a, i) => (
          <Panel key={log.length - i} title={a.question}>
            <div className="prose-answer"><Markdown remarkPlugins={[remarkGfm]}>{a.mode === "extractif" ? extract(a.answer) : a.answer}</Markdown></div>
            <h3 className="mt-5 mb-2 flex items-center gap-2 border-t border-line pt-4 text-sm font-semibold"><BookOpenText size={16} />Sources</h3>
            <ul className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2">{a.sources.map((s) => <li key={s.id} className="flex gap-2"><span className="w-7 shrink-0 font-semibold">{s.id}</span><span>{s.title} <span className="text-muted">({KIND[s.kind] ?? s.kind})</span></span></li>)}</ul>
          </Panel>
        ))}
      </div>
    </>
  );
}

/** Mode sans LLM : chaque ligne « Intitulé : contenu » d'une fiche devient un point de liste lisible. */
function extract(t: string) {
  return t.split("\n\n").slice(1).map((block) => {
    const [head, ...rest] = block.split("\n");
    if (!rest.length) return head;
    return `**${head}**\n\n${rest.map((l) => `- ${l.replace(/^([^:]{3,90}) : /, "**$1** : ")}`).join("\n")}`;
  }).join("\n\n").replace(/(\d)%/g, "$1\u00a0%");
}
