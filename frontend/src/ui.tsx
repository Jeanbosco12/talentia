import { ChartColumn, Check, CircleAlert, Download, LoaderCircle, RotateCw, Table2, type LucideIcon } from "lucide-react";
import { useId, useState, type ReactNode } from "react";

export type Row = Record<string, string | number | null>;

export function PageHead({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <header className="mb-6">
      <h1 className="max-w-[26ch] text-3xl leading-[1.12] font-semibold tracking-tight text-balance sm:max-w-[34ch] sm:text-4xl">{title}</h1>
      {children && <p className="mt-3 max-w-[72ch] text-[15px] leading-relaxed text-muted">{children}</p>}
    </header>
  );
}

export function Panel({ title, note, actions, children, className = "" }: { title?: string; note?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`min-w-0 rounded-lg border border-line bg-white p-4 sm:p-5 ${className}`}>
      {(title || actions) && (
        <div className="mb-4 flex items-start justify-between gap-3">
          <div className="min-w-0">
            {title && <h2 className="text-lg leading-snug font-semibold">{title}</h2>}
            {note && <p className="mt-0.5 text-sm text-muted">{note}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

function toCsv(rows: Row[]) {
  const cell = (v: unknown) => {
    const s = v == null ? "" : typeof v === "number" ? String(v).replace(".", ",") : String(v);
    return /[;"\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const cols = Object.keys(rows[0] ?? {});
  return "\uFEFF" + [cols.join(";"), ...rows.map((r) => cols.map((c) => cell(r[c])).join(";"))].join("\r\n");
}

export function DataTable({ rows, format }: { rows: Row[]; format?: Record<string, (v: any) => string> }) {
  if (!rows.length) return null;
  const cols = Object.keys(rows[0]);
  const numeric = (c: string) => rows.some((r) => typeof r[c] === "number");
  return (
    <div className="max-h-96 overflow-auto">
      <table className="w-full text-sm tabular-nums">
        <thead className="sticky top-0 bg-white">
          <tr>{cols.map((c) => <th key={c} className={`border-b border-line px-2 py-2 font-semibold first:pl-0 last:pr-0 ${numeric(c) ? "text-right" : "text-left"}`}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line/60 last:border-0">
              {cols.map((c) => <td key={c} className={`px-2 py-1.5 first:pl-0 last:pr-0 ${numeric(c) ? "text-right" : ""}`}>{r[c] == null ? "n.d." : format?.[c] ? format[c](r[c]) : String(r[c])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Panneau de graphique : bascule graphique / tableau et export CSV (séparateur « ; », lisible par Excel en français). */
export function ChartPanel(p: { title: string; note?: ReactNode; rows: Row[]; format?: Record<string, (v: any) => string>; file: string; state?: ApiState; empty?: string; children: ReactNode; className?: string }) {
  const [table, setTable] = useState(false);
  const save = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([toCsv(p.rows)], { type: "text/csv;charset=utf-8" }));
    a.download = `${p.file}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const has = p.rows.length > 0;
  return (
    <Panel title={p.title} note={p.note} className={p.className} actions={has && (
      <div className="flex shrink-0 gap-1">
        <IconButton icon={table ? ChartColumn : Table2} label={table ? "Voir le graphique" : "Voir le tableau"} onClick={() => setTable(!table)} />
        <IconButton icon={Download} label="Télécharger en CSV" onClick={save} />
      </div>
    )}>
      <Async state={p.state} empty={!has} emptyText={p.empty}>{table ? <DataTable rows={p.rows} format={p.format} /> : p.children}</Async>
    </Panel>
  );
}

export function IconButton({ icon: Icon, label, onClick }: { icon: LucideIcon; label: string; onClick: () => void }) {
  return <button type="button" onClick={onClick} title={label} aria-label={label} className="rounded-md p-2 text-muted hover:bg-ground hover:text-ink"><Icon size={17} /></button>;
}

type ApiState = { loading: boolean; error: string | null; data: unknown; retry?: () => void };

export function Async({ state, empty, emptyText, children }: { state?: ApiState; empty?: boolean; emptyText?: string; children: ReactNode }) {
  if (state?.error) return <Problem text={state.error} retry={state.retry} />;
  if (state?.loading && !state.data) return <Loading />;
  if (empty) return <p className="py-8 text-sm text-muted">{emptyText ?? "Aucune offre ne correspond à ces filtres. Élargissez la région ou la période."}</p>;
  return <div className={state?.loading ? "opacity-60" : undefined}>{children}</div>;
}

export const Loading = ({ text = "Chargement" }: { text?: string }) => (
  <p role="status" className="flex items-center gap-2 py-8 text-sm text-muted"><LoaderCircle size={18} className="animate-spin" />{text}</p>
);

export function Problem({ text, retry }: { text: string; retry?: () => void }) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-md border border-[#f0c4c4] bg-[#fdf3f3] p-3 text-sm">
      <CircleAlert size={18} className="mt-0.5 shrink-0 text-[#b92c2d]" />
      <div className="min-w-0 [overflow-wrap:anywhere]">
        <p>{text}</p>
        {retry && <button type="button" onClick={retry} className="mt-2 inline-flex items-center gap-1.5 font-semibold text-brand"><RotateCw size={14} />Réessayer</button>}
      </div>
    </div>
  );
}

export function Select({ label, value, onChange, options, hint }: { label: string; value: string; onChange: (v: string) => void; options: (string | [string, string])[]; hint?: string }) {
  const id = useId();
  return (
    <div className="min-w-0">
      <label htmlFor={id} className="mb-1 block text-sm font-medium">{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)} className="field">
        {options.map((o) => { const [v, t] = typeof o === "string" ? [o, o] : o; return <option key={v} value={v}>{t}</option>; })}
      </select>
      {hint && <p className="mt-1 text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function Segmented<T extends string | number>({ label, value, onChange, options }: { label: string; value: T; onChange: (v: T) => void; options: [T, string][] }) {
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1 text-sm font-medium">{label}</legend>
      <div className="inline-flex max-w-full flex-wrap rounded-md border border-line bg-white p-0.5">
        {options.map(([v, t]) => (
          <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}
            className={`rounded px-3 py-1.5 text-sm ${v === value ? "bg-brand font-semibold text-white" : "text-muted hover:text-ink"}`}>{t}</button>
        ))}
      </div>
    </fieldset>
  );
}

export function Figures({ items }: { items: { label: string; value: string; detail?: ReactNode }[] }) {
  return (
    <dl className="mb-6 grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line lg:grid-flow-col lg:auto-cols-fr lg:grid-cols-none">
      {items.map((i) => (
        <div key={i.label} className="flex flex-col bg-white p-4 last:odd:col-span-2 lg:last:odd:col-span-1">
          <dt className="text-sm text-muted">{i.label}</dt>
          <dd className="mt-1 font-display text-2xl font-semibold">{i.value}</dd>
          {i.detail && <dd className="mt-1 text-sm text-muted">{i.detail}</dd>}
        </div>
      ))}
    </dl>
  );
}

export function Chip({ children, tone = "plain", title }: { children: ReactNode; tone?: "plain" | "have" | "miss"; title?: string }) {
  const t = { plain: "bg-ground text-ink", have: "bg-brand-soft text-night", miss: "border border-dashed border-[#c9551a] bg-white text-ink" }[tone];
  return <span title={title} className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-sm ${t}`}>{tone === "have" && <Check size={13} className="text-brand" />}{children}</span>;
}
