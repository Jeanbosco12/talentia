"""ETL : JSON brut France Travail -> tables analytiques propres (Parquet + base SQL).

Étapes : aplatissement, nettoyage, parsing (salaires, expérience, géographie),
dédoublonnage, extraction des compétences, contrôles de qualité.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from talentia.config import Settings, get_settings
from talentia.data.geo import dept_from_libelle, region_from_dept
from talentia.nlp.skills import SkillExtractor, default_extractor
from talentia.nlp.text import clean_raw, normalize_text, normalize_title

log = logging.getLogger(__name__)

HOURS_PER_YEAR = 1607  # durée légale annuelle (35 h)

_NUM = r"(\d+(?:[.,]\d+)?)"
_SAL_RE = re.compile(rf"(annuel|mensuel|horaire)\s+de\s+{_NUM}\s*euros?(?:\s+[àa]\s+{_NUM}\s*euros?)?(?:\s+sur\s+(\d+(?:[.,]\d+)?)\s+mois)?", re.I)
_EXP_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(an|ans|an\(s\)|mois)", re.I)


# --------------------------------------------------------------------------------------
# Parsers unitaires
# --------------------------------------------------------------------------------------


def parse_salary(libelle: str | None) -> tuple[float | None, float | None, str | None]:
    """Convertit un libellé de salaire France Travail en (min, max) annuels bruts en euros.

    >>> parse_salary("Mensuel de 2000.00 Euros sur 13 mois")
    (26000.0, 26000.0, 'mensuel')
    """
    if not libelle:
        return None, None, None
    m = _SAL_RE.search(libelle)
    if not m:
        return None, None, None
    period = m.group(1).lower()
    lo = float(m.group(2).replace(",", "."))
    hi = float(m.group(3).replace(",", ".")) if m.group(3) else lo
    months = float(m.group(4).replace(",", ".")) if m.group(4) else 12.0
    factor = {"annuel": 1.0, "mensuel": months, "horaire": HOURS_PER_YEAR}[period]
    lo, hi = lo * factor, hi * factor
    if hi < lo:
        lo, hi = hi, lo
    return round(lo, 2), round(hi, 2), period


def parse_experience(libelle: str | None, exige: str | None = None) -> float | None:
    if libelle and "debutant" in normalize_text(libelle):
        return 0.0
    if libelle:
        m = _EXP_RE.search(libelle)
        if m:
            v = float(m.group(1).replace(",", "."))
            return round(v / 12, 2) if m.group(2).lower().startswith("mois") else v
    if exige == "D":
        return 0.0
    return None


# --------------------------------------------------------------------------------------
# Chargement / aplatissement
# --------------------------------------------------------------------------------------


def iter_jsonl(paths: Iterable[Path]) -> Iterable[dict]:
    for p in paths:
        with Path(p).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def flatten_offer(o: dict) -> dict:
    lieu = o.get("lieuTravail") or {}
    ent = o.get("entreprise") or {}
    sal = o.get("salaire") or {}
    forms = o.get("formations") or []
    smin, smax, period = parse_salary(sal.get("libelle"))
    dept = dept_from_libelle(lieu.get("libelle"))
    comp_txt = " ; ".join(c.get("libelle", "") for c in (o.get("competences") or []))
    lang_txt = " ; ".join(c.get("libelle", "") for c in (o.get("langues") or []))
    return {
        "offer_id": str(o.get("id")),
        "title": clean_raw(o.get("intitule")),
        "title_norm": normalize_title(o.get("intitule")),
        "appellation": o.get("appellationlibelle"),
        "rome_code": o.get("romeCode"),
        "rome_libelle": o.get("romeLibelle"),
        "description": clean_raw(o.get("description")),
        "extra_skills_text": " ; ".join(x for x in (comp_txt, lang_txt) if x),
        "created_at": o.get("dateCreation"),
        "company": (ent.get("nom") or "").strip() or None,
        "contract_type": o.get("typeContrat"),
        "experience_years": parse_experience(o.get("experienceLibelle"), o.get("experienceExige")),
        "experience_required": o.get("experienceExige") == "E",
        "education_level": forms[0].get("niveauLibelle") if forms else None,
        "qualification": o.get("qualificationLibelle"),
        "sector": o.get("secteurActiviteLibelle"),
        "location": lieu.get("libelle"),
        "dept": dept,
        "region": region_from_dept(dept),
        "lat": lieu.get("latitude"),
        "lon": lieu.get("longitude"),
        "salary_raw": sal.get("libelle") or sal.get("commentaire"),
        "salary_min": smin,
        "salary_max": smax,
        "salary_period": period,
        "n_positions": o.get("nombrePostes"),
        "source": "synthetic" if str(o.get("id", "")).startswith("SYN") else "france_travail",
    }


# --------------------------------------------------------------------------------------
# Transformations
# --------------------------------------------------------------------------------------


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def deduplicate(df: pd.DataFrame, threshold: float = 0.9, window_days: int = 60) -> tuple[pd.DataFrame, int]:
    """Supprime les republications : même intitulé normalisé, entreprise et département,
    descriptions quasi identiques (Jaccard sur les tokens >= seuil) à moins de `window_days`."""
    df = df.drop_duplicates("offer_id").sort_values("created_at").reset_index(drop=True)
    key = df["title_norm"].fillna("") + "|" + df["company"].fillna("").str.lower() + "|" + df["dept"].fillna("")
    tokens = df["description"].map(lambda s: set(normalize_text(s).split()))
    drop: set[int] = set()
    for _, idx in df.groupby(key, sort=False).groups.items():
        idx = list(idx)
        if len(idx) < 2:
            continue
        for i_pos, i in enumerate(idx):
            if i in drop:
                continue
            for j in idx[i_pos + 1:]:
                if j in drop:
                    continue
                if (df.at[j, "created_at"] - df.at[i, "created_at"]).days > window_days:
                    break
                if _jaccard(tokens[i], tokens[j]) >= threshold:
                    drop.add(j)
    out = df.drop(index=list(drop)).reset_index(drop=True)
    return out, len(drop)


def clean_offers(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce").dt.tz_convert(None)
    df = df.dropna(subset=["offer_id", "created_at"])
    df = df[df["description"].str.len() > 30]
    df["week"] = df["created_at"].dt.to_period("W-SUN").dt.start_time
    df["salary_annual"] = df[["salary_min", "salary_max"]].mean(axis=1)
    bad = (df["salary_annual"] < settings.salary_min_annual) | (df["salary_annual"] > settings.salary_max_annual)
    df.loc[bad, ["salary_min", "salary_max", "salary_annual"]] = np.nan
    df["metier"] = df["rome_libelle"].fillna(df["appellation"]).fillna(df["title"])
    return df


def extract_offer_skills(df: pd.DataFrame, extractor: SkillExtractor | None = None) -> pd.DataFrame:
    ex = extractor or default_extractor()
    rows = []
    for oid, title, desc, extra in df[["offer_id", "title", "description", "extra_skills_text"]].itertuples(index=False):
        text = f"{title}. {desc}. {extra or ''}"
        for sid in ex.extract(text):
            rows.append((oid, sid, ex.category(sid)))
    return pd.DataFrame(rows, columns=["offer_id", "skill_id", "category"])


def validate(df: pd.DataFrame, skills: pd.DataFrame) -> dict:
    """Contrôles de qualité ; lève une erreur si une règle bloquante échoue."""
    report = {
        "n_offers": int(len(df)),
        "n_offer_skills": int(len(skills)),
        "period": [str(df["created_at"].min()), str(df["created_at"].max())],
        "missing_rate": {c: round(float(df[c].isna().mean()), 4) for c in
                         ["company", "region", "experience_years", "salary_annual", "rome_libelle", "lat"]},
        "salary_coverage": round(float(df["salary_annual"].notna().mean()), 4),
        "offers_without_skill": round(float(1 - df["offer_id"].isin(skills["offer_id"]).mean()), 4),
        "mean_skills_per_offer": round(float(len(skills) / max(1, len(df))), 2),
    }
    errors = []
    if df["offer_id"].duplicated().any():
        errors.append("identifiants d'offre dupliqués")
    if df["created_at"].isna().any():
        errors.append("dates de création manquantes")
    if (df["salary_annual"].dropna() <= 0).any():
        errors.append("salaires négatifs ou nuls")
    if report["offers_without_skill"] > 0.5:
        errors.append("plus de 50 % des offres sans compétence extraite : vérifier la taxonomie")
    report["errors"] = errors
    if errors:
        raise ValueError("Validation des données en échec : " + "; ".join(errors))
    return report


RAW_PATTERNS = {"synthetic": "synthetic_offers.jsonl", "france_travail": "france_travail_*.jsonl"}


def run_etl(raw_paths: list[Path] | None = None, settings: Settings | None = None, source: str = "auto") -> dict:
    """`source` : 'synthetic', 'france_travail' ou 'auto' (données réelles si présentes, sinon synthétiques).
    Les deux sources ne sont jamais mélangées."""
    s = settings or get_settings()
    if raw_paths is None:
        if source == "auto":
            source = "france_travail" if list(s.raw_dir.glob(RAW_PATTERNS["france_travail"])) else "synthetic"
        raw_paths = sorted(s.raw_dir.glob(RAW_PATTERNS[source]))
    if not raw_paths:
        raise FileNotFoundError(f"Aucun fichier brut dans {s.raw_dir}. Lancez `talentia collect` ou `talentia synth`.")
    log.info("Lecture de %d fichier(s) brut(s)", len(raw_paths))
    df = pd.DataFrame(flatten_offer(o) for o in iter_jsonl(raw_paths))
    n_raw = len(df)
    df = clean_offers(df, s)
    df, n_dups = deduplicate(df)
    skills = extract_offer_skills(df)
    report = validate(df, skills)
    report.update({"n_raw": n_raw, "n_duplicates_removed": n_dups, "raw_files": [str(p.name) for p in raw_paths]})
    df.to_parquet(s.processed_dir / "offers.parquet", index=False)
    skills.to_parquet(s.processed_dir / "offer_skills.parquet", index=False)
    (s.reports_dir / "data_quality.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    log.info("ETL terminé : %d offres, %d doublons retirés", len(df), n_dups)
    return report


def load_processed(settings: Settings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = settings or get_settings()
    return pd.read_parquet(s.processed_dir / "offers.parquet"), pd.read_parquet(s.processed_dir / "offer_skills.parquet")
