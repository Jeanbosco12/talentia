"""Exporte un échantillon stratifié d'offres pour annotation dans Label Studio.

Les mentions trouvées par le dictionnaire sont fournies en *pré-annotations* : l'annotateur
corrige (ajoute les oublis, supprime les faux positifs) au lieu de partir de zéro.

Usage :
    python scripts/export_for_annotation.py --n 600 --out data/external/to_annotate.json
Puis, après annotation, exporter au format JSON depuis Label Studio et lancer :
    python scripts/labelstudio_to_csv.py data/external/export.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from talentia.data.database import load_from_db
from talentia.nlp.skills import default_extractor
from talentia.nlp.text import clean_raw, strip_accents


def main(n: int, out: Path, seed: int = 42) -> None:
    offers, _ = load_from_db()
    per = max(1, n // offers["metier"].nunique())
    sample = offers.groupby("metier", group_keys=False).apply(lambda g: g.sample(min(per, len(g)), random_state=seed))
    ex = default_extractor()
    tasks = []
    for r in sample.itertuples():
        text = clean_raw(f"{r.title}. {r.description}")
        preds = []
        folded = strip_accents(text).lower()  # même longueur que le texte pour les accents français
        if len(folded) != len(text):
            folded = text.lower()
        for skill in ex.extract(text):
            for term in [ex.taxonomy[skill].label, *ex.taxonomy[skill].aliases]:
                m = re.search(rf"(?<![\w]){re.escape(strip_accents(term).lower())}(?![\w])", folded)
                if m:
                    i, j = m.span()
                    preds.append({"from_name": "label", "to_name": "text", "type": "labels",
                                  "value": {"start": i, "end": j, "text": text[i:j], "labels": ["SKILL"]},
                                  "meta": {"skill_id": skill}})
                    break
        tasks.append({"data": {"offer_id": r.offer_id, "text": text}, "predictions": [{"model_version": "dictionnaire", "result": preds}]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), "utf-8")
    print(f"{len(tasks)} offres exportées vers {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", type=Path, default=Path("data/external/to_annotate.json"))
    a = ap.parse_args()
    main(a.n, a.out)
