"""Convertit un export JSON Label Studio en vérité terrain pour l'expérience 1.

Sortie : data/external/annotations.csv (offer_id;skills) — compétences normalisées séparées par « | ».
Chaque span annoté est normalisé vers la taxonomie via le dictionnaire ; les spans non reconnus
sont listés dans data/external/unmapped_spans.csv pour enrichir la taxonomie.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from talentia.nlp.skills import SkillExtractor


def main(export: Path, out_dir: Path = Path("data/external")) -> None:
    ex = SkillExtractor(use_aliases=True, handle_negation=False)
    tasks = json.loads(export.read_text("utf-8"))
    rows, unmapped = [], Counter()
    for t in tasks:
        ann = (t.get("annotations") or [{}])[0].get("result", [])
        skills = set()
        for r in ann:
            span = r.get("value", {}).get("text", "")
            found = ex.extract(span)
            if found:
                skills.update(found)
            elif span:
                unmapped[span.lower()] += 1
        rows.append((t["data"]["offer_id"], "|".join(sorted(skills))))
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "annotations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["offer_id", "skills"])
        w.writerows(rows)
    with (out_dir / "unmapped_spans.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["span", "count"])
        w.writerows(unmapped.most_common())
    print(f"{len(rows)} offres annotées ; {len(unmapped)} expressions hors taxonomie")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
