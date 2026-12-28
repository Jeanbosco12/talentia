"""Fine-tuning de CamemBERT en classification de tokens (NER « SKILL ») — expérience 1, bras 5.

Prérequis : pip install -e ".[nlp]" ; GPU recommandé (≈ 10 min sur un T4 pour 600 offres).
Entrée : export JSON Label Studio (spans annotés « SKILL »), voir scripts/export_for_annotation.py.
Sortie : reports/experiments/camembert_ner.json (fusionné automatiquement dans le rapport)
         artifacts/camembert_ner/ (modèle fine-tuné).

Les métriques sont au niveau entité (seqeval, schéma BIO). Elles mesurent la détection des
spans ; l'expérience 1 mesure ensuite les compétences normalisées (span -> taxonomie).

Usage : python scripts/train_camembert_ner.py data/external/export.json --epochs 5
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LABELS = ["O", "B-SKILL", "I-SKILL"]


def to_bio(text: str, spans: list[tuple[int, int]]) -> tuple[list[str], list[str]]:
    """Découpe en mots (espaces) et étiquette en BIO selon les spans caractères."""
    words, tags, pos = [], [], 0
    for w in text.split():
        start = text.index(w, pos)
        end = start + len(w)
        pos = end
        tag = "O"
        for s, e in spans:
            if start >= s and end <= e + 1:
                tag = "B-SKILL" if start == s or (tags and tags[-1] == "O") else "I-SKILL"
                break
        words.append(w)
        tags.append(tag)
    return words, tags


def load(export: Path) -> list[dict]:
    data = []
    for t in json.loads(export.read_text("utf-8")):
        ann = (t.get("annotations") or [{}])[0].get("result", [])
        spans = sorted((r["value"]["start"], r["value"]["end"]) for r in ann if "SKILL" in r.get("value", {}).get("labels", []))
        words, tags = to_bio(t["data"]["text"], spans)
        data.append({"words": words, "tags": [LABELS.index(x) for x in tags]})
    return data


def main(export: Path, epochs: int, model_name: str, seed: int) -> None:
    import numpy as np
    from datasets import Dataset
    from seqeval.metrics import f1_score, precision_score, recall_score
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    random.seed(seed)
    data = load(export)
    random.shuffle(data)
    n_test = max(1, int(0.2 * len(data)))
    test, train = data[:n_test], data[n_test:]
    tok = AutoTokenizer.from_pretrained(model_name)

    def encode(batch):
        enc = tok(batch["words"], is_split_into_words=True, truncation=True, max_length=512)
        labels = []
        for i, tags in enumerate(batch["tags"]):
            prev, lab = None, []
            for wid in enc.word_ids(i):
                lab.append(-100 if wid is None or wid == prev else tags[wid])
                prev = wid
            labels.append(lab)
        enc["labels"] = labels
        return enc

    ds_tr = Dataset.from_list(train).map(encode, batched=True, remove_columns=["words", "tags"])
    ds_te = Dataset.from_list(test).map(encode, batched=True, remove_columns=["words", "tags"])
    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(LABELS),
                                                            id2label=dict(enumerate(LABELS)), label2id={x: i for i, x in enumerate(LABELS)})

    def metrics(p):
        preds = np.argmax(p.predictions, axis=-1)
        y_true = [[LABELS[t] for t in row if t != -100] for row in p.label_ids]
        y_pred = [[LABELS[pp] for pp, t in zip(pr, row, strict=True) if t != -100] for pr, row in zip(preds, p.label_ids, strict=True)]
        return {"precision": precision_score(y_true, y_pred), "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}

    out = Path("artifacts/camembert_ner")
    args = TrainingArguments(output_dir=str(out), num_train_epochs=epochs, learning_rate=3e-5, per_device_train_batch_size=8,
                             per_device_eval_batch_size=16, weight_decay=0.01, eval_strategy="epoch", save_strategy="no", seed=seed, report_to=[])
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_te, data_collator=DataCollatorForTokenClassification(tok),
                      compute_metrics=metrics)
    trainer.train()
    m = trainer.evaluate()
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    res = {"metrics": {"precision": round(m["eval_precision"], 4), "recall": round(m["eval_recall"], 4), "f1": round(m["eval_f1"], 4),
                       "macro_f1": None, "note": f"F1 entité (spans, seqeval) — {len(train)} offres d'entraînement / {len(test)} de test, {model_name}"}}
    Path("reports/experiments").mkdir(parents=True, exist_ok=True)
    Path("reports/experiments/camembert_ner.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), "utf-8")
    print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--model", default="camembert-base")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.export, a.epochs, a.model, a.seed)
