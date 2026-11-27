"""Offline training script for SnapSecure's local text sensitivity classifier.

Trains a lightweight TF-IDF + LogisticRegression model on local synthetic
examples (plus optional local JSONL data) with zero external network calls,
evaluates stratified cross-validation metrics, and saves the artifact.

Usage:
    python scripts/train_classifier.py
    python scripts/train_classifier.py --output models/sensitivity_classifier.pkl
"""

import argparse
import json
import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ml_classifier import (
    DEFAULT_MODEL_PATH,
    TRAINING_EXAMPLES,
    save_classifier,
    train_classifier_model,
)


def _load_extra_jsonl(path):
    extra = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text", "").strip()
            label = row.get("label", "").strip()
            if text and label in {"sensitive", "normal"}:
                extra.append((text, label))
    return extra


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train SnapSecure local ML sensitivity classifier.")
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH), help="Output model artifact path.")
    parser.add_argument("--data", default=None, help="Optional local JSONL file with {'text', 'label'} rows.")
    parser.add_argument("--folds", type=int, default=5, help="Stratified K-Fold splits for evaluation.")
    args = parser.parse_args(argv)

    dataset = list(TRAINING_EXAMPLES)
    if args.data:
        dataset.extend(_load_extra_jsonl(args.data))

    texts = [t for t, _ in dataset]
    labels = [y for _, y in dataset]

    t0 = time.perf_counter()
    model = train_classifier_model(dataset)
    if model is None:
        print("Error: scikit-learn is required to train the classifier.", file=sys.stderr)
        return 1

    cv = StratifiedKFold(n_splits=max(2, args.folds), shuffle=True, random_state=42)
    preds = cross_val_predict(model, texts, labels, cv=cv)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, pos_label="sensitive")

    # Refit on full dataset and save artifact
    model.fit(texts, labels)
    out_path = save_classifier(model, args.output)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Trained local sensitivity classifier on {len(dataset)} examples in {elapsed_ms:.1f} ms")
    print(f"Stratified {args.folds}-fold CV -> Accuracy: {acc:.3f} | Sensitive F1: {f1:.3f}")
    print(f"Saved artifact to: {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
