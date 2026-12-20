"""Evaluate a trained model on a held-out split and print a report.

    python -m ml.evaluate --data data --split test

Uses the decision threshold stored in the model's metadata (chosen on the
validation set), so the reported numbers are an honest estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensorflow import keras

from deepfake.classifier import DEFAULT_CLASSES, ModelMetadata
from deepfake.metrics import summarize
from ml.train import collect_predictions


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("models/deepfake_model.keras"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=None, help="override the model's threshold")
    ap.add_argument("--save", action="store_true", help="store the results in the model's metadata file")
    args = ap.parse_args(argv)

    meta_path = ModelMetadata.sidecar_path(args.model)
    meta = ModelMetadata.load(meta_path) if meta_path.is_file() else ModelMetadata()
    threshold = args.threshold if args.threshold is not None else meta.threshold

    folder = args.data / args.split
    if not folder.is_dir():
        raise SystemExit(f"{folder} not found.")
    ds = keras.utils.image_dataset_from_directory(
        str(folder), labels="inferred", label_mode="binary", class_names=list(DEFAULT_CLASSES),
        image_size=(meta.input_size, meta.input_size), batch_size=args.batch_size, shuffle=False)

    model = keras.models.load_model(str(args.model), compile=False)
    y, p = collect_predictions(model, ds)
    r = summarize(y, p, threshold)

    c = r["confusion"]
    print(f"\n{args.split} split: {r['n']} images, threshold {threshold:.3f}")
    print(f"  accuracy {r['accuracy']:.3f} | balanced accuracy {r['balanced_accuracy']:.3f} | AUC {r['auc'] if r['auc'] is None else round(r['auc'], 3)}")
    print(f"  precision {r['precision']:.3f} | recall {r['recall']:.3f} | specificity {r['specificity']:.3f} | F1 {r['f1']:.3f}")
    print("\n               predicted real   predicted fake")
    print(f"  actual real  {c['tn']:>14}   {c['fp']:>14}")
    print(f"  actual fake  {c['fn']:>14}   {c['tp']:>14}")

    report = args.model.parent / f"evaluation_{args.split}.json"
    report.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {report}")
    if args.save and meta_path.is_file():
        meta.metrics[args.split] = r
        meta.save(meta_path)
        print(f"Updated {meta_path}")


if __name__ == "__main__":
    main()
