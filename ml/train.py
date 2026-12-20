"""Train the deepfake classifier.

    python -m ml.train --data data

Expects ``data/train/{real,fake}`` (and ideally ``data/val`` and ``data/test``) as
produced by ``python -m ml.prepare_data``. Writes:

    models/deepfake_model.keras   the model
    models/deepfake_model.json    metadata the web app needs (threshold, class order, ...)
    models/training_history.csv   per-epoch metrics

Training happens in two phases: (1) head only on a frozen backbone, then
(2) fine-tuning of the top backbone layers at a low learning rate.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from deepfake.classifier import DEFAULT_CLASSES, ModelMetadata
from deepfake.metrics import choose_threshold, summarize
from deepfake.model import augmentation, build_model, unfreeze_top

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def load_datasets(data: Path, size: int, batch: int, seed: int):
    """Returns (train_ds, val_ds, test_ds_or_None, class_counts).

    ``class_names`` is passed explicitly so label 0 = real and label 1 = fake,
    instead of relying on alphabetical folder order (which silently inverted the
    labels in the original project).
    """
    kwargs = dict(
        labels="inferred", label_mode="binary", class_names=list(DEFAULT_CLASSES),
        color_mode="rgb", image_size=(size, size), batch_size=batch, seed=seed,
    )
    train_dir, val_dir, test_dir = data / "train", data / "val", data / "test"
    if not train_dir.is_dir():
        raise SystemExit(f"{train_dir} not found. Run `python -m ml.prepare_data` first (see README).")

    if val_dir.is_dir():
        train_ds = keras.utils.image_dataset_from_directory(str(train_dir), shuffle=True, **kwargs)
        val_ds = keras.utils.image_dataset_from_directory(str(val_dir), shuffle=False, **kwargs)
    else:
        print("No data/val folder: holding out 20% of data/train (not source-aware; prefer ml.prepare_data).")
        train_ds, val_ds = keras.utils.image_dataset_from_directory(
            str(train_dir), validation_split=0.2, subset="both", shuffle=True, **kwargs)

    test_ds = None
    if test_dir.is_dir():
        test_ds = keras.utils.image_dataset_from_directory(str(test_dir), shuffle=False, **kwargs)
    counts = {c: count_images(train_dir / c) for c in DEFAULT_CLASSES}
    return train_ds, val_ds, test_ds, counts


def class_weights(counts: dict[str, int]) -> dict[int, float]:
    total, k = sum(counts.values()), len(counts)
    return {i: total / (k * max(1, counts[c])) for i, c in enumerate(DEFAULT_CLASSES)}


def collect_predictions(model: keras.Model, ds) -> tuple[np.ndarray, np.ndarray]:
    """Labels and predictions from a *single* pass, so they stay aligned even if
    the dataset reshuffles between iterations."""
    ys, ps = [], []
    for images, labels in ds:
        ps.append(np.asarray(model(images, training=False)).ravel())
        ys.append(labels.numpy().ravel())
    return np.concatenate(ys).astype(int), np.concatenate(ps)


def compile_model(model: keras.Model, lr: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--output", type=Path, default=Path("models/deepfake_model.keras"))
    ap.add_argument("--backbone", default="efficientnetb0", choices=["efficientnetb0", "mobilenetv2", "xception"])
    ap.add_argument("--weights", default="imagenet", choices=["imagenet", "none"],
                    help="'none' trains from scratch (only useful for smoke tests / offline use)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-finetune", type=int, default=15)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-5)
    ap.add_argument("--unfreeze", type=int, default=30, help="backbone layers to fine-tune")
    ap.add_argument("--face-margin", type=float, default=None, help="default: value from data/prep_config.json, else 0.2")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.epochs_head < 1:
        ap.error("--epochs-head must be at least 1")

    keras.utils.set_random_seed(args.seed)
    prep_cfg_path = args.data / "prep_config.json"
    prep_cfg = json.loads(prep_cfg_path.read_text()) if prep_cfg_path.is_file() else {}
    margin = args.face_margin if args.face_margin is not None else float(prep_cfg.get("margin", 0.2))

    train_ds, val_ds, test_ds, counts = load_datasets(args.data, args.img_size, args.batch_size, args.seed)
    print(f"Training images per class: {counts}")
    if min(counts.values()) == 0:
        raise SystemExit("One class has no training images.")
    weights = class_weights(counts)

    aug = augmentation()
    auto = tf.data.AUTOTUNE
    train_in = train_ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=auto).prefetch(auto)
    val_in = val_ds.prefetch(auto)  # validation is never augmented

    model, base = build_model(args.backbone, args.img_size, None if args.weights == "none" else "imagenet")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_path = args.output.parent / "best_checkpoint.keras"
    history_path = args.output.parent / "training_history.csv"

    def callbacks(phase: int, patience: int, threshold: float | None = None):
        return [
            keras.callbacks.ModelCheckpoint(
                str(best_path), monitor="val_auc", mode="max", save_best_only=True,
                **({"initial_value_threshold": threshold} if threshold is not None else {})),
            keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
            keras.callbacks.CSVLogger(str(history_path), append=phase > 1),
        ]

    # Phase 1: classifier head on a frozen backbone
    print("\n== Phase 1: training the head (backbone frozen) ==")
    compile_model(model, args.lr_head)
    h1 = model.fit(train_in, validation_data=val_in, epochs=args.epochs_head,
                   class_weight=weights, callbacks=callbacks(1, patience=3))
    best_auc = max(h1.history["val_auc"])

    # Phase 2: fine-tune the top of the backbone
    if args.epochs_finetune > 0 and args.unfreeze > 0:
        print(f"\n== Phase 2: fine-tuning the top {args.unfreeze} backbone layers ==")
        unfreeze_top(base, args.unfreeze)
        compile_model(model, args.lr_finetune)  # recompile after changing trainable flags
        model.fit(train_in, validation_data=val_in, epochs=args.epochs_finetune,
                  class_weight=weights, callbacks=callbacks(2, patience=4, threshold=best_auc))

    # Best checkpoint over both phases becomes the final model.
    model = keras.models.load_model(str(best_path), compile=False)
    model.save(str(args.output))
    best_path.unlink(missing_ok=True)

    # Choose the decision threshold on validation data only (never on the test set).
    y_val, p_val = collect_predictions(model, val_ds)
    threshold = choose_threshold(y_val, p_val)
    metrics = {"val": summarize(y_val, p_val, threshold)}
    if test_ds is not None:
        y_test, p_test = collect_predictions(model, test_ds)
        metrics["test"] = summarize(y_test, p_test, threshold)

    ModelMetadata(
        classes=DEFAULT_CLASSES, input_size=args.img_size, input_range="0-255",
        threshold=threshold, face_margin=margin, backbone=args.backbone,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), metrics=metrics,
        notes={"train_images": counts, "weights": args.weights, "face_detector_used_for_data": prep_cfg.get("detector")},
    ).save(ModelMetadata.sidecar_path(args.output))

    print(f"\nSaved {args.output}  (threshold {threshold:.3f}, face margin {margin})")
    for split, m in metrics.items():
        auc = f"{m['auc']:.3f}" if m["auc"] is not None else "n/a"
        print(f"  {split:<5} n={m['n']:<6} acc={m['accuracy']:.3f}  bal-acc={m['balanced_accuracy']:.3f}  auc={auc}")
    if test_ds is None:
        print("  No data/test folder, so there is no unbiased estimate of real-world accuracy.")


if __name__ == "__main__":
    main()
