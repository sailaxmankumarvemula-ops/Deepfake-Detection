"""Keras model definition (imported by ``ml/train.py`` only; needs TensorFlow).

Design notes
------------
* The model takes raw RGB pixels in 0..255 and does its own backbone-specific
  preprocessing *inside the graph*, so serving cannot disagree with training.
* Global average pooling instead of ``Flatten`` keeps the head tiny (the old
  VGG16 + Flatten + Dense(512) head had ~12.8 M trainable parameters).
* Two-phase training: train the head on a frozen backbone, then fine-tune the
  top of the backbone with a much lower learning rate. BatchNorm layers stay
  frozen in inference mode, which is what makes fine-tuning stable.
"""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

# name -> (constructor, needs [-1, 1] rescaling in front of it)
# EfficientNet rescales internally; the others expect inputs in [-1, 1].
BACKBONES = {
    "efficientnetb0": (keras.applications.EfficientNetB0, False),
    "mobilenetv2": (keras.applications.MobileNetV2, True),
    "xception": (keras.applications.Xception, True),
}


def build_model(
    backbone: str = "efficientnetb0",
    input_size: int = 224,
    weights: str | None = "imagenet",
    dropout: float = 0.3,
) -> tuple[keras.Model, keras.Model]:
    """Returns ``(model, base)``; ``base`` is the backbone, frozen on return."""
    key = backbone.lower()
    if key not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")
    constructor, needs_rescale = BACKBONES[key]

    base = constructor(include_top=False, weights=weights, input_shape=(input_size, input_size, 3))
    base.trainable = False

    inputs = keras.Input(shape=(input_size, input_size, 3), name="image")  # RGB, 0..255
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="to_minus1_1")(inputs) if needs_rescale else inputs
    x = base(x, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_fake")(x)  # class 1 = fake
    return keras.Model(inputs, outputs, name=f"deepfake_{key}"), base


def unfreeze_top(base: keras.Model, n_layers: int) -> None:
    """Make the last ``n_layers`` of the backbone trainable (never BatchNorm)."""
    base.trainable = True
    for layer in base.layers[:-n_layers] if n_layers > 0 else base.layers:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def augmentation() -> keras.Sequential:
    """Mild augmentation, applied to training batches only (inactive at inference)."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )
