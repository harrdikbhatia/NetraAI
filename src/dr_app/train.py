"""Train and evaluate an EfficientNetB0 model on the APTOS 2019 training set."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from dr_app.labels import DR_GRADE_NAMES
from dr_app.preprocessing import DEFAULT_IMAGE_SIZE, preprocess_image

NUM_CLASSES = len(DR_GRADE_NAMES)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT.parent / "CVIP DATASET"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
RANDOM_SEED = 42


def load_rows(data_dir: Path) -> list[dict[str, Any]]:
    csv_path = data_dir / "train.csv"
    image_dir = data_dir / "train_images"
    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if set(reader.fieldnames or ()) != {"id_code", "diagnosis"}:
            raise ValueError(
                f"Expected train.csv columns id_code,diagnosis; got {reader.fieldnames}"
            )
        rows = list(reader)

    seen_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        image_id = (row.get("id_code") or "").strip()
        label_text = (row.get("diagnosis") or "").strip()
        if not image_id:
            raise ValueError(f"train.csv row {row_number} has an empty id_code")
        if image_id in seen_ids:
            raise ValueError(f"Duplicate image ID in train.csv: {image_id}")
        seen_ids.add(image_id)
        if label_text not in {str(grade) for grade in range(NUM_CLASSES)}:
            raise ValueError(
                f"Invalid diagnosis at train.csv row {row_number}: {label_text!r}"
            )
        image_path = image_dir / f"{image_id}.png"
        if not image_path.is_file():
            raise FileNotFoundError(f"Training image is missing: {image_path}")
        row["id_code"] = image_id
        row["diagnosis"] = label_text
        row["image_path"] = str(image_path)

    if not rows:
        raise ValueError(f"No training rows found in {csv_path}")
    image_ids = {path.stem for path in image_dir.glob("*.png") if path.is_file()}
    unmatched_image_ids = image_ids - seen_ids
    if unmatched_image_ids:
        examples = sorted(unmatched_image_ids)[:5]
        raise ValueError(
            f"Found {len(unmatched_image_ids)} PNG files without CSV labels: {examples}"
        )
    represented_grades = {int(row["diagnosis"]) for row in rows}
    missing_grades = set(range(NUM_CLASSES)) - represented_grades
    if missing_grades:
        raise ValueError(f"Training CSV is missing grades: {sorted(missing_grades)}")
    return rows


def stratified_split(
    rows: list[dict[str, Any]], validation_fraction: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    labels = [int(row["diagnosis"]) for row in rows]
    train_rows, validation_rows = train_test_split(
        rows,
        test_size=validation_fraction,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    train_ids = {row["id_code"] for row in train_rows}
    validation_ids = {row["id_code"] for row in validation_rows}
    if train_ids & validation_ids:
        raise RuntimeError("Training/validation split contains overlapping image IDs")
    return train_rows, validation_rows


def make_dataset(
    rows: list[dict[str, Any]],
    image_size: tuple[int, int],
    batch_size: int,
    training: bool,
) -> tf.data.Dataset:
    paths = [row["image_path"] for row in rows]
    labels = np.asarray([int(row["diagnosis"]) for row in rows], dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def decode_and_preprocess(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        def load_with_shared_preprocessing(
            path_value: bytes | np.ndarray,
        ) -> np.ndarray:
            path_bytes = (
                path_value.item()
                if isinstance(path_value, np.ndarray)
                else path_value
            )
            return preprocess_image(
                Path(os.fsdecode(path_bytes)),
                image_size=image_size,
            )

        image = tf.numpy_function(
            load_with_shared_preprocessing,
            [path],
            Tout=tf.float32,
        )
        image.set_shape((image_size[1], image_size[0], 3))
        return image, label

    dataset = dataset.map(
        decode_and_preprocess,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    dataset = dataset.cache()
    if training:
        dataset = dataset.shuffle(
            len(rows),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(image_size: tuple[int, int]) -> tf.keras.Model:
    width, height = image_size
    inputs = tf.keras.Input(shape=(height, width, 3), name="fundus_rgb_0_to_1")
    augmented = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.08),
        ],
        name="training_augmentation",
    )(inputs)

    # EfficientNetB0's built-in preprocessing expects pixels in [0, 255].
    pixels_0_to_255 = tf.keras.layers.Rescaling(255.0)(augmented)
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(height, width, 3),
    )
    backbone.trainable = False
    features = backbone(pixels_0_to_255, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="grade")(features)

    model = tf.keras.Model(inputs, outputs, name="aptos_efficientnetb0")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history: tf.keras.callbacks.History, output_dir: Path) -> None:
    epochs = range(1, len(history.history["loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history.history["accuracy"], label="Training")
    axes[0].plot(epochs, history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, history.history["loss"], label="Training")
    axes[1].plot(epochs, history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(figure)


def save_confusion_matrix(matrix: np.ndarray, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=DR_GRADE_NAMES,
        yticklabels=DR_GRADE_NAMES,
        xlabel="Predicted grade",
        ylabel="True grade",
        title="Validation confusion matrix",
    )
    axis.tick_params(axis="x", rotation=25)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color="white" if matrix[row_index, column_index] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    rows = load_rows(args.data_dir)
    train_rows, validation_rows = stratified_split(rows, args.validation_fraction)
    image_size = (args.image_size, args.image_size)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_labels = np.asarray([int(row["diagnosis"]) for row in train_rows])
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=train_labels,
    )
    class_weight_map = {
        int(grade): float(weight)
        for grade, weight in enumerate(class_weights)
    }

    train_dataset = make_dataset(train_rows, image_size, args.batch_size, training=True)
    validation_dataset = make_dataset(
        validation_rows, image_size, args.batch_size, training=False
    )

    best_model_path = args.model_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    model = build_model(image_size)
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        class_weight=class_weight_map,
        callbacks=callbacks,
    )

    best_model = tf.keras.models.load_model(best_model_path)
    train_metrics = best_model.evaluate(
        train_dataset,
        verbose=0,
        return_dict=True,
    )
    validation_metrics = best_model.evaluate(
        validation_dataset,
        verbose=0,
        return_dict=True,
    )
    probabilities = best_model.predict(validation_dataset, verbose=0)
    predictions = probabilities.argmax(axis=1)
    true_labels = np.asarray([int(row["diagnosis"]) for row in validation_rows])
    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=np.arange(NUM_CLASSES),
    )
    report = classification_report(
        true_labels,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=DR_GRADE_NAMES,
        output_dict=True,
        zero_division=0,
    )
    qwk = cohen_kappa_score(true_labels, predictions, weights="quadratic")

    save_training_curves(history, args.output_dir)
    save_confusion_matrix(matrix, args.output_dir)
    with (args.output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fieldnames = ["epoch", *history.history.keys()]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for epoch_index in range(len(history.history["loss"])):
            metrics = {
                name: values[epoch_index]
                for name, values in history.history.items()
            }
            writer.writerow({"epoch": epoch_index + 1, **metrics})

    split_manifest = {
        "random_seed": RANDOM_SEED,
        "validation_fraction": args.validation_fraction,
        "train_ids": [row["id_code"] for row in train_rows],
        "validation_ids": [row["id_code"] for row in validation_rows],
        "train_grade_counts": {
            str(grade): int(np.count_nonzero(train_labels == grade))
            for grade in range(NUM_CLASSES)
        },
        "validation_grade_counts": {
            str(grade): sum(int(row["diagnosis"]) == grade for row in validation_rows)
            for grade in range(NUM_CLASSES)
        },
    }
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    evaluation = {
        "model": "EfficientNetB0 (ImageNet weights, frozen backbone)",
        "class_index_mapping": {
            str(grade): name for grade, name in enumerate(DR_GRADE_NAMES)
        },
        "image_size": list(image_size),
        "train_samples": len(train_rows),
        "validation_samples": len(validation_rows),
        "train_accuracy": train_metrics["accuracy"],
        "train_loss": train_metrics["loss"],
        "validation_accuracy": validation_metrics["accuracy"],
        "validation_loss": validation_metrics["loss"],
        "quadratic_weighted_kappa": float(qwk),
        "class_weights": {
            str(grade): weight for grade, weight in class_weight_map.items()
        },
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "best_model_path": str(best_model_path),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "epochs_completed": len(history.history["loss"]),
        "tensorflow_version": tf.__version__,
        "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    (args.output_dir / "evaluation_report.json").write_text(
        json.dumps(evaluation, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evaluation, indent=2))
    return evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_training(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser_error = f"Training failed: {type(error).__name__}: {error}"
        print(parser_error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
