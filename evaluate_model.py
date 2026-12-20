import argparse
import hashlib
import json
import platform
from importlib.metadata import version

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from app import LABELS, MODEL_PATH, get_model, initialize_model
from inference import PredictionModel, predict_probabilities


def evaluate(
    image_paths: list[Path],
    labels: np.ndarray,
    model: PredictionModel,
    crop_ratios: tuple[float, ...],
) -> tuple[dict, np.ndarray]:
    all_probabilities: list[np.ndarray] = []
    latencies_ms: list[float] = []
    started_at = perf_counter()

    for image_path in image_paths:
        image_started_at = perf_counter()
        probabilities = predict_probabilities(
            image_path,
            model=model,
            crop_ratios=crop_ratios,
            class_count=len(LABELS),
        )
        latencies_ms.append((perf_counter() - image_started_at) * 1000)

        all_probabilities.append(probabilities)

    elapsed_seconds = perf_counter() - started_at

    probability_matrix = np.stack(all_probabilities, axis=0)
    predictions = np.argmax(probability_matrix, axis=1)
    top3_indices = np.argsort(-probability_matrix, axis=1, kind="stable")[:, :3]
    top3_correct = np.any(top3_indices == labels[:, None], axis=1)

    true_class_probabilities = probability_matrix[
        np.arange(len(labels)), labels
    ].astype(np.float64)
    clipped_probabilities = np.clip(true_class_probabilities, 1e-15, 1.0)
    log_loss = float(-np.log(clipped_probabilities).mean())
    correct = predictions == labels
    per_class = {}

    for class_index, class_name in enumerate(LABELS):
        selected = labels == class_index
        sample_count = int(selected.sum())
        correct_count = int(correct[selected].sum())
        per_class[class_name] = {
            "samples": sample_count,
            "correct": correct_count,
            "accuracy": correct_count / sample_count if sample_count else None,
        }

        result = {
            "model_calls_per_image": len(crop_ratios),
            "crop_ratios": list(crop_ratios),
            "samples": len(image_paths),
            "accuracy": float(correct.mean()),
            "top3_accuracy": float(top3_correct.mean()),
            "log_loss": log_loss,
            "elapsed_seconds": elapsed_seconds,
            "milliseconds_per_image": elapsed_seconds / len(image_paths) * 1000,
            "median_ms": float(np.median(latencies_ms)),
            "p95_ms": float(np.percentile(latencies_ms, 95)),
            "per_class": per_class,
        }
    return result, correct


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not 1 <= args.limit <= 10_000:
        parser.error("--limit must be between 1 and 10000")

    initialize_model()

    import tensorflow as tf  # type: ignore[import-untyped]

    (_, _), (images, labels) = tf.keras.datasets.cifar10.load_data()
    images = images[: args.limit]
    labels = labels[: args.limit].reshape(-1)

    model = get_model()
    results = {}

    conditions = {
        "baseline": (1.0,),
        "tta": (1.0, 0.8, 0.65),
    }
    correct_by_condition: dict[str, np.ndarray] = {}
    with TemporaryDirectory(prefix="classifier-evaluation-") as directory:
        image_paths = []

        for image_index, image_array in enumerate(images):
            image_path = Path(directory) / f"{image_index}.png"
            Image.fromarray(image_array).save(image_path)
            image_paths.append(image_path)

        for crop_ratios in conditions.values():
            predict_probabilities(
                image_paths[0],
                model=model,
                crop_ratios=crop_ratios,
                class_count=len(LABELS),
            )

        for condition_name, crop_ratios in conditions.items():
            print(
                f"Evaluating {condition_name}: {len(image_paths)} images",
                flush=True,
            )
            result, correct = evaluate(image_paths, labels, model, crop_ratios)
            results[condition_name] = result
            correct_by_condition[condition_name] = correct

            print(
                f"accuracy={result['accuracy']:.4f}, "
                f"elapsed={result['elapsed_seconds']:.2f}s, "
                f"ms/image={result['milliseconds_per_image']:.2f}",
                flush=True,
            )

    baseline_correct = correct_by_condition["baseline"]
    tta_correct = correct_by_condition["tta"]

    comparison = {
        "improved": int((~baseline_correct & tta_correct).sum()),
        "regressed": int((baseline_correct & ~tta_correct).sum()),
        "both_correct": int((baseline_correct & tta_correct).sum()),
        "both_incorrect": int((~baseline_correct & ~tta_correct).sum()),
    }

    accuracy_difference = results["tta"]["accuracy"] - results["baseline"]["accuracy"]
    with MODEL_PATH.open("rb") as model_file:
        model_sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
    report = {
        "model_sha256": model_sha256,
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "tensorflow": tf.__version__,
            "keras": version("keras"),
            "numpy": np.__version__,
        },
        "dataset_source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "dataset_images_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
        "dataset_labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        "python": platform.python_version(),
        "dataset": "CIFAR-10 test",
        "selection": "first N images in dataset order",
        "samples": len(labels),
        "timing_scope": "image preprocessing and model prediction",
        "timing_excludes": [
            "dataset loading",
            "model loading",
            "temporary PNG creation",
            "warmup",
        ],
        "previous_direct_input_accuracy_rounded": 0.652,
        "evaluation_note": (
            "The training script also uses this test set as validation_data."
        ),
        "results": results,
        "accuracy_difference_percentage_points": accuracy_difference * 100,
        "comparison": comparison,
    }

    args.output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"TTA accuracy difference: {accuracy_difference * 100:+.2f} pp")
    print(f"Saved report: {args.output}")


if __name__ == "__main__":
    main()
