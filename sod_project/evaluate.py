"""Evaluation and visualization helpers for Salient Object Detection."""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train import combined_loss, f1_metric, iou_metric, mae_metric, precision_metric, recall_metric


def evaluate_model(model, test_ds):
    """Evaluate a model on the test split."""
    losses = []
    ious = []
    precisions = []
    recalls = []
    f1_scores = []
    maes = []

    for images, masks in test_ds:
        predictions = model(images, training=False)
        losses.append(combined_loss(masks, predictions).numpy())
        ious.append(iou_metric(masks, predictions).numpy())
        precisions.append(precision_metric(masks, predictions).numpy())
        recalls.append(recall_metric(masks, predictions).numpy())
        f1_scores.append(f1_metric(masks, predictions).numpy())
        maes.append(mae_metric(masks, predictions).numpy())

    results = {
        "test_loss": float(np.mean(losses)),
        "test_iou": float(np.mean(ious)),
        "test_precision": float(np.mean(precisions)),
        "test_recall": float(np.mean(recalls)),
        "test_f1": float(np.mean(f1_scores)),
        "test_mae": float(np.mean(maes)),
    }

    print("\nTest Results")
    print(f"Loss: {results['test_loss']:.4f}")
    print(f"IoU: {results['test_iou']:.4f}")
    print(f"Precision: {results['test_precision']:.4f}")
    print(f"Recall: {results['test_recall']:.4f}")
    print(f"F1-score: {results['test_f1']:.4f}")
    print(f"MAE: {results['test_mae']:.4f}")
    return results


def predict_mask(model, image):
    """Predict a saliency mask for a single image."""
    if image.ndim == 3:
        image_batch = np.expand_dims(image, axis=0)
    else:
        image_batch = image
    return model.predict(image_batch, verbose=0)[0]


def create_overlay(image, predicted_mask, alpha=0.45):
    """Blend a predicted saliency mask over the image in red."""
    mask = predicted_mask.squeeze()
    mask_rgb = np.zeros_like(image)
    mask_rgb[:, :, 0] = mask
    overlay = (1.0 - alpha) * image + alpha * mask_rgb
    return np.clip(overlay, 0.0, 1.0)


def show_predictions(model, x_test, y_test, num_samples=3):
    """Show input image, ground truth, prediction, and overlay."""
    num_samples = min(num_samples, len(x_test))
    for index in range(num_samples):
        image = x_test[index]
        true_mask = y_test[index]
        predicted_mask = predict_mask(model, image)
        overlay = create_overlay(image, predicted_mask)

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 4, 1)
        plt.imshow(image)
        plt.title("Input Image")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.imshow(true_mask.squeeze(), cmap="gray")
        plt.title("Ground Truth")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(predicted_mask.squeeze(), cmap="gray")
        plt.title("Predicted Mask")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(overlay)
        plt.title("Overlay")
        plt.axis("off")

        plt.tight_layout()
        plt.show()


def compare_results_table(baseline_results, improved_results):
    """Build a comparison table from actual evaluation results."""
    table = pd.DataFrame(
        {
            "Metric": ["Loss", "IoU", "Precision", "Recall", "F1-score", "MAE"],
            "Baseline Model": [
                baseline_results["test_loss"],
                baseline_results["test_iou"],
                baseline_results["test_precision"],
                baseline_results["test_recall"],
                baseline_results["test_f1"],
                baseline_results["test_mae"],
            ],
            "Improved Model": [
                improved_results["test_loss"],
                improved_results["test_iou"],
                improved_results["test_precision"],
                improved_results["test_recall"],
                improved_results["test_f1"],
                improved_results["test_mae"],
            ],
        }
    )
    table["Difference (Improved - Baseline)"] = table["Improved Model"] - table["Baseline Model"]
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return table


def measure_inference_time(model, image, runs=10):
    """Measure average inference time for one image."""
    image_batch = np.expand_dims(image, axis=0)
    _ = model.predict(image_batch, verbose=0)

    start_time = time.time()
    for _ in range(runs):
        _ = model.predict(image_batch, verbose=0)
    end_time = time.time()

    average_time = (end_time - start_time) / runs
    print(f"Average inference time per image: {average_time:.4f} seconds")
    return average_time


def demo_single_image(model, image):
    """Run the full demo visualization for one image array."""
    start_time = time.time()
    predicted_mask = predict_mask(model, image)
    end_time = time.time()

    inference_time = end_time - start_time
    overlay = create_overlay(image, predicted_mask)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(predicted_mask.squeeze(), cmap="gray")
    plt.title("Output Saliency Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print(f"Inference time: {inference_time:.4f} seconds")
    return predicted_mask, overlay, inference_time


if __name__ == "__main__":
    print("evaluate.py is ready.")
