"""Simple demo entrypoint for Salient Object Detection."""

import argparse
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from evaluate import create_overlay
from sod_model import build_model


IMG_SIZE = 128
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_BASELINE_WEIGHTS = PROJECT_DIR / "best_sod_model.weights.h5"
DEFAULT_IMPROVED_WEIGHTS = PROJECT_DIR / "best_improved_sod_model.weights.h5"

try:
    RESAMPLING = Image.Resampling
except AttributeError:
    RESAMPLING = Image


def load_demo_image(image_path, img_size=IMG_SIZE):
    """Load and preprocess a single RGB image for inference."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((img_size, img_size), RESAMPLING.BILINEAR)
    image = np.asarray(image, dtype=np.float32) / 255.0
    return image.astype(np.float32)


def default_weights_for_variant(variant):
    """Resolve the default weights path for the selected model variant."""
    if variant == "baseline":
        return DEFAULT_BASELINE_WEIGHTS
    if variant == "improved":
        return DEFAULT_IMPROVED_WEIGHTS
    raise ValueError("variant must be 'baseline' or 'improved'")


def load_trained_model(weights_path=None, variant="improved"):
    """Build the correct architecture and load trained weights."""
    resolved_weights = Path(weights_path) if weights_path is not None else default_weights_for_variant(variant)
    model = build_model(variant=variant)
    model.load_weights(resolved_weights)
    return model


def predict_single_image(model, image):
    """Predict a mask and measure inference time."""
    image_batch = np.expand_dims(image, axis=0)

    start_time = time.time()
    predicted_mask = model.predict(image_batch, verbose=0)[0]
    end_time = time.time()

    inference_time = end_time - start_time
    return predicted_mask, inference_time


def show_demo_result(image, predicted_mask, inference_time):
    """Display the image, predicted mask, overlay, and inference time."""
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

    print(f"Inference time per image: {inference_time:.4f} seconds")


def run_demo(image_path, weights_path=None, variant="improved"):
    """Run the full demo pipeline for one input image."""
    model = load_trained_model(weights_path=weights_path, variant=variant)
    image = load_demo_image(image_path)
    predicted_mask, inference_time = predict_single_image(model, image)
    show_demo_result(image, predicted_mask, inference_time)
    return predicted_mask, inference_time


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the SOD demo on one image.")
    parser.add_argument("image_path", help="Path to the input image.")
    parser.add_argument(
        "--variant",
        choices=["baseline", "improved"],
        default="improved",
        help="Which model architecture to use.",
    )
    parser.add_argument(
        "--weights-path",
        default=None,
        help="Optional path to a .weights.h5 file. If omitted, the default weights for the chosen variant are used.",
    )
    args = parser.parse_args()

    run_demo(args.image_path, weights_path=args.weights_path, variant=args.variant)
