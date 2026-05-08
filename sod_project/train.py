"""Training utilities for the Salient Object Detection project."""

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import tensorflow as tf


EPSILON = 1e-7
DEFAULT_LR = 1e-3


def soft_iou_score(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = EPSILON) -> tf.Tensor:
    """Differentiable IoU used inside the training loss."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


def iou_metric(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = EPSILON) -> tf.Tensor:
    """Thresholded IoU used for reporting segmentation quality."""
    y_true = tf.cast(y_true > 0.5, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


def precision_metric(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = EPSILON) -> tf.Tensor:
    """Thresholded precision."""
    y_true = tf.cast(y_true > 0.5, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)

    true_positive = tf.reduce_sum(y_true * y_pred)
    false_positive = tf.reduce_sum((1.0 - y_true) * y_pred)
    return (true_positive + smooth) / (true_positive + false_positive + smooth)


def recall_metric(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = EPSILON) -> tf.Tensor:
    """Thresholded recall."""
    y_true = tf.cast(y_true > 0.5, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)

    true_positive = tf.reduce_sum(y_true * y_pred)
    false_negative = tf.reduce_sum(y_true * (1.0 - y_pred))
    return (true_positive + smooth) / (true_positive + false_negative + smooth)


def f1_metric(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Thresholded F1 score."""
    precision = precision_metric(y_true, y_pred)
    recall = recall_metric(y_true, y_pred)
    return 2.0 * precision * recall / (precision + recall + EPSILON)


def mae_metric(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Mean absolute error."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def combined_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Required loss: BCE + 0.5 * (1 - IoU)."""
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = tf.reduce_mean(bce)
    iou_penalty = 1.0 - soft_iou_score(y_true, y_pred)
    return bce + 0.5 * iou_penalty


def train_step(
    model: tf.keras.Model,
    images: tf.Tensor,
    masks: tf.Tensor,
    optimizer: tf.keras.optimizers.Optimizer,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Run one forward/backward pass."""
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = combined_loss(masks, predictions)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss, predictions


def validation_step(model: tf.keras.Model, images: tf.Tensor, masks: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Run one validation step."""
    predictions = model(images, training=False)
    loss = combined_loss(masks, predictions)
    return loss, predictions


def summarize_batch_metrics(losses, ious, precisions, recalls, f1s) -> Dict[str, float]:
    """Convert metric lists to a plain dictionary."""
    return {
        "loss": float(np.mean(losses)),
        "iou": float(np.mean(ious)),
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
    }


def evaluate_dataset(model: tf.keras.Model, dataset: tf.data.Dataset) -> Dict[str, float]:
    """Evaluate a model on a dataset."""
    losses = []
    ious = []
    precisions = []
    recalls = []
    f1s = []
    maes = []

    for images, masks in dataset:
        predictions = model(images, training=False)
        losses.append(combined_loss(masks, predictions).numpy())
        ious.append(iou_metric(masks, predictions).numpy())
        precisions.append(precision_metric(masks, predictions).numpy())
        recalls.append(recall_metric(masks, predictions).numpy())
        f1s.append(f1_metric(masks, predictions).numpy())
        maes.append(mae_metric(masks, predictions).numpy())

    summary = summarize_batch_metrics(losses, ious, precisions, recalls, f1s)
    summary["mae"] = float(np.mean(maes))
    return summary


def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = 25,
    learning_rate: float = DEFAULT_LR,
    checkpoint_dir: Union[str, Path] = "checkpoints",
    best_model_path: Union[str, Path] = "best_sod_model.weights.h5",
    patience: int = 5,
    resume: bool = True,
) -> Dict[str, list]:
    """Train a model with logging, early stopping, and resume support."""
    checkpoint_dir = Path(checkpoint_dir)
    best_model_path = Path(best_model_path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    epoch_var = tf.Variable(0, trainable=False, dtype=tf.int64)
    best_val_loss_var = tf.Variable(np.inf, trainable=False, dtype=tf.float32)
    wait_var = tf.Variable(0, trainable=False, dtype=tf.int64)

    checkpoint = tf.train.Checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epoch_var,
        best_val_loss=best_val_loss_var,
        wait_counter=wait_var,
    )
    manager = tf.train.CheckpointManager(checkpoint, str(checkpoint_dir), max_to_keep=3)

    start_epoch = 0
    if resume and manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint)
        start_epoch = int(epoch_var.numpy())
        print(f"Checkpoint restored from: {manager.latest_checkpoint}")
        print(f"Resuming training from epoch {start_epoch + 1}.")
    else:
        print("No checkpoint found. Training from beginning.")

    history = {
        "train_loss": [],
        "train_iou": [],
        "train_precision": [],
        "train_recall": [],
        "train_f1": [],
        "val_loss": [],
        "val_iou": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_mae": [],
    }

    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        train_losses = []
        train_ious = []
        train_precisions = []
        train_recalls = []
        train_f1s = []

        for step, (images, masks) in enumerate(train_ds):
            loss, predictions = train_step(model, images, masks, optimizer)
            train_losses.append(loss.numpy())
            train_ious.append(iou_metric(masks, predictions).numpy())
            train_precisions.append(precision_metric(masks, predictions).numpy())
            train_recalls.append(recall_metric(masks, predictions).numpy())
            train_f1s.append(f1_metric(masks, predictions).numpy())

            if step % 10 == 0:
                print(f"Step {step}: loss={loss.numpy():.4f}")

        train_metrics = summarize_batch_metrics(
            train_losses,
            train_ious,
            train_precisions,
            train_recalls,
            train_f1s,
        )
        val_metrics = evaluate_dataset(model, val_ds)

        history["train_loss"].append(train_metrics["loss"])
        history["train_iou"].append(train_metrics["iou"])
        history["train_precision"].append(train_metrics["precision"])
        history["train_recall"].append(train_metrics["recall"])
        history["train_f1"].append(train_metrics["f1"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_iou"].append(val_metrics["iou"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_mae"].append(val_metrics["mae"])

        print(
            "Train Loss: {loss:.4f} | Train IoU: {iou:.4f} | Train F1: {f1:.4f}".format(
                loss=train_metrics["loss"],
                iou=train_metrics["iou"],
                f1=train_metrics["f1"],
            )
        )
        print(
            "Val Loss:   {loss:.4f} | Val IoU:   {iou:.4f} | Val F1:   {f1:.4f}".format(
                loss=val_metrics["loss"],
                iou=val_metrics["iou"],
                f1=val_metrics["f1"],
            )
        )
        print(
            "Val Precision: {precision:.4f} | Val Recall: {recall:.4f} | Val MAE: {mae:.4f}".format(
                precision=val_metrics["precision"],
                recall=val_metrics["recall"],
                mae=val_metrics["mae"],
            )
        )

        if val_metrics["loss"] < float(best_val_loss_var.numpy()):
            best_val_loss_var.assign(val_metrics["loss"])
            wait_var.assign(0)
            model.save_weights(best_model_path)
            print(f"Best model saved to: {best_model_path}")
        else:
            wait_var.assign_add(1)
            print(f"No improvement. Patience: {int(wait_var.numpy())}/{patience}")

        epoch_var.assign(epoch + 1)
        save_path = manager.save()
        print(f"Checkpoint saved: {save_path}")

        if int(wait_var.numpy()) >= patience:
            print("Early stopping triggered.")
            break

    return history


def load_best_weights(
    model: tf.keras.Model,
    best_model_path: Union[str, Path] = "best_sod_model.weights.h5",
) -> tf.keras.Model:
    """Load the best saved weights back into a model."""
    best_model_path = Path(best_model_path)
    if best_model_path.exists():
        model.load_weights(best_model_path)
        print(f"Loaded best weights from: {best_model_path}")
    else:
        print(f"Best model weights were not found at: {best_model_path}")
    return model


if __name__ == "__main__":
    print("train.py is ready.")
    print("This file includes the required BCE + 0.5 * (1 - IoU) loss and checkpoint resume support.")
