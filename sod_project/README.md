# Salient Object Detection Project

## Overview

This project implements a Salient Object Detection (SOD) system from scratch in TensorFlow/Keras.
It covers the full pipeline:

- ECSSD dataset download and inspection
- preprocessing to `128 x 128`
- normalization to the `0-1` range
- `70 / 15 / 15` train/validation/test split
- data augmentation
- custom CNN encoder-decoder models
- custom training loop
- required loss function `BCE + 0.5 * (1 - IoU)`
- evaluation with IoU, Precision, Recall, F1-score, and MAE
- prediction visualization and overlay demo

## Dataset

The project uses the **ECSSD** dataset:

- images: RGB input images
- masks: pixel-level saliency annotations

All images and masks are resized to `128 x 128`.
Images are normalized to `[0, 1]`, and masks are binarized after resizing.

## Models

### Baseline model

The baseline model matches the notebook training architecture:

- encoder: `Conv32 -> Conv32 -> Pool -> Conv64 -> Conv64 -> Pool -> Conv128 -> Conv128 -> Pool -> Conv256 -> Conv256`
- decoder: `Deconv128 -> Conv128 -> Deconv64 -> Conv64 -> Deconv32 -> Conv32`
- output: `1-channel sigmoid mask`

### Improved model

The improved experiment adds two required changes and a few extra tuning choices:

- batch normalization
- dropout
- deeper encoder/decoder blocks
- stronger augmentation
- lower learning rate (`5e-4`)

## Training

Training uses a fully custom loop with:

- forward pass
- backward pass with `GradientTape`
- epoch-level validation
- logging of loss and metrics
- early stopping
- checkpoint save/resume support

Saved checkpoints include:

- model weights
- optimizer state
- current epoch
- best validation loss
- early-stopping wait counter

## Evaluation

The project reports:

- IoU
- Precision
- Recall
- F1-score
- MAE

It also includes visualization helpers for:

- input image
- ground-truth mask
- predicted mask
- overlay visualization

## Recorded Notebook Results

The saved notebook run produced the following results:

| Metric | Baseline Model | Improved Model |
|---|---:|---:|
| IoU | 0.4015 | 0.1264 |
| Precision | 0.5960 | 1.0000 |
| Recall | 0.7843 | 0.0000 |
| F1-score | 0.6763 | 0.0000 |
| MAE | 0.2223 | 0.3537 |

Important interpretation:

- the improved configuration in that recorded run **did not outperform** the baseline
- this is still a valid experiment because it shows that architecture changes must be verified empirically
- after the code fixes in this folder, you should rerun training and use the newly generated comparison table for the final report

## Files

- `data_loader.py`: download, preprocessing, splitting, and augmentation
- `sod_model.py`: baseline and improved CNN architectures
- `train.py`: loss, metrics, training loop, checkpoint save/resume
- `evaluate.py`: evaluation and visualization helpers
- `app.py`: single-image demo with inference time
- `run_experiments.py`: end-to-end baseline vs improved runner
- `requirements.txt`: Python dependencies

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full experiment pipeline:

```bash
python run_experiments.py
```

`run_experiments.py` starts fresh on each full rerun so you do not get empty plots from an already-finished checkpoint. If you want true resume behavior after an interruption, call `train_model(..., resume=True)` directly.

Run the demo on one image:

```bash
python app.py path/to/image.jpg --variant improved --weights-path best_improved_sod_model.weights.h5
```

If you want to demo the baseline model instead:

```bash
python app.py path/to/image.jpg --variant baseline --weights-path best_sod_model.weights.h5
```

## Submission Notes

This fixed version resolves the main issues from the original notebook:

- the standalone model files now match the trained notebook architectures
- the loss function now follows the assignment exactly
- result comparison is meant to be computed from actual evaluation outputs, not hard-coded values
- the project now has a reproducible runner for clean reruns
