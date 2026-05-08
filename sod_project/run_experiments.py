"""End-to-end experiment runner for the SOD project."""

from pathlib import Path

from data_loader import create_folders, create_tf_datasets, prepare_ecssd_arrays
from evaluate import compare_results_table, evaluate_model, show_predictions
from sod_model import build_improved_sod_model, build_sod_model
from train import load_best_weights, train_model


PROJECT_DIR = Path(__file__).resolve().parent


def run_all_experiments(base_dir=PROJECT_DIR):
    """Train baseline and improved models, then compare them."""
    paths = create_folders(base_dir)
    x_train, x_val, x_test, y_train, y_val, y_test = prepare_ecssd_arrays(base_dir=base_dir)

    print("\nTraining baseline model...")
    baseline_train_ds, baseline_val_ds, baseline_test_ds = create_tf_datasets(
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test,
        improved=False,
    )
    baseline_model = build_sod_model()
    train_model(
        baseline_model,
        baseline_train_ds,
        baseline_val_ds,
        epochs=25,
        learning_rate=1e-3,
        checkpoint_dir=paths["checkpoints"] / "baseline",
        best_model_path=Path(base_dir) / "best_sod_model.weights.h5",
        patience=5,
        resume=False,
    )
    load_best_weights(baseline_model, Path(base_dir) / "best_sod_model.weights.h5")
    baseline_results = evaluate_model(baseline_model, baseline_test_ds)

    print("\nTraining improved model...")
    improved_train_ds, improved_val_ds, improved_test_ds = create_tf_datasets(
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test,
        improved=True,
    )
    improved_model = build_improved_sod_model()
    train_model(
        improved_model,
        improved_train_ds,
        improved_val_ds,
        epochs=25,
        learning_rate=5e-4,
        checkpoint_dir=paths["checkpoints"] / "improved",
        best_model_path=Path(base_dir) / "best_improved_sod_model.weights.h5",
        patience=5,
        resume=False,
    )
    load_best_weights(improved_model, Path(base_dir) / "best_improved_sod_model.weights.h5")
    improved_results = evaluate_model(improved_model, improved_test_ds)

    print("\nComparison table")
    comparison_df = compare_results_table(baseline_results, improved_results)
    comparison_path = paths["results"] / "comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print(f"Saved comparison table to: {comparison_path}")

    print("\nSample predictions from the improved model")
    show_predictions(improved_model, x_test, y_test, num_samples=3)

    return baseline_results, improved_results, comparison_df


if __name__ == "__main__":
    run_all_experiments()
