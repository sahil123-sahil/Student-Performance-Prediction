"""
Training script for the Student Performance Prediction System.
Loads dataset, splits into train/val/test, trains Ridge Regression,
MLP Neural Network, and Logistic Regression models, evaluates on test set,
generates diagnostic plots, and saves the trained bundle.
"""

import argparse
import csv
import os
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_data import FEATURE_COLUMNS, generate_student_dataset
from ml_engine import (
    LogisticRegression,
    MLPRegressor,
    RidgeRegression,
    StandardScaler,
    classification_metrics,
    regression_metrics,
    save_bundle,
)


FEATURE_LABELS = {
    "study_hours_per_week": "Study Hours / Week",
    "attendance_rate": "Attendance Rate (%)",
    "previous_gpa": "Previous GPA (0-4)",
    "assignments_completed": "Assignments Completed (%)",
    "sleep_hours_per_night": "Sleep Hours / Night",
    "extracurricular_hours": "Extracurricular Hrs / Week",
    "tutoring_sessions": "Tutoring Sessions / Month",
    "internet_access": "Internet Access (0/1)",
    "parental_support_level": "Parental Support (1-5)",
}


def load_csv_dataset(csv_path: str):
    """Load features and targets from CSV."""
    rows_x = []
    rows_y_score = []
    rows_y_pass = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_x.append([float(row[col]) for col in FEATURE_COLUMNS])
            score = float(row["final_score"])
            rows_y_score.append(score)
            if "passed" in row and row["passed"] != "":
                rows_y_pass.append(int(float(row["passed"])))
            else:
                rows_y_pass.append(1 if score >= 50.0 else 0)

    return (
        np.array(rows_x, dtype=np.float64),
        np.array(rows_y_score, dtype=np.float64),
        np.array(rows_y_pass, dtype=np.int64),
    )


def generate_plots(
    plots_dir: str,
    mlp: MLPRegressor,
    y_test: np.ndarray,
    y_pred_best: np.ndarray,
    best_model_name: str,
    feature_importance: dict,
):
    """Create training and evaluation charts."""
    os.makedirs(plots_dir, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#111111",
        "axes.labelcolor": "#111111",
        "text.color": "#111111",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "grid.color": "#e5e5e5",
    })

    # 1. Training vs Validation Loss Curve
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    epochs = range(1, len(mlp.history_["train_loss"]) + 1)
    ax.plot(epochs, mlp.history_["train_loss"], label="Training Error", color="#111111", linewidth=2)
    if mlp.history_["val_loss"]:
        ax.plot(epochs, mlp.history_["val_loss"], "--", label="Validation Error", color="#666666", linewidth=2)
    ax.set_title("Learning Progress Over Time", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Training Rounds (Epochs)")
    ax.set_ylabel("Error (MSE)")
    ax.grid(True, alpha=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "loss_curve.png"))
    plt.close(fig)

    # 2. Actual vs Predicted Scatter
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.scatter(y_test, y_pred_best, alpha=0.65, color="#111111", edgecolors="#ffffff", s=36)
    min_val = min(float(np.min(y_test)), float(np.min(y_pred_best)))
    max_val = max(float(np.max(y_test)), float(np.max(y_pred_best)))
    ax.plot([min_val, max_val], [min_val, max_val], "--", color="#666666", linewidth=1.8, label="Perfect Prediction")
    ax.set_title(f"Actual vs. Predicted Scores", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Actual Score")
    ax.set_ylabel("Predicted Score")
    ax.grid(True, alpha=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "actual_vs_predicted.png"))
    plt.close(fig)

    # 3. Feature Importance Bar Chart
    sorted_items = sorted(feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=False)
    labels = [FEATURE_LABELS.get(k, k) for k, _ in sorted_items]
    values = [v for _, v in sorted_items]
    colors = ["#111111" if v >= 0 else "#777777" for v in values]

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=130)
    ax.barh(labels, values, color=colors, height=0.6)
    ax.axvline(0, color="#111111", linewidth=1)
    ax.set_title("What Matters Most for Student Scores", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Score Impact")
    ax.grid(True, axis="x", alpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "feature_importance.png"))
    plt.close(fig)


def train_pipeline(
    data_path: str = os.path.join("data", "student_performance.csv"),
    model_path: str = os.path.join("models", "student_model.json"),
    plots_dir: str = os.path.join("static", "plots"),
    epochs: int = 120,
    lr: float = 0.005,
    seed: int = 42,
) -> dict:
    """Run full training, evaluation, plotting, and save trained model bundle."""
    if not os.path.exists(data_path):
        generate_student_dataset(data_path, n_samples=1200, seed=seed)

    X, y_score, y_pass = load_csv_dataset(data_path)
    n_samples = X.shape[0]
    if n_samples < 30:
        raise ValueError("Dataset must contain at least 30 rows for train/val/test split.")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_samples)
    n_train = int(0.70 * n_samples)
    n_val = int(0.15 * n_samples)

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    X_train, y_train_s, y_train_p = X[train_idx], y_score[train_idx], y_pass[train_idx]
    X_val, y_val_s = X[val_idx], y_score[val_idx]
    X_test, y_test_s, y_test_p = X[test_idx], y_score[test_idx], y_pass[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # 1. Ridge Regression
    ridge = RidgeRegression(alpha=1.0).fit(X_train_scaled, y_train_s)
    ridge_preds = np.clip(ridge.predict(X_test_scaled), 0.0, 100.0)
    ridge_metrics = regression_metrics(y_test_s, ridge_preds)

    # 2. MLP Neural Network Regressor
    mlp = MLPRegressor(hidden_dims=(64, 32), lr=lr, epochs=epochs, batch_size=32, seed=seed)
    mlp.fit(X_train_scaled, y_train_s, X_val_scaled, y_val_s)
    mlp_preds = np.clip(mlp.predict(X_test_scaled), 0.0, 100.0)
    mlp_metrics = regression_metrics(y_test_s, mlp_preds)

    # 3. Logistic Regression Classifier (Pass/Fail)
    clf = LogisticRegression(lr=0.15, epochs=450, l2=0.01).fit(X_train_scaled, y_train_p)
    clf_preds = clf.predict(X_test_scaled)
    clf_metrics = classification_metrics(y_test_p, clf_preds)

    # Pick best regression model by RMSE
    if mlp_metrics["rmse"] <= ridge_metrics["rmse"]:
        best_model_key = "mlp"
        best_model_name = "MLP Neural Network"
        best_preds = mlp_preds
    else:
        best_model_key = "ridge"
        best_model_name = "Ridge Regression"
        best_preds = ridge_preds

    feature_importance = {
        col: round(float(w), 3) for col, w in zip(FEATURE_COLUMNS, ridge.weights_)
    }

    generate_plots(plots_dir, mlp, y_test_s, best_preds, best_model_name, feature_importance)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    bundle = {
        "metadata": {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "data_path": data_path,
            "n_samples": int(n_samples),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "feature_columns": FEATURE_COLUMNS,
            "feature_labels": FEATURE_LABELS,
            "best_regressor": best_model_key,
            "best_regressor_name": best_model_name,
        },
        "metrics": {
            "ridge": ridge_metrics,
            "mlp": mlp_metrics,
            "classifier": clf_metrics,
        },
        "feature_importance": feature_importance,
        "scaler": scaler.to_dict(),
        "ridge": ridge.to_dict(),
        "mlp": mlp.to_dict(),
        "classifier": clf.to_dict(),
    }
    save_bundle(bundle, model_path)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Student Performance Prediction models.")
    parser.add_argument("--data", default=os.path.join("data", "student_performance.csv"))
    parser.add_argument("--out", default=os.path.join("models", "student_model.json"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = train_pipeline(
        data_path=args.data,
        model_path=args.out,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
    )
    print("=== Training Complete ===")
    print(f"Samples: {result['metadata']['n_samples']} (Train={result['metadata']['n_train']}, Val={result['metadata']['n_val']}, Test={result['metadata']['n_test']})")
    print(f"Best Regressor: {result['metadata']['best_regressor_name']}")
    print("Ridge Metrics:", result["metrics"]["ridge"])
    print("MLP Metrics:  ", result["metrics"]["mlp"])
    print("Classifier:   ", result["metrics"]["classifier"])
