"""
Machine Learning Engine for Student Performance Prediction System.
Implemented cleanly with NumPy: StandardScaler, Ridge Regression,
MLP Neural Network Regressor (Adam), and Logistic Regression Classifier.
"""

import json
import numpy as np


class StandardScaler:
    """Standardizes features by removing the mean and scaling to unit variance."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_ = np.where(self.scale_ < 1e-8, 1.0, self.scale_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> dict:
        return {
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StandardScaler":
        scaler = cls()
        scaler.mean_ = np.array(data["mean"], dtype=np.float64)
        scaler.scale_ = np.array(data["scale"], dtype=np.float64)
        return scaler


class RidgeRegression:
    """Closed-form L2-regularized Linear Regression."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.weights_ = None
        self.bias_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        n_samples, n_features = X.shape
        X_aug = np.column_stack([np.ones(n_samples), X])
        reg = self.alpha * np.eye(n_features + 1)
        reg[0, 0] = 0.0  # Do not regularize bias term
        theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
        self.bias_ = float(theta[0])
        self.weights_ = theta[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights_ + self.bias_

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "bias": self.bias_,
            "weights": self.weights_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RidgeRegression":
        model = cls(alpha=data["alpha"])
        model.bias_ = float(data["bias"])
        model.weights_ = np.array(data["weights"], dtype=np.float64)
        return model


class MLPRegressor:
    """2-hidden-layer Neural Network Regressor trained with Adam optimizer."""

    def __init__(
        self,
        hidden_dims=(64, 32),
        lr: float = 0.005,
        epochs: int = 120,
        batch_size: int = 32,
        l2: float = 1e-4,
        seed: int = 42,
    ):
        self.hidden_dims = tuple(hidden_dims)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.seed = seed
        self.params_ = {}
        self.history_ = {"train_loss": [], "val_loss": []}

    def _init_params(self, input_dim: int):
        rng = np.random.default_rng(self.seed)
        dims = [input_dim, self.hidden_dims[0], self.hidden_dims[1], 1]
        self.params_ = {}
        for i in range(1, len(dims)):
            scale = np.sqrt(2.0 / dims[i - 1])
            self.params_[f"W{i}"] = rng.normal(0.0, scale, size=(dims[i - 1], dims[i]))
            self.params_[f"b{i}"] = np.zeros((1, dims[i]))

    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def _forward(self, X: np.ndarray):
        z1 = X @ self.params_["W1"] + self.params_["b1"]
        a1 = self._relu(z1)
        z2 = a1 @ self.params_["W2"] + self.params_["b2"]
        a2 = self._relu(z2)
        out = a2 @ self.params_["W3"] + self.params_["b3"]
        cache = (X, z1, a1, z2, a2, out)
        return out.ravel(), cache

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> "MLPRegressor":
        rng = np.random.default_rng(self.seed)
        n_samples, input_dim = X_train.shape
        self._init_params(input_dim)
        self.history_ = {"train_loss": [], "val_loss": []}

        # Adam state
        m = {k: np.zeros_like(v) for k, v in self.params_.items()}
        v = {k: np.zeros_like(v) for k, v in self.params_.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                xb = X_train[batch_idx]
                yb = y_train[batch_idx].reshape(-1, 1)
                nb = xb.shape[0]

                _, (x_in, z1, a1, z2, a2, out) = self._forward(xb)
                dout = (2.0 / nb) * (out - yb)

                grads = {}
                grads["W3"] = a2.T @ dout + self.l2 * self.params_["W3"]
                grads["b3"] = np.sum(dout, axis=0, keepdims=True)

                da2 = dout @ self.params_["W3"].T
                dz2 = da2 * (z2 > 0)
                grads["W2"] = a1.T @ dz2 + self.l2 * self.params_["W2"]
                grads["b2"] = np.sum(dz2, axis=0, keepdims=True)

                da1 = dz2 @ self.params_["W2"].T
                dz1 = da1 * (z1 > 0)
                grads["W1"] = x_in.T @ dz1 + self.l2 * self.params_["W1"]
                grads["b1"] = np.sum(dz1, axis=0, keepdims=True)

                step += 1
                for k in self.params_:
                    m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                    m_hat = m[k] / (1.0 - beta1 ** step)
                    v_hat = v[k] / (1.0 - beta2 ** step)
                    self.params_[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

            train_pred = self.predict(X_train)
            train_mse = float(np.mean((train_pred - y_train) ** 2))
            self.history_["train_loss"].append(round(train_mse, 4))

            if X_val is not None and y_val is not None:
                val_pred = self.predict(X_val)
                val_mse = float(np.mean((val_pred - y_val) ** 2))
                self.history_["val_loss"].append(round(val_mse, 4))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds, _ = self._forward(X)
        return preds

    def to_dict(self) -> dict:
        return {
            "hidden_dims": list(self.hidden_dims),
            "lr": self.lr,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "l2": self.l2,
            "seed": self.seed,
            "params": {k: v.tolist() for k, v in self.params_.items()},
            "history": self.history_,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MLPRegressor":
        model = cls(
            hidden_dims=tuple(data["hidden_dims"]),
            lr=data["lr"],
            epochs=data["epochs"],
            batch_size=data["batch_size"],
            l2=data["l2"],
            seed=data["seed"],
        )
        model.params_ = {
            k: np.array(v, dtype=np.float64) for k, v in data["params"].items()
        }
        model.history_ = data.get("history", {"train_loss": [], "val_loss": []})
        return model


class LogisticRegression:
    """L2-regularized Logistic Regression for binary Pass/Fail classification."""

    def __init__(self, lr: float = 0.1, epochs: int = 400, l2: float = 0.01):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.weights_ = None
        self.bias_ = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        n_samples, n_features = X.shape
        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0

        for _ in range(self.epochs):
            probs = self._sigmoid(X @ self.weights_ + self.bias_)
            err = probs - y
            dw = (X.T @ err) / n_samples + self.l2 * self.weights_
            db = float(np.mean(err))
            self.weights_ -= self.lr * dw
            self.bias_ -= self.lr * db

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(X @ self.weights_ + self.bias_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def to_dict(self) -> dict:
        return {
            "lr": self.lr,
            "epochs": self.epochs,
            "l2": self.l2,
            "bias": self.bias_,
            "weights": self.weights_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticRegression":
        model = cls(lr=data["lr"], epochs=data["epochs"], l2=data["l2"])
        model.bias_ = float(data["bias"])
        model.weights_ = np.array(data["weights"], dtype=np.float64)
        return model


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, and R^2 score."""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute accuracy, precision, recall, F1, and confusion matrix."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = max(len(y_true), 1)
    acc = (tp + tn) / total
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def score_to_grade(score: float) -> dict:
    """Map numeric score (0-100) to letter grade, status, and risk tier."""
    if score >= 90:
        return {"grade": "A+", "status": "Pass", "risk": "Low Risk"}
    if score >= 80:
        return {"grade": "A", "status": "Pass", "risk": "Low Risk"}
    if score >= 70:
        return {"grade": "B", "status": "Pass", "risk": "Low Risk"}
    if score >= 60:
        return {"grade": "C", "status": "Pass", "risk": "Moderate Risk"}
    if score >= 50:
        return {"grade": "D", "status": "Pass", "risk": "At Risk"}
    return {"grade": "F", "status": "Fail", "risk": "High Risk"}


def save_bundle(bundle: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)


def load_bundle(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
