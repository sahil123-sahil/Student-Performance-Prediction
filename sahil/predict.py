"""
Inference module & CLI for the Student Performance Prediction System.
Loads the trained model bundle and predicts final score, pass probability,
letter grade, risk tier, and personalized recommendations.
"""

import argparse
import os
import numpy as np

from ml_engine import (
    LogisticRegression,
    MLPRegressor,
    RidgeRegression,
    StandardScaler,
    load_bundle,
    score_to_grade,
)


def generate_recommendations(features: dict) -> list:
    """Return actionable study recommendations based on input features."""
    tips = []
    if features["study_hours_per_week"] < 12:
        tips.append("Increase weekly study hours toward 14-18 hrs for stronger score gains.")
    if features["attendance_rate"] < 80:
        tips.append("Improve class attendance above 85% to avoid missing core concepts.")
    if features["assignments_completed"] < 75:
        tips.append("Prioritize completing assignments on time (target 85%+ completion).")
    if features["sleep_hours_per_night"] < 6.5 or features["sleep_hours_per_night"] > 9.0:
        tips.append("Aim for a consistent 7-8 hours of sleep per night for optimal recall.")
    if features["tutoring_sessions"] == 0 and features["previous_gpa"] < 2.5:
        tips.append("Consider 1-2 tutoring sessions per month to reinforce foundational topics.")
    if not tips:
        tips.append("Strong academic habits overall — maintain current study and attendance consistency.")
    return tips


class StudentPredictor:
    """Loads trained models from bundle and runs single-student predictions."""

    def __init__(self, model_path: str = os.path.join("models", "student_model.json")):
        self.model_path = model_path
        self.bundle = None
        self.scaler = None
        self.ridge = None
        self.mlp = None
        self.classifier = None
        self.reload()

    def reload(self):
        self.bundle = load_bundle(self.model_path)
        self.scaler = StandardScaler.from_dict(self.bundle["scaler"])
        self.ridge = RidgeRegression.from_dict(self.bundle["ridge"])
        self.mlp = MLPRegressor.from_dict(self.bundle["mlp"])
        self.classifier = LogisticRegression.from_dict(self.bundle["classifier"])

    def predict(self, features: dict, model_choice: str = "best") -> dict:
        cols = self.bundle["metadata"]["feature_columns"]
        x = np.array([[float(features[c]) for c in cols]], dtype=np.float64)
        x_scaled = self.scaler.transform(x)

        ridge_score = float(np.clip(self.ridge.predict(x_scaled)[0], 0.0, 100.0))
        mlp_score = float(np.clip(self.mlp.predict(x_scaled)[0], 0.0, 100.0))
        pass_prob = float(self.classifier.predict_proba(x_scaled)[0])

        if model_choice == "ridge":
            chosen_score = ridge_score
            chosen_name = "Ridge Regression"
        elif model_choice == "mlp":
            chosen_score = mlp_score
            chosen_name = "MLP Neural Network"
        else:
            best_key = self.bundle["metadata"]["best_regressor"]
            chosen_score = mlp_score if best_key == "mlp" else ridge_score
            chosen_name = self.bundle["metadata"]["best_regressor_name"]

        grade_info = score_to_grade(chosen_score)
        return {
            "predicted_score": round(chosen_score, 1),
            "ridge_score": round(ridge_score, 1),
            "mlp_score": round(mlp_score, 1),
            "model_used": chosen_name,
            "pass_probability": round(pass_prob * 100.0, 1),
            "grade": grade_info["grade"],
            "status": grade_info["status"],
            "risk_level": grade_info["risk"],
            "recommendations": generate_recommendations(features),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict student performance.")
    parser.add_argument("--model", default=os.path.join("models", "student_model.json"))
    parser.add_argument("--study-hours", type=float, default=18.0)
    parser.add_argument("--attendance", type=float, default=88.0)
    parser.add_argument("--gpa", type=float, default=3.2)
    parser.add_argument("--assignments", type=float, default=85.0)
    parser.add_argument("--sleep", type=float, default=7.5)
    parser.add_argument("--extracurricular", type=float, default=4.0)
    parser.add_argument("--tutoring", type=int, default=2)
    parser.add_argument("--internet", type=int, default=1)
    parser.add_argument("--parental-support", type=int, default=4)
    args = parser.parse_args()

    predictor = StudentPredictor(args.model)
    sample = {
        "study_hours_per_week": args.study_hours,
        "attendance_rate": args.attendance,
        "previous_gpa": args.gpa,
        "assignments_completed": args.assignments,
        "sleep_hours_per_night": args.sleep,
        "extracurricular_hours": args.extracurricular,
        "tutoring_sessions": args.tutoring,
        "internet_access": args.internet,
        "parental_support_level": args.parental_support,
    }
    res = predictor.predict(sample)
    print("Prediction Result:", res)
