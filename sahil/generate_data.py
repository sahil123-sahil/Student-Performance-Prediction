"""
Synthetic Student Performance Dataset Generator.
Generates a realistic dataset of student academic, behavioral, and demographic features
along with final exam score (0-100) and pass/fail / grade tier targets.
"""

import csv
import os
import numpy as np


FEATURE_COLUMNS = [
    "study_hours_per_week",
    "attendance_rate",
    "previous_gpa",
    "assignments_completed",
    "sleep_hours_per_night",
    "extracurricular_hours",
    "tutoring_sessions",
    "internet_access",
    "parental_support_level",
]


def generate_student_dataset(
    output_path: str = os.path.join("data", "student_performance.csv"),
    n_samples: int = 1200,
    seed: int = 42,
) -> str:
    """Generate a realistic student performance CSV dataset and return its path."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    study_hours = np.clip(rng.normal(15.0, 6.0, n_samples), 1.0, 40.0)
    attendance = np.clip(rng.normal(82.0, 12.0, n_samples), 35.0, 100.0)
    prev_gpa = np.clip(rng.normal(2.9, 0.65, n_samples), 0.8, 4.0)
    assignments = np.clip(rng.normal(80.0, 15.0, n_samples), 20.0, 100.0)
    sleep_hours = np.clip(rng.normal(6.9, 1.1, n_samples), 4.0, 10.0)
    extracurricular = np.clip(rng.normal(4.5, 3.0, n_samples), 0.0, 15.0)
    tutoring = rng.integers(0, 6, size=n_samples)
    internet_access = rng.choice([0, 1], size=n_samples, p=[0.14, 0.86])
    parental_support = rng.integers(1, 6, size=n_samples)  # 1 (low) to 5 (high)

    # Non-linear realistic relationship for final score (0-100)
    # Centered so average student scores ~70 with realistic spread across A-F
    sleep_penalty = -2.0 * np.abs(sleep_hours - 7.5)
    extra_effect = 0.45 * extracurricular - 0.05 * (extracurricular ** 2)

    raw_score = (
        -18.0
        + 1.30 * study_hours
        + 0.26 * attendance
        + 8.2 * prev_gpa
        + 0.18 * assignments
        + sleep_penalty
        + extra_effect
        + 1.25 * tutoring
        + 3.5 * internet_access
        + 1.6 * parental_support
        + rng.normal(0.0, 4.0, n_samples)
    )
    final_score = np.clip(np.round(raw_score, 1), 0.0, 100.0)

    passed = (final_score >= 50.0).astype(int)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_COLUMNS + ["final_score", "passed"])
        for i in range(n_samples):
            writer.writerow([
                round(float(study_hours[i]), 1),
                round(float(attendance[i]), 1),
                round(float(prev_gpa[i]), 2),
                round(float(assignments[i]), 1),
                round(float(sleep_hours[i]), 1),
                round(float(extracurricular[i]), 1),
                int(tutoring[i]),
                int(internet_access[i]),
                int(parental_support[i]),
                float(final_score[i]),
                int(passed[i]),
            ])

    return output_path


if __name__ == "__main__":
    path = generate_student_dataset()
    print(f"Dataset generated at: {path}")
