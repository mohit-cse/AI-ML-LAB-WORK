"""
Experiment 05: Introduction to Python Scientific & Data Science Libraries
Demonstrating Math, NumPy, SciPy, Pandas, Matplotlib, and Seaborn.
"""

import math
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns


def run_experiment():
    print("=" * 50)
    print("  PYTHON LIBRARIES FOR DATA SCIENCE & ML")
    print("=" * 50)

    # 1. Math Library
    val = 49
    print(f"\n[Math] Square root of {val}: {math.sqrt(val):.2f}")

    # 2. NumPy - Array operations & statistics
    marks = np.array([55, 62, 78, 85, 90, 78, 92, 88])
    print("\n[NumPy] Marks Array:", marks)
    print(f"  -> Mean Score: {np.mean(marks):.2f}")
    print(f"  -> Standard Deviation: {np.std(marks):.2f}")
    print(f"  -> Median: {np.median(marks):.2f}")

    # 3. SciPy - Statistical calculations
    mode_res = stats.mode(marks, keepdims=True)
    print(f"\n[SciPy] Mode Score: {mode_res.mode[0]} (count: {mode_res.count[0]})")

    # 4. Pandas - DataFrame creation and exploration
    study_hours = [2.0, 2.5, 4.0, 5.0, 5.5, 4.0, 6.0, 5.8]
    student_data = pd.DataFrame({
        "Study_Hours": study_hours,
        "Exam_Marks": marks
    })

    print("\n[Pandas] Student Dataset:")
    print(student_data.to_string(index=False))

    print("\n[Pandas] Summary Statistics:")
    print(student_data.describe().round(2))

    # 5. Matplotlib - Trend visualization
    plt.figure(figsize=(7, 4))
    plt.plot(student_data["Study_Hours"], student_data["Exam_Marks"],
             marker="o", color="#1f77b4", linestyle="-", linewidth=2, label="Score Trend")
    plt.title("Study Hours vs Exam Marks", fontsize=12, fontweight="bold")
    plt.xlabel("Hours Studied", fontsize=10)
    plt.ylabel("Marks Scored", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 6. Seaborn - Distribution plot
    plt.figure(figsize=(7, 4))
    sns.histplot(data=student_data, x="Exam_Marks", kde=True, color="teal", bins=5)
    plt.title("Distribution of Student Exam Marks", fontsize=12, fontweight="bold")
    plt.xlabel("Marks", fontsize=10)
    plt.ylabel("Frequency", fontsize=10)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_experiment()
