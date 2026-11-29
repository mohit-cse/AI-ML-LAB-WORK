"""
Experiment 06: Data Preprocessing Techniques
Handling missing values, categorical encoding, and feature scaling.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def run_experiment():
    print("=" * 55)
    print("       DATA PREPROCESSING WORKFLOW")
    print("=" * 55)

    # 1. Dataset Initialization with missing values (NaN)
    raw_data = {
        "Student_Age": [19, 21, None, 22, 24, 20],
        "City": ["Mumbai", "Pune", "Mumbai", None, "Nagpur", "Pune"],
        "Aptitude_Score": [65, 78, 82, None, 95, 70]
    }
    df = pd.DataFrame(raw_data)

    print("\n[Step 1] Initial Raw Data:")
    print(df.to_string())

    # 2. Imputation of Missing Values
    # Impute numerical features using mean
    df["Student_Age"] = df["Student_Age"].fillna(round(df["Student_Age"].mean(), 1))
    df["Aptitude_Score"] = df["Aptitude_Score"].fillna(round(df["Aptitude_Score"].mean(), 1))

    # Impute categorical features using mode
    city_mode = df["City"].mode()[0]
    df["City"] = df["City"].fillna(city_mode)

    print("\n[Step 2] Data After Handling Missing Values:")
    print(df.to_string())

    # 3. Categorical Encoding (Label Encoding)
    encoder = LabelEncoder()
    df["City_Code"] = encoder.fit_transform(df["City"])

    # 4. Feature Scaling (Min-Max Normalization to [0, 1])
    scaler = MinMaxScaler()
    numeric_cols = ["Student_Age", "Aptitude_Score"]
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    print("\n[Step 3] Final Preprocessed & Normalized Dataset:")
    print(df.round(3).to_string())
    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    run_experiment()
