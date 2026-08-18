# ============================================================
# PROJECT:
# Data-Driven Analysis of Factors Influencing
# Student Academic Performance
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 2. READ DATA
# ============================================================

df = pd.read_csv("student_performance.csv")

print("First 5 rows:")
print(df.head())

# ============================================================
# 3. BASIC INFORMATION
# ============================================================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nColumn Names:")
print(df.columns.tolist())

# ============================================================
# 4. CHECK MISSING VALUES
# ============================================================

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================
# 5. CHECK DUPLICATE VALUES
# ============================================================

print("\nNumber of Duplicate Rows:")
print(df.duplicated().sum())

# Remove duplicates if present
df = df.drop_duplicates()

# ============================================================
# 6. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# Distribution of Average Score

plt.figure(figsize=(8, 5))
sns.histplot(df["Average_Score"], kde=True)
plt.title("Distribution of Average Student Scores")
plt.xlabel("Average Score")
plt.ylabel("Number of Students")
plt.show()


# Distribution of Study Hours

plt.figure(figsize=(8, 5))
sns.histplot(df["Study_Hours_Per_Day"], kde=True)
plt.title("Distribution of Study Hours per Day")
plt.xlabel("Study Hours per Day")
plt.ylabel("Number of Students")
plt.show()


# Distribution of Attendance

plt.figure(figsize=(8, 5))
sns.histplot(df["Attendance_Rate"], kde=True)
plt.title("Distribution of Attendance Rate")
plt.xlabel("Attendance Rate")
plt.ylabel("Number of Students")
plt.show()


# ============================================================
# 7. STUDY HOURS VS AVERAGE SCORE
# ============================================================

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Study_Hours_Per_Day",
    y="Average_Score"
)

plt.title("Study Hours vs Average Score")
plt.xlabel("Study Hours per Day")
plt.ylabel("Average Score")
plt.show()


# ============================================================
# 8. ATTENDANCE VS AVERAGE SCORE
# ============================================================

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Attendance_Rate",
    y="Average_Score"
)

plt.title("Attendance Rate vs Average Score")
plt.xlabel("Attendance Rate")
plt.ylabel("Average Score")
plt.show()


# ============================================================
# 9. SLEEP HOURS VS AVERAGE SCORE
# ============================================================

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Sleep_Hours_Per_Day",
    y="Average_Score"
)

plt.title("Sleep Hours vs Average Score")
plt.xlabel("Sleep Hours per Day")
plt.ylabel("Average Score")
plt.show()


# ============================================================
# 10. STRESS LEVEL VS AVERAGE SCORE
# ============================================================

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Stress_Level",
    y="Average_Score"
)

plt.title("Stress Level vs Average Score")
plt.xlabel("Stress Level")
plt.ylabel("Average Score")
plt.show()


# ============================================================
# 11. AVERAGE SCORE BY GENDER
# ============================================================

plt.figure(figsize=(7, 5))
sns.boxplot(
    data=df,
    x="Gender",
    y="Average_Score"
)

plt.title("Average Score by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Score")
plt.show()


# ============================================================
# 12. AVERAGE SCORE BY MAJOR
# ============================================================

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Major",
    y="Average_Score"
)

plt.title("Average Score by Major")
plt.xlabel("Major")
plt.ylabel("Average Score")
plt.xticks(rotation=45)
plt.show()


# ============================================================
# 13. AVERAGE SCORE BY PARENT EDUCATION
# ============================================================

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Parent_Education",
    y="Average_Score"
)

plt.title("Average Score by Parent Education")
plt.xlabel("Parent Education")
plt.ylabel("Average Score")
plt.xticks(rotation=30)
plt.show()


# ============================================================
# 14. AVERAGE SCORE BY PART-TIME JOB
# ============================================================

plt.figure(figsize=(7, 5))
sns.boxplot(
    data=df,
    x="Part_Time_Job",
    y="Average_Score"
)

plt.title("Average Score by Part-Time Job")
plt.xlabel("Part-Time Job")
plt.ylabel("Average Score")
plt.show()


# ============================================================
# 15. AVERAGE SCORE BY EXTRACURRICULAR ACTIVITIES
# ============================================================

plt.figure(figsize=(7, 5))
sns.boxplot(
    data=df,
    x="Extracurricular_Activities",
    y="Average_Score"
)

plt.title("Average Score by Extracurricular Activities")
plt.xlabel("Extracurricular Activities")
plt.ylabel("Average Score")
plt.show()


# ============================================================
# 16. CORRELATION ANALYSIS
# ============================================================

numeric_columns = [
    "Age",
    "Study_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Attendance_Rate",
    "Stress_Level",
    "Average_Score"
]

correlation = df[numeric_columns].corr()

print("\nCorrelation with Average Score:")
print(correlation["Average_Score"].sort_values(ascending=False))


# ============================================================
# 17. CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()


# ============================================================
# 18. FEATURE SELECTION
# ============================================================

# IMPORTANT:
# We are NOT using subject scores because they are used
# to calculate Average_Score.

features = [
    "Age",
    "Gender",
    "Major",
    "Living_Area",
    "Parent_Education",
    "Scholarship_Status",
    "Part_Time_Job",
    "Extracurricular_Activities",
    "Internet_Access",
    "Study_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Attendance_Rate",
    "Stress_Level",
    "Exam_Proximity"
]

X = df[features]
y = df["Average_Score"]

print("\nFeatures used for prediction:")
print(X.columns.tolist())

# ============================================================
# 19. IDENTIFY CATEGORICAL AND NUMERICAL FEATURES
# ============================================================

categorical_features = [
    "Gender",
    "Major",
    "Living_Area",
    "Parent_Education",
    "Scholarship_Status",
    "Part_Time_Job",
    "Extracurricular_Activities",
    "Internet_Access",
    "Exam_Proximity"
]

numerical_features = [
    "Age",
    "Study_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Attendance_Rate",
    "Stress_Level"
]

# ============================================================
# 20. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# ============================================================
# 21. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# ============================================================
# 22. LINEAR REGRESSION MODEL
# ============================================================

linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

linear_model.fit(X_train, y_train)

# Prediction
y_pred_lr = linear_model.predict(X_test)

# ============================================================
# 23. LINEAR REGRESSION EVALUATION
# ============================================================

mae_lr = mean_absolute_error(y_test, y_pred_lr)
mse_lr = mean_squared_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mse_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("\n========== LINEAR REGRESSION ==========")
print("MAE :", round(mae_lr, 2))
print("MSE :", round(mse_lr, 2))
print("RMSE:", round(rmse_lr, 2))
print("R²  :", round(r2_lr, 2))


# ============================================================
# 24. RANDOM FOREST REGRESSION
# ============================================================

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)

rf_model.fit(X_train, y_train)

# Prediction
y_pred_rf = rf_model.predict(X_test)

# ============================================================
# 25. RANDOM FOREST EVALUATION
# ============================================================

mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("\n========== RANDOM FOREST ==========")
print("MAE :", round(mae_rf, 2))
print("MSE :", round(mse_rf, 2))
print("RMSE:", round(rmse_rf, 2))
print("R²  :", round(r2_rf, 2))


# ============================================================
# 26. MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest"
    ],
    "MAE": [
        mae_lr,
        mae_rf
    ],
    "MSE": [
        mse_lr,
        mse_rf
    ],
    "RMSE": [
        rmse_lr,
        rmse_rf
    ],
    "R2 Score": [
        r2_lr,
        r2_rf
    ]
})

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(2))


# ============================================================
# 27. ACTUAL VS PREDICTED VALUES
# ============================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred_rf
)

plt.xlabel("Actual Average Score")
plt.ylabel("Predicted Average Score")
plt.title("Actual vs Predicted Average Score")

# Perfect prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.show()


# ============================================================
# 28. RESIDUAL ANALYSIS
# ============================================================

residuals = y_test - y_pred_rf

plt.figure(figsize=(8, 5))

plt.scatter(
    y_pred_rf,
    residuals
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Average Score")
plt.ylabel("Residuals")
plt.title("Residual Analysis - Random Forest")

plt.show()


# ============================================================
# 29. CROSS-VALIDATION
# ============================================================

cv_scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("\n========== 5-FOLD CROSS VALIDATION ==========")
print("Fold R² Scores:", np.round(cv_scores, 3))
print("Mean CV R²:", round(cv_scores.mean(), 3))


# ============================================================
# 30. FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("FINAL PROJECT SUMMARY")
print("==========================================")

print("Dataset size:", df.shape)
print("Best model: Random Forest Regression")
print("Random Forest MAE:", round(mae_rf, 2))
print("Random Forest RMSE:", round(rmse_rf, 2))
print("Random Forest R²:", round(r2_rf, 2))
print("Mean 5-Fold CV R²:", round(cv_scores.mean(), 2))

print("\nProject completed successfully!")