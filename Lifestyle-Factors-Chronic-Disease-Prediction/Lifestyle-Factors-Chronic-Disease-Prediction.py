import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# Load the dataset
df = pd.read_csv("lifestyle_health_data.csv")

print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# Basic cleaning
df = df.drop(columns=["ID"], errors="ignore")
df = df.drop_duplicates()

# Fill missing values
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include="object").columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nCleaned dataset shape:", df.shape)

# Target distribution
print("\nChronic disease distribution:")
print(df["Chronic_Disease"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Chronic_Disease")
plt.title("Chronic Disease Distribution")
plt.xlabel("Chronic Disease")
plt.ylabel("Number of Individuals")
plt.tight_layout()
plt.show()

# Numerical variable distributions
figures = ["Age", "BMI", "Sleep_Hours"]

for column in figures:
    plt.figure(figsize=(7, 5))
    sns.histplot(df[column], kde=True)
    plt.title(f"{column} Distribution")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# Lifestyle factors and chronic disease
lifestyle_columns = [
    "Smoker",
    "Exercise_Freq",
    "Diet_Quality",
    "Alcohol_Consumption"
]

for column in lifestyle_columns:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=column, hue="Chronic_Disease")
    plt.title(f"{column} vs Chronic Disease")
    plt.xlabel(column)
    plt.ylabel("Number of Individuals")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()

# Compare numerical variables by disease status
for column in ["BMI", "Stress_Level", "Sleep_Hours"]:
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="Chronic_Disease", y=column)
    plt.title(f"{column} by Chronic Disease Status")
    plt.xlabel("Chronic Disease")
    plt.ylabel(column)
    plt.tight_layout()
    plt.show()

# Correlation analysis
numeric_data = df.select_dtypes(include=np.number)

plt.figure(figsize=(9, 6))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Numerical Variables")
plt.tight_layout()
plt.show()

# Group statistics
print("\nAverage values by chronic disease status:")
print(
    df.groupby("Chronic_Disease")[
        ["Age", "BMI", "Stress_Level", "Sleep_Hours"]
    ].mean().round(2)
)

# Prepare data for machine learning
X = df.drop(columns=["Chronic_Disease"])
y = df["Chronic_Disease"].map({"No": 0, "Yes": 1})

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Scaling for Logistic Regression
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
logistic_model = LogisticRegression(max_iter=1000, random_state=42)
logistic_model.fit(X_train_scaled, y_train)

logistic_pred = logistic_model.predict(X_test_scaled)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

# Model evaluation
def evaluate_model(name, actual, predicted):
    print(f"\n{name}")
    print("-" * len(name))
    print("Accuracy :", round(accuracy_score(actual, predicted), 4))
    print("Precision:", round(precision_score(actual, predicted, zero_division=0), 4))
    print("Recall   :", round(recall_score(actual, predicted, zero_division=0), 4))
    print("F1 Score :", round(f1_score(actual, predicted, zero_division=0), 4))
    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        target_names=["No Disease", "Disease"],
        zero_division=0
    ))

evaluate_model("Logistic Regression", y_test, logistic_pred)
evaluate_model("Random Forest", y_test, rf_pred)

# Confusion matrices
models = [
    ("Logistic Regression", logistic_pred),
    ("Random Forest", rf_pred)
]

for name, predictions in models:
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"]
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# Cross-validation
logistic_cv = cross_val_score(
    logistic_model,
    X_train_scaled,
    y_train,
    cv=5,
    scoring="accuracy"
)

rf_cv = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\n5-Fold Cross-Validation")
print("Logistic Regression:", round(logistic_cv.mean(), 4))
print("Random Forest:", round(rf_cv.mean(), 4))

# Feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nTop features:")
print(importance.head(10))

plt.figure(figsize=(8, 6))
sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)
plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# Model comparison
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [
        accuracy_score(y_test, logistic_pred),
        accuracy_score(y_test, rf_pred)
    ],
    "Precision": [
        precision_score(y_test, logistic_pred, zero_division=0),
        precision_score(y_test, rf_pred, zero_division=0)
    ],
    "Recall": [
        recall_score(y_test, logistic_pred, zero_division=0),
        recall_score(y_test, rf_pred, zero_division=0)
    ],
    "F1 Score": [
        f1_score(y_test, logistic_pred, zero_division=0),
        f1_score(y_test, rf_pred, zero_division=0)
    ]
})

print("\nModel Comparison:")
print(results.round(4))

best_model = results.loc[results["F1 Score"].idxmax(), "Model"]
print("\nBest model based on F1 Score:", best_model)