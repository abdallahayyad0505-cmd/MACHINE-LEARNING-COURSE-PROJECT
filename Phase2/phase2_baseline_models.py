# ML 402331 - Phase 2 Baseline Models & Evaluation (Smart Room Occupancy)
# Student: Abdallah Ayyad (2310216)
# Software-Only Track: Cleaning, EDA Plots, Logistic Regression, Ridge vs Lasso, and 5-Fold CV

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)

# ---------------------------------------------------------
# Step 1: Load the Phase 2 Sensor Dataset (5,500 rows)
# ---------------------------------------------------------
df = pd.read_csv("room_occupancy_phase2.csv")
print("Raw dataset shape:", df.shape)
print("Missing values per column:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

# ---------------------------------------------------------
# Step 2: Clean the Data (Remove Duplicates & Missing Rows)
# ---------------------------------------------------------
df = df.drop_duplicates()
df = df.dropna()
df = df.reset_index(drop=True)
print("Cleaned dataset shape:", df.shape)
print(df.head())

# ---------------------------------------------------------
# Step 3: Exploratory Data Analysis (EDA) Plots
# ---------------------------------------------------------
# Plot 1: Light distribution for Empty (0) vs Occupied (1)
plt.figure(figsize=(6, 4))
plt.hist(df[df["Occupancy"] == 0]["Light"], bins=25, alpha=0.7, label="Empty (0)")
plt.hist(df[df["Occupancy"] == 1]["Light"], bins=25, alpha=0.7, label="Occupied (1)")
plt.xlabel("Light (Lux)")
plt.ylabel("Count")
plt.title("Light Readings: Empty vs. Occupied")
plt.legend()
plt.show()

# Plot 2: CO2 distribution for Empty (0) vs Occupied (1)
plt.figure(figsize=(6, 4))
plt.hist(df[df["Occupancy"] == 0]["CO2"], bins=25, alpha=0.7, label="Empty (0)")
plt.hist(df[df["Occupancy"] == 1]["CO2"], bins=25, alpha=0.7, label="Occupied (1)")
plt.xlabel("CO2 (ppm)")
plt.ylabel("Count")
plt.title("CO2 Readings: Empty vs. Occupied")
plt.legend()
plt.show()

# ---------------------------------------------------------
# Step 4: Features, Targets, Train/Test Split (80/20), Scaling
# ---------------------------------------------------------
features = ["Temperature", "Humidity", "Light", "CO2"]
X = df[features]
y_class = df["Occupancy"]       # Classification target (0 = Empty, 1 = Occupied)
y_reg = df["People_Count"]      # Regression target (number of people)

split_index = int(len(df) * 0.8)
X_train = X[:split_index]
X_test = X[split_index:]
y_class_train = y_class[:split_index]
y_class_test = y_class[split_index:]
y_reg_train = y_reg[:split_index]
y_reg_test = y_reg[split_index:]

# Scale features using only training data to avoid data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# Step 5: Baseline Model - Logistic Regression (Classification)
# ---------------------------------------------------------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_class_train)
class_preds = log_model.predict(X_test_scaled)

print("\n--- Baseline Logistic Regression (Test Set) ---")
print("Accuracy:", round(accuracy_score(y_class_test, class_preds), 4))
print("Precision:", round(precision_score(y_class_test, class_preds), 4))
print("Recall:", round(recall_score(y_class_test, class_preds), 4))
print("F1 Score:", round(f1_score(y_class_test, class_preds), 4))
print("Confusion Matrix:\n", confusion_matrix(y_class_test, class_preds))

# 5-Fold Cross-Validation for Logistic Regression
X_all_scaled = scaler.fit_transform(X)
log_cv_scores = cross_val_score(LogisticRegression(max_iter=1000), X_all_scaled, y_class, cv=5, scoring="accuracy")
print("5-Fold CV Accuracy:", round(log_cv_scores.mean(), 4), "+/-", round(log_cv_scores.std(), 4))

# ---------------------------------------------------------
# Step 6: Regularization Comparison - Linear vs Ridge vs Lasso
# ---------------------------------------------------------
lin_model = LinearRegression()
ridge_model = Ridge(alpha=10.0)
lasso_model = Lasso(alpha=0.1)

lin_model.fit(X_train_scaled, y_reg_train)
ridge_model.fit(X_train_scaled, y_reg_train)
lasso_model.fit(X_train_scaled, y_reg_train)

print("\n--- Regression Comparison: Linear vs Ridge vs Lasso ---")
for name, model in [("Linear Regression", lin_model), ("Ridge (alpha=10)", ridge_model), ("Lasso (alpha=0.1)", lasso_model)]:
    preds = model.predict(X_test_scaled)
    mse_val = mean_squared_error(y_reg_test, preds)
    r2_val = r2_score(y_reg_test, preds)
    cv_r2 = cross_val_score(model, X_all_scaled, y_reg, cv=5, scoring="r2")
    print(f"{name}: Test MSE={mse_val:.4f}, Test R2={r2_val:.4f}, 5-Fold CV R2={cv_r2.mean():.4f}")
    print("  Weights:", [round(w, 4) for w in model.coef_])
