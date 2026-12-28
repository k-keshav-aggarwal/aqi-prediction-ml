# -*- coding: utf-8 -*-
"""
Project Python 8.ipynb
BASF SE, a global leader in chemical manufacturing, is seeking to enhance environmental monitoring capabilities by predicting the Air Quality Index (AQI) in industrial and urban areas. Using historical air quality datasets containing parameters such as PM2.5, PM10, NO₂, SO₂, CO, O₃, temperature, and humidity, students will develop a supervised regression model to predict future AQI values.The goal is to assist environmental engineers and regulatory bodies in taking proactive measures to control emissions and safeguard public health.
"""

# -*- coding: utf-8 -*-
"""Air Quality Index Prediction - Cleaned Script with Direct CSV Upload (No Kaggle API)"""

# ==========================
# 1. Imports & Setup
# ==========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from google.colab import files

sns.set_style("whitegrid")
np.random.seed(42)

# ==========================
# 2. Upload & Load CSV Dataset
# ==========================
print("--- Data Loading ---")
print("Please upload your dataset CSV file:")

uploaded = files.upload()
csv_filename = list(uploaded.keys())[0]

df = pd.read_csv(csv_filename)

if df.empty:
    raise ValueError("Error: Loaded dataset is empty.")

# Ensure non-negative values
df = df.clip(lower=0)
print(f"Dataset loaded. Shape: {df.shape}")
display(df.head())

# ==========================
# 3. Data Preprocessing
# ==========================
print("--- Data Preprocessing ---")

features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
target = 'AQI'

missing = [col for col in features + [target] if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data split and scaled.")

# ==========================
# 4. Model Training
# ==========================
print("--- Model Training ---")

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

# Save model & scaler
joblib.dump(model, "rf_aqi_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved.")

# ==========================
# 5. Model Evaluation
# ==========================
print("--- Model Evaluation ---")

y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.4f}")

cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5, scoring='r2')
print(f"Cross-validated R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ==========================
# 6. Visualization
# ==========================
print("--- Visualization ---")

# Actual vs Predicted
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")
plt.title("Actual vs Predicted AQI")
plt.show()

# Residuals
residuals = y_test - y_pred
plt.figure(figsize=(10, 6))
sns.histplot(residuals, kde=True, bins=30)
plt.title("Residual Distribution")
plt.show()

# Feature Importance
feature_importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
plt.figure(figsize=(10, 6))
feature_importances.plot(kind='bar')
plt.title("Feature Importance")
plt.ylabel("Importance Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==========================
# 7. Exploratory Plots
# ==========================
print("--- Exploratory Visualizations ---")

numerical_features = features + [target]
plt.figure(figsize=(15, 10))
for i, feature in enumerate(numerical_features):
    plt.subplot(3, 3, i + 1)
    sns.histplot(df[feature], kde=True)
    plt.title(f'Distribution of {feature}')
plt.tight_layout()
plt.show()

sns.scatterplot(data=df, x='PM2.5', y='AQI')
plt.title('PM2.5 vs AQI')
plt.show()

plt.plot(df.index, df['AQI'])
plt.title('Raw AQI Values')
plt.xlabel('Index')
plt.ylabel('AQI')
plt.show()

# ==========================
# 8. Predictions on New Data
# ==========================
print("--- Prediction on New Data ---")

loaded_model = joblib.load("rf_aqi_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")

sample_data = pd.DataFrame({
    'PM2.5': [50, 120, 30],
    'PM10': [70, 150, 40],
    'NO2': [20, 40, 10],
    'SO2': [15, 35, 5],
    'CO': [10, 30, 8],
    'O3': [25, 45, 15]
})

sample_scaled = loaded_scaler.transform(sample_data)
predictions = loaded_model.predict(sample_scaled)

print("Sample Data:")
display(sample_data)
print("\nPredicted AQI:")
for i, val in enumerate(predictions):
    print(f"Sample {i+1}: {val:.2f}")