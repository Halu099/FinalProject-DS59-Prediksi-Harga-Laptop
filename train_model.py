#!/usr/bin/env python3
"""
Standalone training script for Laptop Price Prediction.
Replicates the Digital Skola DS59 notebook pipeline.
Generates laptop_price_model.pkl for Streamlit deployment.
"""

import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "laptop_price.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "laptop_price_model.pkl")

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
print("[1/8] Loading dataset...")
df = pd.read_csv(CSV_PATH, encoding='latin1')
print(f"      Shape: {df.shape}")

# ------------------------------------------------------------------
# 2. Clean numeric columns
# ------------------------------------------------------------------
print("[2/8] Cleaning data...")
df['Ram'] = df['Ram'].str.replace('GB', '', regex=False).astype(int)
df['Weight'] = df['Weight'].str.replace('kg', '', regex=False).astype(float)

# ------------------------------------------------------------------
# 3. Feature engineering
# ------------------------------------------------------------------
print("[3/8] Engineering features...")

# CPU / GPU brand
df['Cpu_Brand'] = df['Cpu'].apply(lambda x: x.split()[0])
df['Gpu_Brand'] = df['Gpu'].apply(lambda x: x.split()[0])

# Storage flags
df['Has_SSD'] = df['Memory'].apply(lambda x: 1 if 'SSD' in str(x) else 0)
df['Has_HDD'] = df['Memory'].apply(lambda x: 1 if 'HDD' in str(x) else 0)
df['Has_Hybrid'] = df['Memory'].apply(lambda x: 1 if 'Hybrid' in str(x) else 0)
df['Has_Flash'] = df['Memory'].apply(lambda x: 1 if 'Flash' in str(x) else 0)

# Screen resolution -> total pixels
def extract_resolution(res_str):
    match = re.search(r'(\d{3,4})x(\d{3,4})', str(res_str))
    if match:
        return int(match.group(1)) * int(match.group(2))
    return None

df['Total_Pixels'] = df['ScreenResolution'].apply(extract_resolution)
median_pixels = df['Total_Pixels'].median()
df['Total_Pixels'] = df['Total_Pixels'].fillna(median_pixels).astype(int)

# Touchscreen
df['Touchscreen'] = df['ScreenResolution'].apply(
    lambda x: 1 if 'Touchscreen' in str(x) or 'Touch' in str(x) else 0
)

# Drop raw text columns
cols_to_drop = ['Cpu', 'Gpu', 'Memory', 'ScreenResolution']
df_clean = df.drop(columns=cols_to_drop)

print(f"      Clean shape: {df_clean.shape}")

# ------------------------------------------------------------------
# 4. Outlier removal (3x IQR on Price_euros)
# ------------------------------------------------------------------
print("[4/8] Removing outliers...")
Q1 = df_clean['Price_euros'].quantile(0.25)
Q3 = df_clean['Price_euros'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 3 * IQR
upper_bound = Q3 + 3 * IQR

before = len(df_clean)
df_clean = df_clean[
    (df_clean['Price_euros'] >= lower_bound) &
    (df_clean['Price_euros'] <= upper_bound)
]
print(f"      Removed {before - len(df_clean)} outliers. Shape: {df_clean.shape}")

# ------------------------------------------------------------------
# 5. Encoding
# ------------------------------------------------------------------
print("[5/8] Encoding categorical features...")
cat_cols = df_clean.select_dtypes(include='object').columns.tolist()
print(f"      Categorical columns: {cat_cols}")

# MUST use drop_first=False to match app.py expectations
df_encoded = pd.get_dummies(df_clean, columns=cat_cols, drop_first=False)
print(f"      Encoded shape: {df_encoded.shape}")

# ------------------------------------------------------------------
# 6. Train-test split & scaling
# ------------------------------------------------------------------
print("[6/8] Splitting and scaling...")
X = df_encoded.drop(columns=['Price_euros'])
y = df_encoded['Price_euros']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------------------------
# 7. Model training & selection
# ------------------------------------------------------------------
print("[7/8] Training models...")

def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'Model': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2}

models = {
    'Dummy Baseline': DummyRegressor(strategy='median'),
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42
    ),
}

results = []
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    results.append(evaluate(name, y_test, y_pred))

results_df = pd.DataFrame(results).sort_values('RMSE')
print("\n      Model comparison:")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]['Model']
best_model = models[best_name]
print(f"\n      Best model (before tuning): {best_name}")

# ------------------------------------------------------------------
# 8. Hyperparameter tuning (only for tree-based models)
# ------------------------------------------------------------------
print("[8/8] Tuning hyperparameters...")

if best_name in ['Gradient Boosting', 'Extra Trees', 'Random Forest']:
    if best_name == 'Gradient Boosting':
        estimator = GradientBoostingRegressor(random_state=42)
        param_dist = {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [3, 4, 5, 6],
            'learning_rate': [0.03, 0.05, 0.1, 0.15, 0.2],
            'subsample': [0.7, 0.8, 0.9, 1.0],
            'min_samples_leaf': [1, 3, 5, 10],
            'max_features': ['sqrt', 'log2', None],
        }
    elif best_name == 'Extra Trees':
        estimator = ExtraTreesRegressor(random_state=42, n_jobs=-1)
        param_dist = {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [None, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],
        }
    else:  # Random Forest
        estimator = RandomForestRegressor(random_state=42, n_jobs=-1)
        param_dist = {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [None, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],
        }

    random_search = RandomizedSearchCV(
        estimator,
        param_distributions=param_dist,
        n_iter=30,
        scoring='neg_root_mean_squared_error',
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    random_search.fit(X_train_scaled, y_train)

    y_pred_tuned = random_search.predict(X_test_scaled)
    rmse_before = np.sqrt(mean_squared_error(y_test, best_model.predict(X_test_scaled)))
    rmse_after = np.sqrt(mean_squared_error(y_test, y_pred_tuned))

    if rmse_after <= rmse_before:
        final_model = random_search.best_estimator_
        tuning_decision = 'Accepted; tuned model improves or matches RMSE.'
        print(f"      Tuning accepted. RMSE: {rmse_before:.2f} -> {rmse_after:.2f}")
    else:
        final_model = best_model
        tuning_decision = 'Rejected; default best model has lower RMSE on test set.'
        print(f"      Tuning rejected. Using default model. RMSE: {rmse_before:.2f}")

    best_params = random_search.best_params_
else:
    final_model = best_model
    tuning_decision = 'Skipped; best model is not a tunable tree ensemble.'
    best_params = {}

# Final evaluation
y_pred_final = final_model.predict(X_test_scaled)
mae_final = mean_absolute_error(y_test, y_pred_final)
rmse_final = np.sqrt(mean_squared_error(y_test, y_pred_final))
r2_final = r2_score(y_test, y_pred_final)

print(f"\n      Final metrics:")
print(f"        MAE : €{mae_final:.2f}")
print(f"        RMSE: €{rmse_final:.2f}")
print(f"        R²  : {r2_final:.4f}")

# ------------------------------------------------------------------
# 9. Cross validation
# ------------------------------------------------------------------
print("\n      Running 5-fold cross validation...")
cv_pipeline = make_pipeline(StandardScaler(), final_model)

cv_mae = -cross_val_score(cv_pipeline, X, y, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)
cv_rmse = np.sqrt(-cross_val_score(cv_pipeline, X, y, cv=5, scoring='neg_mean_squared_error', n_jobs=-1))
cv_r2 = cross_val_score(cv_pipeline, X, y, cv=5, scoring='r2', n_jobs=-1)

print(f"        CV MAE : {cv_mae.mean():.2f} ± {cv_mae.std():.2f}")
print(f"        CV RMSE: {cv_rmse.mean():.2f} ± {cv_rmse.std():.2f}")
print(f"        CV R²  : {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

# ------------------------------------------------------------------
# 10. Build and save bundle
# ------------------------------------------------------------------
print("\n[SAVE] Building model bundle...")

category_options = {
    col: sorted(df_clean[col].dropna().astype(str).unique().tolist())
    for col in cat_cols
}

bundle = {
    'model': final_model,
    'scaler': scaler,
    'feature_names': list(X.columns),
    'cat_cols': cat_cols,
    'category_options': category_options,
    'input_columns': [c for c in df_clean.columns if c != 'Price_euros'],
    'target': 'Price_euros',
    'encoding': {'method': 'pd.get_dummies', 'drop_first': False},
    'model_name': best_name,
    'tuning': {
        'decision': tuning_decision,
        'best_params': best_params,
    },
    'outlier_bounds': {
        'lower': float(lower_bound),
        'upper': float(upper_bound),
        'method': '3x IQR on Price_euros'
    },
    'metrics': {
        'MAE': round(mae_final, 2),
        'RMSE': round(rmse_final, 2),
        'R2': round(r2_final, 4),
        'CV_RMSE_mean': round(cv_rmse.mean(), 2),
        'CV_R2_mean': round(cv_r2.mean(), 4),
    }
}

joblib.dump(bundle, OUTPUT_PATH, compress=3)
file_size = os.path.getsize(OUTPUT_PATH) / 1024
print(f"      Saved: {OUTPUT_PATH}")
print(f"      Size: {file_size:.1f} KB")
print(f"      Features: {len(bundle['feature_names'])}")
print(f"      Model: {bundle['model_name']}")
print("\n✅ Training complete!")
