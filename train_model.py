import pandas as pd
import joblib
import numpy as np
import sys
import os
from sklearn.model_selection import cross_val_score, KFold
import warnings

# Add parent directory to path to import from backend
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.app import FEATURE_COLS, _build_model

warnings.filterwarnings("ignore")

# Load calibration data
df = pd.read_csv("data/calibration.csv")

print(f"Loaded {len(df)} calibration points")

# Remove rows with missing values
df_clean = df.dropna()
print(f"After removing NaN: {len(df_clean)} points")

missing_cols = [c for c in FEATURE_COLS if c not in df_clean.columns]
if missing_cols:
    print(f"Error: calibration.csv is missing required columns:\n {missing_cols}")
    print("Please collect new calibration data using the updated application.")
    exit(1)

X = df_clean[FEATURE_COLS]
Y = df_clean[["screen_x", "screen_y"]]

print(f"\nFinal training set: {len(X)} samples")
print(f"Features: {FEATURE_COLS}")

# ──────────────────────────────────────────────────────────────────
# Build model
# ──────────────────────────────────────────────────────────────────
model = _build_model()

# ──────────────────────────────────────────────────────────────────
# Cross-validation evaluation
# ──────────────────────────────────────────────────────────────────
kfold = KFold(n_splits=min(3, max(2, len(X) // 3)), shuffle=True, random_state=42)

print("\n" + "="*60)
print("CROSS-VALIDATION EVALUATION")
print("="*60)

cv_scores = cross_val_score(
    model, X, Y, 
    cv=kfold, 
    scoring='r2',
    n_jobs=-1
)

print(f"R² scores: {cv_scores}")
print(f"Mean R²: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ──────────────────────────────────────────────────────────────────
# Train final model on full dataset
# ──────────────────────────────────────────────────────────────────
print("\nTraining final model on full calibration dataset...")
model.fit(X, Y)

# Save model
model_path = "gaze_model.pkl"
joblib.dump(model, model_path)
print(f"✓ Model saved to {model_path}")

# ──────────────────────────────────────────────────────────────────
# Report training statistics
# ──────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("TRAINING SUMMARY")
print("="*60)

train_score = model.score(X, Y)
print(f"Training R² Score: {train_score:.4f}")

y_pred = model.predict(X)
mse = np.mean((Y.values - y_pred)**2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(Y.values - y_pred))

print(f"Mean Squared Error (MSE): {mse:.2f} pixels²")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} pixels")
print(f"Mean Absolute Error (MAE): {mae:.2f} pixels")
print(f"\n✓ Model training complete!")