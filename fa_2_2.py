import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. DEFINE FILE SCHEMAS & UTILITIES
# ==========================================
index_columns = ['unit_number', 'time_in_cycles']
setting_columns = ['op_setting_1', 'op_setting_2', 'op_setting_3']
sensor_columns = [f'sensor_{i}' for i in range(1, 22)]
all_columns = index_columns + setting_columns + sensor_columns

# Features selected based on responsiveness to degradation trends
selected_sensors = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_11', 'sensor_12', 'sensor_15', 'sensor_20']

def engineer_rolling_features(df, sensors, window_size=5):
    """Computes rolling averages and variations to smooth out high-frequency noise."""
    df_out = df.copy()
    for sensor in sensors:
        df_out[f'{sensor}_roll_mean'] = df_out.groupby('unit_number')[sensor].transform(
            lambda x: x.rolling(window_size, min_periods=1).mean()
        )
        df_out[f'{sensor}_roll_std'] = df_out.groupby('unit_number')[sensor].transform(
            lambda x: x.rolling(window_size, min_periods=1).std().fillna(0)
        )
    return df_out

# ==========================================
# 2. PIPELINE STEP 1: PROCESS TRAINING DATA
# ==========================================
print("Processing training records from 'train_FD001.txt'...")
try:
    train_df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=all_columns)
except FileNotFoundError:
    print("Error: Make sure 'train_FD001.txt', 'test_FD001.txt', and 'RUL_FD001.txt' are in this folder.")
    exit()

# Compute ground truth RUL for training data (run until total functional failure)
max_cycles_train = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
max_cycles_train.columns = ['unit_number', 'max_cycle']
train_df = pd.merge(train_df, max_cycles_train, on='unit_number')
train_df['RUL'] = train_df['max_cycle'] - train_df['time_in_cycles']
train_df = train_df.drop(columns=['max_cycle'])

# Apply rolling window transformation
train_df = engineer_rolling_features(train_df, selected_sensors)

# ==========================================
# 3. PIPELINE STEP 2: PROCESS TEST & GROUND TRUTH DATA
# ==========================================
print("Processing test and ground truth records from folder...")
test_df = pd.read_csv('test_FD001.txt', sep=r'\s+', header=None, names=all_columns)
rul_ground_truth = pd.read_csv('RUL_FD001.txt', sep=r'\s+', header=None, names=['true_rul'])
rul_ground_truth['unit_number'] = rul_ground_truth.index + 1

# Extract the final operational cycle recorded for each test engine unit
final_test_cycles = test_df.groupby('unit_number').last().reset_index()

# Incorporate the true remaining lifecycle cycles from RUL_FD001.txt
test_eval_df = pd.merge(final_test_cycles, rul_ground_truth, on='unit_number')

# Apply the same exact feature extraction to ensure feature space matches
test_df_engineered = engineer_rolling_features(test_df, selected_sensors)
test_features_final = test_df_engineered.groupby('unit_number').last().reset_index()
test_eval_df = pd.merge(test_features_final, rul_ground_truth, on='unit_number')

# ==========================================
# 4. TRAINING THE REGRESSION MODELS
# ==========================================
feature_cols = selected_sensors + [f'{s}_roll_mean' for s in selected_sensors] + [f'{s}_roll_std' for s in selected_sensors]

X_train = train_df[feature_cols]
y_train = train_df['RUL']

X_test = test_eval_df[feature_cols]
y_test = test_eval_df['true_rul']

print(f"\nTraining on {X_train.shape[0]} windows. Evaluating on {X_test.shape[0]} final engine profiles.")

# Model A: Baseline Multi-Variable Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

# Model B: Advanced Tree Ensemble Regressor
rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# ==========================================
# 5. METRIC COMPARISON SUMMARY
# ==========================================
print("\n" + "="*50)
print("EVALUATION METRICS AGAINST UNSEEN TRUE TEST DATA")
print("="*50)

for name, preds in [("LINEAR REGRESSION", lr_preds), ("RANDOM FOREST REGRESSOR", rf_preds)]:
    # Cap predictions at 0 to ensure logical lifecycle boundaries
    preds_clipped = np.clip(preds, 0, None)
    rmse = np.sqrt(mean_squared_error(y_test, preds_clipped))
    r2 = r2_score(y_test, preds_clipped)
    print(f"\n--- {name} ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} cycles")
    print(f"Coefficient of Determination (R2): {r2:.4f}")

# ==========================================
# 6. VISUAL DEGRADATION DIAGNOSIS PLOT
# ==========================================
plt.figure(figsize=(10, 5))
plt.scatter(y_test, rf_preds, color='purple', alpha=0.6, edgecolors='k', label='Predicted RUL Value')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Optimal Prediction Baseline')
plt.title('Unseen Engine Lifecycle Testing: Actual RUL vs Ensemble Forest Forecasts')
plt.xlabel('Actual Remaining Useful Life (Cycles)')
plt.ylabel('Predicted Remaining Useful Life (Cycles)')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.5)
plt.tight_layout()
plt.show()
