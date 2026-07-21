import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. SETUP FILE PATHS & FORMAT HEADERS
# ==========================================
# Ensure these files are saved directly in your VS Code workspace folder
TRAIN_PATH = 'train_FD002.txt'
TEST_PATH = 'test_FD002.txt'
RUL_PATH = 'RUL_FD002.txt'

# Standard structural columns for C-MAPSS dataset formatting
index_cols = ['engine_id', 'cycle']
setting_cols = ['setting1', 'setting2', 'setting3']
sensor_cols = [f'sensor{i}' for i in range(1, 22)] # 21 sensors total
all_cols = index_cols + setting_cols + sensor_cols

# ==========================================
# 2. LOAD DATASETS WITH CLEAN SCHEMAS
# ==========================================
print("Loading C-MAPSS dataset components...")
train_df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None, names=all_cols)
test_df = pd.read_csv(TEST_PATH, sep=r"\s+", header=None, names=all_cols)
rul_true = pd.read_csv(RUL_PATH, header=None, names=['true_rul'])

# Add engine index tracking array for RUL validation
rul_true['engine_id'] = rul_true.index + 1 

# ==========================================
# 3. FEATURE ENGINEERING & RUL CALCULATION
# ==========================================
# Calculate Maximum Lifetime per engine inside the Training dataframe
max_cycles = train_df.groupby('engine_id')['cycle'].max().reset_index()
max_cycles.rename(columns={'cycle': 'max_cycle'}, inplace=True)

# Merge back and calculate Target RUL (Remaining Useful Life = Max Cycle - Current Cycle)
train_df = train_df.merge(max_cycles, on='engine_id')
train_df['RUL'] = train_df['max_cycle'] - train_df['cycle']
train_df.drop(columns=['max_cycle'], inplace=True)

# Preprocessing: Drop sensors that provide constant flat lines without variance
# Common drop list for FD001: 1, 5, 6, 10, 16, 18, 19
dropped_features = ['setting3', 'sensor1', 'sensor5', 'sensor10', 'sensor16', 'sensor18', 'sensor19']
features = [col for col in all_cols if col not in (index_cols + dropped_features)]

# ==========================================
# 4. TRAINING SEGMENTATION
# ==========================================
X_train = train_df[features]
y_train = train_df['RUL']

print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Model training execution complete.")

# ==========================================
# 5. DATA MATRICES FOR THE TEST SET
# ==========================================
# Test data cuts off randomly. We isolate the LAST recorded row for each engine to predict.
X_test_last_record = test_df.groupby('engine_id').last().reset_index()
X_test_features = X_test_last_record[features]
y_test_true = rul_true['true_rul']

# ==========================================
# 6. INFERENCE & EVALUATION METRICS
# ==========================================
y_pred = model.predict(X_test_features)

rmse = np.sqrt(mean_squared_error(y_test_true, y_pred))
r2 = r2_score(y_test_true, y_pred)

print("\n=== QUESTION 3 EVALUATION METRICS ===")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} cycles")
print(f"R-Squared Score (R2): {r2:.4f}")

# ==========================================
# 7. VISUALIZING ACTUAL VS PREDICTED VALUES
# ==========================================
plt.figure(figsize=(10, 5))
plt.plot(y_test_true.values, label='True Remaining Useful Life (RUL)', color='blue', marker='o', alpha=0.7)
plt.plot(y_pred, label='Predicted RUL', color='red', linestyle='--', marker='x', alpha=0.7)
plt.xlabel('Engine Unit ID Index')
plt.ylabel('Remaining Operational Cycles')
plt.title('C-MAPSS Predictive Maintenance Framework: Regressor Forecast Output')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.5)
plt.show()
