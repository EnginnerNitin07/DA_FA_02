import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# 1. SETUP FILE PATHS & FORMAT HEADERS
# ==========================================
# Ensure these files are in your active VS Code workspace directory
TRAIN_PATH = 'train_FD001.txt'
TEST_PATH = 'test_FD001.txt'
RUL_PATH = 'RUL_FD001.txt'

index_cols = ['engine_id', 'cycle']
setting_cols = ['setting1', 'setting2', 'setting3']
sensor_cols = [f'sensor{i}' for i in range(1, 22)]
all_cols = index_cols + setting_cols + sensor_cols

# ==========================================
# 2. LOAD DATASETS
# ==========================================
print("Loading data for Question 4 Classification Framework...")
train_df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None, names=all_cols)
test_df = pd.read_csv(TEST_PATH, sep=r"\s+", header=None, names=all_cols)
rul_true = pd.read_csv(RUL_PATH, header=None, names=['true_rul'])
rul_true['engine_id'] = rul_true.index + 1

# ==========================================
# 3. FEATURE ENGINEERING & WINDOW LABELING
# ==========================================
# Calculate RUL for training data exactly like Question 3
max_cycles = train_df.groupby('engine_id')['cycle'].max().reset_index()
max_cycles.rename(columns={'cycle': 'max_cycle'}, inplace=True)
train_df = train_df.merge(max_cycles, on='engine_id')
train_df['RUL'] = train_df['max_cycle'] - train_df['cycle']
train_df.drop(columns=['max_cycle'], inplace=True)

# Define the critical maintenance warning window (w = 30 cycles)
WINDOW_SIZE = 30

# Label definition: 1 if engine is within 30 cycles of failure, else 0
train_df['Label'] = np.where(train_df['RUL'] <= WINDOW_SIZE, 1, 0)

# Drop static, non-informative features
dropped_features = ['setting3', 'sensor1', 'sensor5', 'sensor10', 'sensor16', 'sensor18', 'sensor19']
features = [col for col in all_cols if col not in (index_cols + dropped_features)]

# ==========================================
# 4. TRAINING THE CLASSIFIER
# ==========================================
X_train = train_df[features]
y_train = train_df['Label']

print(f"Training Classifier with shape: {X_train.shape}")
classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
classifier.fit(X_train, y_train)
print("Classifier training complete.")

# ==========================================
# 5. PREPROCESSING THE TEST DATA
# ==========================================
# Extract the final telemetry record line for each test engine
test_last_record = test_df.groupby('engine_id').last().reset_index()

# Merge with true ground-truth RUL values to calculate the real target state
test_last_record = test_last_record.merge(rul_true, on='engine_id')

# Label test data based on true RUL remaining at the cutoff point
test_last_record['Label'] = np.where(test_last_record['true_rul'] <= WINDOW_SIZE, 1, 0)

X_test = test_last_record[features]
y_test_true = test_last_record['Label']

# ==========================================
# 6. INFERENCE & METRIC EVALUATION
# ==========================================
y_pred = classifier.predict(X_test)

accuracy = accuracy_score(y_test_true, y_pred)
print("\n=== QUESTION 4 CLASSIFICATION METRICS ===")
print(f"Overall Model Accuracy: {accuracy * 100:.2f}%")
print("\nDetailed Classification Report:")
print(classification_report(y_test_true, y_pred, target_names=['Normal (0)', 'Urgent Maintenance (1)']))

# ==========================================
# 7. VISUALIZING THE CONFUSION MATRIX
# ==========================================
cm = confusion_matrix(y_test_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Predict Normal (0)', 'Predict Fail (1)'],
            yticklabels=['Actual Normal (0)', 'Actual Fail (1)'])
plt.title('Question 4 Matrix: Predictive Maintenance Alert Verification')
plt.ylabel('Ground Truth Class')
plt.xlabel('Model Predicted Class')
plt.tight_layout()
plt.show()
