# Sugar Patient Detection using Logistic Regression
# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, 
                             classification_report)
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
df = pd.read_csv('data/diabetes.csv')

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nBasic Statistics:")
print(df.describe())

# ─────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Replace 0s with NaN in columns where 0 is not realistic
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 
                   'Insulin', 'BMI']
df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)

# Fill NaN with column mean
df.fillna(df.mean(), inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ─────────────────────────────────────────
# 3. FEATURES & TARGET
# ─────────────────────────────────────────
X = df.drop('Outcome', axis=1)   # Features
y = df['Outcome']                 # Target (1=Diabetic, 0=Not Diabetic)

# ─────────────────────────────────────────
# 4. SPLIT DATA
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

# ─────────────────────────────────────────
# 5. FEATURE SCALING
# ─────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ─────────────────────────────────────────
# 6. TRAIN LOGISTIC REGRESSION MODEL
# ─────────────────────────────────────────
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# ─────────────────────────────────────────
# 7. PREDICTIONS & EVALUATION
# ─────────────────────────────────────────
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, 
      target_names=['Not Diabetic', 'Diabetic']))

# ─────────────────────────────────────────
# 8. CONFUSION MATRIX PLOT
# ─────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Diabetic', 'Diabetic'],
            yticklabels=['Not Diabetic', 'Diabetic'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("\nConfusion matrix saved as confusion_matrix.png")

# ─────────────────────────────────────────
# 9. FEATURE IMPORTANCE
# ─────────────────────────────────────────
feature_names = df.drop('Outcome', axis=1).columns
coefficients  = model.coef_[0]

feat_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients
}).sort_values('Coefficient', ascending=False)

print("\nFeature Importance (Coefficients):")
print(feat_df)

plt.figure(figsize=(8, 5))
sns.barplot(x='Coefficient', y='Feature', data=feat_df, palette='coolwarm')
plt.title('Feature Importance - Logistic Regression')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()
print("Feature importance plot saved as feature_importance.png")

# ─────────────────────────────────────────
# 10. PREDICT ON NEW PATIENT
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("PREDICT NEW PATIENT")
print("=" * 50)

# Format: [Pregnancies, Glucose, BloodPressure, SkinThickness,
#          Insulin, BMI, DiabetesPedigreeFunction, Age]
new_patient = np.array([[2, 138, 62, 35, 0, 33.6, 0.127, 47]])
new_patient_scaled = scaler.transform(new_patient)

prediction = model.predict(new_patient_scaled)
probability = model.predict_proba(new_patient_scaled)

print(f"Prediction  : {'Diabetic 🔴' if prediction[0] == 1 else 'Not Diabetic 🟢'}")
print(f"Probability : Not Diabetic = {probability[0][0]*100:.2f}% | "
      f"Diabetic = {probability[0][1]*100:.2f}%")