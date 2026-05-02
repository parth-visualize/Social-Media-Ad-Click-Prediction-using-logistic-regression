# model_test.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

print("Loading model and scaler...")
model = joblib.load('ad_click_model.pkl')
scaler = joblib.load('scaler.pkl')

print("Loading data...")
data = pd.read_csv('social_media_ads.csv')

# Prepare data
X = data.drop('clicked', axis=1)
y = data['clicked']

# Split (same as training)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale test data
X_test_scaled = scaler.transform(X_test)

# Make predictions
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n" + "="*50)
print("MODEL PERFORMANCE METRICS")
print("="*50)
print(f"Accuracy:  {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall:    {recall*100:.2f}%")
print(f"F1-Score:  {f1*100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n" + "="*50)
print("CONFUSION MATRIX")
print("="*50)
print(f"True Negatives (Predicted No, Actual No):   {cm[0,0]:,}")
print(f"False Positives (Predicted Yes, Actual No): {cm[0,1]:,}")
print(f"False Negatives (Predicted No, Actual Yes): {cm[1,0]:,}")
print(f"True Positives (Predicted Yes, Actual Yes): {cm[1,1]:,}")

# Show sample predictions
print("\n" + "="*50)
print("SAMPLE PREDICTIONS (First 20 test samples)")
print("="*50)
print(f"{'#':<3} {'Actual':<8} {'Predicted':<10} {'Probability':<12} {'Correct'}")
print("-" * 50)

for i in range(20):
    actual = y_test.iloc[i]
    predicted = y_pred[i]
    prob = y_pred_proba[i] * 100
    correct = "✓" if actual == predicted else "✗"
    print(f"{i+1:<3} {actual:<8} {predicted:<10} {prob:<12.1f}% {correct}")

print("\n" + "="*50)
print("TESTING COMPLETE")
print("="*50)

if accuracy >= 0.95:
    print(f"\n🎉 EXCELLENT! Model accuracy is {accuracy*100:.2f}%")
elif accuracy >= 0.90:
    print(f"\n👍 GOOD! Model accuracy is {accuracy*100:.2f}%")
else:
    print(f"\n⚠️ Model accuracy is {accuracy*100:.2f}%")