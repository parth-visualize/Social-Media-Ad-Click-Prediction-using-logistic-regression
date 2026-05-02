# model_train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib

print("Loading data...")
data = pd.read_csv('social_media_ads.csv')

# Separate features (X) and target (y)
X = data.drop('clicked', axis=1)
y = data['clicked']

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Scale the features (makes model work better)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train the model
print("\nTraining Logistic Regression model...")
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# Check accuracy
train_accuracy = model.score(X_train_scaled, y_train)
test_accuracy = model.score(X_test_scaled, y_test)

print(f"\nTraining Accuracy: {train_accuracy*100:.2f}%")
print(f"Testing Accuracy: {test_accuracy*100:.2f}%")

# Save the model and scaler
joblib.dump(model, 'ad_click_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\nModel saved as 'ad_click_model.pkl'")
print("Scaler saved as 'scaler.pkl'")

# Show feature importance
print("\nFeature Importance (how each feature affects clicks):")
feature_names = X.columns
coefficients = model.coef_[0]

for i in range(len(feature_names)):
    if coefficients[i] > 0:
        effect = "INCREASES"
    else:
        effect = "DECREASES"
    print(f"  {feature_names[i]}: {coefficients[i]:+.2f} ({effect} clicks)")