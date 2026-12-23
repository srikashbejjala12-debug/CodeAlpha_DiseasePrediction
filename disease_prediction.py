
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the medical dataset
dataset = load_breast_cancer()

X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = dataset.target

print("Medical dataset loaded successfully!")
print("Total records:", len(X))

# 2. Split the data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Scale the data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Train the prediction model
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# 5. Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== DISEASE PREDICTION RESULTS =====")
print("Model trained successfully!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=dataset.target_names
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 6. Predict one sample from the test dataset
sample = X_test[0].reshape(1, -1)
result = model.predict(sample)

print("\n===== SAMPLE PREDICTION =====")

if result[0] == 0:
    print("Prediction: Malignant")
else:
    print("Prediction: Benign")

print("====================================")
