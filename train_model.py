import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv("winequality-red.csv")

# Remove unwanted column
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

# Features and target
X = df.drop("quality", axis=1)
y = df["quality"]

# Convert quality into good/bad
y = y.apply(lambda x: 1 if x >= 7 else 0)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "Random Forest": RandomForestClassifier(),
    "SGD": SGDClassifier(),
    "SVC": SVC()
}

best_model = None
best_accuracy = 0

# Train models
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"{name} Accuracy: {accuracy}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# Save best model
joblib.dump(best_model, "model.pkl")

print("\n✅ Best model saved successfully!")