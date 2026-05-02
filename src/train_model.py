import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from data_preprocessing import load_data, preprocess_data

# Load data
df = load_data("data/train.csv")

# Preprocess
df = preprocess_data(df)

# Features
features = [
    'Pclass',
    'Sex',
    'Age',
    'Fare',
    'SibSp',
    'Parch',
    'FamilySize',
    'IsAlone',
    'Embarked_Q',
    'Embarked_S'
]

X = df[features]
y = df['Survived']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/titanic_model.pkl")

print("Model saved successfully.")