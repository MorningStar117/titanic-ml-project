import joblib
from sklearn.metrics import classification_report, confusion_matrix
from data_preprocessing import load_data, preprocess_data

df = load_data("data/train.csv")
df = preprocess_data(df)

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

model = joblib.load("models/titanic_model.pkl")

predictions = model.predict(X)

print(confusion_matrix(y, predictions))
print(classification_report(y, predictions))