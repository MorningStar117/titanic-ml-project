import joblib
import pandas as pd

model = joblib.load("models/titanic_model.pkl")

sample_data = pd.DataFrame([{
    "Pclass": 1,
    "Sex": 1,
    "Age": 25,
    "Fare": 100,
    "SibSp": 0,
    "Parch": 0,
    "FamilySize": 0,
    "IsAlone": 1,
    "Embarked_Q": 0,
    "Embarked_S": 1
}])

prediction = model.predict(sample_data)

if prediction[0] == 1:
    print("Passenger likely survived.")
else:
    print("Passenger likely did not survive.")