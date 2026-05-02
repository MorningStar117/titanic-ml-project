import pandas as pd

def load_data(path):
    return pd.read_csv(path)


def preprocess_data(df):
    # Fill missing Age values
    df['Age'] = df['Age'].fillna(df['Age'].median())

    # Fill missing Fare values
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    # Drop Cabin column
    if 'Cabin' in df.columns:
        df.drop(columns=['Cabin'], inplace=True)

    # Drop rows with missing Embarked
    df.dropna(subset=['Embarked'], inplace=True)

    # Convert Sex
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    # Feature engineering
    df['FamilySize'] = df['SibSp'] + df['Parch']
    df['IsAlone'] = (df['FamilySize'] == 0).astype(int)

    # One-hot encoding
    df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

    return df