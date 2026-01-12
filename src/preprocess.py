import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def preprocess_data(path):
    df = pd.read_csv(path)
    df.dropna(inplace=True)

    le = LabelEncoder()
    df['species'] = le.fit_transform(df['species'])

    X = df.drop('species', axis=1)
    y = df['species']

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return train_test_split(X, y, test_size=0.2, random_state=42)
