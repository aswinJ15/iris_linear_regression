from sklearn.linear_model import LinearRegression
import joblib
from preprocess import preprocess_data

X_train, X_test, y_train, y_test = preprocess_data("../data/iris.dataset.csv")

model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, "../models/linear_model.pkl")

print("Model trained and saved successfully")
