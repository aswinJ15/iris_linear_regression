import joblib
from sklearn.metrics import mean_squared_error, r2_score
from preprocess import preprocess_data

X_train, X_test, y_train, y_test = preprocess_data("../data/iris.dataset.csv")

model = joblib.load("../models/linear_model.pkl")

y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
