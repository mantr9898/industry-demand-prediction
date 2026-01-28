import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# Load dataset
df = pd.read_csv("dataset/industry_demand_1500_rows_with_prediction.csv")

# Features & Target
X = df[["Historical_Demand"]]
y = df["Future_Demand"]


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("Model Accuracy (R2 Score):", round(r2 * 100, 2), "%")
print("RMSE:", round(rmse, 2))

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/demand_model.pkl")

print(" ML Model trained and saved successfully")
