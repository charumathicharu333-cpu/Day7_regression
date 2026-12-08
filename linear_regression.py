
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Step 1: Create housing dataset
data = {
    "Area": [500, 800, 1000, 1200, 1500,
             1800, 2000, 2200, 2500, 3000],
    "Price": [25, 40, 50, 60, 75,
              90, 100, 110, 125, 150]
}

df = pd.DataFrame(data)

print("Housing Dataset:")
print(df)

# Step 2: Separate input and output
X = df[["Area"]]
y = df["Price"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict house prices
y_pred = model.predict(X_test)

print("\nActual Prices:", list(y_test))
print("Predicted Prices:", y_pred)

# Step 6: Evaluate model
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Mean Squared Error:", mse)
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Step 7: Predict a new house price
new_house = pd.DataFrame({"Area": [1600]})
predicted_price = model.predict(new_house)

print("\nPredicted price for 1600 sq.ft house:",
      predicted_price[0], "Lakhs")

# Step 8: Visualize results
plt.scatter(X, y, color="blue", label="Actual Prices")
plt.plot(X, model.predict(X), color="red", label="Regression Line")

plt.xlabel("House Area (sq.ft)")
plt.ylabel("House Price (Lakhs)")
plt.title("House Price Prediction using Linear Regression")
plt.legend()
plt.grid()
plt.show()
