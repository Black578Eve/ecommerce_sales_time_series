import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

# 1. Data - Time Series
data = {
    'Day': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Sales': [120, 135, 140, 160, 200, 350, 380, 150, 145, 155]
}
df = pd.DataFrame(data)

# 2. Training and Testing 
X = df[['Day']]
y = df['Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Training - Decision Tree, like Project 2 but for numbers
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

# 4. Testing + Metrics - MAE, like Viju
y_pred = model.predict(X_test)
print("Prediction:", y_pred)
print("Real:", list(y_test))
print("MAE:", mean_absolute_error(y_test, y_pred))

# 5. Forecasting - Next 3 Days
future = pd.DataFrame({'Day': [11, 12, 13]})
print("Next 3 Days Forecast:", model.predict(future))