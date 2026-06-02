import pandas as pd

df = pd.read_csv("house_price_ml_ready.csv")

df = df.drop(
    ['area_type',
     'availability',
     'size',
     'balcony',
     'price_per_sqft'],
    axis='columns'
)

print(df.head())
dummies = pd.get_dummies(df.location, drop_first=True)

df = pd.concat([df, dummies], axis='columns')

df = df.drop('location', axis='columns')

print(df.head())
X = df.drop('price', axis='columns')

y = df.price
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=10
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
score = model.score(X_test, y_test)

print("Accuracy:", score)
prediction = model.predict([X_test.iloc[0]])

print("Predicted Price:", prediction[0])
print("Actual Price:", y_test.iloc[0])

import joblib

joblib.dump(model, "house_price_model.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("Model Saved!")
print("Columns Saved!")