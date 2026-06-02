from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and columns
model = joblib.load("house_price_model.pkl")
columns = joblib.load("model_columns.pkl")


def get_locations():
    return sorted([
        col for col in columns
        if col not in ['total_sqft', 'bath', 'bhk']
    ])


@app.route('/')
def home():
    return render_template("landing.html")


@app.route('/predictor', methods=['GET', 'POST'])
def predictor():
    if request.method == 'POST':
        location = request.form['location']
        sqft = float(request.form['sqft'])
        bath = float(request.form['bath'])
        bhk = float(request.form['bhk'])

        data = pd.DataFrame([[0] * len(columns)], columns=columns)

        data['total_sqft'] = sqft
        data['bath'] = bath
        data['bhk'] = bhk

        if location in data.columns:
            data[location] = 1

        prediction = max(0, model.predict(data)[0])

        if prediction >= 100:
            price_text = f"₹ {prediction/100:.2f} Crore"
        else:
            price_text = f"₹ {prediction:.2f} Lakhs"

        return render_template(
            "index.html",
            locations=get_locations(),
            selected_location=location,
            sqft=sqft,
            bath=int(bath),
            bhk=int(bhk),
            prediction_text=f"Estimated House Price: {price_text}"
        )
    
    return render_template(
        "index.html",
        locations=get_locations()
    )


@app.route('/predict', methods=['POST'])
def predict():

    location = request.form['location']
    sqft = float(request.form['sqft'])
    bath = float(request.form['bath'])
    bhk = float(request.form['bhk'])

    data = pd.DataFrame([[0] * len(columns)], columns=columns)

    data['total_sqft'] = sqft
    data['bath'] = bath
    data['bhk'] = bhk

    if location in data.columns:
        data[location] = 1

    prediction = max(0, model.predict(data)[0])

    if prediction >= 100:
        price_text = f"₹ {prediction/100:.2f} Crore"
    else:
        price_text = f"₹ {prediction:.2f} Lakhs"

    return render_template(
        "index.html",
        locations=get_locations(),
        selected_location=location,
        sqft=sqft,
        bath=int(bath),
        bhk=int(bhk),
        prediction_text=f"Estimated House Price: {price_text}"
    )


if __name__ == "__main__":
    app.run(debug=True)