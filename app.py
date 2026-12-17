
from flask import Flask, render_template, request
import pandas as pd

from main import (
    train_model,
    numeric_features,
    categorical_features
)

app = Flask(__name__)

model, metrics = train_model()

cities = [
    "Seattle", "Renton", "Kent", "Bellevue",
    "Redmond", "Kirkland", "Shoreline",
    "Issaquah", "Sammamish", "Auburn",
    "Federal Way", "Bothell", "Woodinville",
    "Other"
]


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    values = {
        "bedrooms": "3",
        "bathrooms": "2",
        "sqft_living": "1800",
        "sqft_lot": "5000",
        "floors": "1",
        "waterfront": "0",
        "view": "0",
        "condition": "3",
        "sqft_above": "1500",
        "sqft_basement": "300",
        "yr_built": "2000",
        "yr_renovated": "0",
        "city": "Seattle",
        "statezip": "WA 98103"
    }

    if request.method == "POST":

        values.update(request.form.to_dict())

        try:
            input_data = {}

            for col in numeric_features:
                input_data[col] = float(request.form[col])

            for col in categorical_features:
                input_data[col] = request.form[col]

            input_df = pd.DataFrame([input_data])

            prediction = float(model.predict(input_df)[0])

            prediction = max(0, prediction)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        metrics=metrics,
        cities=cities,
        values=values,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
