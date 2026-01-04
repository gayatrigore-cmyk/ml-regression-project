from flask import Flask, render_template, request
import pickle
import pandas as pd
import patsy.eval

app = Flask(__name__)

# Workaround for patsy frame inspection issue during unpickling
original_capture = patsy.eval.EvalEnvironment.capture

@staticmethod
def safe_capture(eval_env, reference=1):
    import inspect
    frame = inspect.currentframe()
    if frame is None:
        return patsy.eval.EvalEnvironment({})
    try:
        return original_capture(eval_env, reference)
    finally:
        del frame

patsy.eval.EvalEnvironment.capture = safe_capture

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form values
        hp = float(request.form["HP"])
        sp = float(request.form["SP"])
        vol = float(request.form["VOL"])

        # Create DataFrame (IMPORTANT for statsmodels)
        input_data = pd.DataFrame({
            "VOL": [vol],
            "SP": [sp],
            "HP": [hp]
        })

        # Predict MPG
        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Mileage (MPG): {prediction:.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Error in prediction. Please enter valid values."
        )

if __name__ == "__main__":
    app.run(debug=True)
