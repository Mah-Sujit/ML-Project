from flask import Flask, request, render_template
import numpy as np
import pandas as pd

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    try:
        # Pull values from form (ensure these 'name' attributes exist in home.html)
        gender = request.form.get("gender")
        ethnicity = request.form.get("ethnicity")  # maps to race_ethnicity
        parental = request.form.get("parental_level_of_education")
        lunch = request.form.get("lunch")
        prep = request.form.get("test_preparation_course")

        # Correct mapping (don't swap!)
        reading_score = float(request.form.get("reading_score"))
        writing_score = float(request.form.get("writing_score"))

        data = CustomData(
            gender=gender,
            race_ethnicity=ethnicity,
            parental_level_of_education=parental,
            lunch=lunch,
            test_preparation_course=prep,
            reading_score=reading_score,
            writing_score=writing_score,
        )

        pred_df = data.get_data_as_data_frame()
        pipeline = PredictPipeline()
        results = pipeline.predict(pred_df)

        return render_template("home.html", results=float(results[0]))

    except (TypeError, ValueError):
        # Missing or non-numeric scores
        return render_template("home.html", error="Please enter numeric Reading/Writing scores.")
    except Exception as e:
        # Generic server-side error
        return render_template("home.html", error=f"Internal error: {e}")

@app.route("/healthz")
def healthz():
    return {"status": "ok"}, 200

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
