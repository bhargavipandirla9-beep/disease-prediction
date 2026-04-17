from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model and encoder
model = joblib.load("App/model/fine_tune.pkl")
le = joblib.load("../Data/label_encoder.pkl")

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    # Get input values
    features = [
        int(request.form["fever"]),
        int(request.form["cough"]),
        int(request.form["headache"]),
        int(request.form["fatigue"]),
        int(request.form["body_pain"]),
        int(request.form["sore_throat"]),
        int(request.form["breathing_difficulty"]),
        int(request.form["age"])
    ]

    # Predict disease
    prediction = model.predict([features])[0]
    probabilities = model.predict_proba([features])[0]

    result = le.inverse_transform([prediction])[0]
    confidence = round(max(probabilities) * 100, 2)

    # 🔥 Risk level logic
    if confidence > 85:
        risk = "High"
    elif confidence > 60:
        risk = "Medium"
    else:
        risk = "Low"

    # 💡 Suggestions
    suggestions = {
        "Flu": "Take rest, drink fluids, and consult a doctor if needed.",
        "Cold": "Stay hydrated and take steam inhalation.",
        "COVID-19": "Isolate and consult a doctor immediately.",
        "Malaria": "Seek medical attention and proper medication.",
        "Migraine": "Rest in a dark room and avoid stress.",
        "Fatigue": "Maintain good sleep and healthy diet."
    }

    suggestion = suggestions.get(result, "Consult a doctor.")

    # Send all data to HTML
    return render_template(
        "index.html",
        prediction_text=result,
        confidence=confidence,
        suggestion=suggestion,
        risk=risk,
        form_data=request.form
    )

# Run app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)