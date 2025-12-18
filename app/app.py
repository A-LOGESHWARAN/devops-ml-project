from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(model_path)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["text"]
    prediction = model.predict([data])[0]
    return jsonify({"prediction": int(prediction)})

@app.route("/")
def home():
    return "ML DevOps App Running"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
