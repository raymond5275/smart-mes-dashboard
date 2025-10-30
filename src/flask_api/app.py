from flask import Flask, jsonify, request
import joblib, pandas as pd

app = Flask(__name__)
model = joblib.load("C:\Projects\smart-mes-dashboard\models\model.pkl")

@app.route("/predict", methods=["POST"])
def predict_failure():
    data = pd.DataFrame(request.json)
    prob = model.predict_proba(data)[0,1]
    return jsonify({"failure_probability": round(float(prob), 2)})

if __name__ == "__main__":
    app.run(debug=True)
