from flask import Flask, request, jsonify
import joblib
import pandas as pd

app=Flask(__name__)

model = joblib.load('model.pkl')
@app.route("/")

def home():
    return "welcome to the app"

@app.route("/predict ",methods=["POST"])
def predict():
    data=request.get_json()
    hours=data["hours"]
    df=pd.DataFrame({
        "hours":[hours]
    })
    prediction=model.predict(df)
    return jsonify({
        "predicted_marks":float(prediction[0])
    })

if __name__=="__main__":
    app.run(debug=True)
    