from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import joblib
import pandas as pd

app = FastAPI()

model = tf.keras.models.load_model("saved_model.keras")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoders.pkl")
dataset = pd.read_csv("predictive_maintenance.csv")

class InputData(BaseModel):
    MachineID: str

def fetch_data(machine_id: str):
    data_csv = dataset[dataset["Product ID"] == machine_id]

    if data_csv.empty:
        raise HTTPException(status_code=404, detail=f"No data found for Machine ID: {machine_id}")
    
    features = np.array([[
        data_csv["Type"].iloc[0],
        data_csv["Air temperature [K]"].iloc[0],
        data_csv["Process temperature [K]"].iloc[0],
        data_csv["Rotational speed [rpm]"].iloc[0],
        data_csv["Torque [Nm]"].iloc[0],
        data_csv["Tool wear [min]"].iloc[0]
    ]])

    return features


def preprocess(features):
    type_encoder = encoder["Type"]

    encoded_type = type_encoder.transform([features[0][0]])[0]

    numeric_part = features[0][1:].reshape(1, -1)
    scaled_numeric = scaler.transform(numeric_part)[0]

    final_features = np.hstack([[encoded_type], scaled_numeric])

    return final_features.reshape(1, -1)


@app.post("/classification")
def classification(input_data: InputData):
    reverse_encoder = encoder["Failure Type"]

    data = fetch_data(input_data.MachineID)
    preprocessed_data = preprocess(data)
    predict_result = model.predict(preprocessed_data)

    cls_index = int(np.argmax(predict_result))
    cls_label = reverse_encoder.inverse_transform([cls_index])[0]

    return {
        "Machine ID": input_data.MachineID,
        "Type": data[0][0],
        "Air temperature [K]": data[0][1],
        "Process temperature [K]": data[0][2],
        "Rotational speed [rpm]": data[0][3],
        "Torque [Nm]": data[0][4],
        "Tool wear [min]": data[0][5],
        "Predicted Failure Type": cls_label
    }


@app.get("/ping")
def ping():
    return {"status": "OK"}
