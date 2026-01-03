from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import keras
import joblib
import pandas as pd
import tensorflow as tf
from datetime import datetime

app = FastAPI()
LOOK_BACK = 20
INTERVAL = 60
dataset = pd.read_csv("/home/fredly/0 Fredly Sukrata/0 Classification_Machine Predictive Maintenance Classification/ML Model/0 Update Dataset/[Updated] Predictive Maintenance.csv")
dataset["Timestamp"] = pd.to_datetime(dataset["Timestamp"])

# Essentials Model Import
classfication_model_path = "/home/fredly/0 Fredly Sukrata/0 Classification_Machine Predictive Maintenance Classification/ML Model/1 Classification Model/classification_model.keras"
forecast_model_l_path = "/home/fredly/0 Fredly Sukrata/0 Classification_Machine Predictive Maintenance Classification/ML Model/3 Forecasting Model/l_model.keras"
forecast_model_m_path = "/home/fredly/0 Fredly Sukrata/0 Classification_Machine Predictive Maintenance Classification/ML Model/3 Forecasting Model/m_model.keras"
forecast_model_h_path = "/home/fredly/0 Fredly Sukrata/0 Classification_Machine Predictive Maintenance Classification/ML Model/3 Forecasting Model/h_model.keras"
label_encoder_path = "/home/fredly/0 Fredly Sukrata/0 Classification_Machine Predictive Maintenance Classification/ML Model/1 Classification Model/classification_label_encoders.pkl"
scaler_path = "/home/fredly/0 Fredly Sukrata/0 Classification_Machine Predictive Maintenance Classification/ML Model/1 Classification Model/classification_scaler.pkl"

classification_model = keras.models.load_model(classfication_model_path)
forecast_model_l = keras.models.load_model(forecast_model_l_path)
forecast_model_m = keras.models.load_model(forecast_model_m_path)
forecast_model_h = keras.models.load_model(forecast_model_h_path)
label_encoders = joblib.load(label_encoder_path)
scaler = joblib.load(scaler_path)

def time_adjustment():
    current_dt = datetime.now()

    hour = current_dt.hour

    if hour < 8:
        hour = 8
    elif hour > 17:
        hour = 17

    adjusted_dt = current_dt.replace(hour=hour, minute=0, second=0, microsecond=0)

    return adjusted_dt.strftime("%Y-%m-%d %H:%M:%S")

def fetch_data_classification(machine_id: str):
    date = time_adjustment()

    data = dataset[(dataset['Product ID'] == machine_id) & (dataset["Timestamp"] == date)]

    features = np.array([[
        data["Type"].iloc[0],
        data["Air temperature [K]"].iloc[0],
        data["Process temperature [K]"].iloc[0],
        data["Rotational speed [rpm]"].iloc[0],
        data["Torque [Nm]"].iloc[0],
        data["Tool wear [min]"].iloc[0],
        data["Target"].iloc[0]
    ]])

    return features

def preprocess_classification(features):
    type_encoder = label_encoders["Type"]

    encoded_type = type_encoder.transform([features[0][0]])[0]

    numeric_part = features[0][1:].reshape(1, -1)
    scaled_numeric = scaler.transform(numeric_part)[0]

    final_features = np.hstack([[encoded_type], scaled_numeric])

    return final_features.reshape(1, -1)

def fetch_data_forecast(machine_id: str):
    machine_type = machine_id[0].lower()
    date = time_adjustment()

    matching_rows = dataset[
        (dataset["Product ID"] == machine_id) &
        (dataset["Timestamp"] == date)
    ]
    
    if matching_rows.empty:
        print(f"[WARN] No timestamp match for {machine_id} at {date}.")
        return None, None

    last_index = matching_rows.index[0]
    first_index = last_index - LOOK_BACK

    if first_index < 0:
        print("[WARN] Not enough historical data for look_back window.")
        return None, None

    data_window = dataset.iloc[first_index: last_index]
    
    return data_window, machine_type, date

def preprocess_forecast(data_window: pd.DataFrame):
    data_window = data_window.drop(columns=['Unnamed: 0', 'Product ID', 'Failure Type', 'Timestamp'])

    num_features = data_window.select_dtypes(include='number').columns
    data_window[num_features] = scaler.transform(data_window[num_features])

    skip_list = ["Failure Type"]

    for col, encoder in label_encoders.items():
        if col in skip_list:
            continue

        data_window[col] = encoder.transform(data_window[col])
    
    return data_window

def forecast_next_week(data_window, forecast_model, steps=70):
    window = data_window.values.copy()
    predictions = []
    
    for _ in range(steps):
        raw_output = forecast_model.predict(window[np.newaxis, ...])[0]

        # If the model outputs multiple steps, reshape safely
        if raw_output.size % window.shape[1] != 0:
            raise ValueError(
                f"Forecast model output size {raw_output.size} is incompatible "
                f"with expected feature count {window.shape[1]}"
            )

        num_features = window.shape[1]
        num_steps = raw_output.size // num_features

        # Take the FIRST predicted step
        next_step = raw_output.reshape(num_steps, num_features)[0]

        # Ensure (1, features)
        next_step = next_step.reshape(1, num_features)

        predictions.append(next_step.flatten())

        # Slide window
        window = np.vstack([window[1:], next_step])

    return pd.DataFrame(predictions, columns=data_window.columns)

def get_first_failure(classification_result, start_timestamp):
    normal_condition = ["No Failure", "Maintenance"]

    for i, label in enumerate(classification_result):
        if label in normal_condition:
            continue
        
        failure_type = label
        failure_countdown = i
        failure_timestamp = start_timestamp + pd.Timedelta(minutes=i * INTERVAL)

        return failure_type, failure_timestamp, failure_countdown
    
    failure_type = "No Failure"
    failure_countdown = None
    failure_timestamp = None

    return failure_type, failure_timestamp, failure_countdown

def to_python(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o

@app.post("/predictive-maintenance/{machine_id}")
def predictive(machine_id: str):
    # Classification
    reverse_encoder = label_encoders["Failure Type"]

    data = fetch_data_classification(machine_id)
    preprocessed_classification_data = preprocess_classification(data)
    
    predicted_result = classification_model.predict(preprocessed_classification_data)
    cls_index = int(np.argmax(predicted_result))
    cls_label = reverse_encoder.inverse_transform([cls_index])[0]

    # Forecasting
    data_window, machine_type, date = fetch_data_forecast(machine_id)

    if data_window is None:
        raise HTTPException(status_code=404, detail="Insufficient historical data for forecasting.")

    preprocessed_forecast_data = preprocess_forecast(data_window)

    model_map = {
        "l": forecast_model_l,
        "m": forecast_model_m,
        "h": forecast_model_h
    }

    model = model_map.get(machine_type)
    if model is None:
        raise HTTPException(status_code=400, detail=f"Invalid machine type: {machine_type}")

    forecasted_data = forecast_next_week(preprocessed_forecast_data, model, steps=70)

    classification_result = classification_model.predict(forecasted_data).argmax(axis=1)
    decoded_forecast_failure_type = reverse_encoder.inverse_transform(classification_result)

    start_dt = pd.to_datetime(date)
    failure_type, failure_timestamp, failure_countdown = get_first_failure(
        decoded_forecast_failure_type, start_dt
    )

    response = {
        "Machine ID": machine_id,
        "Type": to_python(data[0][0]),
        "Air temperature [K]": to_python(data[0][1]),
        "Process temperature [K]": to_python(data[0][2]),
        "Rotational speed [rpm]": to_python(data[0][3]),
        "Torque [Nm]": to_python(data[0][4]),
        "Tool wear [min]": to_python(data[0][5]),
        "Predicted Failure Type": cls_label
    }

    if (failure_type != "No Failure") & (cls_label != "Maintenance"):
        response = {
            **response,
            "Forecast Failure Type": to_python(failure_type),
            "Forecast Failure Timestamp": str(failure_timestamp),
            "Forecast Failure Countdown": to_python(failure_countdown)
        }

    return response

@app.post("/full-request")
def full_request():
    list_machine_id = [
        'H_001', 'H_002', 'L_001', 'L_002', 'L_003', 'L_004', 'L_005',
        'L_006', 'L_007', 'L_008', 'L_009', 'L_010', 'L_011', 'L_012',
        'M_001', 'M_002', 'M_003', 'M_004', 'M_005', 'M_006'
    ]

    full_response = []

    for machine_id in list_machine_id:
        new_response = predictive(machine_id)
        full_response.append(new_response)

    return full_response

@app.get("/ping")
def ping():
    return {"status": "OK"}